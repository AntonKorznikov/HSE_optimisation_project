import argparse
import json
import os
from typing import Dict

import torch
from torch.utils.tensorboard import SummaryWriter

from data import SyntheticConfig, SyntheticActivationSampler, ensure_dir
from metrics import avg_max_cosine, log_scalar, mean_max_intra_dict_cosine

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.autograd as autograd
from dataclasses import dataclass


class BaseAutoencoder(nn.Module):
    """Base class for autoencoder models."""

    def __init__(self, cfg):
        super().__init__()

        self.config = cfg
        torch.manual_seed(self.config["seed"])

        self.b_dec = nn.Parameter(torch.zeros(self.config["act_size"]))
        self.b_enc = nn.Parameter(torch.zeros(self.config["dict_size"]))
        self.W_enc = nn.Parameter(
            torch.nn.init.kaiming_uniform_(
                torch.empty(self.config["act_size"], self.config["dict_size"])
            )
        )
        self.W_dec = nn.Parameter(
            torch.nn.init.kaiming_uniform_(
                torch.empty(self.config["dict_size"], self.config["act_size"])
            )
        )
        self.W_dec.data[:] = self.W_enc.t().data
        self.W_dec.data[:] = self.W_dec / self.W_dec.norm(dim=-1, keepdim=True)
        self.num_batches_not_active = torch.zeros((self.config["dict_size"],)).to(
            cfg["device"]
        )

        self.to(cfg["dtype"]).to(cfg["device"])
        
        # self.dtype = cfg["dtype"]
        self.device = cfg['device']
        
        # cfg = CustomSaeConfig(
        #     d_in=cfg["act_size"], 
        #     d_sae=cfg['dict_size'], 
        #     model_name=cfg["model_name"],
        #     dtype = cfg['dtype'],
        #     architecture = 'topk',
        #     training_tokens = cfg['num_tokens'],
        #     model_from_pretrained_kwargs = {}, 
        #     hook_name = cfg['hook_point'], 
        #     hook_layer = cfg['layer'],
        #     hook_head_index = None,
        #     prepend_bos = True, 
        #     normalize_activations = False,
        #     )
        
        # self.cfg = cfg

    def preprocess_input(self, x):
        if self.config["input_unit_norm"]:
            x_mean = x.mean(dim=-1, keepdim=True)
            x = x - x_mean
            x_std = x.std(dim=-1, keepdim=True)
            x = x / (x_std + 1e-5)
            return x, x_mean, x_std
        return x, None, None

    def postprocess_output(self, x_reconstruct, x_mean, x_std):
        if self.config["input_unit_norm"]:
            x_reconstruct = x_reconstruct * x_std + x_mean
        return x_reconstruct

    @torch.no_grad()
    def make_decoder_weights_and_grad_unit_norm(self):
        W_dec_normed = self.W_dec / self.W_dec.norm(dim=-1, keepdim=True)
        W_dec_grad_proj = (self.W_dec.grad * W_dec_normed).sum(
            -1, keepdim=True
        ) * W_dec_normed
        self.W_dec.grad -= W_dec_grad_proj
        self.W_dec.data = W_dec_normed

    @torch.no_grad()
    def update_inactive_features(self, acts):
        self.num_batches_not_active += (acts.sum(0) == 0).float()
        self.num_batches_not_active[acts.sum(0) > 0] = 0

    def encode(self, x):
        raise NotImplementedError("Encode method must be implemented by subclasses")



class BatchTopKSAE(BaseAutoencoder):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.register_buffer('threshold', torch.tensor(0.0))
        
    def compute_activations(self, x):
        x_cent = x - self.b_dec
        pre_acts = x_cent @ self.W_enc
        acts = F.relu(pre_acts)
        
        if self.training:
            # Per-example TopK: select top_k features independently for each row
            topk_vals, topk_idx = torch.topk(
                acts,
                self.config["top_k"],
                dim=-1,
            )
            acts_topk = torch.zeros_like(acts)
            acts_topk.scatter_(-1, topk_idx, topk_vals)
        else:
            acts_topk = torch.where(acts > self.threshold, acts, torch.zeros_like(acts))
        
        return acts, acts_topk

    def forward(self, x):
        x, x_mean, x_std = self.preprocess_input(x)
        acts, acts_topk = self.compute_activations(x)
        x_reconstruct = acts_topk @ self.W_dec + self.b_dec
        self.update_threshold(acts_topk)
        self.update_inactive_features(acts_topk)
        output = self.get_loss_dict(x, x_reconstruct, acts, acts_topk, x_mean, x_std)
        return output

    def encode(self, x):
        x, x_mean, x_std = self.preprocess_input(x)
        self.x_mean = x_mean
        self.x_std = x_std
        acts, acts_topk = self.compute_activations(x)
        return acts_topk
    
    def decode(self, acts_topk):
        x_reconstruct = acts_topk @ self.W_dec + self.b_dec
        return self.postprocess_output(x_reconstruct, self.x_mean, self.x_std)

    def get_loss_dict(self, x, x_reconstruct, acts, acts_topk, x_mean, x_std):
        l2_loss = (x_reconstruct.float() - x.float()).pow(2).mean()
        l1_norm = acts_topk.float().abs().sum(-1).mean()
        l1_loss = self.config["l1_coeff"] * l1_norm
        l0_norm = (acts_topk > 0).float().sum(-1).mean()
        aux_loss = self.get_auxiliary_loss(x, x_reconstruct, acts)
        loss = l2_loss + l1_loss + aux_loss
        num_dead_features = (
            self.num_batches_not_active > self.config["n_batches_to_dead"]
        ).sum()
        sae_out = self.postprocess_output(x_reconstruct, x_mean, x_std)
        output = {
            "sae_out": sae_out,
            "feature_acts": acts_topk,
            "num_dead_features": num_dead_features,
            "loss": loss,
            "l1_loss": l1_loss,
            "l2_loss": l2_loss,
            "l0_norm": l0_norm,
            "l1_norm": l1_norm,
            "aux_loss": aux_loss,
            "threshold": self.threshold,
        }
        return output

    def get_auxiliary_loss(self, x, x_reconstruct, acts):
        dead_features = self.num_batches_not_active >= self.config["n_batches_to_dead"]
        if dead_features.sum() > 0:
            residual = x.float() - x_reconstruct.float()
            acts_topk_aux = torch.topk(
                acts[:, dead_features],
                min(self.config["top_k_aux"], dead_features.sum()),
                dim=-1,
            )
            acts_aux = torch.zeros_like(acts[:, dead_features]).scatter(
                -1, acts_topk_aux.indices, acts_topk_aux.values
            )
            x_reconstruct_aux = acts_aux @ self.W_dec[dead_features]
            l2_loss_aux = (
                self.config["aux_penalty"]
                * (x_reconstruct_aux.float() - residual.float()).pow(2).mean()
            )
            return l2_loss_aux
        return torch.tensor(0, dtype=x.dtype, device=x.device)
        
    @torch.no_grad()
    def update_threshold(self, acts_topk, lr=0.01):
        positive_mask = acts_topk > 0
        if positive_mask.any():
            min_positive = acts_topk[positive_mask].min()
            self.threshold = (1 - lr) * self.threshold + lr * min_positive


def build_sae_config(
    act_size: int,
    dict_size: int,
    top_k: int,
    device: str,
    seed: int,
    dtype: torch.dtype,
) -> Dict:
    cfg = {
        "seed": seed,
        "act_size": act_size,
        "dict_size": dict_size,
        "top_k": top_k,
        "top_k_aux": max(1, act_size // 2),
        "aux_penalty": 1.0 / 32.0,
        "l1_coeff": 0.0,
        "n_batches_to_dead": 1000000,
        "input_unit_norm": False,
        "dtype": dtype,
        "device": device,
    }
    return cfg


def save_checkpoint(save_dir: str, sae: BatchTopKSAE, sae_cfg: Dict, step: int) -> None:
    ensure_dir(save_dir)
    payload = {
        "state_dict": {
            "W_dec": sae.W_dec.detach().cpu(),
            "W_enc": sae.W_enc.detach().cpu(),
            "b_dec": sae.b_dec.detach().cpu(),
            "b_enc": sae.b_enc.detach().cpu(),
        },
        "config": sae_cfg,
        "step": step,
    }
    torch.save(payload, os.path.join(save_dir, f"batch_topk_step_{step}.pt"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=50_000)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--act-size", type=int, default=100)
    parser.add_argument("--dict-size", type=int, default=5000)
    parser.add_argument("--k", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument(
        "--lr-schedule",
        type=str,
        default="none",
        choices=["none", "sqrt", "inv", "cosine"],
        help="Learning rate schedule; mainly intended for SGD. 'sqrt' uses 1/sqrt(t), 'inv' uses 1/t.",
    )
    parser.add_argument(
        "--lr-min",
        type=float,
        default=0.0,
        help="Minimum LR for cosine schedule.",
    )
    parser.add_argument(
        "--optimizer",
        type=str,
        default="adam",
        choices=["sgd", "adam", "adamw", "rmsprop", "adagrad", "adamax"],
        help="Optimizer to use for training.",
    )
    parser.add_argument(
        "--momentum",
        type=float,
        default=0.9,
        help="Momentum for SGD (ignored for other optimizers).",
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=0.0,
        help="Weight decay for optimizers that support it.",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--log-every", type=int, default=5)
    parser.add_argument("--metric-every", type=int, default=500)
    parser.add_argument("--run-dir", type=str, default="runs/toy_sae/batch_topk/seed_0")
    parser.add_argument("--gt-path", type=str, default="")
    parser.add_argument("--probs-path", type=str, default="")
    args = parser.parse_args()

    device = torch.device(args.device)
    dtype = torch.float32

    # Synthetic data
    synth_cfg = SyntheticConfig(
        act_size=args.act_size, dict_size=args.dict_size, seed=args.seed, device=args.device, dtype=dtype
    )
    if args.gt_path and args.probs_path:
        gt_loaded = torch.load(args.gt_path, map_location="cpu")
        probs_loaded = torch.load(args.probs_path, map_location="cpu")
        sampler = SyntheticActivationSampler(synth_cfg, gt_dictionary=gt_loaded, probs=probs_loaded)
    else:
        # Try to reuse existing assets in run directory
        gt_local_path = os.path.join(args.run_dir, "gt_dictionary.pt")
        probs_local_path = os.path.join(args.run_dir, "feature_probs.pt")
        if os.path.exists(gt_local_path) and os.path.exists(probs_local_path):
            gt_loaded = torch.load(gt_local_path, map_location="cpu")
            probs_loaded = torch.load(probs_local_path, map_location="cpu")
            sampler = SyntheticActivationSampler(synth_cfg, gt_dictionary=gt_loaded, probs=probs_loaded)
        else:
            sampler = SyntheticActivationSampler(synth_cfg)
    gt_dict = sampler.get_gt_dictionary()

    # SAE
    sae_cfg = build_sae_config(
        act_size=args.act_size,
        dict_size=args.dict_size,
        top_k=args.k,
        device=args.device,
        seed=args.seed,
        dtype=dtype,
    )
    sae = BatchTopKSAE(sae_cfg).to(device=device, dtype=dtype)
    sae.train()

    # Optimizer selection
    if args.optimizer == "sgd":
        opt = torch.optim.SGD(
            sae.parameters(),
            lr=args.lr,
            momentum=args.momentum,
            weight_decay=args.weight_decay,
        )
    elif args.optimizer == "adam":
        opt = torch.optim.Adam(
            sae.parameters(),
            lr=args.lr,
            betas=(0.9, 0.999),
            weight_decay=args.weight_decay,
        )
    elif args.optimizer == "adamw":
        opt = torch.optim.AdamW(
            sae.parameters(),
            lr=args.lr,
            betas=(0.9, 0.999),
            weight_decay=args.weight_decay,
        )
    elif args.optimizer == "rmsprop":
        opt = torch.optim.RMSprop(
            sae.parameters(),
            lr=args.lr,
            momentum=args.momentum,
            weight_decay=args.weight_decay,
        )
    elif args.optimizer == "adagrad":
        opt = torch.optim.Adagrad(
            sae.parameters(),
            lr=args.lr,
            weight_decay=args.weight_decay,
        )
    elif args.optimizer == "adamax":
        opt = torch.optim.Adamax(
            sae.parameters(),
            lr=args.lr,
            weight_decay=args.weight_decay,
        )
    else:
        raise ValueError(f"Unknown optimizer: {args.optimizer}")

    # Optional LR scheduler (e.g., for SGD in non-convex settings)
    scheduler = None
    if args.lr_schedule == "sqrt":
        # Classical non-convex SGD schedule: eta_t = eta_0 / sqrt(t)
        def lr_lambda(step: int) -> float:
            if step <= 0:
                return 1.0
            return 1.0 / (step ** 0.5)

        scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lr_lambda)
    elif args.lr_schedule == "inv":
        # Inverse time decay: eta_t = eta_0 / t
        def lr_lambda(step: int) -> float:
            if step <= 0:
                return 1.0
            return 1.0 / float(step)

        scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lr_lambda)
    elif args.lr_schedule == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=args.steps, eta_min=args.lr_min
        )

    # Logging
    tb_dir = os.path.join(args.run_dir, "tb")
    ckpt_dir = os.path.join(args.run_dir, "checkpoints")
    ensure_dir(tb_dir)
    ensure_dir(ckpt_dir)
    writer = SummaryWriter(log_dir=tb_dir)

    # Save config
    with open(os.path.join(args.run_dir, "config.json"), "w") as f:
        json.dump(
            {
                "steps": args.steps,
                "batch_size": args.batch_size,
                "act_size": args.act_size,
                "dict_size": args.dict_size,
                "k": args.k,
                "lr": args.lr,
                "optimizer": args.optimizer,
                "momentum": args.momentum,
                "weight_decay": args.weight_decay,
                "seed": args.seed,
                "device": args.device,
            },
            f,
            indent=2,
        )

    # Save GT dictionary and feature probabilities only if not provided externally
    if not args.gt_path or not args.probs_path:
        gt_local_path = os.path.join(args.run_dir, "gt_dictionary.pt")
        probs_local_path = os.path.join(args.run_dir, "feature_probs.pt")
        if not (os.path.exists(gt_local_path) and os.path.exists(probs_local_path)):
            torch.save(gt_dict.detach().cpu(), gt_local_path)
            torch.save(sampler.get_feature_probs().detach().cpu(), probs_local_path)

    last_grad_norm = None

    for step in range(1, args.steps + 1):
        x = sampler.sample(args.batch_size).to(device=device, dtype=dtype)
        out = sae(x)
        loss = out["loss"]
        loss.backward()
        # Gradient norm (before clipping) returned by clip_grad_norm_
        last_grad_norm = torch.nn.utils.clip_grad_norm_(sae.parameters(), 1.0)
        sae.make_decoder_weights_and_grad_unit_norm()
        opt.step()
        if scheduler is not None:
            scheduler.step()
        opt.zero_grad(set_to_none=True)

        if step % args.log_every == 0:
            # Scalars from model output
            for key in ["loss", "l2_loss", "l1_loss", "l0_norm", "l1_norm"]:
                if key in out:
                    val = out[key]
                    val = val.item() if isinstance(val, torch.Tensor) else float(val)
                    log_scalar(writer, f"train/{key}", val, step)
            if "num_dead_features" in out:
                log_scalar(writer, "train/num_dead_features", float(out["num_dead_features"]), step)
            if "threshold" in out:
                val = out["threshold"]
                if isinstance(val, torch.Tensor):
                    val = float(val.detach().cpu().item())
                log_scalar(writer, "train/threshold", val, step)
            # Gradient norm (after clipping call, before optimizer step)
            if last_grad_norm is not None:
                grad_val = last_grad_norm.item() if isinstance(last_grad_norm, torch.Tensor) else float(last_grad_norm)
                log_scalar(writer, "train/grad_norm", grad_val, step)
            # Learning rate (assumes single param group)
            if len(opt.param_groups) > 0 and "lr" in opt.param_groups[0]:
                lr_val = float(opt.param_groups[0]["lr"])
                log_scalar(writer, "train/lr", lr_val, step)
            # Explained variance ratio on current batch
            with torch.no_grad():
                x_hat = out["sae_out"]
                total_var = torch.var(x, dim=0).sum()
                resid = x - x_hat
                unexplained = torch.var(resid, dim=0).sum()
                evr = ((total_var - unexplained) / (total_var + 1e-12)).item()
            log_scalar(writer, "metrics/explained_variance_ratio", evr, step)

        if step % args.metric_every == 0:
            with torch.no_grad():
                avg_cos = avg_max_cosine(gt_dict, sae.W_dec)
            log_scalar(writer, "metrics/avg_max_cosine_gt_to_sae", avg_cos, step)

    # Final metric and checkpoint
    with torch.no_grad():
        avg_cos = avg_max_cosine(gt_dict, sae.W_dec)
    log_scalar(writer, "metrics/avg_max_cosine_gt_to_sae", avg_cos, args.steps)
    with torch.no_grad():
        mmic = mean_max_intra_dict_cosine(sae.W_dec)
    log_scalar(writer, "metrics/mean_max_intra_dict_cosine", mmic, args.steps)
    save_checkpoint(ckpt_dir, sae, sae_cfg, args.steps)
    writer.flush()
    writer.close()


if __name__ == "__main__":
    main()


