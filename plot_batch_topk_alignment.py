import argparse
import os
from typing import Tuple

import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

from data import ensure_dir


def load_gt_and_probs(
    run_dir: str,
    device: torch.device,
    dtype: torch.dtype,
    gt_path: str | None = None,
    probs_path: str | None = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Load GT dictionary and feature probabilities.

    If explicit paths are given, those are used.
    Otherwise, we first look in <run_dir>/gt_dictionary.pt and feature_probs.pt.
    If that fails, we fall back to runs/toy_sae/shared/seed_0 with pattern
    gt_dictionary_*.pt and feature_probs_*.pt.
    """
    # 1) Explicit paths (highest priority)
    if gt_path is not None and probs_path is not None:
        if not os.path.exists(gt_path):
            raise FileNotFoundError(f"Could not find gt_dictionary at {gt_path}")
        if not os.path.exists(probs_path):
            raise FileNotFoundError(f"Could not find feature_probs at {probs_path}")
        gt_dict = torch.load(gt_path, map_location="cpu").to(device=device, dtype=dtype)
        probs = torch.load(probs_path, map_location="cpu").to(device=device, dtype=dtype)
        return gt_dict, probs

    # 2) Local copies in run_dir (what train_batch_topk.py writes)
    local_gt = os.path.join(run_dir, "gt_dictionary.pt")
    local_probs = os.path.join(run_dir, "feature_probs.pt")
    if os.path.exists(local_gt) and os.path.exists(local_probs):
        gt_dict = torch.load(local_gt, map_location="cpu").to(device=device, dtype=dtype)
        probs = torch.load(local_probs, map_location="cpu").to(device=device, dtype=dtype)
        return gt_dict, probs

    # 3) Fallback: shared GT and probs in runs/toy_sae/shared/seed_0
    shared_root = os.path.join("runs", "toy_sae", "shared", "seed_0")
    if os.path.isdir(shared_root):
        # Try to find any file that looks like gt_dictionary_*.pt and feature_probs_*.pt
        shared_files = os.listdir(shared_root)
        gt_candidates = sorted(
            [f for f in shared_files if f.startswith("gt_dictionary") and f.endswith(".pt")]
        )
        prob_candidates = sorted(
            [f for f in shared_files if f.startswith("feature_probs") and f.endswith(".pt")]
        )
        if gt_candidates and prob_candidates:
            gt_path_fallback = os.path.join(shared_root, gt_candidates[0])
            probs_path_fallback = os.path.join(shared_root, prob_candidates[0])
            gt_dict = torch.load(gt_path_fallback, map_location="cpu").to(device=device, dtype=dtype)
            probs = torch.load(probs_path_fallback, map_location="cpu").to(device=device, dtype=dtype)
            return gt_dict, probs

    raise FileNotFoundError(
        "Could not find GT dictionary and feature probabilities. "
        "Tried explicit paths, <run_dir>/gt_dictionary.pt & feature_probs.pt, "
        "and runs/toy_sae/shared/seed_0."
    )


def find_checkpoint(ckpt_dir: str, ckpt_step: int | None) -> str:
    if ckpt_step is not None:
        ckpt_path = os.path.join(ckpt_dir, f"batch_topk_step_{ckpt_step}.pt")
        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(f"Checkpoint for step {ckpt_step} not found at {ckpt_path}")
        return ckpt_path

    if not os.path.isdir(ckpt_dir):
        raise FileNotFoundError(f"Checkpoint directory not found: {ckpt_dir}")

    candidates = []
    for fname in os.listdir(ckpt_dir):
        if fname.startswith("batch_topk_step_") and fname.endswith(".pt"):
            # Expect pattern batch_topk_step_{step}.pt
            step_str = fname[len("batch_topk_step_") : -len(".pt")]
            try:
                step = int(step_str)
                candidates.append((step, fname))
            except ValueError:
                continue

    if not candidates:
        raise FileNotFoundError(f"No batch_topk checkpoints found in {ckpt_dir}")

    best_step, best_fname = max(candidates, key=lambda x: x[0])
    return os.path.join(ckpt_dir, best_fname)


def load_decoder_weights(ckpt_path: str, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    payload = torch.load(ckpt_path, map_location="cpu")
    state_dict = payload.get("state_dict", payload)
    if "W_dec" not in state_dict:
        raise KeyError(f"'W_dec' not found in checkpoint state_dict keys: {list(state_dict.keys())}")
    W_dec = state_dict["W_dec"].to(device=device, dtype=dtype)
    return W_dec


@torch.no_grad()
def compute_max_cosine_per_gt(gt_dict: torch.Tensor, W_dec: torch.Tensor) -> torch.Tensor:
    """
    gt_dict: (D_gt, H)
    W_dec: (D_sae, H)
    Returns:
        max_cos: (D_gt,) tensor where each entry is the maximum cosine similarity
                 between a GT feature and any SAE latent.
    """
    gt_norm = F.normalize(gt_dict, p=2, dim=-1)
    W_norm = F.normalize(W_dec, p=2, dim=-1)
    cos = gt_norm @ W_norm.T  # (D_gt, D_sae)
    max_cos, _ = cos.max(dim=1)
    return max_cos


def plot_histogram(max_cos: torch.Tensor, out_path: str) -> None:
    values = max_cos.detach().cpu().numpy()
    plt.figure(figsize=(6, 4))
    plt.hist(values, bins=200, range=(0.0, 1.0))
    plt.xlabel("max cosine(gt_feature, closest SAE latent)")
    plt.ylabel("count")
    plt.title("Histogram of max cosine per GT feature")
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def plot_scatter(max_cos: torch.Tensor, probs: torch.Tensor, out_path: str) -> None:
    x = max_cos.detach().cpu().numpy()
    # Clamp probabilities to avoid log10(0)
    probs_clamped = torch.clamp(probs, min=1e-20)
    y_log10 = torch.log10(probs_clamped).detach().cpu().numpy()

    plt.figure(figsize=(6, 4))
    plt.scatter(x, y_log10, s=5, alpha=0.4)
    plt.xlabel("max cosine(gt_feature, closest SAE latent)")
    plt.ylabel("log10 activation probability")
    plt.title("GT feature activation probability vs. alignment")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--run-dir",
        type=str,
        default="runs/toy_sae/batch_topk/seed_0",
        help="Directory containing gt_dictionary.pt, feature_probs.pt, and checkpoints/",
    )
    parser.add_argument(
        "--ckpt-step",
        type=int,
        default=None,
        help="Checkpoint step to load; if omitted, uses the latest batch_topk_step_*.pt",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device to put tensors on for cosine computation",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="float32",
        choices=["float32", "float64"],
        help="Floating point dtype for computations",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Where to save plots (default: <run-dir>/plots)",
    )
    parser.add_argument(
        "--gt-path",
        type=str,
        default=None,
        help="Explicit path to GT dictionary tensor (.pt). If set, overrides discovery logic.",
    )
    parser.add_argument(
        "--probs-path",
        type=str,
        default=None,
        help="Explicit path to feature probabilities tensor (.pt). If set, overrides discovery logic.",
    )
    args = parser.parse_args()

    device = torch.device(args.device)
    dtype = torch.float32 if args.dtype == "float32" else torch.float64

    run_dir = args.run_dir
    ckpt_dir = os.path.join(run_dir, "checkpoints")
    ckpt_path = find_checkpoint(ckpt_dir, args.ckpt_step)

    gt_dict, probs = load_gt_and_probs(
        run_dir,
        device=device,
        dtype=dtype,
        gt_path=args.gt_path,
        probs_path=args.probs_path,
    )
    W_dec = load_decoder_weights(ckpt_path, device=device, dtype=dtype)

    max_cos = compute_max_cosine_per_gt(gt_dict, W_dec)

    output_dir = args.output_dir or os.path.join(run_dir, "plots")
    ensure_dir(output_dir)

    hist_path = os.path.join(output_dir, "gt_max_cosine_hist.png")
    scatter_path = os.path.join(output_dir, "gt_max_cosine_vs_log10_prob.png")

    plot_histogram(max_cos, hist_path)
    plot_scatter(max_cos, probs, scatter_path)

    print(f"Saved histogram to {hist_path}")
    print(f"Saved scatter plot to {scatter_path}")


if __name__ == "__main__":
    main()


