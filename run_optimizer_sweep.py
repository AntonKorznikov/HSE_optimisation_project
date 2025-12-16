import argparse
import os
import subprocess
import sys

import torch

from data import SyntheticConfig, SyntheticActivationSampler, ensure_dir


def run(cmd):
    print(f"Running: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--steps", type=int, default=500_000)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--act-size", type=int, default=100)
    parser.add_argument("--dict-size", type=int, default=100 * 32)
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument(
        "--optimizers",
        type=str,
        nargs="+",
        default=["sgd", "adam", "adamw", "rmsprop", "adagrad", "adamax"],
        help="Optimizers to sweep over. Must match train_batch_topk.py choices.",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--runs-root", type=str, default="runs/toy_sae")
    parser.add_argument(
        "--run-alignment-plots",
        action="store_true",
        help="If set, run plot_batch_topk_alignment.py for each finished run.",
    )
    args = parser.parse_args()

    # Prepare root dirs
    root_opt = os.path.join(args.runs_root, "batch_topk_opt", f"seed_{args.seed}")
    ensure_dir(root_opt)

    # Create shared GT dictionary & probabilities (one for all SAEs) and save once
    shared_dir = os.path.join(args.runs_root, "shared", f"seed_{args.seed}")
    ensure_dir(shared_dir)
    gt_path = os.path.join(shared_dir, f"gt_dictionary_act{args.act_size}_dict{args.dict_size}.pt")
    probs_path = os.path.join(shared_dir, f"feature_probs_act{args.act_size}_dict{args.dict_size}.pt")
    if not (os.path.exists(gt_path) and os.path.exists(probs_path)):
        synth_cfg = SyntheticConfig(
            act_size=args.act_size,
            dict_size=args.dict_size,
            seed=args.seed,
            device="cpu",
            dtype=torch.bfloat16,
        )
        sampler = SyntheticActivationSampler(synth_cfg)
        torch.save(sampler.get_gt_dictionary().to(dtype=torch.bfloat16).cpu(), gt_path)
        torch.save(sampler.get_feature_probs().to(dtype=torch.bfloat16).cpu(), probs_path)

    py = sys.executable

    for opt_name in args.optimizers:
        run_dir = os.path.join(root_opt, opt_name, f"lr_{args.lr}_bs_{args.batch_size}")
        ensure_dir(run_dir)

        cmd = [
            py,
            "-m",
            "train_batch_topk",
            "--device",
            args.device,
            "--steps",
            str(args.steps),
            "--batch-size",
            str(args.batch_size),
            "--act-size",
            str(args.act_size),
            "--dict-size",
            str(args.dict_size),
            "--k",
            str(args.k),
            "--lr",
            str(args.lr),
            "--optimizer",
            opt_name,
            "--seed",
            str(args.seed),
            "--gt-path",
            gt_path,
            "--probs-path",
            probs_path,
            "--run-dir",
            run_dir,
        ]
        run(cmd)

        # Optionally generate alignment plots for this run
        if args.run_alignment_plots:
            plot_cmd = [
                py,
                "-m",
                "plot_batch_topk_alignment",
                "--run-dir",
                run_dir,
                "--device",
                args.device,
            ]
            run(plot_cmd)


if __name__ == "__main__":
    main()


