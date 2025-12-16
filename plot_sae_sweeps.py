import argparse
import json
import os
from collections import defaultdict
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
from tensorboard.backend.event_processing import event_accumulator

from data import ensure_dir


def find_run_dirs(root: str) -> List[str]:
    run_dirs: List[str] = []
    if not os.path.isdir(root):
        return run_dirs
    for dirpath, dirnames, filenames in os.walk(root):
        if "config.json" in filenames and "tb" in dirnames:
            run_dirs.append(dirpath)
    return run_dirs


def load_config(run_dir: str) -> Optional[Dict]:
    cfg_path = os.path.join(run_dir, "config.json")
    if not os.path.exists(cfg_path):
        return None
    with open(cfg_path, "r") as f:
        return json.load(f)


def get_final_scalar(tb_dir: str, tag: str) -> Optional[float]:
    if not os.path.isdir(tb_dir):
        return None
    ea = event_accumulator.EventAccumulator(tb_dir, size_guidance={"scalars": 0})
    try:
        ea.Reload()
    except Exception:
        return None
    if tag not in ea.Tags().get("scalars", []):
        return None
    events = ea.Scalars(tag)
    if not events:
        return None
    return float(events[-1].value)


def collect_runs(root: str, tag: str) -> List[Dict]:
    runs: List[Dict] = []
    for run_dir in find_run_dirs(root):
        cfg = load_config(run_dir)
        if cfg is None:
            continue
        tb_dir = os.path.join(run_dir, "tb")
        score = get_final_scalar(tb_dir, tag)
        if score is None:
            continue
        record = {
            "run_dir": run_dir,
            "score": score,
            "lr": cfg.get("lr"),
            "batch_size": cfg.get("batch_size"),
            "optimizer": cfg.get("optimizer", "adam"),
            "seed": cfg.get("seed"),
        }
        runs.append(record)
    return runs


def plot_sgd_lr_sweep(root: str, tag: str, out_dir: str) -> None:
    runs = collect_runs(root, tag)
    if not runs:
        print(f"No SGD lr sweep runs found under {root}")
        return

    by_lr: Dict[float, List[float]] = defaultdict(list)
    for r in runs:
        if r["optimizer"] != "sgd":
            continue
        lr = r["lr"]
        if lr is None:
            continue
        by_lr[float(lr)].append(r["score"])

    if not by_lr:
        print(f"No SGD runs with optimizer=sgd found under {root}")
        return

    lrs = sorted(by_lr.keys())
    scores = [sum(vals) / len(vals) for vals in (by_lr[lr] for lr in lrs)]

    plt.figure(figsize=(6, 4))
    plt.plot(lrs, scores, marker="o")
    plt.xscale("log")
    plt.xlabel("SGD learning rate")
    plt.ylabel(tag)
    plt.title("SGD learning rate sweep: recovery (avg_max_cosine)")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    out_path = os.path.join(out_dir, "sgd_lr_vs_recovery.png")
    plt.savefig(out_path)
    plt.close()
    print(f"Saved SGD lr sweep plot to {out_path}")


def plot_sgd_batch_sweep(root: str, tag: str, out_dir: str) -> None:
    runs = collect_runs(root, tag)
    if not runs:
        print(f"No batch-size sweep runs found under {root}")
        return

    by_bs: Dict[int, List[float]] = defaultdict(list)
    for r in runs:
        # Filter to Adam runs for the batch-size sweep
        if r["optimizer"] != "adam":
            continue
        bs = r["batch_size"]
        if bs is None:
            continue
        by_bs[int(bs)].append(r["score"])

    if not by_bs:
        print(f"No runs with optimizer=adam found under {root}")
        return

    batch_sizes = sorted(by_bs.keys())
    scores = [sum(vals) / len(vals) for vals in (by_bs[bs] for bs in batch_sizes)]

    plt.figure(figsize=(6, 4))
    plt.plot(batch_sizes, scores, marker="o")
    plt.xlabel("Batch size")
    plt.ylabel(tag)
    plt.title("Adam batch-size sweep: recovery (avg_max_cosine)")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    out_path = os.path.join(out_dir, "sgd_batchsize_vs_recovery.png")
    plt.savefig(out_path)
    plt.close()
    print(f"Saved SGD batch-size sweep plot to {out_path}")


def plot_optimizer_sweep(root: str, tag: str, out_dir: str) -> None:
    runs = collect_runs(root, tag)
    if not runs:
        print(f"No optimizer sweep runs found under {root}")
        return

    by_opt: Dict[str, List[float]] = defaultdict(list)
    for r in runs:
        opt = r["optimizer"]
        if opt is None:
            continue
        by_opt[str(opt)].append(r["score"])

    if not by_opt:
        print(f"No runs with optimizer information found under {root}")
        return

    optimizers = sorted(by_opt.keys())
    scores = [sum(vals) / len(vals) for vals in (by_opt[o] for o in optimizers)]

    plt.figure(figsize=(6, 4))
    x = range(len(optimizers))
    plt.bar(x, scores)
    plt.xticks(x, optimizers, rotation=45)
    plt.ylabel(tag)
    plt.title("Optimizer comparison: recovery (avg_max_cosine)")
    plt.tight_layout()
    out_path = os.path.join(out_dir, "optimizer_vs_recovery.png")
    plt.savefig(out_path)
    plt.close()
    print(f"Saved optimizer comparison plot to {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-root", type=str, default="runs/toy_sae")
    parser.add_argument(
        "--tag",
        type=str,
        default="metrics/avg_max_cosine_gt_to_sae",
        help="TensorBoard scalar tag to use as the recovery score.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Directory to save summary plots (default: <runs-root>/summary_plots).",
    )
    args = parser.parse_args()

    out_dir = args.output_dir or os.path.join(args.runs_root, "summary_plots")
    ensure_dir(out_dir)

    # SGD lr sweep
    root_sgd_lr = os.path.join(args.runs_root, "batch_topk_sgd_lr")
    plot_sgd_lr_sweep(root_sgd_lr, args.tag, out_dir)

    # SGD batch-size sweep
    root_sgd_bs = os.path.join(args.runs_root, "batch_topk_sgd_bs")
    plot_sgd_batch_sweep(root_sgd_bs, args.tag, out_dir)

    # Optimizer sweep
    root_opt = os.path.join(args.runs_root, "batch_topk_opt")
    plot_optimizer_sweep(root_opt, args.tag, out_dir)


if __name__ == "__main__":
    main()


