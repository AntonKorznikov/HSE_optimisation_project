import argparse
import math
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
from tensorboard.backend.event_processing import event_accumulator


@dataclass
class RunSeries:
    run_dir: str
    label: str
    hparam_value: float
    # metric_name -> (steps, values)
    metrics: Dict[str, Tuple[np.ndarray, np.ndarray]]


def load_scalars(tb_dir: str, tags: List[str]) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Load scalar time series from a TensorBoard log directory."""
    if not os.path.isdir(tb_dir):
        return {}

    ea = event_accumulator.EventAccumulator(tb_dir)
    ea.Reload()

    out: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for tag in tags:
        if tag not in ea.Tags().get("scalars", []):
            continue
        events = ea.Scalars(tag)
        steps = np.array([e.step for e in events], dtype=np.int64)
        values = np.array([float(e.value) for e in events], dtype=np.float64)
        out[tag] = (steps, values)
    return out


def ema(values: np.ndarray, alpha: float = 0.9) -> np.ndarray:
    """Compute exponential moving average of a 1D array."""
    if values.size == 0:
        return values
    ema_vals = np.empty_like(values)
    ema_vals[0] = values[0]
    for i in range(1, len(values)):
        ema_vals[i] = alpha * ema_vals[i - 1] + (1.0 - alpha) * values[i]
    return ema_vals


def safe_log10(values: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Compute log10 with clipping to avoid -inf."""
    return np.log10(np.clip(values, eps, None))


def plot_metric_over_steps(
    runs: List[RunSeries],
    metric_key: str,
    title: str,
    out_path: str,
    logy: bool = False,
    ema_alpha: float = 0.9,
) -> None:
    if not runs:
        return

    plt.figure(figsize=(8, 5))
    cmap = plt.get_cmap("tab10")

    for i, run in enumerate(runs):
        if metric_key not in run.metrics:
            continue
        steps, values = run.metrics[metric_key]
        if steps.size == 0:
            continue
        x = safe_log10(steps.astype(np.float64))

        # Light \"raw\" line: lightly smoothed with EMA(alpha=0.5) to reduce noise
        raw_smooth = ema(values, alpha=0.5)
        y_raw = raw_smooth
        if logy:
            y_raw = safe_log10(y_raw)
        color = cmap(i % cmap.N)
        # Thinner, semi-transparent line to reduce overplotting
        plt.plot(x, y_raw, color=color, alpha=0.5, linewidth=0.5)

        # EMA curve (bold but still semi-transparent)
        y_ema = ema(values, alpha=ema_alpha)
        if logy:
            y_ema = safe_log10(y_ema)
        plt.plot(x, y_ema, color=color, alpha=0.5, linewidth=1.0, label=run.label)

    plt.xlabel("log10(step)")
    ylabel_text = metric_key + " (log10)" if logy else metric_key
    plt.ylabel(ylabel_text)
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path)
    plt.close()


def plot_metric_over_steps_linear(
    runs: List[RunSeries],
    metric_key: str,
    title: str,
    out_path: str,
    ema_alpha: float = 0.9,
) -> None:
    """
    Variant of plot_metric_over_steps that uses linear scale for both axes:
    x = step, y = metric (no log10).
    """
    if not runs:
        return

    plt.figure(figsize=(8, 5))
    cmap = plt.get_cmap("tab10")

    for i, run in enumerate(runs):
        if metric_key not in run.metrics:
            continue
        steps, values = run.metrics[metric_key]
        if steps.size == 0:
            continue
        x = steps.astype(np.float64)

        # Light "raw" line: lightly smoothed with EMA(alpha=0.5) to reduce noise
        raw_smooth = ema(values, alpha=0.5)
        y_raw = raw_smooth
        color = cmap(i % cmap.N)
        plt.plot(x, y_raw, color=color, alpha=0.5, linewidth=0.5)

        # EMA curve (bold but still semi-transparent)
        y_ema = ema(values, alpha=ema_alpha)
        plt.plot(x, y_ema, color=color, alpha=0.5, linewidth=1.0, label=run.label)

    plt.xlabel("step")
    plt.ylabel(metric_key)
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path)
    plt.close()


def scatter_final_metric_vs_hparam(
    runs: List[RunSeries],
    metric_key: str,
    title: str,
    out_path: str,
    logx: bool = False,
    logy: bool = False,
    ema_alpha: float = 0.9,
) -> None:
    if not runs:
        return

    xs: List[float] = []
    ys: List[float] = []
    labels: List[str] = []
    for run in runs:
        if metric_key not in run.metrics:
            continue
        steps, values = run.metrics[metric_key]
        if values.size == 0:
            continue
        y_ema = ema(values, alpha=ema_alpha)[-1]
        xs.append(run.hparam_value)
        ys.append(float(y_ema))
        labels.append(run.label)

    if not xs:
        return

    xs_arr = np.array(xs, dtype=np.float64)
    ys_arr = np.array(ys, dtype=np.float64)

    plt.figure(figsize=(7, 5))
    if logx:
        xs_plot = safe_log10(xs_arr)
        plt.xlabel("log10(hparam)")
    else:
        xs_plot = xs_arr
        plt.xlabel("hparam")

    if logy:
        ys_plot = safe_log10(ys_arr)
        plt.ylabel(metric_key + " (log10)")
    else:
        ys_plot = ys_arr
        plt.ylabel(metric_key)

    plt.scatter(xs_plot, ys_plot, alpha=0.8)
    # Annotate points lightly with labels
    for x, y, lab in zip(xs_plot, ys_plot, labels):
        plt.annotate(lab, (x, y), textcoords="offset points", xytext=(3, 3), fontsize=7, alpha=0.7)

    plt.title(title)
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path)
    plt.close()


def scatter_final_metric_vs_hparam_at_step(
    runs: List[RunSeries],
    metric_key: str,
    title: str,
    out_path: str,
    target_step_fn,
    logx: bool = False,
    logy: bool = False,
    ema_alpha: float = 0.9,
) -> None:
    """
    Scatter final metric where the metric is evaluated at a run-specific target
    step given by target_step_fn(hparam_value).
    """
    if not runs:
        return

    xs: List[float] = []
    ys: List[float] = []
    labels: List[str] = []
    for run in runs:
        if metric_key not in run.metrics:
            continue
        steps, values = run.metrics[metric_key]
        if values.size == 0:
            continue
        target_step = float(target_step_fn(run.hparam_value))
        # Find index of last step <= target_step (or closest if outside range)
        idx = np.searchsorted(steps, target_step, side="right") - 1
        idx = int(np.clip(idx, 0, len(steps) - 1))
        ema_vals = ema(values, alpha=ema_alpha)
        y_val = float(ema_vals[idx])
        xs.append(run.hparam_value)
        ys.append(y_val)
        labels.append(run.label + f"@{int(target_step)}")

    if not xs:
        return

    xs_arr = np.array(xs, dtype=np.float64)
    ys_arr = np.array(ys, dtype=np.float64)

    plt.figure(figsize=(7, 5))
    if logx:
        xs_plot = safe_log10(xs_arr)
        plt.xlabel("log10(hparam)")
    else:
        xs_plot = xs_arr
        plt.xlabel("hparam")

    if logy:
        ys_plot = safe_log10(ys_arr)
        plt.ylabel(metric_key + " (log10)")
    else:
        ys_plot = ys_arr
        plt.ylabel(metric_key)

    plt.scatter(xs_plot, ys_plot, alpha=0.8)
    for x, y, lab in zip(xs_plot, ys_plot, labels):
        plt.annotate(lab, (x, y), textcoords="offset points", xytext=(3, 3), fontsize=7, alpha=0.7)

    plt.title(title)
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path)
    plt.close()


def bar_final_metric_vs_optimizer(
    runs: List[RunSeries],
    metric_key: str,
    title: str,
    out_path: str,
    logy: bool = False,
    ema_alpha: float = 0.9,
) -> None:
    """
    Bar chart version of final metrics for optimizer sweep.
    X-axis is categorical (optimizer labels).
    """
    if not runs:
        return

    labels: List[str] = []
    vals: List[float] = []
    for run in runs:
        if metric_key not in run.metrics:
            continue
        steps, values = run.metrics[metric_key]
        if values.size == 0:
            continue
        y_ema = ema(values, alpha=ema_alpha)[-1]
        labels.append(run.label)
        vals.append(float(y_ema))

    if not vals:
        return

    vals_arr = np.array(vals, dtype=np.float64)
    x_pos = np.arange(len(labels))

    plt.figure(figsize=(8, 5))
    if logy:
        vals_plot = safe_log10(vals_arr)
        ylabel_text = metric_key + " (log10)"
    else:
        vals_plot = vals_arr
        ylabel_text = metric_key

    plt.bar(x_pos, vals_plot, alpha=0.7)
    plt.xticks(x_pos, labels, rotation=45, ha="right")
    plt.ylabel(ylabel_text)
    plt.title(title)
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path)
    plt.close()


def build_runs_for_lr_sweep(
    runs_root: str,
    seed: int,
    ema_alpha: float,
) -> List[RunSeries]:
    root = os.path.join(runs_root, "batch_topk_sgd_lr", f"seed_{seed}")
    if not os.path.isdir(root):
        return []

    metrics_to_load = [
        "metrics/explained_variance_ratio",
        "train/grad_norm",
        "metrics/avg_max_cosine_gt_to_sae",
    ]
    runs: List[RunSeries] = []
    for name in sorted(os.listdir(root)):
        run_dir = os.path.join(root, name)
        if not os.path.isdir(run_dir):
            continue
        # Expect name like lr_<lr>_bs_<batch>_k_<k>
        parts = name.split("_")
        if len(parts) < 2 or parts[0] != "lr":
            continue
        try:
            lr_val = float(parts[1])
        except ValueError:
            continue

        tb_dir = os.path.join(run_dir, "tb")
        scalars = load_scalars(tb_dir, metrics_to_load)
        if not scalars:
            continue

        metrics: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        for tag, (steps, vals) in scalars.items():
            if tag == "metrics/explained_variance_ratio":
                # Convert to normalized MSE = 1 - EVR
                nmse = 1.0 - vals
                metrics["normalized_mse"] = (steps, nmse)
            elif tag == "train/grad_norm":
                metrics["grad_norm"] = (steps, vals)
            elif tag == "metrics/avg_max_cosine_gt_to_sae":
                metrics["avg_max_cosine"] = (steps, vals)

        if not metrics:
            continue

        runs.append(
            RunSeries(
                run_dir=run_dir,
                label=f"lr={lr_val:g}",
                hparam_value=lr_val,
                metrics=metrics,
            )
        )
    return runs


def build_runs_for_batch_sweep(
    runs_root: str,
    seed: int,
    ema_alpha: float,
) -> List[RunSeries]:
    root = os.path.join(runs_root, "batch_topk_sgd_bs", f"seed_{seed}")
    if not os.path.isdir(root):
        return []

    metrics_to_load = [
        "metrics/explained_variance_ratio",
        "train/grad_norm",
        "metrics/avg_max_cosine_gt_to_sae",
    ]
    runs: List[RunSeries] = []
    for name in sorted(os.listdir(root)):
        run_dir = os.path.join(root, name)
        if not os.path.isdir(run_dir):
            continue
        # Expect name like bs_<bs>_lr_<lr>_k_<k>
        parts = name.split("_")
        if len(parts) < 2 or parts[0] != "bs":
            continue
        try:
            bs_val = float(parts[1])
        except ValueError:
            continue

        tb_dir = os.path.join(run_dir, "tb")
        scalars = load_scalars(tb_dir, metrics_to_load)
        if not scalars:
            continue

        metrics: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        for tag, (steps, vals) in scalars.items():
            if tag == "metrics/explained_variance_ratio":
                nmse = 1.0 - vals
                metrics["normalized_mse"] = (steps, nmse)
            elif tag == "train/grad_norm":
                metrics["grad_norm"] = (steps, vals)
            elif tag == "metrics/avg_max_cosine_gt_to_sae":
                metrics["avg_max_cosine"] = (steps, vals)

        if not metrics:
            continue

        runs.append(
            RunSeries(
                run_dir=run_dir,
                label=f"bs={int(bs_val)}",
                hparam_value=bs_val,
                metrics=metrics,
            )
        )
    return runs


def build_runs_for_optimizer_sweep(
    runs_root: str,
    seed: int,
    ema_alpha: float,
) -> List[RunSeries]:
    root = os.path.join(runs_root, "batch_topk_opt", f"seed_{seed}")
    if not os.path.isdir(root):
        return []

    metrics_to_load = [
        "metrics/explained_variance_ratio",
        "train/grad_norm",
        "metrics/avg_max_cosine_gt_to_sae",
    ]
    runs: List[RunSeries] = []
    optimizers = sorted(
        [
            d
            for d in os.listdir(root)
            if os.path.isdir(os.path.join(root, d)) and d != "rmsprop"
        ]
    )
    for idx, opt_name in enumerate(optimizers):
        opt_root = os.path.join(root, opt_name)
        # Each optimizer has a single run dir like lr_<lr>_bs_<batch>
        subdirs = [
            d
            for d in os.listdir(opt_root)
            if os.path.isdir(os.path.join(opt_root, d))
        ]
        if not subdirs:
            continue
        run_dir = os.path.join(opt_root, subdirs[0])

        tb_dir = os.path.join(run_dir, "tb")
        scalars = load_scalars(tb_dir, metrics_to_load)
        if not scalars:
            continue

        metrics: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        for tag, (steps, vals) in scalars.items():
            if tag == "metrics/explained_variance_ratio":
                nmse = 1.0 - vals
                metrics["normalized_mse"] = (steps, nmse)
            elif tag == "train/grad_norm":
                metrics["grad_norm"] = (steps, vals)
            elif tag == "metrics/avg_max_cosine_gt_to_sae":
                metrics["avg_max_cosine"] = (steps, vals)

        if not metrics:
            continue

        runs.append(
            RunSeries(
                run_dir=run_dir,
                label=opt_name,
                hparam_value=float(len(runs)),
                metrics=metrics,
            )
        )

    # Also include two adaptive SGD runs as additional "optimizers"
    adapt_root = os.path.join(runs_root, "batch_topk_sgd_adaptive", f"seed_{seed}")
    for sched_name, label in [("inv", "sgd_inv"), ("sqrt", "sgd_sqrt")]:
        adapt_dir_name = f"{sched_name}_lr_3e-1_bs_4096_k_3"
        adapt_run_dir = os.path.join(adapt_root, adapt_dir_name)
        if not os.path.isdir(adapt_run_dir):
            continue
        tb_dir = os.path.join(adapt_run_dir, "tb")
        scalars = load_scalars(tb_dir, metrics_to_load)
        if not scalars:
            continue

        metrics: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        for tag, (steps, vals) in scalars.items():
            if tag == "metrics/explained_variance_ratio":
                nmse = 1.0 - vals
                metrics["normalized_mse"] = (steps, nmse)
            elif tag == "train/grad_norm":
                metrics["grad_norm"] = (steps, vals)
            elif tag == "metrics/avg_max_cosine_gt_to_sae":
                metrics["avg_max_cosine"] = (steps, vals)

        if not metrics:
            continue

        runs.append(
            RunSeries(
                run_dir=adapt_run_dir,
                label=label,
                hparam_value=float(len(runs)),
                metrics=metrics,
            )
        )

    return runs


def build_runs_for_adaptive_vs_constant(
    runs_root: str,
    seed: int,
) -> List[RunSeries]:
    """Collect constant-LR and adaptive-LR runs that share the same base LR and batch size."""
    root_const = os.path.join(runs_root, "batch_topk_sgd_lr", f"seed_{seed}")
    root_adapt = os.path.join(runs_root, "batch_topk_sgd_adaptive", f"seed_{seed}")
    if not (os.path.isdir(root_const) and os.path.isdir(root_adapt)):
        return []

    metrics_to_load = [
        "metrics/explained_variance_ratio",
        "train/grad_norm",
        "metrics/avg_max_cosine_gt_to_sae",
    ]

    # Map (lr, bs) -> const run_dir
    const_map: Dict[Tuple[float, int], str] = {}
    for name in os.listdir(root_const):
        parts = name.split("_")
        # lr_<lr>_bs_<bs>_k_<k>
        if len(parts) >= 4 and parts[0] == "lr" and parts[2] == "bs":
            try:
                lr_val = float(parts[1])
                bs_val = int(parts[3])
            except ValueError:
                continue
            const_map[(lr_val, bs_val)] = os.path.join(root_const, name)

    runs: List[RunSeries] = []

    # Now look at adaptive runs and, when possible, pair them with constant ones.
    for name in os.listdir(root_adapt):
        parts = name.split("_")
        # sqrt_lr_<lr>_bs_<bs>_k_<k> or inv_lr_<lr>_bs_<bs>_k_<k>
        if len(parts) >= 5 and parts[2] == "bs":
            schedule = parts[0]  # sqrt or inv
            try:
                lr_val = float(parts[2 - 1])  # parts[1]
                bs_val = int(parts[3])
            except ValueError:
                continue

            # Adaptive run
            adapt_run_dir = os.path.join(root_adapt, name)
            tb_dir_adapt = os.path.join(adapt_run_dir, "tb")
            scalars_adapt = load_scalars(tb_dir_adapt, metrics_to_load)
            if scalars_adapt:
                metrics_adapt: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
                for tag, (steps, vals) in scalars_adapt.items():
                    if tag == "metrics/explained_variance_ratio":
                        nmse = 1.0 - vals
                        metrics_adapt["normalized_mse"] = (steps, nmse)
                    elif tag == "train/grad_norm":
                        metrics_adapt["grad_norm"] = (steps, vals)
                    elif tag == "metrics/avg_max_cosine_gt_to_sae":
                        metrics_adapt["avg_max_cosine"] = (steps, vals)

                if metrics_adapt:
                    runs.append(
                        RunSeries(
                            run_dir=adapt_run_dir,
                            label=f"{schedule}_lr={lr_val:g}",
                            hparam_value=lr_val,
                            metrics=metrics_adapt,
                        )
                    )

            # Corresponding constant-LR run (if available)
            const_key = (lr_val, bs_val)
            if const_key in const_map:
                const_run_dir = const_map[const_key]
                tb_dir_const = os.path.join(const_run_dir, "tb")
                scalars_const = load_scalars(tb_dir_const, metrics_to_load)
                if scalars_const:
                    metrics_const: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
                    for tag, (steps, vals) in scalars_const.items():
                        if tag == "metrics/explained_variance_ratio":
                            nmse = 1.0 - vals
                            metrics_const["normalized_mse"] = (steps, nmse)
                        elif tag == "train/grad_norm":
                            metrics_const["grad_norm"] = (steps, vals)
                        elif tag == "metrics/avg_max_cosine_gt_to_sae":
                            metrics_const["avg_max_cosine"] = (steps, vals)

                    if metrics_const:
                        runs.append(
                            RunSeries(
                                run_dir=const_run_dir,
                                label=f"const_lr={lr_val:g}",
                                hparam_value=lr_val,
                                metrics=metrics_const,
                            )
                        )

    return runs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-root", type=str, default="runs/toy_sae")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--ema-alpha", type=float, default=0.9)
    parser.add_argument("--no-lr-sweep", action="store_true")
    parser.add_argument("--no-batch-sweep", action="store_true")
    parser.add_argument("--no-opt-sweep", action="store_true")
    parser.add_argument("--no-adaptive-compare", action="store_true")
    args = parser.parse_args()

    plots_root = os.path.join(args.runs_root, "plots")
    os.makedirs(plots_root, exist_ok=True)

    # 1) SGD learning-rate sweep
    if not args.no_lr_sweep:
        lr_runs = build_runs_for_lr_sweep(args.runs_root, args.seed, args.ema_alpha)
        if lr_runs:
            # Full LR sweep, including all learning rates
            out_dir_all = os.path.join(plots_root, "sgd_lr_sweep_all")
            os.makedirs(out_dir_all, exist_ok=True)

            plot_metric_over_steps(
                lr_runs,
                "normalized_mse",
                "SGD LR sweep (all): normalized MSE vs step (log-log)",
                os.path.join(out_dir_all, "nmse_vs_step.png"),
                logy=True,
                ema_alpha=args.ema_alpha,
            )
            plot_metric_over_steps_linear(
                lr_runs,
                "normalized_mse",
                "SGD LR sweep (all): normalized MSE vs step (linear)",
                os.path.join(out_dir_all, "nmse_vs_step_linear.png"),
                ema_alpha=args.ema_alpha,
            )
            plot_metric_over_steps(
                lr_runs,
                "grad_norm",
                "SGD LR sweep (all): grad_norm vs step (log-log)",
                os.path.join(out_dir_all, "grad_norm_vs_step.png"),
                logy=True,
                ema_alpha=args.ema_alpha,
            )
            plot_metric_over_steps_linear(
                lr_runs,
                "grad_norm",
                "SGD LR sweep (all): grad_norm vs step (linear)",
                os.path.join(out_dir_all, "grad_norm_vs_step_linear.png"),
                ema_alpha=args.ema_alpha,
            )
            plot_metric_over_steps(
                lr_runs,
                "avg_max_cosine",
                "SGD LR sweep (all): avg_max_cosine_gt_to_sae vs step",
                os.path.join(out_dir_all, "avg_max_cosine_vs_step.png"),
                logy=False,
                ema_alpha=args.ema_alpha,
            )
            plot_metric_over_steps_linear(
                lr_runs,
                "avg_max_cosine",
                "SGD LR sweep (all): avg_max_cosine_gt_to_sae vs step (linear)",
                os.path.join(out_dir_all, "avg_max_cosine_vs_step_linear.png"),
                ema_alpha=args.ema_alpha,
            )

            scatter_final_metric_vs_hparam(
                lr_runs,
                "normalized_mse",
                "SGD LR sweep (all): final normalized MSE vs lr",
                os.path.join(out_dir_all, "nmse_vs_lr.png"),
                logx=True,
                logy=True,
                ema_alpha=args.ema_alpha,
            )
            scatter_final_metric_vs_hparam(
                lr_runs,
                "normalized_mse",
                "SGD LR sweep (all): final normalized MSE vs lr (linear y)",
                os.path.join(out_dir_all, "nmse_vs_lr_linear.png"),
                logx=True,
                logy=False,
                ema_alpha=args.ema_alpha,
            )
            scatter_final_metric_vs_hparam(
                lr_runs,
                "grad_norm",
                "SGD LR sweep (all): final grad_norm vs lr",
                os.path.join(out_dir_all, "grad_norm_vs_lr.png"),
                logx=True,
                logy=True,
                ema_alpha=args.ema_alpha,
            )
            scatter_final_metric_vs_hparam(
                lr_runs,
                "avg_max_cosine",
                "SGD LR sweep (all): final avg_max_cosine_gt_to_sae vs lr",
                os.path.join(out_dir_all, "avg_max_cosine_vs_lr.png"),
                logx=True,
                logy=False,
                ema_alpha=args.ema_alpha,
            )

            # LR sweep excluding lr=30 and lr=100
            lr_runs_filtered = [
                r for r in lr_runs if r.hparam_value not in (30.0, 100.0)
            ]
            if lr_runs_filtered:
                out_dir_filt = os.path.join(plots_root, "sgd_lr_sweep_no_30_100")
                os.makedirs(out_dir_filt, exist_ok=True)

                plot_metric_over_steps(
                    lr_runs_filtered,
                    "normalized_mse",
                    "SGD LR sweep (no 30,100): normalized MSE vs step (log-log)",
                    os.path.join(out_dir_filt, "nmse_vs_step.png"),
                    logy=True,
                    ema_alpha=args.ema_alpha,
                )
                plot_metric_over_steps_linear(
                    lr_runs_filtered,
                    "normalized_mse",
                    "SGD LR sweep (no 30,100): normalized MSE vs step (linear)",
                    os.path.join(out_dir_filt, "nmse_vs_step_linear.png"),
                    ema_alpha=args.ema_alpha,
                )
                plot_metric_over_steps(
                    lr_runs_filtered,
                    "grad_norm",
                    "SGD LR sweep (no 30,100): grad_norm vs step (log-log)",
                    os.path.join(out_dir_filt, "grad_norm_vs_step.png"),
                    logy=True,
                    ema_alpha=args.ema_alpha,
                )
                plot_metric_over_steps_linear(
                    lr_runs_filtered,
                    "grad_norm",
                    "SGD LR sweep (no 30,100): grad_norm vs step (linear)",
                    os.path.join(out_dir_filt, "grad_norm_vs_step_linear.png"),
                    ema_alpha=args.ema_alpha,
                )
                plot_metric_over_steps(
                    lr_runs_filtered,
                    "avg_max_cosine",
                    "SGD LR sweep (no 30,100): avg_max_cosine_gt_to_sae vs step",
                    os.path.join(out_dir_filt, "avg_max_cosine_vs_step.png"),
                    logy=False,
                    ema_alpha=args.ema_alpha,
                )
                plot_metric_over_steps_linear(
                    lr_runs_filtered,
                    "avg_max_cosine",
                    "SGD LR sweep (no 30,100): avg_max_cosine_gt_to_sae vs step (linear)",
                    os.path.join(out_dir_filt, "avg_max_cosine_vs_step_linear.png"),
                    ema_alpha=args.ema_alpha,
                )

                scatter_final_metric_vs_hparam(
                    lr_runs_filtered,
                    "normalized_mse",
                    "SGD LR sweep (no 30,100): final normalized MSE vs lr",
                    os.path.join(out_dir_filt, "nmse_vs_lr.png"),
                    logx=True,
                    logy=True,
                    ema_alpha=args.ema_alpha,
                )
                scatter_final_metric_vs_hparam(
                    lr_runs_filtered,
                    "normalized_mse",
                    "SGD LR sweep (no 30,100): final normalized MSE vs lr (linear y)",
                    os.path.join(out_dir_filt, "nmse_vs_lr_linear.png"),
                    logx=True,
                    logy=False,
                    ema_alpha=args.ema_alpha,
                )
                scatter_final_metric_vs_hparam(
                    lr_runs_filtered,
                    "grad_norm",
                    "SGD LR sweep (no 30,100): final grad_norm vs lr",
                    os.path.join(out_dir_filt, "grad_norm_vs_lr.png"),
                    logx=True,
                    logy=True,
                    ema_alpha=args.ema_alpha,
                )
                scatter_final_metric_vs_hparam(
                    lr_runs_filtered,
                    "avg_max_cosine",
                    "SGD LR sweep (no 30,100): final avg_max_cosine_gt_to_sae vs lr",
                    os.path.join(out_dir_filt, "avg_max_cosine_vs_lr.png"),
                    logx=True,
                    logy=False,
                    ema_alpha=args.ema_alpha,
                )

    # 2) Constant vs decaying LR comparison
    if not args.no_adaptive_compare:
        adapt_runs = build_runs_for_adaptive_vs_constant(args.runs_root, args.seed)
        if adapt_runs:
            out_dir = os.path.join(plots_root, "sgd_lr_schedules")
            os.makedirs(out_dir, exist_ok=True)

            plot_metric_over_steps(
                adapt_runs,
                "normalized_mse",
                "SGD schedules: normalized MSE vs step (log-log)",
                os.path.join(out_dir, "nmse_vs_step.png"),
                logy=True,
                ema_alpha=args.ema_alpha,
            )
            plot_metric_over_steps_linear(
                adapt_runs,
                "normalized_mse",
                "SGD schedules: normalized MSE vs step (linear)",
                os.path.join(out_dir, "nmse_vs_step_linear.png"),
                ema_alpha=args.ema_alpha,
            )
            plot_metric_over_steps(
                adapt_runs,
                "grad_norm",
                "SGD schedules: grad_norm vs step",
                os.path.join(out_dir, "grad_norm_vs_step.png"),
                logy=True,
                ema_alpha=args.ema_alpha,
            )
            plot_metric_over_steps(
                adapt_runs,
                "avg_max_cosine",
                "SGD schedules: avg_max_cosine_gt_to_sae vs step",
                os.path.join(out_dir, "avg_max_cosine_vs_step.png"),
                logy=False,
                ema_alpha=args.ema_alpha,
            )

            scatter_final_metric_vs_hparam(
                adapt_runs,
                "normalized_mse",
                "SGD schedules: final normalized MSE vs base lr",
                os.path.join(out_dir, "nmse_vs_base_lr.png"),
                logx=True,
                logy=True,
                ema_alpha=args.ema_alpha,
            )
            scatter_final_metric_vs_hparam(
                adapt_runs,
                "normalized_mse",
                "SGD schedules: final normalized MSE vs base lr (linear y)",
                os.path.join(out_dir, "nmse_vs_base_lr_linear.png"),
                logx=True,
                logy=False,
                ema_alpha=args.ema_alpha,
            )
            scatter_final_metric_vs_hparam(
                adapt_runs,
                "grad_norm",
                "SGD schedules: final grad_norm vs base lr",
                os.path.join(out_dir, "grad_norm_vs_base_lr.png"),
                logx=True,
                logy=True,
                ema_alpha=args.ema_alpha,
            )
            scatter_final_metric_vs_hparam(
                adapt_runs,
                "avg_max_cosine",
                "SGD schedules: final avg_max_cosine_gt_to_sae vs base lr",
                os.path.join(out_dir, "avg_max_cosine_vs_base_lr.png"),
                logx=True,
                logy=False,
                ema_alpha=args.ema_alpha,
            )

    # 3) Batch-size sweep
    if not args.no_batch_sweep:
        bs_runs = build_runs_for_batch_sweep(args.runs_root, args.seed, args.ema_alpha)
        if bs_runs:
            out_dir = os.path.join(plots_root, "sgd_batch_sweep")
            os.makedirs(out_dir, exist_ok=True)

            plot_metric_over_steps(
                bs_runs,
                "normalized_mse",
                "SGD batch-size sweep: normalized MSE vs step (log-log)",
                os.path.join(out_dir, "nmse_vs_step.png"),
                logy=True,
                ema_alpha=args.ema_alpha,
            )
            plot_metric_over_steps_linear(
                bs_runs,
                "normalized_mse",
                "SGD batch-size sweep: normalized MSE vs step (linear)",
                os.path.join(out_dir, "nmse_vs_step_linear.png"),
                ema_alpha=args.ema_alpha,
            )
            plot_metric_over_steps(
                bs_runs,
                "grad_norm",
                "SGD batch-size sweep: grad_norm vs step (log-log)",
                os.path.join(out_dir, "grad_norm_vs_step.png"),
                logy=True,
                ema_alpha=args.ema_alpha,
            )
            plot_metric_over_steps_linear(
                bs_runs,
                "grad_norm",
                "SGD batch-size sweep: grad_norm vs step (linear)",
                os.path.join(out_dir, "grad_norm_vs_step_linear.png"),
                ema_alpha=args.ema_alpha,
            )
            plot_metric_over_steps(
                bs_runs,
                "avg_max_cosine",
                "SGD batch-size sweep: avg_max_cosine_gt_to_sae vs step",
                os.path.join(out_dir, "avg_max_cosine_vs_step.png"),
                logy=False,
                ema_alpha=args.ema_alpha,
            )
            plot_metric_over_steps_linear(
                bs_runs,
                "avg_max_cosine",
                "SGD batch-size sweep: avg_max_cosine_gt_to_sae vs step (linear)",
                os.path.join(out_dir, "avg_max_cosine_vs_step_linear.png"),
                ema_alpha=args.ema_alpha,
            )

            scatter_final_metric_vs_hparam(
                bs_runs,
                "normalized_mse",
                "SGD batch-size sweep: final normalized MSE vs batch size",
                os.path.join(out_dir, "nmse_vs_batch_size.png"),
                logx=True,
                logy=True,
                ema_alpha=args.ema_alpha,
            )
            scatter_final_metric_vs_hparam(
                bs_runs,
                "normalized_mse",
                "SGD batch-size sweep: final normalized MSE vs batch size (linear y)",
                os.path.join(out_dir, "nmse_vs_batch_size_linear.png"),
                logx=True,
                logy=False,
                ema_alpha=args.ema_alpha,
            )
            scatter_final_metric_vs_hparam(
                bs_runs,
                "grad_norm",
                "SGD batch-size sweep: final grad_norm vs batch size",
                os.path.join(out_dir, "grad_norm_vs_batch_size.png"),
                logx=True,
                logy=True,
                ema_alpha=args.ema_alpha,
            )
            scatter_final_metric_vs_hparam(
                bs_runs,
                "avg_max_cosine",
                "SGD batch-size sweep: final avg_max_cosine_gt_to_sae vs batch size",
                os.path.join(out_dir, "avg_max_cosine_vs_batch_size.png"),
                logx=True,
                logy=False,
                ema_alpha=args.ema_alpha,
            )

            # Variant: final metrics evaluated at step = 50000 * (bs / 8192)
            def target_step_from_bs(bs_val: float) -> float:
                return 50000.0 * (bs_val / 8192.0)

            scatter_final_metric_vs_hparam_at_step(
                bs_runs,
                "normalized_mse",
                "SGD batch-size sweep: normalized MSE vs batch size @step=50000*(bs/8192)",
                os.path.join(out_dir, "nmse_vs_batch_size_equalized_step.png"),
                target_step_fn=target_step_from_bs,
                logx=True,
                logy=True,
                ema_alpha=args.ema_alpha,
            )
            scatter_final_metric_vs_hparam_at_step(
                bs_runs,
                "normalized_mse",
                "SGD batch-size sweep: normalized MSE vs batch size @step=50000*(bs/8192) (linear y)",
                os.path.join(out_dir, "nmse_vs_batch_size_equalized_step_linear.png"),
                target_step_fn=target_step_from_bs,
                logx=True,
                logy=False,
                ema_alpha=args.ema_alpha,
            )
            scatter_final_metric_vs_hparam_at_step(
                bs_runs,
                "grad_norm",
                "SGD batch-size sweep: grad_norm vs batch size @step=50000*(bs/8192)",
                os.path.join(out_dir, "grad_norm_vs_batch_size_equalized_step.png"),
                target_step_fn=target_step_from_bs,
                logx=True,
                logy=True,
                ema_alpha=args.ema_alpha,
            )
            scatter_final_metric_vs_hparam_at_step(
                bs_runs,
                "avg_max_cosine",
                "SGD batch-size sweep: avg_max_cosine_gt_to_sae vs batch size @step=50000*(bs/8192)",
                os.path.join(out_dir, "avg_max_cosine_vs_batch_size_equalized_step.png"),
                target_step_fn=target_step_from_bs,
                logx=True,
                logy=False,
                ema_alpha=args.ema_alpha,
            )

    # 4) Optimizer sweep
    if not args.no_opt_sweep:
        opt_runs = build_runs_for_optimizer_sweep(args.runs_root, args.seed, args.ema_alpha)
        if opt_runs:
            out_dir = os.path.join(plots_root, "optimizer_sweep")
            os.makedirs(out_dir, exist_ok=True)

            plot_metric_over_steps(
                opt_runs,
                "normalized_mse",
                "Optimizer sweep: normalized MSE vs step (log-log)",
                os.path.join(out_dir, "nmse_vs_step.png"),
                logy=True,
                ema_alpha=args.ema_alpha,
            )
            plot_metric_over_steps_linear(
                opt_runs,
                "normalized_mse",
                "Optimizer sweep: normalized MSE vs step (linear)",
                os.path.join(out_dir, "nmse_vs_step_linear.png"),
                ema_alpha=args.ema_alpha,
            )
            plot_metric_over_steps(
                opt_runs,
                "grad_norm",
                "Optimizer sweep: grad_norm vs step",
                os.path.join(out_dir, "grad_norm_vs_step.png"),
                logy=True,
                ema_alpha=args.ema_alpha,
            )
            plot_metric_over_steps(
                opt_runs,
                "avg_max_cosine",
                "Optimizer sweep: avg_max_cosine_gt_to_sae vs step",
                os.path.join(out_dir, "avg_max_cosine_vs_step.png"),
                logy=False,
                ema_alpha=args.ema_alpha,
            )

            # For optimizers, x-axis is categorical; we do not log-scale x
            scatter_final_metric_vs_hparam(
                opt_runs,
                "normalized_mse",
                "Optimizer sweep: final normalized MSE vs optimizer (scatter)",
                os.path.join(out_dir, "nmse_vs_optimizer.png"),
                logx=False,
                logy=True,
                ema_alpha=args.ema_alpha,
            )
            scatter_final_metric_vs_hparam(
                opt_runs,
                "normalized_mse",
                "Optimizer sweep: final normalized MSE vs optimizer (scatter, linear y)",
                os.path.join(out_dir, "nmse_vs_optimizer_linear.png"),
                logx=False,
                logy=False,
                ema_alpha=args.ema_alpha,
            )
            scatter_final_metric_vs_hparam(
                opt_runs,
                "grad_norm",
                "Optimizer sweep: final grad_norm vs optimizer (scatter)",
                os.path.join(out_dir, "grad_norm_vs_optimizer.png"),
                logx=False,
                logy=True,
                ema_alpha=args.ema_alpha,
            )
            scatter_final_metric_vs_hparam(
                opt_runs,
                "avg_max_cosine",
                "Optimizer sweep: final avg_max_cosine_gt_to_sae vs optimizer (scatter)",
                os.path.join(out_dir, "avg_max_cosine_vs_optimizer.png"),
                logx=False,
                logy=False,
                ema_alpha=args.ema_alpha,
            )

            # Bar chart versions for optimizer metrics
            bar_final_metric_vs_optimizer(
                opt_runs,
                "normalized_mse",
                "Optimizer sweep: final normalized MSE vs optimizer (bar)",
                os.path.join(out_dir, "nmse_vs_optimizer_bar.png"),
                logy=True,
                ema_alpha=args.ema_alpha,
            )
            bar_final_metric_vs_optimizer(
                opt_runs,
                "grad_norm",
                "Optimizer sweep: final grad_norm vs optimizer (bar)",
                os.path.join(out_dir, "grad_norm_vs_optimizer_bar.png"),
                logy=True,
                ema_alpha=args.ema_alpha,
            )
            bar_final_metric_vs_optimizer(
                opt_runs,
                "avg_max_cosine",
                "Optimizer sweep: final avg_max_cosine_gt_to_sae vs optimizer (bar)",
                os.path.join(out_dir, "avg_max_cosine_vs_optimizer_bar.png"),
                logy=False,
                ema_alpha=args.ema_alpha,
            )


if __name__ == "__main__":
    main()


