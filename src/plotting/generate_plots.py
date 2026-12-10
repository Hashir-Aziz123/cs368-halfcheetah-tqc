"""Generate publication-ready 300 DPI figures and summary tables for the report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Okabe-Ito colorblind-friendly palette
PALETTE = {
    "blue": "#0072B2",
    "vermilion": "#D55E00",
    "green": "#009E73",
    "purple": "#CC79A7",
    "orange": "#E69F00",
    "sky": "#56B4E9",
    "black": "#1F2937",
    "gray": "#6B7280",
}

# Published RL Baselines3 Zoo benchmark returns on HalfCheetah-v4 (1M timesteps)
LITERATURE_BASELINES = {
    "PPO (RL Zoo3)": {"mean": 3800.0, "std": 650.0, "color": PALETTE["orange"]},
    "Vanilla SAC (RL Zoo3)": {"mean": 11200.0, "std": 800.0, "color": PALETTE["green"]},
}


def configure_matplotlib_style() -> None:
    """Apply clean, publication-ready Matplotlib defaults."""
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "legend.frameon": True,
            "legend.framealpha": 0.9,
            "legend.fontsize": 9,
        }
    )


def _load_eval_history(run_dir: Path) -> Optional[pd.DataFrame]:
    csv_path = run_dir / "eval_logs" / "eval_history.csv"
    if csv_path.is_file():
        df = pd.read_csv(csv_path)
        if not df.empty:
            return df.sort_values("timesteps")

    npz_path = run_dir / "eval_logs" / "evaluations.npz"
    if npz_path.is_file():
        archive = np.load(npz_path)
        timesteps = archive["timesteps"]
        results = archive["results"]
        ep_lengths = archive["ep_lengths"]
        return pd.DataFrame(
            {
                "timesteps": timesteps,
                "mean_reward": np.mean(results, axis=1),
                "std_reward": np.std(results, axis=1),
                "min_reward": np.min(results, axis=1),
                "max_reward": np.max(results, axis=1),
                "mean_ep_length": np.mean(ep_lengths, axis=1),
            }
        ).sort_values("timesteps")
    return None


def _load_progress_csv(run_dir: Path) -> Optional[pd.DataFrame]:
    progress_path = run_dir / "sb3_logs" / "progress.csv"
    if not progress_path.is_file():
        return None
    df = pd.read_csv(progress_path)
    if df.empty or "time/total_timesteps" not in df.columns:
        return None
    return df.sort_values("time/total_timesteps")


def _aggregate_series_on_common_grid(
    dfs: List[pd.DataFrame], x_col: str, y_col: str, n_points: int = 200
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Interpolate multiple seed trajectories onto a shared x-grid for mean +/- std."""
    valid = []
    for df in dfs:
        sub = df[[x_col, y_col]].dropna()
        if len(sub) >= 1:
            valid.append(sub)
    if not valid:
        return np.array([]), np.array([]), np.array([])

    # If all runs share identical timesteps, avoid interpolation artifacts.
    first_x = valid[0][x_col].to_numpy(dtype=np.float64)
    if all(
        len(sub) == len(first_x)
        and np.allclose(sub[x_col].to_numpy(dtype=np.float64), first_x)
        for sub in valid
    ):
        ys = np.vstack([sub[y_col].to_numpy(dtype=np.float64) for sub in valid])
        return first_x, np.mean(ys, axis=0), np.std(ys, axis=0)

    x_min = max(float(sub[x_col].min()) for sub in valid)
    x_max = min(float(sub[x_col].max()) for sub in valid)
    if x_max <= x_min:
        x_min = min(float(sub[x_col].min()) for sub in valid)
        x_max = max(float(sub[x_col].max()) for sub in valid)

    grid = np.linspace(x_min, x_max, n_points)
    interp_ys = [
        np.interp(
            grid,
            sub[x_col].to_numpy(dtype=np.float64),
            sub[y_col].to_numpy(dtype=np.float64),
        )
        for sub in valid
    ]
    ys = np.vstack(interp_ys)
    return grid, np.mean(ys, axis=0), np.std(ys, axis=0)


def _format_timesteps_axis(ax: plt.Axes, max_steps: float) -> float:
    """Choose K or M scaling for the timestep axis and return the divisor."""
    if max_steps >= 200_000:
        ax.set_xlabel("Environment Timesteps (Millions)")
        return 1e6
    ax.set_xlabel("Environment Timesteps (Thousands)")
    return 1e3


def plot_learning_curves(
    base_runs: List[Path],
    random_baseline: Optional[Dict[str, float]],
    output_path: Path,
) -> Optional[Dict[str, float]]:
    """Plot multi-seed TQC evaluation return with literature and random baselines."""
    eval_dfs: List[Tuple[str, pd.DataFrame]] = []
    for run_dir in base_runs:
        df = _load_eval_history(run_dir)
        if df is not None:
            eval_dfs.append((run_dir.name, df))
    if not eval_dfs:
        print("[plot] Skipping fig1_learning_curves: no base evaluation logs found.")
        return None

    max_step = max(float(df["timesteps"].max()) for _, df in eval_dfs)
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    divisor = _format_timesteps_axis(ax, max_step)

    for run_name, df in eval_dfs:
        ax.plot(
            df["timesteps"] / divisor,
            df["mean_reward"],
            color=PALETTE["blue"],
            alpha=0.28,
            linewidth=1.1,
            label="_nolegend_",
        )

    grid_x, mean_y, std_y = _aggregate_series_on_common_grid(
        [df for _, df in eval_dfs], "timesteps", "mean_reward"
    )
    ax.plot(
        grid_x / divisor,
        mean_y,
        color=PALETTE["blue"],
        linewidth=2.2,
        label=f"TQC (Ours, n={len(eval_dfs)} seeds)",
    )
    if len(eval_dfs) > 1:
        ax.fill_between(
            grid_x / divisor,
            mean_y - std_y,
            mean_y + std_y,
            color=PALETTE["blue"],
            alpha=0.2,
        )

    for name, stats in LITERATURE_BASELINES.items():
        ax.axhline(
            stats["mean"],
            color=stats["color"],
            linestyle="--",
            linewidth=1.5,
            label=f"{name}: {stats['mean']:.0f}",
        )

    if random_baseline is not None:
        ax.axhline(
            random_baseline["mean_reward"],
            color=PALETTE["gray"],
            linestyle=":",
            linewidth=1.5,
            label=f"Random Policy (Empirical): {random_baseline['mean_reward']:.0f}",
        )

    ax.set_ylabel("Deterministic Evaluation Return")
    ax.set_title("HalfCheetah-v4: TQC Learning Curve vs. Benchmarks")
    ax.legend(loc="lower right")
    fig.savefig(output_path)
    plt.close(fig)
    print(f"[plot] Saved {output_path}")

    final_returns = [float(df["mean_reward"].iloc[-1]) for _, df in eval_dfs]
    best_returns = [float(df["mean_reward"].max()) for _, df in eval_dfs]
    return {
        "n_seeds": len(eval_dfs),
        "final_mean": float(np.mean(final_returns)),
        "final_std": float(np.std(final_returns)),
        "best_mean": float(np.mean(best_returns)),
        "best_std": float(np.std(best_returns)),
    }


def plot_training_diagnostics(base_runs: List[Path], output_path: Path) -> None:
    """Plot critic loss, actor loss, and entropy coefficient from SB3 progress.csv."""
    progress_dfs = [df for run in base_runs if (df := _load_progress_csv(run)) is not None]
    if not progress_dfs:
        print("[plot] Skipping fig2_training_diagnostics: no progress.csv files found.")
        return

    metrics = [
        ("train/critic_loss", "Critic Loss (Quantile Huber)", PALETTE["vermilion"], True),
        ("train/actor_loss", "Actor Loss", PALETTE["blue"], False),
        ("train/ent_coef", "Entropy Coefficient (alpha)", PALETTE["green"], True),
    ]
    available_metrics = [
        m for m in metrics if any(m[0] in df.columns and df[m[0]].notna().any() for df in progress_dfs)
    ]
    if not available_metrics:
        print("[plot] Skipping fig2_training_diagnostics: no train/* loss columns logged yet.")
        return

    max_step = max(float(df["time/total_timesteps"].max()) for df in progress_dfs)
    fig, axes = plt.subplots(
        1, len(available_metrics), figsize=(4.5 * len(available_metrics), 3.8)
    )
    if len(available_metrics) == 1:
        axes = [axes]

    for ax, (col, title, color, use_log) in zip(axes, available_metrics):
        divisor = _format_timesteps_axis(ax, max_step)
        valid_dfs = [df for df in progress_dfs if col in df.columns and df[col].notna().any()]
        for df in valid_dfs:
            sub = df[["time/total_timesteps", col]].dropna()
            ax.plot(
                sub["time/total_timesteps"] / divisor,
                sub[col],
                color=color,
                alpha=0.25,
                linewidth=1.0,
            )
        grid_x, mean_y, std_y = _aggregate_series_on_common_grid(
            valid_dfs, "time/total_timesteps", col
        )
        if len(grid_x) > 0:
            ax.plot(grid_x / divisor, mean_y, color=color, linewidth=2.0)
            if len(valid_dfs) > 1:
                lower = np.maximum(mean_y - std_y, 1e-8) if use_log else mean_y - std_y
                ax.fill_between(
                    grid_x / divisor, lower, mean_y + std_y, color=color, alpha=0.2
                )
        if use_log:
            ax.set_yscale("log")
        ax.set_title(title)
        ax.set_ylabel(f"{col.split('/')[-1]} (log)" if use_log else col.split("/")[-1])

    fig.suptitle("TQC Optimization Diagnostics (HalfCheetah-v4)", fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    print(f"[plot] Saved {output_path}")


def plot_baseline_comparison(
    tqc_summary: Optional[Dict[str, float]],
    random_baseline: Optional[Dict[str, float]],
    output_path: Path,
    tables_dir: Path,
) -> None:
    """Create quantitative bar comparison and summary CSV/Markdown tables."""
    rows: List[Dict[str, object]] = []
    if random_baseline is not None:
        rows.append(
            {
                "Method": "Random Policy (Empirical)",
                "Source": f"Empirical ({random_baseline.get('n_episodes', 50)} eps)",
                "Mean Return": float(random_baseline["mean_reward"]),
                "Std": float(random_baseline["std_reward"]),
                "Color": PALETTE["gray"],
            }
        )

    for name, stats in LITERATURE_BASELINES.items():
        rows.append(
            {
                "Method": name,
                "Source": "Literature (1M steps)",
                "Mean Return": stats["mean"],
                "Std": stats["std"],
                "Color": stats["color"],
            }
        )

    if tqc_summary is not None:
        rows.append(
            {
                "Method": f"TQC (Ours, n={tqc_summary['n_seeds']})",
                "Source": "Empirical (Best Eval)",
                "Mean Return": tqc_summary["best_mean"],
                "Std": tqc_summary["best_std"],
                "Color": PALETTE["blue"],
            }
        )

    if not rows:
        print("[plot] Skipping fig3_baseline_comparison: no baseline or TQC data found.")
        return

    df = pd.DataFrame(rows)
    tables_dir.mkdir(parents=True, exist_ok=True)
    export_df = df[["Method", "Source", "Mean Return", "Std"]].copy()
    export_df.to_csv(tables_dir / "benchmark_summary.csv", index=False)

    md_lines = [
        "| Method | Source | Mean Return | Std |",
        "| :--- | :--- | ---: | ---: |",
    ]
    for _, row in export_df.iterrows():
        md_lines.append(
            f"| {row['Method']} | {row['Source']} | {row['Mean Return']:.1f} | {row['Std']:.1f} |"
        )
    (tables_dir / "benchmark_summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    x_pos = np.arange(len(df))
    bars = ax.bar(
        x_pos,
        df["Mean Return"],
        yerr=df["Std"],
        capsize=5,
        color=df["Color"],
        edgecolor=PALETTE["black"],
        linewidth=0.8,
        width=0.58,
    )
    ax.axhline(0.0, color=PALETTE["black"], linewidth=0.8)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(df["Method"], rotation=12, ha="right")
    ax.set_ylabel("Episodic Return")
    ax.set_title("HalfCheetah-v4: Quantitative Benchmark Comparison")

    for bar, mean_val, std_val in zip(bars, df["Mean Return"], df["Std"]):
        offset = max(std_val, 150.0)
        y_text = mean_val + offset if mean_val >= 0 else mean_val - offset
        va = "bottom" if mean_val >= 0 else "top"
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            y_text,
            f"{mean_val:.0f}",
            ha="center",
            va=va,
            fontsize=9,
            fontweight="bold",
        )

    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    print(f"[plot] Saved {output_path} and {tables_dir / 'benchmark_summary.md'}")


def plot_hyperparameter_sensitivity(
    runs_root: Path,
    base_runs: List[Path],
    output_path: Path,
    tables_dir: Path,
) -> None:
    """Plot learning rate and quantile truncation sensitivity curves up to 500k steps."""
    sweep_groups = {
        "Learning Rate Sensitivity": [
            ("lr = 1e-4", "sweep_lr_1e-4_seed*", PALETTE["sky"]),
            ("lr = 3e-4 (Base)", None, PALETTE["blue"]),
            ("lr = 1e-3", "sweep_lr_1e-3_seed*", PALETTE["vermilion"]),
        ],
        "Quantile Truncation Sensitivity": [
            ("drop = 0 (Dist. SAC)", "sweep_drop_quantiles_0_seed*", PALETTE["orange"]),
            ("drop = 2 (Base TQC)", None, PALETTE["blue"]),
            ("drop = 5 (Pessimistic)", "sweep_drop_quantiles_5_seed*", PALETTE["purple"]),
        ],
    }

    base_df: Optional[pd.DataFrame] = None
    if base_runs:
        base_df = _load_eval_history(base_runs[0])

    any_sweep_found = False
    summary_rows: List[Dict[str, object]] = []
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.3), sharey=True)

    for ax, (panel_title, specs) in zip(axes, sweep_groups.items()):
        panel_dfs: List[Tuple[str, pd.DataFrame, str]] = []
        for label, glob_pattern, color in specs:
            if glob_pattern is None:
                if base_df is not None:
                    clipped = base_df[base_df["timesteps"] <= 500_000].copy()
                    if not clipped.empty:
                        panel_dfs.append((label, clipped, color))
            else:
                matches = sorted(p for p in runs_root.glob(glob_pattern) if p.is_dir())
                if matches:
                    df = _load_eval_history(matches[0])
                    if df is not None:
                        any_sweep_found = True
                        panel_dfs.append((label, df, color))

        if not panel_dfs:
            ax.set_title(f"{panel_title} (Pending)")
            ax.text(0.5, 0.5, "No sweep runs found", ha="center", va="center", transform=ax.transAxes)
            continue

        max_step = max(float(df["timesteps"].max()) for _, df, _ in panel_dfs)
        divisor = _format_timesteps_axis(ax, max_step)

        for label, df, color in panel_dfs:
            linestyle = "-" if "Base" in label else "--"
            linewidth = 2.3 if "Base" in label else 1.8
            ax.plot(
                df["timesteps"] / divisor,
                df["mean_reward"],
                label=label,
                color=color,
                linestyle=linestyle,
                linewidth=linewidth,
            )
            summary_rows.append(
                {
                    "Group": panel_title,
                    "Configuration": label,
                    "Max Timesteps": int(df["timesteps"].max()),
                    "Final Return": float(df["mean_reward"].iloc[-1]),
                    "Peak Return": float(df["mean_reward"].max()),
                }
            )

        ax.set_title(panel_title)
        ax.legend(loc="lower right")

    if not any_sweep_found:
        plt.close(fig)
        print("[plot] Skipping fig4_hyperparameter_sensitivity: no sweep runs found.")
        return

    axes[0].set_ylabel("Deterministic Evaluation Return")
    fig.suptitle("TQC Hyperparameter Sensitivity Analysis (500k Timesteps)", fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)

    tables_dir.mkdir(parents=True, exist_ok=True)
    sweep_df = pd.DataFrame(summary_rows)
    sweep_df.to_csv(tables_dir / "sweep_summary.csv", index=False)
    print(f"[plot] Saved {output_path} and {tables_dir / 'sweep_summary.csv'}")


def plot_robustness_analysis(robustness_csv: Path, output_path: Path) -> None:
    """Plot 1D physics degradation curves and 2D Mass x Friction return heatmap."""
    if not robustness_csv.is_file():
        print(f"[plot] Skipping fig5_robustness_analysis: {robustness_csv} not found.")
        return

    df = pd.read_csv(robustness_csv)
    if df.empty:
        print("[plot] Skipping fig5_robustness_analysis: robustness summary is empty.")
        return

    mass_slice = df[np.isclose(df["friction_scale"], 1.0)].sort_values("mass_scale")
    fric_slice = df[np.isclose(df["mass_scale"], 1.0)].sort_values("friction_scale")
    pivot = df.pivot(index="mass_scale", columns="friction_scale", values="mean_reward")
    has_grid = pivot.shape[0] > 1 and pivot.shape[1] > 1 and not pivot.isna().any().any()

    ncols = 2 if has_grid else 1
    fig, axes = plt.subplots(1, ncols, figsize=(6.2 * ncols, 4.6))
    if ncols == 1:
        axes = [axes]

    ax_curve = axes[0]
    if not mass_slice.empty:
        ax_curve.plot(
            mass_slice["mass_scale"],
            mass_slice["mean_reward"],
            marker="o",
            linewidth=2.0,
            color=PALETTE["blue"],
            label="Body Mass Perturbation (friction = 1.0x)",
        )
        err = mass_slice["std_across_runs"].where(
            mass_slice["n_runs"] > 1, mass_slice["mean_episode_std"]
        )
        ax_curve.fill_between(
            mass_slice["mass_scale"],
            mass_slice["mean_reward"] - err,
            mass_slice["mean_reward"] + err,
            color=PALETTE["blue"],
            alpha=0.18,
        )

    if not fric_slice.empty:
        ax_curve.plot(
            fric_slice["friction_scale"],
            fric_slice["mean_reward"],
            marker="s",
            linewidth=2.0,
            color=PALETTE["vermilion"],
            label="Geom Friction Perturbation (mass = 1.0x)",
        )
        err = fric_slice["std_across_runs"].where(
            fric_slice["n_runs"] > 1, fric_slice["mean_episode_std"]
        )
        ax_curve.fill_between(
            fric_slice["friction_scale"],
            fric_slice["mean_reward"] - err,
            fric_slice["mean_reward"] + err,
            color=PALETTE["vermilion"],
            alpha=0.18,
        )

    ax_curve.axvline(1.0, color=PALETTE["gray"], linestyle=":", linewidth=1.2, label="Nominal (1.0x)")
    ax_curve.set_xlabel("Physics Parameter Scale Factor")
    ax_curve.set_ylabel("Deterministic Evaluation Return")
    ax_curve.set_title("1D Physics Perturbation Sensitivity")
    ax_curve.legend(loc="best")

    if has_grid:
        ax_heat = axes[1]
        values = pivot.to_numpy(dtype=np.float64)
        im = ax_heat.imshow(values, cmap="viridis", origin="lower", aspect="auto")
        ax_heat.set_xticks(np.arange(len(pivot.columns)))
        ax_heat.set_yticks(np.arange(len(pivot.index)))
        ax_heat.set_xticklabels([f"{c:.2f}x" for c in pivot.columns])
        ax_heat.set_yticklabels([f"{r:.2f}x" for r in pivot.index])
        ax_heat.set_xlabel("Geom Friction Scale")
        ax_heat.set_ylabel("Body Mass Scale")
        ax_heat.set_title("2D Mass x Friction Return Heatmap")
        ax_heat.grid(False)

        vmin, vmax = float(np.min(values)), float(np.max(values))
        mid = (vmin + vmax) / 2.0
        for row_idx in range(values.shape[0]):
            for col_idx in range(values.shape[1]):
                val = values[row_idx, col_idx]
                text_color = "white" if val < mid else "black"
                ax_heat.text(
                    col_idx,
                    row_idx,
                    f"{val:.0f}",
                    ha="center",
                    va="center",
                    color=text_color,
                    fontsize=8.5,
                    fontweight="bold",
                )
        cbar = fig.colorbar(im, ax=ax_heat, fraction=0.046, pad=0.04)
        cbar.set_label("Mean Episodic Return")

    fig.suptitle("Zero-Shot Robustness to MuJoCo Physics Variations", fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    print(f"[plot] Saved {output_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate 300 DPI publication-ready figures and summary tables."
    )
    parser.add_argument("--runs-root", type=str, default="results/runs")
    parser.add_argument("--base-pattern", type=str, default="tqc_base_seed*")
    parser.add_argument(
        "--random-baseline",
        type=str,
        default="results/baselines/random_policy.json",
    )
    parser.add_argument(
        "--robustness-csv",
        type=str,
        default="results/robustness/robustness_summary.csv",
    )
    parser.add_argument("--output-dir", type=str, default="results/plots")
    parser.add_argument("--tables-dir", type=str, default="results/tables")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_matplotlib_style()

    runs_root = Path(args.runs_root)
    output_dir = Path(args.output_dir)
    tables_dir = Path(args.tables_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    base_runs = sorted(p for p in runs_root.glob(args.base_pattern) if p.is_dir())

    random_baseline: Optional[Dict[str, float]] = None
    random_path = Path(args.random_baseline)
    if random_path.is_file():
        with random_path.open("r", encoding="utf-8") as handle:
            random_baseline = json.load(handle)

    tqc_summary = plot_learning_curves(
        base_runs=base_runs,
        random_baseline=random_baseline,
        output_path=output_dir / "fig1_learning_curves.png",
    )
    plot_training_diagnostics(
        base_runs=base_runs,
        output_path=output_dir / "fig2_training_diagnostics.png",
    )
    plot_baseline_comparison(
        tqc_summary=tqc_summary,
        random_baseline=random_baseline,
        output_path=output_dir / "fig3_baseline_comparison.png",
        tables_dir=tables_dir,
    )
    plot_hyperparameter_sensitivity(
        runs_root=runs_root,
        base_runs=base_runs,
        output_path=output_dir / "fig4_hyperparameter_sensitivity.png",
        tables_dir=tables_dir,
    )
    plot_robustness_analysis(
        robustness_csv=Path(args.robustness_csv),
        output_path=output_dir / "fig5_robustness_analysis.png",
    )


if __name__ == "__main__":
    main()
