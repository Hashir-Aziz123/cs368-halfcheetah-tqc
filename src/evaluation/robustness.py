"""Physics perturbation stress-test runner for MuJoCo generalization analysis."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.evaluate import (
    evaluate_tqc_checkpoint,
    resolve_checkpoint_artifacts,
)

DEFAULT_PERTURBATION_SCALES = [0.7, 0.85, 1.0, 1.15, 1.3]


def _build_perturbation_pairs(
    scales: List[float], axes_only: bool
) -> List[Tuple[float, float]]:
    if axes_only:
        pairs: List[Tuple[float, float]] = [(1.0, 1.0)]
        for scale in scales:
            if scale != 1.0:
                pairs.append((scale, 1.0))
                pairs.append((1.0, scale))
        return sorted(set(pairs))
    return [(m, f) for m in scales for f in scales]


def run_robustness_suite(
    run_dirs: List[Path],
    output_dir: Path,
    env_id: str = "HalfCheetah-v4",
    scales: List[float] = DEFAULT_PERTURBATION_SCALES,
    n_episodes: int = 10,
    seed: int = 200,
    device: str = "auto",
    axes_only: bool = False,
    prefer_best: bool = True,
) -> pd.DataFrame:
    """Evaluate trained checkpoints across MuJoCo mass/friction perturbations."""
    output_dir.mkdir(parents=True, exist_ok=True)
    pairs = _build_perturbation_pairs(scales, axes_only=axes_only)
    records: List[Dict[str, object]] = []

    for run_dir in run_dirs:
        model_path, vecnorm_path = resolve_checkpoint_artifacts(
            run_dir, prefer_best=prefer_best
        )
        run_name = run_dir.name
        nominal_reward: float | None = None

        # Evaluate nominal (1.0, 1.0) first so retention percentage is computed cleanly.
        ordered_pairs = [(1.0, 1.0)] + [p for p in pairs if p != (1.0, 1.0)]
        for mass_scale, friction_scale in ordered_pairs:
            result = evaluate_tqc_checkpoint(
                model_path=model_path,
                vecnormalize_path=vecnorm_path,
                env_id=env_id,
                n_episodes=n_episodes,
                seed=seed,
                device=device,
                deterministic=True,
                mass_scale=mass_scale,
                friction_scale=friction_scale,
            )
            mean_r = float(result["mean_reward"])
            if mass_scale == 1.0 and friction_scale == 1.0:
                nominal_reward = mean_r

            retention_pct = (
                (mean_r / nominal_reward) * 100.0
                if nominal_reward is not None and abs(nominal_reward) > 1e-8
                else float("nan")
            )

            records.append(
                {
                    "run_name": run_name,
                    "mass_scale": mass_scale,
                    "friction_scale": friction_scale,
                    "mean_reward": mean_r,
                    "std_reward": float(result["std_reward"]),
                    "min_reward": float(result["min_reward"]),
                    "max_reward": float(result["max_reward"]),
                    "retention_pct": retention_pct,
                    "n_episodes": n_episodes,
                }
            )
            print(
                f"[robustness] {run_name} | mass={mass_scale:.2f}, friction={friction_scale:.2f} "
                f"-> {mean_r:.1f} +/- {result['std_reward']:.1f} ({retention_pct:.1f}%)"
            )

    per_run_df = pd.DataFrame(records)
    per_run_csv = output_dir / "robustness_per_run.csv"
    per_run_df.to_csv(per_run_csv, index=False)

    summary_df = (
        per_run_df.groupby(["mass_scale", "friction_scale"], as_index=False)
        .agg(
            n_runs=("run_name", "count"),
            mean_reward=("mean_reward", "mean"),
            std_across_runs=("mean_reward", lambda s: float(np.std(s, ddof=0))),
            mean_episode_std=("std_reward", "mean"),
            mean_retention_pct=("retention_pct", "mean"),
            std_retention_pct=("retention_pct", lambda s: float(np.std(s, ddof=0))),
        )
        .sort_values(["mass_scale", "friction_scale"])
    )
    summary_csv = output_dir / "robustness_summary.csv"
    summary_df.to_csv(summary_csv, index=False)

    summary_json = output_dir / "robustness_summary.json"
    with summary_json.open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "env_id": env_id,
                "run_dirs": [str(p) for p in run_dirs],
                "scales": scales,
                "n_episodes": n_episodes,
                "results": summary_df.to_dict(orient="records"),
            },
            handle,
            indent=2,
        )

    print(f"[robustness] Saved detailed results to {per_run_csv} and summary to {summary_csv}")
    return summary_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run MuJoCo mass & friction perturbation stress tests on trained TQC checkpoints."
    )
    parser.add_argument(
        "--run-dirs",
        nargs="+",
        default=None,
        help="Explicit list of trained run directories to evaluate.",
    )
    parser.add_argument(
        "--runs-root",
        type=str,
        default="results/runs",
        help="Parent directory searched with --pattern if --run-dirs is omitted.",
    )
    parser.add_argument(
        "--pattern",
        type=str,
        default="tqc_base_seed*",
        help="Glob pattern under --runs-root selecting runs to evaluate.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results/robustness",
        help="Directory to write robustness CSV/JSON summaries.",
    )
    parser.add_argument("--env-id", type=str, default="HalfCheetah-v4")
    parser.add_argument(
        "--scales",
        nargs="+",
        type=float,
        default=DEFAULT_PERTURBATION_SCALES,
        help="Perturbation multipliers applied to body_mass and geom_friction.",
    )
    parser.add_argument("--n-episodes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=200)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument(
        "--axes-only",
        action="store_true",
        help="Evaluate only 1D mass and 1D friction sweeps instead of the full 2D grid.",
    )
    parser.add_argument(
        "--use-final",
        action="store_true",
        help="Evaluate final_model.zip instead of best_model.zip.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.run_dirs:
        run_dirs = [Path(p) for p in args.run_dirs]
    else:
        run_dirs = sorted(
            p for p in Path(args.runs_root).glob(args.pattern) if p.is_dir()
        )

    if not run_dirs:
        raise FileNotFoundError(
            f"No run directories matched (runs_root={args.runs_root}, pattern={args.pattern})."
        )

    run_robustness_suite(
        run_dirs=run_dirs,
        output_dir=Path(args.output_dir),
        env_id=args.env_id,
        scales=args.scales,
        n_episodes=args.n_episodes,
        seed=args.seed,
        device=args.device,
        axes_only=args.axes_only,
        prefer_best=not args.use_final,
    )


if __name__ == "__main__":
    main()
