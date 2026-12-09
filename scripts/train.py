"""Unified CLI entry point for local and Kaggle TQC training runs."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.algorithms.tqc_builder import (
    build_tqc_callbacks,
    build_tqc_model,
    configure_sb3_logger,
    save_vecnormalize_stats,
)
from src.config import load_experiment_config, save_resolved_config
from src.envs.make_env import create_eval_env, create_train_env, set_global_seeds


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train TQC on HalfCheetah-v4 with VecNormalize and structured logging."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/tqc_base.yaml",
        help="Path to base YAML configuration file.",
    )
    parser.add_argument(
        "--sweep-config",
        type=str,
        default="configs/tqc_sweeps.yaml",
        help="Path to sweep YAML overrides file.",
    )
    parser.add_argument(
        "--sweep",
        type=str,
        default=None,
        help="Optional sweep name defined in --sweep-config (e.g., lr_1e-4).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed for training, environment, and model initialization.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="PyTorch device string (e.g., auto, cpu, cuda:0, cuda:1).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results/runs",
        help="Root directory where experiment run artifacts are saved.",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="Optional explicit subdirectory name under --output-dir.",
    )
    parser.add_argument(
        "--total-timesteps",
        type=int,
        default=None,
        help="Override total_timesteps from config (useful for smoke tests).",
    )
    parser.add_argument(
        "--learning-starts",
        type=int,
        default=None,
        help="Override algorithm.learning_starts from config (useful for smoke tests).",
    )
    parser.add_argument(
        "--eval-freq",
        type=int,
        default=None,
        help="Override evaluation.eval_freq from config.",
    )
    parser.add_argument(
        "--n-eval-episodes",
        type=int,
        default=None,
        help="Override evaluation.n_eval_episodes from config.",
    )
    parser.add_argument(
        "--save-freq",
        type=int,
        default=None,
        help="Override checkpoint.save_freq from config.",
    )
    parser.add_argument(
        "--resume-from",
        type=str,
        default=None,
        help="Path to an existing model .zip file to resume training from.",
    )
    parser.add_argument(
        "--resume-vecnormalize",
        type=str,
        default=None,
        help="Optional path to VecNormalize .pkl stats matching --resume-from.",
    )
    return parser.parse_args()


def _resolve_resume_vecnormalize(
    resume_model: Optional[str], resume_vecnorm: Optional[str]
) -> Optional[Path]:
    if resume_vecnorm is not None:
        return Path(resume_vecnorm)
    if resume_model is None:
        return None
    model_path = Path(resume_model)
    candidates = [
        model_path.parent / "final_vecnormalize.pkl",
        model_path.parent / "best_vecnormalize.pkl",
        model_path.with_name(model_path.stem.replace("tqc_model", "tqc_model_vecnormalize") + ".pkl"),
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def main() -> None:
    args = parse_args()
    config = load_experiment_config(
        base_config_path=args.config,
        sweep_config_path=args.sweep_config if args.sweep else None,
        sweep_name=args.sweep,
    )

    if args.total_timesteps is not None:
        config["total_timesteps"] = int(args.total_timesteps)
    if args.learning_starts is not None:
        config["algorithm"]["learning_starts"] = int(args.learning_starts)
    if args.eval_freq is not None:
        config["evaluation"]["eval_freq"] = int(args.eval_freq)
    if args.n_eval_episodes is not None:
        config["evaluation"]["n_eval_episodes"] = int(args.n_eval_episodes)
    if args.save_freq is not None:
        config["checkpoint"]["save_freq"] = int(args.save_freq)

    run_name = args.run_name or f"{config['experiment_name']}_seed{args.seed}"
    run_dir = Path(args.output_dir) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    config["seed"] = int(args.seed)
    config["device"] = args.device
    save_resolved_config(config, run_dir / "resolved_config.yaml")

    set_global_seeds(args.seed)

    env_id = config["env_id"]
    n_envs = int(config.get("n_envs", 1))
    vec_norm_cfg = config.get("vec_normalize", {"enabled": True})
    resume_vecnorm_path = _resolve_resume_vecnormalize(
        args.resume_from, args.resume_vecnormalize
    )

    train_env = create_train_env(
        env_id=env_id,
        seed=args.seed,
        n_envs=n_envs,
        vec_norm_cfg=vec_norm_cfg,
        monitor_dir=run_dir / "monitor",
        vecnormalize_path=resume_vecnorm_path,
    )
    # Offset eval seed so evaluation trajectories do not duplicate training rollouts.
    eval_env = create_eval_env(
        env_id=env_id,
        seed=args.seed + 10_000,
        vec_norm_cfg=vec_norm_cfg,
    )

    model = build_tqc_model(
        train_env=train_env,
        config=config,
        seed=args.seed,
        device=args.device,
        resume_model_path=args.resume_from,
    )

    log_cfg = config.get("logging", {})
    sb3_logger = configure_sb3_logger(
        log_dir=run_dir / "sb3_logs",
        use_tensorboard=bool(log_cfg.get("tensorboard", True)),
    )
    model.set_logger(sb3_logger)

    callbacks = build_tqc_callbacks(
        eval_env=eval_env,
        run_dir=run_dir,
        config=config,
        n_envs=n_envs,
    )

    start_time = time.perf_counter()
    try:
        model.learn(
            total_timesteps=int(config["total_timesteps"]),
            callback=callbacks,
            log_interval=int(log_cfg.get("log_interval", 4)),
            reset_num_timesteps=(args.resume_from is None),
            progress_bar=False,
        )
    finally:
        # Always persist final artifacts even if interrupted after partial training.
        final_model_path = run_dir / "final_model.zip"
        model.save(str(final_model_path))
        save_vecnormalize_stats(train_env, run_dir / "final_vecnormalize.pkl")

        elapsed_sec = time.perf_counter() - start_time
        summary = {
            "run_name": run_name,
            "experiment_name": config["experiment_name"],
            "sweep_name": config.get("sweep_name"),
            "env_id": env_id,
            "seed": args.seed,
            "device": str(model.device),
            "target_timesteps": int(config["total_timesteps"]),
            "completed_timesteps": int(model.num_timesteps),
            "elapsed_seconds": round(elapsed_sec, 2),
        }
        with (run_dir / "run_summary.json").open("w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2)

        train_env.close()
        eval_env.close()

    print(
        f"[train] Completed {run_name}: {model.num_timesteps} timesteps in {elapsed_sec:.1f}s "
        f"(saved to {run_dir})"
    )


if __name__ == "__main__":
    main()
