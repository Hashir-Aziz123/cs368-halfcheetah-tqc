"""TQC model factory, SB3 logger setup, and VecNormalize-aware callbacks."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from sb3_contrib import TQC
from stable_baselines3.common.callbacks import (
    CallbackList,
    CheckpointCallback,
    EvalCallback,
)
from stable_baselines3.common.logger import Logger, configure
from stable_baselines3.common.vec_env import VecEnv, VecNormalize


def save_vecnormalize_stats(vec_env: VecEnv, output_path: str | Path) -> bool:
    """Save VecNormalize statistics if the given VecEnv is a VecNormalize instance."""
    if isinstance(vec_env, VecNormalize):
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        vec_env.save(str(path))
        return True
    return False


class VecNormalizeEvalCallback(EvalCallback):
    """EvalCallback that persists VecNormalize stats whenever a new best model is saved.

    Also appends deterministic evaluation summaries to `eval_history.csv` so downstream
    plotting scripts do not need to parse binary `.npz` archives exclusively.
    """

    def __init__(
        self,
        *args: Any,
        eval_csv_path: Optional[str | Path] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self._eval_csv_path = Path(eval_csv_path) if eval_csv_path is not None else None
        self._prev_best_mean_reward = -np.inf
        self._csv_initialized = False

    def _init_csv(self) -> None:
        if self._eval_csv_path is None or self._csv_initialized:
            return
        self._eval_csv_path.parent.mkdir(parents=True, exist_ok=True)
        if not self._eval_csv_path.exists():
            with self._eval_csv_path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(
                    [
                        "timesteps",
                        "mean_reward",
                        "std_reward",
                        "min_reward",
                        "max_reward",
                        "mean_ep_length",
                    ]
                )
        self._csv_initialized = True

    def _on_step(self) -> bool:
        prev_eval_count = len(self.evaluations_timesteps)
        continue_training = super()._on_step()

        if len(self.evaluations_timesteps) > prev_eval_count:
            latest_step = int(self.evaluations_timesteps[-1])
            latest_rewards = np.asarray(self.evaluations_results[-1], dtype=np.float64)
            latest_lengths = np.asarray(self.evaluations_length[-1], dtype=np.float64)

            if self._eval_csv_path is not None:
                self._init_csv()
                with self._eval_csv_path.open("a", newline="", encoding="utf-8") as handle:
                    writer = csv.writer(handle)
                    writer.writerow(
                        [
                            latest_step,
                            float(np.mean(latest_rewards)),
                            float(np.std(latest_rewards)),
                            float(np.min(latest_rewards)),
                            float(np.max(latest_rewards)),
                            float(np.mean(latest_lengths)),
                        ]
                    )

            # Save matching VecNormalize stats whenever EvalCallback updates best_model.zip.
            if self.best_mean_reward > self._prev_best_mean_reward:
                self._prev_best_mean_reward = self.best_mean_reward
                if self.best_model_save_path is not None:
                    best_stats_path = Path(self.best_model_save_path) / "best_vecnormalize.pkl"
                    save_vecnormalize_stats(self.training_env, best_stats_path)

        return continue_training


class VecNormalizeCheckpointCallback(CheckpointCallback):
    """CheckpointCallback that always saves paired VecNormalize statistics."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        kwargs["save_vecnormalize"] = True
        super().__init__(*args, **kwargs)


def configure_sb3_logger(log_dir: str | Path, use_tensorboard: bool = True) -> Logger:
    """Configure SB3 logger to write stdout, CSV, and optional TensorBoard events."""
    path = Path(log_dir)
    path.mkdir(parents=True, exist_ok=True)
    format_strings: List[str] = ["stdout", "csv"]
    if use_tensorboard:
        format_strings.append("tensorboard")
    return configure(str(path), format_strings)


def build_tqc_model(
    train_env: VecEnv,
    config: Dict[str, Any],
    seed: int,
    device: str = "auto",
    resume_model_path: Optional[str | Path] = None,
) -> TQC:
    """Instantiate a new TQC model or reload one from a checkpoint."""
    algo_cfg = config["algorithm"]

    if resume_model_path is not None:
        model_path = Path(resume_model_path)
        if not model_path.is_file():
            raise FileNotFoundError(f"Resume checkpoint not found: {model_path}")
        model = TQC.load(str(model_path), env=train_env, device=device)
        return model

    policy_kwargs = dict(algo_cfg.get("policy_kwargs", {}))
    model = TQC(
        policy=algo_cfg.get("policy", "MlpPolicy"),
        env=train_env,
        learning_rate=float(algo_cfg.get("learning_rate", 3e-4)),
        buffer_size=int(algo_cfg.get("buffer_size", 1_000_000)),
        learning_starts=int(algo_cfg.get("learning_starts", 10_000)),
        batch_size=int(algo_cfg.get("batch_size", 256)),
        tau=float(algo_cfg.get("tau", 0.005)),
        gamma=float(algo_cfg.get("gamma", 0.99)),
        train_freq=int(algo_cfg.get("train_freq", 1)),
        gradient_steps=int(algo_cfg.get("gradient_steps", 1)),
        ent_coef=algo_cfg.get("ent_coef", "auto"),
        target_entropy=algo_cfg.get("target_entropy", "auto"),
        top_quantiles_to_drop_per_net=int(
            algo_cfg.get("top_quantiles_to_drop_per_net", 2)
        ),
        use_sde=bool(algo_cfg.get("use_sde", False)),
        policy_kwargs=policy_kwargs,
        seed=seed,
        device=device,
        verbose=1,
    )
    return model


def build_tqc_callbacks(
    eval_env: VecEnv,
    run_dir: str | Path,
    config: Dict[str, Any],
    n_envs: int = 1,
) -> CallbackList:
    """Build synchronized evaluation and checkpointing callbacks for a training run."""
    run_path = Path(run_dir)
    eval_cfg = config.get("evaluation", {})
    ckpt_cfg = config.get("checkpoint", {})

    eval_freq = max(int(eval_cfg.get("eval_freq", 20_000)) // max(n_envs, 1), 1)
    save_freq = max(int(ckpt_cfg.get("save_freq", 200_000)) // max(n_envs, 1), 1)

    eval_callback = VecNormalizeEvalCallback(
        eval_env=eval_env,
        best_model_save_path=str(run_path / "best_model"),
        log_path=str(run_path / "eval_logs"),
        eval_freq=eval_freq,
        n_eval_episodes=int(eval_cfg.get("n_eval_episodes", 10)),
        deterministic=bool(eval_cfg.get("deterministic", True)),
        render=False,
        eval_csv_path=run_path / "eval_logs" / "eval_history.csv",
    )

    checkpoint_callback = VecNormalizeCheckpointCallback(
        save_freq=save_freq,
        save_path=str(run_path / "checkpoints"),
        name_prefix="tqc_model",
    )

    return CallbackList([eval_callback, checkpoint_callback])
