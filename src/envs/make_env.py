"""Vectorized Gymnasium environment factories with VecNormalize management."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any, Callable, Dict, Optional

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecEnv, VecNormalize

from src.envs.wrappers import MuJoCoPhysicsPerturbationWrapper


def set_global_seeds(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def create_raw_env(
    env_id: str,
    seed: int,
    render_mode: Optional[str] = None,
    mass_scale: float = 1.0,
    friction_scale: float = 1.0,
    monitor_path: Optional[str | Path] = None,
) -> gym.Env:
    """Create a single seeded Gymnasium environment with optional physics perturbation."""
    env = gym.make(env_id, render_mode=render_mode)
    if mass_scale != 1.0 or friction_scale != 1.0:
        env = MuJoCoPhysicsPerturbationWrapper(
            env,
            mass_scale=mass_scale,
            friction_scale=friction_scale,
        )

    monitor_file = str(monitor_path) if monitor_path is not None else None
    env = Monitor(env, filename=monitor_file)
    env.reset(seed=seed)
    env.action_space.seed(seed)
    env.observation_space.seed(seed)
    return env


def _make_env_thunk(
    env_id: str,
    seed: int,
    rank: int,
    render_mode: Optional[str] = None,
    mass_scale: float = 1.0,
    friction_scale: float = 1.0,
    monitor_dir: Optional[Path] = None,
) -> Callable[[], gym.Env]:
    def _init() -> gym.Env:
        monitor_path: Optional[Path] = None
        if monitor_dir is not None:
            monitor_dir.mkdir(parents=True, exist_ok=True)
            monitor_path = monitor_dir / f"monitor_rank{rank}.csv"
        return create_raw_env(
            env_id=env_id,
            seed=seed + rank,
            render_mode=render_mode,
            mass_scale=mass_scale,
            friction_scale=friction_scale,
            monitor_path=monitor_path,
        )

    return _init


def create_train_env(
    env_id: str,
    seed: int,
    n_envs: int = 1,
    vec_norm_cfg: Optional[Dict[str, Any]] = None,
    monitor_dir: Optional[str | Path] = None,
    vecnormalize_path: Optional[str | Path] = None,
) -> VecEnv:
    """Build a vectorized training environment with optional VecNormalize wrapping.

    If `vecnormalize_path` is provided, existing normalization statistics are restored
    in training mode so resumed runs continue updating running moments seamlessly.
    """
    mon_dir = Path(monitor_dir) if monitor_dir is not None else None
    vec_env: VecEnv = DummyVecEnv(
        [
            _make_env_thunk(
                env_id=env_id,
                seed=seed,
                rank=idx,
                monitor_dir=mon_dir,
            )
            for idx in range(n_envs)
        ]
    )

    norm_cfg = vec_norm_cfg or {}
    if not norm_cfg.get("enabled", True):
        return vec_env

    if vecnormalize_path is not None:
        stats_path = Path(vecnormalize_path)
        if not stats_path.is_file():
            raise FileNotFoundError(f"VecNormalize stats not found: {stats_path}")
        vec_env = VecNormalize.load(str(stats_path), vec_env)
        vec_env.training = True
        vec_env.norm_reward = bool(norm_cfg.get("norm_reward", True))
        return vec_env

    return VecNormalize(
        vec_env,
        training=True,
        norm_obs=bool(norm_cfg.get("norm_obs", True)),
        norm_reward=bool(norm_cfg.get("norm_reward", True)),
        clip_obs=float(norm_cfg.get("clip_obs", 10.0)),
        clip_reward=float(norm_cfg.get("clip_reward", 10.0)),
        gamma=float(norm_cfg.get("gamma", 0.99)),
    )


def create_eval_env(
    env_id: str,
    seed: int,
    vec_norm_cfg: Optional[Dict[str, Any]] = None,
    vecnormalize_path: Optional[str | Path] = None,
    render_mode: Optional[str] = None,
    mass_scale: float = 1.0,
    friction_scale: float = 1.0,
) -> VecEnv:
    """Build a single-env vectorized evaluation environment.

    Always enforces `training=False` and `norm_reward=False` when VecNormalize is
    active so reported episodic returns reflect true unnormalized environment rewards.
    """
    vec_env: VecEnv = DummyVecEnv(
        [
            _make_env_thunk(
                env_id=env_id,
                seed=seed,
                rank=0,
                render_mode=render_mode,
                mass_scale=mass_scale,
                friction_scale=friction_scale,
            )
        ]
    )

    norm_cfg = vec_norm_cfg or {}
    if vecnormalize_path is not None:
        stats_path = Path(vecnormalize_path)
        if not stats_path.is_file():
            raise FileNotFoundError(f"VecNormalize stats not found: {stats_path}")
        vec_env = VecNormalize.load(str(stats_path), vec_env)
        vec_env.training = False
        vec_env.norm_reward = False
        return vec_env

    if not norm_cfg.get("enabled", True):
        return vec_env

    return VecNormalize(
        vec_env,
        training=False,
        norm_obs=bool(norm_cfg.get("norm_obs", True)),
        norm_reward=False,
        clip_obs=float(norm_cfg.get("clip_obs", 10.0)),
        clip_reward=float(norm_cfg.get("clip_reward", 10.0)),
        gamma=float(norm_cfg.get("gamma", 0.99)),
    )
