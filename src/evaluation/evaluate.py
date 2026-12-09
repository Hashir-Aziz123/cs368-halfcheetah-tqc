"""Deterministic checkpoint evaluation, random baseline, and MP4 video recording."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import imageio.v2 as imageio
import numpy as np
from sb3_contrib import TQC

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.envs.make_env import create_eval_env, create_raw_env, set_global_seeds


def resolve_checkpoint_artifacts(
    run_dir: str | Path, prefer_best: bool = True
) -> Tuple[Path, Optional[Path]]:
    """Locate model .zip and paired VecNormalize .pkl inside a run directory."""
    base = Path(run_dir)
    if prefer_best and (base / "best_model" / "best_model.zip").is_file():
        model_path = base / "best_model" / "best_model.zip"
        stats_path = base / "best_model" / "best_vecnormalize.pkl"
        if not stats_path.is_file():
            stats_path = base / "final_vecnormalize.pkl"
        return model_path, stats_path if stats_path.is_file() else None

    model_path = base / "final_model.zip"
    if not model_path.is_file():
        raise FileNotFoundError(f"No model checkpoint found in {base}")
    stats_path = base / "final_vecnormalize.pkl"
    return model_path, stats_path if stats_path.is_file() else None


def _summarize_episodes(
    rewards: List[float], lengths: List[int]
) -> Dict[str, Any]:
    rewards_arr = np.asarray(rewards, dtype=np.float64)
    lengths_arr = np.asarray(lengths, dtype=np.float64)
    return {
        "n_episodes": len(rewards),
        "mean_reward": float(np.mean(rewards_arr)),
        "std_reward": float(np.std(rewards_arr)),
        "median_reward": float(np.median(rewards_arr)),
        "min_reward": float(np.min(rewards_arr)),
        "max_reward": float(np.max(rewards_arr)),
        "mean_ep_length": float(np.mean(lengths_arr)),
        "episode_rewards": [float(r) for r in rewards],
    }


def evaluate_tqc_checkpoint(
    model_path: str | Path,
    vecnormalize_path: Optional[str | Path] = None,
    env_id: str = "HalfCheetah-v4",
    n_episodes: int = 20,
    seed: int = 100,
    device: str = "auto",
    deterministic: bool = True,
    mass_scale: float = 1.0,
    friction_scale: float = 1.0,
) -> Dict[str, Any]:
    """Evaluate a saved TQC policy deterministically with frozen VecNormalize stats."""
    set_global_seeds(seed)
    eval_env = create_eval_env(
        env_id=env_id,
        seed=seed,
        vec_norm_cfg={"enabled": vecnormalize_path is not None},
        vecnormalize_path=vecnormalize_path,
        mass_scale=mass_scale,
        friction_scale=friction_scale,
    )
    model = TQC.load(str(model_path), env=eval_env, device=device)

    episode_rewards: List[float] = []
    episode_lengths: List[int] = []

    try:
        obs = eval_env.reset()
        while len(episode_rewards) < n_episodes:
            action, _ = model.predict(obs, deterministic=deterministic)
            obs, _, dones, infos = eval_env.step(action)
            if dones[0]:
                ep_info = infos[0].get("episode")
                if ep_info is not None:
                    episode_rewards.append(float(ep_info["r"]))
                    episode_lengths.append(int(ep_info["l"]))
    finally:
        eval_env.close()

    summary = _summarize_episodes(episode_rewards, episode_lengths)
    summary.update(
        {
            "env_id": env_id,
            "model_path": str(model_path),
            "vecnormalize_path": str(vecnormalize_path) if vecnormalize_path else None,
            "seed": seed,
            "deterministic": deterministic,
            "mass_scale": mass_scale,
            "friction_scale": friction_scale,
        }
    )
    return summary


def evaluate_random_policy(
    env_id: str = "HalfCheetah-v4",
    n_episodes: int = 50,
    seed: int = 0,
) -> Dict[str, Any]:
    """Evaluate a uniformly random action policy as the empirical baseline."""
    set_global_seeds(seed)
    env = create_raw_env(env_id=env_id, seed=seed)

    episode_rewards: List[float] = []
    episode_lengths: List[int] = []

    try:
        for ep_idx in range(n_episodes):
            _, _ = env.reset(seed=seed + ep_idx)
            terminated = False
            truncated = False
            ep_reward = 0.0
            ep_len = 0
            while not (terminated or truncated):
                action = env.action_space.sample()
                _, reward, terminated, truncated, _ = env.step(action)
                ep_reward += float(reward)
                ep_len += 1
            episode_rewards.append(ep_reward)
            episode_lengths.append(ep_len)
    finally:
        env.close()

    summary = _summarize_episodes(episode_rewards, episode_lengths)
    summary.update({"env_id": env_id, "policy": "random", "seed": seed})
    return summary


def record_rollout_video(
    output_video_path: str | Path,
    env_id: str = "HalfCheetah-v4",
    model_path: Optional[str | Path] = None,
    vecnormalize_path: Optional[str | Path] = None,
    seed: int = 0,
    device: str = "cpu",
    max_steps: int = 1000,
    fps: int = 30,
    mass_scale: float = 1.0,
    friction_scale: float = 1.0,
) -> Dict[str, Any]:
    """Record a single evaluation episode as an MP4 video for presentation slides."""
    if sys.platform.startswith("linux") and "MUJOCO_GL" not in os.environ:
        # Headless Linux environments (e.g., Kaggle) require EGL or OSMesa for offscreen rendering.
        os.environ["MUJOCO_GL"] = "egl"

    out_path = Path(output_video_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    set_global_seeds(seed)

    frames: List[np.ndarray] = []
    total_reward = 0.0
    steps = 0

    if model_path is None:
        env = create_raw_env(
            env_id=env_id,
            seed=seed,
            render_mode="rgb_array",
            mass_scale=mass_scale,
            friction_scale=friction_scale,
        )
        try:
            _, _ = env.reset(seed=seed)
            frame = env.render()
            if frame is not None:
                frames.append(frame)
            for _ in range(max_steps):
                action = env.action_space.sample()
                _, reward, terminated, truncated, _ = env.step(action)
                total_reward += float(reward)
                steps += 1
                frame = env.render()
                if frame is not None:
                    frames.append(frame)
                if terminated or truncated:
                    break
        finally:
            env.close()
    else:
        eval_env = create_eval_env(
            env_id=env_id,
            seed=seed,
            vec_norm_cfg={"enabled": vecnormalize_path is not None},
            vecnormalize_path=vecnormalize_path,
            render_mode="rgb_array",
            mass_scale=mass_scale,
            friction_scale=friction_scale,
        )
        model = TQC.load(str(model_path), env=eval_env, device=device)
        try:
            obs = eval_env.reset()
            frame = eval_env.render()
            if frame is not None:
                frames.append(frame)
            for _ in range(max_steps):
                action, _ = model.predict(obs, deterministic=True)
                obs, rewards, dones, infos = eval_env.step(action)
                total_reward += float(rewards[0])
                steps += 1
                frame = eval_env.render()
                if frame is not None:
                    frames.append(frame)
                if dones[0]:
                    ep_info = infos[0].get("episode")
                    if ep_info is not None:
                        total_reward = float(ep_info["r"])
                    break
        finally:
            eval_env.close()

    if not frames:
        raise RuntimeError("No frames were rendered; check MuJoCo rendering backend.")

    imageio.mimsave(str(out_path), frames, fps=fps, macro_block_size=1)
    return {
        "video_path": str(out_path),
        "frames": len(frames),
        "steps": steps,
        "episode_reward": total_reward,
    }


def _save_eval_outputs(summary: Dict[str, Any], output_json: str | Path) -> None:
    json_path = Path(output_json)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    csv_path = json_path.with_suffix(".csv")
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["episode", "reward"])
        for idx, reward in enumerate(summary["episode_rewards"]):
            writer.writerow([idx, reward])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate trained TQC checkpoints, run random baseline, or record MP4 videos."
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["eval", "random", "video"],
        required=True,
        help="Execution mode: eval (checkpoint), random (baseline), or video (MP4 capture).",
    )
    parser.add_argument("--env-id", type=str, default="HalfCheetah-v4")
    parser.add_argument(
        "--run-dir",
        type=str,
        default=None,
        help="Run directory containing best_model/ or final_model.zip.",
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default=None,
        help="Explicit path to a saved TQC .zip model.",
    )
    parser.add_argument(
        "--vecnormalize-path",
        type=str,
        default=None,
        help="Explicit path to matching VecNormalize .pkl file.",
    )
    parser.add_argument(
        "--use-final",
        action="store_true",
        help="When --run-dir is given, load final_model.zip instead of best_model.zip.",
    )
    parser.add_argument("--n-episodes", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--mass-scale", type=float, default=1.0)
    parser.add_argument("--friction-scale", type=float, default=1.0)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output path (.json for eval/random, .mp4 for video).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    model_path: Optional[Path] = Path(args.model_path) if args.model_path else None
    vecnorm_path: Optional[Path] = (
        Path(args.vecnormalize_path) if args.vecnormalize_path else None
    )
    if args.run_dir is not None and model_path is None:
        model_path, vecnorm_path = resolve_checkpoint_artifacts(
            args.run_dir, prefer_best=not args.use_final
        )

    if args.mode == "random":
        summary = evaluate_random_policy(
            env_id=args.env_id, n_episodes=args.n_episodes, seed=args.seed
        )
        out_path = args.output or "results/baselines/random_policy.json"
        _save_eval_outputs(summary, out_path)
        print(
            f"[random] {args.env_id} ({args.n_episodes} eps): "
            f"{summary['mean_reward']:.2f} +/- {summary['std_reward']:.2f} -> {out_path}"
        )
        return

    if args.mode == "eval":
        if model_path is None:
            raise ValueError("Provide --run-dir or --model-path for --mode eval.")
        summary = evaluate_tqc_checkpoint(
            model_path=model_path,
            vecnormalize_path=vecnorm_path,
            env_id=args.env_id,
            n_episodes=args.n_episodes,
            seed=args.seed,
            device=args.device,
            deterministic=True,
            mass_scale=args.mass_scale,
            friction_scale=args.friction_scale,
        )
        default_out = (
            Path(args.run_dir) / "eval_summary.json"
            if args.run_dir
            else Path("results/eval_summary.json")
        )
        out_path = args.output or str(default_out)
        _save_eval_outputs(summary, out_path)
        print(
            f"[eval] {model_path.name} ({args.n_episodes} eps): "
            f"{summary['mean_reward']:.2f} +/- {summary['std_reward']:.2f} -> {out_path}"
        )
        return

    if args.mode == "video":
        out_path = args.output or (
            "results/videos/tqc_rollout.mp4"
            if model_path is not None
            else "results/videos/random_rollout.mp4"
        )
        info = record_rollout_video(
            output_video_path=out_path,
            env_id=args.env_id,
            model_path=model_path,
            vecnormalize_path=vecnorm_path,
            seed=args.seed,
            device=args.device,
            max_steps=args.max_steps,
            fps=args.fps,
            mass_scale=args.mass_scale,
            friction_scale=args.friction_scale,
        )
        print(
            f"[video] Saved {info['frames']} frames ({info['steps']} steps, "
            f"reward={info['episode_reward']:.2f}) -> {info['video_path']}"
        )


if __name__ == "__main__":
    main()
