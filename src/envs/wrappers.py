"""Custom Gymnasium wrappers for MuJoCo physics robustness evaluation."""

from __future__ import annotations

from typing import Any, Dict, Tuple

import gymnasium as gym
import numpy as np


class MuJoCoPhysicsPerturbationWrapper(gym.Wrapper):
    """Scales MuJoCo body masses and geom friction coefficients at test time.

    Original MuJoCo model parameters are snapshotted once on initialization so
    scaling is idempotent across resets and does not accumulate drift.
    """

    def __init__(
        self,
        env: gym.Env,
        mass_scale: float = 1.0,
        friction_scale: float = 1.0,
    ) -> None:
        super().__init__(env)
        if mass_scale <= 0.0:
            raise ValueError(f"mass_scale must be positive, got {mass_scale}")
        if friction_scale <= 0.0:
            raise ValueError(f"friction_scale must be positive, got {friction_scale}")

        self.mass_scale = float(mass_scale)
        self.friction_scale = float(friction_scale)

        mj_model = self._get_mujoco_model()
        self._base_body_mass = np.array(mj_model.body_mass, copy=True)
        self._base_geom_friction = np.array(mj_model.geom_friction, copy=True)
        self._apply_perturbation()

    def _get_mujoco_model(self) -> Any:
        unwrapped = self.env.unwrapped
        if not hasattr(unwrapped, "model"):
            raise AttributeError(
                f"Environment {type(unwrapped).__name__} does not expose a MuJoCo `model`."
            )
        return unwrapped.model

    def _apply_perturbation(self) -> None:
        mj_model = self._get_mujoco_model()
        # Preserve world body (index 0) mass at 0.0 while scaling all articulated bodies.
        scaled_mass = self._base_body_mass * self.mass_scale
        scaled_mass[0] = self._base_body_mass[0]
        mj_model.body_mass[:] = scaled_mass
        mj_model.geom_friction[:] = self._base_geom_friction * self.friction_scale

    def reset(
        self, *, seed: int | None = None, options: Dict[str, Any] | None = None
    ) -> Tuple[Any, Dict[str, Any]]:
        self._apply_perturbation()
        return self.env.reset(seed=seed, options=options)
