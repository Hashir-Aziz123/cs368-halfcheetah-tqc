"""Configuration loading and deep-merge utilities."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Dict, Optional

import yaml


def deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merge override dictionary into a copy of base."""
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def load_experiment_config(
    base_config_path: str | Path,
    sweep_config_path: Optional[str | Path] = None,
    sweep_name: Optional[str] = None,
) -> Dict[str, Any]:
    """Load base YAML config and optionally apply a named sweep override."""
    base_path = Path(base_config_path)
    if not base_path.is_file():
        raise FileNotFoundError(f"Base config not found: {base_path}")

    with base_path.open("r", encoding="utf-8") as handle:
        config: Dict[str, Any] = yaml.safe_load(handle)

    if sweep_name is not None:
        if sweep_config_path is None:
            raise ValueError("sweep_config_path must be provided when sweep_name is set.")
        sweep_path = Path(sweep_config_path)
        if not sweep_path.is_file():
            raise FileNotFoundError(f"Sweep config not found: {sweep_path}")

        with sweep_path.open("r", encoding="utf-8") as handle:
            sweeps_doc = yaml.safe_load(handle) or {}
        sweeps = sweeps_doc.get("sweeps", {})
        if sweep_name not in sweeps:
            available = ", ".join(sorted(sweeps.keys()))
            raise KeyError(f"Unknown sweep '{sweep_name}'. Available sweeps: {available}")

        config = deep_merge(config, sweeps[sweep_name])
        config["experiment_name"] = f"sweep_{sweep_name}"
        config["sweep_name"] = sweep_name

    return config


def save_resolved_config(config: Dict[str, Any], output_path: str | Path) -> None:
    """Persist the fully resolved experiment configuration as YAML."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(config, handle, sort_keys=False)
