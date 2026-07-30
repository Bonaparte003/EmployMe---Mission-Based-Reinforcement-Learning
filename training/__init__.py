"""Shared helpers for Stable-Baselines3 and REINFORCE training."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from stable_baselines3.common.monitor import Monitor

from environment.custom_env import EmployMeEnv


def _mask_fn(env) -> np.ndarray:
    # ActionMasker may wrap Monitor; always read masks from EmployMeEnv.
    return env.unwrapped.action_masks()


def make_env(seed: int | None = None, *, mask_actions: bool = False) -> object:
    env: object = EmployMeEnv()
    if seed is not None:
        env.reset(seed=seed)  # type: ignore[union-attr]
    env = Monitor(env)
    if mask_actions:
        from sb3_contrib.common.wrappers import ActionMasker

        env = ActionMasker(env, _mask_fn)
    return env


def ensure_dirs(*paths: str) -> None:
    for path in paths:
        Path(path).mkdir(parents=True, exist_ok=True)
