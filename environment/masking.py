"""Helpers for legal-action masking across training, play, and evaluation."""

from __future__ import annotations

from typing import Any

import numpy as np


def get_action_mask(env: Any) -> np.ndarray:
    """Fetch a boolean action mask from an env or wrapper stack."""
    base = getattr(env, "unwrapped", env)
    if not hasattr(base, "action_masks"):
        raise AttributeError("Environment does not expose action_masks()")
    return np.asarray(base.action_masks(), dtype=bool)


def apply_mask_to_scores(scores: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Copy scores with illegal actions set to -inf for argmax selection."""
    masked = np.array(scores, dtype=np.float64, copy=True).reshape(-1)
    legal = np.asarray(mask, dtype=bool).reshape(-1)
    if masked.shape != legal.shape:
        raise ValueError(
            f"Score/mask length mismatch: {masked.shape} vs {legal.shape}"
        )
    if not legal.any():
        legal = np.zeros_like(legal)
        legal[7 if legal.size > 7 else 0] = True
    masked[~legal] = -np.inf
    return masked


def masked_argmax(scores: np.ndarray, mask: np.ndarray) -> int:
    return int(np.argmax(apply_mask_to_scores(scores, mask)))
