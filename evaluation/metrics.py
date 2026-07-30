"""Evaluation metrics and combined scoring."""

from __future__ import annotations

from typing import Any

import numpy as np


def summarise_episode_metrics(
    rewards: list[float],
    employment_rates: list[float],
    business_rates: list[float],
    dropout_rates: list[float],
    retention_rates: list[float],
    budgets: list[float],
    lengths: list[int],
) -> dict[str, float]:
    return {
        "mean_reward": float(np.mean(rewards)),
        "reward_std": float(np.std(rewards)),
        "employment_rate": float(np.mean(employment_rates)),
        "business_rate": float(np.mean(business_rates)),
        "dropout_rate": float(np.mean(dropout_rates)),
        "retention_rate": float(np.mean(retention_rates)),
        "average_remaining_budget": float(np.mean(budgets)),
        "average_episode_length": float(np.mean(lengths)),
        "resource_efficiency": float(np.mean(budgets)) / 100.0,
    }


def combined_score(metrics: dict[str, float], reward_scale: float = 100.0) -> float:
    """Weighted score used to choose the demonstration model.

    Score = 0.35R + 0.25E + 0.15Biz + 0.10T + 0.10(1-D) + 0.05B
    """
    normalised_reward = float(
        np.clip(metrics["mean_reward"] / max(reward_scale, 1e-8), -1.0, 1.0)
    )
    # Shift negative rewards into [0, 1] for ranking friendliness
    reward_component = (normalised_reward + 1.0) / 2.0
    employment = float(np.clip(metrics["employment_rate"], 0.0, 1.0))
    business = float(np.clip(metrics.get("business_rate", 0.0), 0.0, 1.0))
    retention = float(np.clip(metrics.get("retention_rate", 0.0), 0.0, 1.0))
    dropout = float(np.clip(metrics["dropout_rate"], 0.0, 1.0))
    budget_eff = float(np.clip(metrics.get("resource_efficiency", 0.0), 0.0, 1.0))

    return float(
        0.35 * reward_component
        + 0.25 * employment
        + 0.15 * business
        + 0.10 * retention
        + 0.10 * (1.0 - dropout)
        + 0.05 * budget_eff
    )


def metrics_table_row(algorithm: str, metrics: dict[str, Any]) -> dict[str, Any]:
    return {
        "algorithm": algorithm,
        **metrics,
        "combined_score": combined_score(metrics),
    }
