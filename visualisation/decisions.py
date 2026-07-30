"""Helpers to surface how an agent chose an action."""

from __future__ import annotations

from typing import Any

import numpy as np

from environment.custom_env import INTERVENTIONS
from environment.masking import apply_mask_to_scores, get_action_mask, masked_argmax


def decode_action(action: int) -> tuple[int, int]:
    return int(action) // 8, int(action) % 8


def action_label(action: int) -> str:
    candidate_id, intervention_id = decode_action(action)
    name = INTERVENTIONS[intervention_id].replace("_", " ")
    return f"C{candidate_id + 1} → {name}"


def top_alternatives_from_scores(
    scores: np.ndarray,
    chosen: int,
    k: int = 3,
    mask: np.ndarray | None = None,
) -> list[tuple[str, float]]:
    """Return top-k action labels (excluding the chosen action) with scores."""
    ranked = np.array(scores, dtype=np.float64, copy=True).reshape(-1)
    if mask is not None:
        ranked = apply_mask_to_scores(ranked, mask)
    order = np.argsort(ranked)[::-1]
    results: list[tuple[str, float]] = []
    for idx in order:
        action = int(idx)
        if action == chosen or not np.isfinite(ranked[action]):
            continue
        results.append((action_label(action), float(scores.reshape(-1)[action])))
        if len(results) >= k:
            break
    return results


def score_sb3_action(
    model: Any,
    observation: np.ndarray,
    algorithm: str,
    env: Any | None = None,
) -> tuple[int, list[tuple[str, float]]]:
    """Pick a deterministic action and expose near alternatives when possible."""
    obs = observation.reshape(1, -1)
    mask = get_action_mask(env) if env is not None else None

    if algorithm == "dqn":
        import torch

        with torch.no_grad():
            obs_tensor = model.policy.obs_to_tensor(obs)[0]
            q_values = model.q_net(obs_tensor).cpu().numpy().reshape(-1)
        if mask is None:
            action = int(np.argmax(q_values))
            return action, top_alternatives_from_scores(q_values, action)
        action = masked_argmax(q_values, mask)
        return action, top_alternatives_from_scores(q_values, action, mask=mask)

    # PPO / A2C (including Maskable*): distribution probabilities
    distribution = model.policy.get_distribution(
        model.policy.obs_to_tensor(obs)[0]
    )
    probs = distribution.distribution.probs.detach().cpu().numpy().reshape(-1)
    if mask is None:
        action = int(np.argmax(probs))
        return action, top_alternatives_from_scores(probs, action)
    action = masked_argmax(probs, mask)
    return action, top_alternatives_from_scores(probs, action, mask=mask)


def score_reinforce_action(
    policy: Any,
    observation: np.ndarray,
    env: Any | None = None,
) -> tuple[int, list[tuple[str, float]]]:
    import torch

    with torch.no_grad():
        obs_tensor = torch.as_tensor(observation, dtype=torch.float32)
        probabilities = policy(obs_tensor).cpu().numpy().reshape(-1)
    mask = get_action_mask(env) if env is not None else None
    if mask is None:
        action = int(np.argmax(probabilities))
        return action, top_alternatives_from_scores(probabilities, action)
    action = masked_argmax(probabilities, mask)
    return action, top_alternatives_from_scores(probabilities, action, mask=mask)
