"""Evaluate trained models with shared seeds."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Callable

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np
from stable_baselines3 import DQN

from environment.custom_env import EmployMeEnv
from environment.masking import get_action_mask, masked_argmax
from evaluation.metrics import combined_score, summarise_episode_metrics
from training.reinforce_training import load_reinforce_policy, predict_reinforce


EVALUATION_SEEDS = list(range(100, 110))

PredictFn = Callable[[np.ndarray, EmployMeEnv], int]


def _load_maskable_or_sb3(algorithm: str, path: str):
    if algorithm == "dqn":
        return DQN.load(path)
    if algorithm == "ppo":
        try:
            from sb3_contrib import MaskablePPO

            return MaskablePPO.load(path)
        except Exception:
            from stable_baselines3 import PPO

            return PPO.load(path)
    if algorithm == "a2c":
        from stable_baselines3 import A2C

        return A2C.load(path)
    raise ValueError(f"Unknown algorithm: {algorithm}")


def _sb3_predict(model: Any, observation: np.ndarray, env: EmployMeEnv) -> int:
    mask = get_action_mask(env)
    try:
        action, _ = model.predict(
            observation,
            deterministic=True,
            action_masks=mask,
        )
        return int(action)
    except TypeError:
        action, _ = model.predict(observation, deterministic=True)
        if hasattr(model, "q_net"):
            import torch

            with torch.no_grad():
                obs_tensor = model.policy.obs_to_tensor(
                    observation.reshape(1, -1)
                )[0]
                scores = model.q_net(obs_tensor).cpu().numpy().reshape(-1)
        else:
            distribution = model.policy.get_distribution(
                model.policy.obs_to_tensor(observation.reshape(1, -1))[0]
            )
            scores = (
                distribution.distribution.probs.detach().cpu().numpy().reshape(-1)
            )
        return masked_argmax(scores, mask)


def _default_predictors() -> dict[str, PredictFn]:
    predictors: dict[str, PredictFn] = {}

    for name in ("dqn", "ppo", "a2c"):
        path = Path(f"models/{name}/best_model.zip")
        if path.exists():
            model = _load_maskable_or_sb3(name, path.as_posix())
            predictors[name] = lambda obs, env, m=model: _sb3_predict(m, obs, env)

    reinforce_path = Path("models/reinforce/best_model.pt")
    if reinforce_path.exists():
        policy, _ = load_reinforce_policy(reinforce_path.as_posix())
        predictors["reinforce"] = (
            lambda obs, env, p=policy: predict_reinforce(
                p,
                obs,
                deterministic=True,
                action_mask=get_action_mask(env),
            )
        )

    return predictors


def evaluate_policy(
    predict_fn: PredictFn,
    episodes: int = 50,
    env_kwargs: dict[str, Any] | None = None,
    seed_offset: int = 1000,
) -> dict[str, float]:
    env_kwargs = env_kwargs or {}
    rewards: list[float] = []
    employment_rates: list[float] = []
    business_rates: list[float] = []
    dropout_rates: list[float] = []
    retention_rates: list[float] = []
    budgets: list[float] = []
    lengths: list[int] = []

    for episode in range(episodes):
        env = EmployMeEnv(**env_kwargs)
        observation, _ = env.reset(seed=seed_offset + episode)
        episode_reward = 0.0
        steps = 0

        while True:
            action = predict_fn(observation, env)
            observation, reward, terminated, truncated, info = env.step(action)
            episode_reward += reward
            steps += 1
            if terminated or truncated:
                break

        rewards.append(episode_reward)
        employment_rates.append(info["employment_rate"])
        business_rates.append(info["business_rate"])
        dropout_rates.append(info["dropout_rate"])
        retention_rates.append(info["retention_rate"])
        budgets.append(info["budget"])
        lengths.append(steps)
        env.close()

    metrics = summarise_episode_metrics(
        rewards,
        employment_rates,
        business_rates,
        dropout_rates,
        retention_rates,
        budgets,
        lengths,
    )
    metrics["combined_score"] = combined_score(metrics)
    return metrics


def evaluate_all(
    episodes: int = 50,
    output_path: str = "results/evaluation_summary.json",
) -> dict[str, dict[str, float]]:
    predictors = _default_predictors()
    if not predictors:
        raise FileNotFoundError(
            "No trained models found under models/. Train first with train_all.py"
        )

    results: dict[str, dict[str, float]] = {}
    for name, predict_fn in predictors.items():
        print(f"Evaluating {name}...")
        results[name] = evaluate_policy(predict_fn, episodes=episodes)
        print(json.dumps(results[name], indent=2))

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)

    best = max(results.items(), key=lambda item: item[1]["combined_score"])
    print(
        f"Best model by combined score: {best[0]} "
        f"({best[1]['combined_score']:.4f})"
    )
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=50)
    args = parser.parse_args()
    evaluate_all(episodes=args.episodes)
