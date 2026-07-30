"""Custom REINFORCE (Monte-Carlo policy gradient) trainer."""

from __future__ import annotations

import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from environment.custom_env import EmployMeEnv
from training import ensure_dirs
from visualisation.console import episode_title, train_progress


class PolicyNetwork(nn.Module):
    def __init__(
        self,
        observation_size: int,
        action_size: int,
        hidden_size: int = 128,
    ) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(observation_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, action_size),
        )

    def forward(self, observation: torch.Tensor) -> torch.Tensor:
        logits = self.network(observation)
        return torch.softmax(logits, dim=-1)


def calculate_returns(
    rewards: list[float],
    gamma: float,
) -> torch.Tensor:
    returns: list[float] = []
    discounted_return = 0.0

    for reward in reversed(rewards):
        discounted_return = reward + gamma * discounted_return
        returns.insert(0, discounted_return)

    returns_tensor = torch.tensor(returns, dtype=torch.float32)
    if len(returns_tensor) > 1:
        returns_tensor = (returns_tensor - returns_tensor.mean()) / (
            returns_tensor.std() + 1e-8
        )
    return returns_tensor


def train_reinforce(
    episodes: int = 3_000,
    seed: int = 42,
    learning_rate: float = 1e-3,
    gamma: float = 0.99,
    hidden_size: int = 128,
    model_path: str = "models/reinforce/best_model.pt",
    log_dir: str = "logs/reinforce/",
    max_steps_per_episode: int = 200,
) -> PolicyNetwork:
    ensure_dirs(Path(model_path).parent.as_posix(), log_dir, "results")
    torch.manual_seed(seed)
    np.random.seed(seed)

    env = EmployMeEnv()
    observation, _ = env.reset(seed=seed)
    observation_size = int(np.prod(env.observation_space.shape))
    action_size = int(env.action_space.n)

    policy = PolicyNetwork(observation_size, action_size, hidden_size)
    optimizer = torch.optim.Adam(policy.parameters(), lr=learning_rate)

    episode_rewards: list[float] = []
    entropy_history: list[float] = []
    best_mean = -float("inf")
    log_every = max(1, min(50, episodes // 10 or 1))
    window = max(20, min(50, episodes // 5 or 1))

    episode_title(
        "train",
        "REINFORCE",
        detail=f"{episodes:,} episodes · Monte-Carlo policy gradient",
    )

    for episode in range(episodes):
        observation, _ = env.reset(seed=seed + episode)
        log_probabilities: list[torch.Tensor] = []
        rewards: list[float] = []
        entropies: list[float] = []

        for _ in range(max_steps_per_episode):
            obs_tensor = torch.as_tensor(observation, dtype=torch.float32)
            logits = policy.network(obs_tensor)
            mask = torch.as_tensor(env.action_masks(), dtype=torch.bool)
            logits = logits.masked_fill(~mask, -1e9)
            distribution = Categorical(logits=logits)
            action = distribution.sample()
            log_probabilities.append(distribution.log_prob(action))
            entropies.append(float(distribution.entropy().item()))

            observation, reward, terminated, truncated, _ = env.step(
                int(action.item())
            )
            rewards.append(float(reward))

            if terminated or truncated:
                break

        returns = calculate_returns(rewards, gamma)
        loss = torch.zeros((), dtype=torch.float32)
        for log_probability, discounted_return in zip(
            log_probabilities, returns
        ):
            loss = loss + (-log_probability * discounted_return)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_reward = float(sum(rewards))
        episode_rewards.append(total_reward)
        mean_entropy = float(np.mean(entropies)) if entropies else 0.0
        entropy_history.append(mean_entropy)

        if (episode + 1) % log_every == 0:
            recent = float(np.mean(episode_rewards[-window:]))
            episode_title(
                "train",
                f"REINFORCE episode {episode + 1}/{episodes}",
                detail=f"seed={seed + episode}",
            )
            train_progress(
                "reinforce",
                episode + 1,
                episodes,
                episode_reward=total_reward,
                extras={"mean_window": recent, "entropy": mean_entropy},
            )
            if recent > best_mean:
                best_mean = recent
                torch.save(policy.state_dict(), model_path)

    # Keep best checkpoint if one was saved; otherwise persist final weights.
    if not Path(model_path).exists():
        torch.save(policy.state_dict(), model_path)
    final_path = Path(model_path).with_name("final_model.pt")
    torch.save(policy.state_dict(), final_path)
    metrics = {
        "algorithm": "reinforce",
        "episode_rewards": episode_rewards,
        "entropies": entropy_history,
        "entropy": entropy_history,
        "best_mean_reward": best_mean if best_mean > -float("inf") else None,
        "final_mean_reward_20": float(np.mean(episode_rewards[-20:])),
        "final_mean_reward_50": float(np.mean(episode_rewards[-50:])),
    }
    with open(Path(log_dir) / "training_metrics.json", "w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)

    env.close()
    return policy


def load_reinforce_policy(
    model_path: str = "models/reinforce/best_model.pt",
    hidden_size: int | None = None,
) -> tuple[PolicyNetwork, EmployMeEnv]:
    env = EmployMeEnv()
    observation, _ = env.reset()
    observation_size = int(np.prod(env.observation_space.shape))
    action_size = int(env.action_space.n)
    state_dict = torch.load(model_path, map_location="cpu", weights_only=True)
    if hidden_size is None:
        # Infer from first Linear weight: [hidden, obs]
        hidden_size = int(state_dict["network.0.weight"].shape[0])
    policy = PolicyNetwork(observation_size, action_size, hidden_size)
    policy.load_state_dict(state_dict)
    policy.eval()
    return policy, env


def predict_reinforce(
    policy: PolicyNetwork,
    observation: np.ndarray,
    deterministic: bool = True,
    action_mask: np.ndarray | None = None,
) -> int:
    with torch.no_grad():
        obs_tensor = torch.as_tensor(observation, dtype=torch.float32)
        logits = policy.network(obs_tensor)
        if action_mask is not None:
            mask = torch.as_tensor(action_mask, dtype=torch.bool)
            logits = logits.masked_fill(~mask, -1e9)
        if deterministic:
            return int(torch.argmax(logits).item())
        distribution = Categorical(logits=logits)
        return int(distribution.sample().item())


if __name__ == "__main__":
    train_reinforce(episodes=200)
