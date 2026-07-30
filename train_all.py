"""Run all four algorithm trainers."""

from __future__ import annotations

import argparse

from training.a2c_training import train_a2c
from training.dqn_training import train_dqn
from training.ppo_training import train_ppo
from training.reinforce_training import train_reinforce
from visualisation.console import episode_title


def train_all(total_timesteps: int = 100_000, reinforce_episodes: int = 3_000) -> None:
    episode_title(
        "train",
        "EmployMe full pipeline",
        detail=(
            f"DQN/PPO/A2C {total_timesteps:,} steps · "
            f"REINFORCE {reinforce_episodes:,} episodes"
        ),
    )

    train_dqn(total_timesteps=total_timesteps)
    train_ppo(total_timesteps=total_timesteps)
    train_a2c(total_timesteps=total_timesteps)
    train_reinforce(episodes=reinforce_episodes)

    episode_title("train", "All trainers finished")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--timesteps",
        type=int,
        default=100_000,
        help="Timesteps for DQN/PPO/A2C",
    )
    parser.add_argument(
        "--reinforce-episodes",
        type=int,
        default=3_000,
        help="Episode count for REINFORCE",
    )
    args = parser.parse_args()
    train_all(
        total_timesteps=args.timesteps,
        reinforce_episodes=args.reinforce_episodes,
    )
