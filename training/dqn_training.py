"""Train a DQN agent on EmployMeEnv."""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from stable_baselines3 import DQN

from training import ensure_dirs, make_env
from training.callbacks import build_training_callbacks


def train_dqn(
    total_timesteps: int = 100_000,
    seed: int = 42,
    learning_rate: float = 1e-4,
    buffer_size: int = 50_000,
    batch_size: int = 64,
    gamma: float = 0.99,
    exploration_fraction: float = 0.30,
    exploration_final_eps: float = 0.05,
    target_update_interval: int = 1_000,
    learning_starts: int = 2_000,
    model_path: str = "models/dqn/best_model",
    log_dir: str = "logs/dqn/",
) -> DQN:
    model_dir = Path(model_path).parent
    ensure_dirs(model_dir.as_posix(), log_dir)
    env = make_env(seed=seed)

    model = DQN(
        policy="MlpPolicy",
        env=env,
        learning_rate=learning_rate,
        buffer_size=buffer_size,
        learning_starts=min(learning_starts, max(100, total_timesteps // 10)),
        batch_size=batch_size,
        gamma=gamma,
        exploration_fraction=exploration_fraction,
        exploration_final_eps=exploration_final_eps,
        target_update_interval=target_update_interval,
        verbose=0,
        tensorboard_log=log_dir,
        seed=seed,
    )

    callbacks = build_training_callbacks(
        algorithm="dqn",
        total_timesteps=total_timesteps,
        model_dir=model_dir.as_posix(),
        log_dir=log_dir,
        seed=seed,
    )
    model.learn(
        total_timesteps=total_timesteps,
        callback=callbacks,
        progress_bar=False,
    )
    model.save(model_dir / "final_model")
    if not (model_dir / "best_model.zip").exists():
        model.save(model_path)
    env.close()
    return model


if __name__ == "__main__":
    train_dqn(total_timesteps=5_000)
