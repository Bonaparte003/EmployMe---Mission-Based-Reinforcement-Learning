"""Train a Maskable PPO agent on EmployMeEnv."""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from sb3_contrib import MaskablePPO

from training import ensure_dirs, make_env
from training.callbacks import build_training_callbacks


def train_ppo(
    total_timesteps: int = 100_000,
    seed: int = 42,
    learning_rate: float = 3e-4,
    n_steps: int = 1024,
    batch_size: int = 64,
    n_epochs: int = 10,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    clip_range: float = 0.20,
    ent_coef: float = 0.02,
    model_path: str = "models/ppo/best_model",
    log_dir: str = "logs/ppo/",
) -> MaskablePPO:
    model_dir = Path(model_path).parent
    ensure_dirs(model_dir.as_posix(), log_dir)
    env = make_env(seed=seed, mask_actions=True)

    # Keep n_steps / batch_size compatible with shorter training budgets.
    n_steps = min(n_steps, max(64, total_timesteps // 2))
    batch_size = min(batch_size, n_steps)
    if n_steps % batch_size != 0:
        for candidate in range(batch_size, 0, -1):
            if n_steps % candidate == 0:
                batch_size = candidate
                break

    model = MaskablePPO(
        policy="MlpPolicy",
        env=env,
        learning_rate=learning_rate,
        n_steps=n_steps,
        batch_size=batch_size,
        n_epochs=n_epochs,
        gamma=gamma,
        gae_lambda=gae_lambda,
        clip_range=clip_range,
        ent_coef=ent_coef,
        verbose=0,
        tensorboard_log=log_dir,
        seed=seed,
    )

    callbacks = build_training_callbacks(
        algorithm="ppo",
        total_timesteps=total_timesteps,
        model_dir=model_dir.as_posix(),
        log_dir=log_dir,
        seed=seed,
        mask_actions=True,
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
    train_ppo(total_timesteps=100_000)
