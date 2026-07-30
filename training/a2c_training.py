"""Train an A2C agent on EmployMeEnv."""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from stable_baselines3 import A2C

from training import ensure_dirs, make_env
from training.callbacks import build_training_callbacks


def train_a2c(
    total_timesteps: int = 100_000,
    seed: int = 42,
    learning_rate: float = 7e-4,
    n_steps: int = 5,
    gamma: float = 0.99,
    gae_lambda: float = 1.0,
    ent_coef: float = 0.02,
    vf_coef: float = 0.5,
    max_grad_norm: float = 0.5,
    model_path: str = "models/a2c/best_model",
    log_dir: str = "logs/a2c/",
) -> A2C:
    model_dir = Path(model_path).parent
    ensure_dirs(model_dir.as_posix(), log_dir)
    # Vanilla A2C has no Maskable* variant in sb3-contrib; illegal actions are
    # still blocked at play/eval via inference masking.
    env = make_env(seed=seed, mask_actions=False)

    model = A2C(
        policy="MlpPolicy",
        env=env,
        learning_rate=learning_rate,
        n_steps=n_steps,
        gamma=gamma,
        gae_lambda=gae_lambda,
        ent_coef=ent_coef,
        vf_coef=vf_coef,
        max_grad_norm=max_grad_norm,
        verbose=0,
        tensorboard_log=log_dir,
        seed=seed,
    )

    callbacks = build_training_callbacks(
        algorithm="a2c",
        total_timesteps=total_timesteps,
        model_dir=model_dir.as_posix(),
        log_dir=log_dir,
        seed=seed,
        mask_actions=False,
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
    train_a2c(total_timesteps=5_000)
