"""Training callbacks: progress logging and JSON metric export."""

from __future__ import annotations

import json
from pathlib import Path

from stable_baselines3.common.callbacks import BaseCallback, CallbackList, EvalCallback

from training import make_env
from visualisation.console import episode_title, train_progress


class NonTabularProgressCallback(BaseCallback):
    """Replace SB3's tabular rollout dump with compact progress lines."""

    def __init__(
        self,
        algorithm: str,
        total_timesteps: int,
        log_freq: int = 2_000,
        verbose: int = 0,
    ) -> None:
        super().__init__(verbose)
        self.algorithm = algorithm
        self.total_timesteps = total_timesteps
        self.log_freq = max(1, log_freq)
        self._last_logged = 0
        self._episode_rewards: list[float] = []

    def _on_training_start(self) -> None:
        episode_title(
            "train",
            self.algorithm.upper(),
            detail=f"budget {self.total_timesteps:,} timesteps  progress",
        )

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        for info in infos:
            if "episode" in info:
                self._episode_rewards.append(float(info["episode"]["r"]))

        if self.num_timesteps - self._last_logged < self.log_freq:
            return True

        self._last_logged = self.num_timesteps
        recent = None
        extras: dict[str, float] = {}
        if self._episode_rewards:
            window = self._episode_rewards[-10:]
            recent = float(sum(window) / len(window))
            extras["episodes"] = float(len(self._episode_rewards))

        train_progress(
            self.algorithm,
            self.num_timesteps,
            self.total_timesteps,
            episode_reward=recent,
            extras=extras or None,
        )
        return True

    def _on_training_end(self) -> None:
        train_progress(
            self.algorithm,
            self.num_timesteps,
            self.total_timesteps,
            episode_reward=(
                float(sum(self._episode_rewards[-10:]) / len(self._episode_rewards[-10:]))
                if self._episode_rewards
                else None
            ),
            extras={"episodes": float(len(self._episode_rewards))}
            if self._episode_rewards
            else None,
        )
        print(f"  ✓ {self.algorithm.upper()} training finished · model saved\n")


class MetricsExportCallback(BaseCallback):
    """Persist episode rewards and key SB3 scalars for report plots."""

    def __init__(
        self,
        metrics_path: str,
        algorithm: str,
        log_freq: int = 500,
        verbose: int = 0,
    ) -> None:
        super().__init__(verbose)
        self.metrics_path = Path(metrics_path)
        self.algorithm = algorithm
        self.log_freq = max(1, log_freq)
        self.episode_rewards: list[float] = []
        self.timesteps: list[int] = []
        self.losses: list[float] = []
        self.entropies: list[float] = []
        self.exploration_rates: list[float] = []
        self._last_logged = 0

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        for info in infos:
            if "episode" in info:
                self.episode_rewards.append(float(info["episode"]["r"]))
                self.timesteps.append(int(self.num_timesteps))

        if self.num_timesteps - self._last_logged < self.log_freq:
            return True
        self._last_logged = self.num_timesteps

        values = getattr(self.logger, "name_to_value", {}) or {}
        if "train/loss" in values:
            self.losses.append(float(values["train/loss"]))
        if "train/entropy_loss" in values:
            # SB3 stores negative entropy loss; invert for readability.
            self.entropies.append(float(-values["train/entropy_loss"]))
        if "train/ent_coef" in values:
            self.entropies.append(float(values["train/ent_coef"]))
        if "rollout/exploration_rate" in values:
            self.exploration_rates.append(float(values["rollout/exploration_rate"]))
        elif hasattr(self.model, "exploration_rate"):
            self.exploration_rates.append(float(self.model.exploration_rate))

        return True

    def _on_training_end(self) -> None:
        self.metrics_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "algorithm": self.algorithm,
            "episode_rewards": self.episode_rewards,
            "episode_timesteps": self.timesteps,
            "losses": self.losses,
            "entropies": self.entropies,
            "exploration_rates": self.exploration_rates,
            "final_mean_reward_20": (
                float(sum(self.episode_rewards[-20:]) / len(self.episode_rewards[-20:]))
                if self.episode_rewards
                else None
            ),
        }
        with open(self.metrics_path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)


def build_training_callbacks(
    algorithm: str,
    total_timesteps: int,
    model_dir: str,
    log_dir: str,
    seed: int,
    eval_freq: int | None = None,
    mask_actions: bool = False,
) -> CallbackList:
    """Progress + metrics export + best-model EvalCallback."""
    progress = NonTabularProgressCallback(
        algorithm=algorithm,
        total_timesteps=total_timesteps,
        log_freq=max(500, total_timesteps // 20),
    )
    metrics = MetricsExportCallback(
        metrics_path=str(Path(log_dir) / "training_metrics.json"),
        algorithm=algorithm,
        log_freq=max(250, total_timesteps // 40),
    )

    callbacks: list[BaseCallback] = [progress, metrics]

    if total_timesteps >= 5_000:
        freq = eval_freq or max(2_000, total_timesteps // 10)
        eval_env = make_env(seed=seed + 10_000, mask_actions=mask_actions)
        eval_cls = EvalCallback
        if mask_actions:
            from sb3_contrib.common.maskable.callbacks import MaskableEvalCallback

            eval_cls = MaskableEvalCallback
        eval_callback = eval_cls(
            eval_env,
            best_model_save_path=model_dir,
            log_path=str(Path(log_dir) / "eval"),
            eval_freq=freq,
            n_eval_episodes=5,
            deterministic=True,
            render=False,
            verbose=0,
        )
        callbacks.append(eval_callback)

    return CallbackList(callbacks)
