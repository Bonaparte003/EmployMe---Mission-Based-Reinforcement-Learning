"""Run YAML-configured hyperparameter experiments for each algorithm."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

import yaml
from evaluation.evaluate_models import evaluate_policy, _sb3_predict, _load_maskable_or_sb3
from evaluation.metrics import combined_score
from environment.masking import get_action_mask
from training.a2c_training import train_a2c
from training.dqn_training import train_dqn
from training.ppo_training import train_ppo
from training.reinforce_training import (
    load_reinforce_policy,
    predict_reinforce,
    train_reinforce,
)
from visualisation.console import episode_title


def load_experiments(path: str) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    return list(data["experiments"])


def _write_metrics(exp_id: str, metrics: dict[str, Any], cfg: dict[str, Any]) -> None:
    metrics = dict(metrics)
    metrics["config"] = cfg
    metrics["combined_score"] = combined_score(metrics)
    Path("results").mkdir(exist_ok=True)
    with open(f"results/{exp_id}_metrics.json", "w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)


def run_dqn_experiments(timesteps: int) -> None:
    for cfg in load_experiments("experiments/dqn.yaml"):
        exp_id = cfg["id"]
        episode_title("train", exp_id)
        model_path = f"models/dqn/{exp_id}/best_model"
        train_dqn(
            total_timesteps=timesteps,
            seed=42,
            learning_rate=cfg["learning_rate"],
            gamma=cfg["gamma"],
            buffer_size=cfg["buffer_size"],
            batch_size=cfg["batch_size"],
            exploration_fraction=cfg["exploration_fraction"],
            target_update_interval=cfg["target_update_interval"],
            model_path=model_path,
            log_dir=f"logs/dqn/{exp_id}/",
        )
        model = _load_maskable_or_sb3("dqn", model_path)
        metrics = evaluate_policy(
            lambda obs, env, m=model: _sb3_predict(m, obs, env),
            episodes=30,
        )
        _write_metrics(exp_id, metrics, cfg)


def run_ppo_experiments(timesteps: int) -> None:
    for cfg in load_experiments("experiments/ppo.yaml"):
        exp_id = cfg["id"]
        episode_title("train", exp_id)
        model_path = f"models/ppo/{exp_id}/best_model"
        train_ppo(
            total_timesteps=timesteps,
            seed=42,
            learning_rate=cfg["learning_rate"],
            gamma=cfg["gamma"],
            n_steps=cfg["n_steps"],
            batch_size=cfg["batch_size"],
            n_epochs=cfg["n_epochs"],
            clip_range=cfg["clip_range"],
            ent_coef=cfg["ent_coef"],
            model_path=model_path,
            log_dir=f"logs/ppo/{exp_id}/",
        )
        model = _load_maskable_or_sb3("ppo", model_path)
        metrics = evaluate_policy(
            lambda obs, env, m=model: _sb3_predict(m, obs, env),
            episodes=30,
        )
        _write_metrics(exp_id, metrics, cfg)


def run_a2c_experiments(timesteps: int) -> None:
    for cfg in load_experiments("experiments/a2c.yaml"):
        exp_id = cfg["id"]
        episode_title("train", exp_id)
        model_path = f"models/a2c/{exp_id}/best_model"
        train_a2c(
            total_timesteps=timesteps,
            seed=42,
            learning_rate=cfg["learning_rate"],
            gamma=cfg["gamma"],
            n_steps=cfg["n_steps"],
            ent_coef=cfg["ent_coef"],
            vf_coef=cfg["vf_coef"],
            gae_lambda=cfg["gae_lambda"],
            model_path=model_path,
            log_dir=f"logs/a2c/{exp_id}/",
        )
        model = _load_maskable_or_sb3("a2c", model_path)
        metrics = evaluate_policy(
            lambda obs, env, m=model: _sb3_predict(m, obs, env),
            episodes=30,
        )
        _write_metrics(exp_id, metrics, cfg)


def run_reinforce_experiments() -> None:
    for cfg in load_experiments("experiments/reinforce.yaml"):
        exp_id = cfg["id"]
        episode_title("train", exp_id)
        model_path = f"models/reinforce/{exp_id}/best_model.pt"
        train_reinforce(
            episodes=int(cfg["episodes"]),
            seed=42,
            learning_rate=cfg["learning_rate"],
            gamma=cfg["gamma"],
            hidden_size=cfg["hidden_size"],
            model_path=model_path,
            log_dir=f"logs/reinforce/{exp_id}/",
        )
        policy, _ = load_reinforce_policy(
            model_path, hidden_size=cfg["hidden_size"]
        )
        metrics = evaluate_policy(
            lambda obs, env, p=policy: predict_reinforce(
                p,
                obs,
                deterministic=True,
                action_mask=get_action_mask(env),
            ),
            episodes=30,
        )
        _write_metrics(exp_id, metrics, cfg)


def export_experiment_tables() -> dict[str, dict[str, Any]]:
    """Write per-algorithm CSV/JSON summaries and return winners."""
    import pandas as pd

    rows: list[dict[str, Any]] = []
    for path in sorted(Path("results").glob("*_metrics.json")):
        with open(path, encoding="utf-8") as handle:
            payload = json.load(handle)
        cfg = payload.get("config", {})
        rows.append(
            {
                "id": path.stem.replace("_metrics", ""),
                "mean_reward": payload.get("mean_reward"),
                "employment_rate": payload.get("employment_rate"),
                "business_rate": payload.get("business_rate"),
                "dropout_rate": payload.get("dropout_rate"),
                "combined_score": payload.get(
                    "combined_score", combined_score(payload)
                ),
                **{k: v for k, v in cfg.items() if k != "id"},
            }
        )

    if not rows:
        return {}

    df = pd.DataFrame(rows)
    df.to_csv("results/experiment_table.csv", index=False)
    winners: dict[str, dict[str, Any]] = {}
    for algo in ("dqn", "ppo", "a2c", "reinforce"):
        subset = df[df["id"].astype(str).str.startswith(f"{algo}_")]
        if subset.empty:
            continue
        subset.to_csv(f"results/{algo}_experiment_table.csv", index=False)
        best_row = subset.sort_values("combined_score", ascending=False).iloc[0]
        winners[algo] = best_row.to_dict()

    with open("results/experiment_winners.json", "w", encoding="utf-8") as handle:
        json.dump(winners, handle, indent=2, default=str)
    return winners


def promote_winners(winners: dict[str, dict[str, Any]]) -> None:
    """Copy each algorithm's best experiment checkpoint into models/<algo>/best_model*."""
    for algo, row in winners.items():
        exp_id = str(row["id"])
        if algo == "reinforce":
            src = Path(f"models/reinforce/{exp_id}/best_model.pt")
            dst = Path("models/reinforce/best_model.pt")
            if src.exists():
                shutil.copy2(src, dst)
                print(f"Promoted {src} → {dst}")
            continue

        src = Path(f"models/{algo}/{exp_id}/best_model.zip")
        dst = Path(f"models/{algo}/best_model.zip")
        if src.exists():
            shutil.copy2(src, dst)
            print(f"Promoted {src} → {dst}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--algorithm",
        choices=["dqn", "ppo", "a2c", "reinforce", "all"],
        default="all",
    )
    parser.add_argument("--timesteps", type=int, default=100_000)
    parser.add_argument(
        "--promote-best",
        action="store_true",
        help="Copy best experiment checkpoints into models/<algo>/best_model*",
    )
    args = parser.parse_args()

    if args.algorithm in {"dqn", "all"}:
        run_dqn_experiments(args.timesteps)

    if args.algorithm in {"ppo", "all"}:
        run_ppo_experiments(args.timesteps)

    if args.algorithm in {"a2c", "all"}:
        run_a2c_experiments(args.timesteps)

    if args.algorithm in {"reinforce", "all"}:
        run_reinforce_experiments()

    winners = export_experiment_tables()
    if winners:
        episode_title("train", "Experiment winners")
        for algo, row in winners.items():
            print(
                f"  {algo}: {row['id']}  "
                f"reward={row['mean_reward']:.2f}  "
                f"score={row['combined_score']:.4f}"
            )
        if args.promote_best:
            promote_winners(winners)


if __name__ == "__main__":
    main()
