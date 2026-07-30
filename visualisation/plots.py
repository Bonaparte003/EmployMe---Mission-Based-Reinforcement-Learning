"""Create report figures from evaluation and training artefacts."""

from __future__ import annotations

import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ASSETS = Path("assets")
RESULTS = Path("results")
LOGS = Path("logs")


def _save(fig: plt.Figure, name: str) -> None:
    ASSETS.mkdir(parents=True, exist_ok=True)
    path = ASSETS / name
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print(f"Saved {path}")


def _moving_average(values: list[float], window: int = 20) -> np.ndarray:
    if not values:
        return np.asarray([])
    series = pd.Series(values, dtype=float)
    return series.rolling(window=min(window, len(series)), min_periods=1).mean().to_numpy()


def _load_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def plot_reward_comparison(summary: dict) -> None:
    algorithms = list(summary.keys())
    means = [summary[a]["mean_reward"] for a in algorithms]
    stds = [summary[a]["reward_std"] for a in algorithms]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(algorithms, means, yerr=stds, color="#2EA884", capsize=4)
    ax.set_title("Algorithm comparison: mean episode reward")
    ax.set_ylabel("Mean reward")
    ax.set_xlabel("Algorithm")
    _save(fig, "reward_comparison.png")


def plot_outcome_rates(summary: dict) -> None:
    algorithms = list(summary.keys())
    metrics = ["employment_rate", "business_rate", "dropout_rate"]
    x = np.arange(len(algorithms))
    width = 0.25

    fig, ax = plt.subplots(figsize=(9, 4.5))
    for i, metric in enumerate(metrics):
        values = [summary[a][metric] for a in algorithms]
        ax.bar(x + i * width, values, width, label=metric.replace("_", " "))
    ax.set_xticks(x + width)
    ax.set_xticklabels(algorithms)
    ax.set_ylim(0, 1)
    ax.set_title("Employment, business, and dropout rates")
    ax.legend()
    _save(fig, "outcome_rates.png")


def plot_generalisation(path: Path = RESULTS / "generalisation.json") -> None:
    data = _load_json(path)
    if data is None:
        print(f"Skip generalisation plot; missing {path}")
        return

    algorithms = list(data.keys())
    scenarios = list(next(iter(data.values())).keys())
    matrix = np.array(
        [[data[a][s] for s in scenarios] for a in algorithms], dtype=float
    )

    fig, ax = plt.subplots(figsize=(10, 4.5))
    im = ax.imshow(matrix, aspect="auto", cmap="YlGn")
    ax.set_xticks(range(len(scenarios)))
    ax.set_xticklabels(scenarios, rotation=20)
    ax.set_yticks(range(len(algorithms)))
    ax.set_yticklabels(algorithms)
    ax.set_title("Generalisation: mean reward by scenario")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    _save(fig, "generalisation_results.png")


def plot_experiment_tables() -> None:
    rows = []
    for path in sorted(RESULTS.glob("*_metrics.json")):
        payload = _load_json(path)
        if payload is None:
            continue
        cfg = payload.get("config", {})
        rows.append(
            {
                "id": path.stem.replace("_metrics", ""),
                "mean_reward": payload.get("mean_reward"),
                "employment_rate": payload.get("employment_rate"),
                "business_rate": payload.get("business_rate"),
                "dropout_rate": payload.get("dropout_rate"),
                "combined_score": payload.get("combined_score"),
                **{k: v for k, v in cfg.items() if k != "id"},
            }
        )
    if not rows:
        print("No experiment metrics found for table export.")
        return
    df = pd.DataFrame(rows)
    RESULTS.mkdir(parents=True, exist_ok=True)
    df.to_csv(RESULTS / "experiment_table.csv", index=False)
    print(f"Saved {RESULTS / 'experiment_table.csv'}")

    for algo in ("dqn", "ppo", "a2c", "reinforce"):
        subset = df[df["id"].astype(str).str.startswith(algo)]
        if not subset.empty:
            out = RESULTS / f"{algo}_experiment_table.csv"
            subset.to_csv(out, index=False)
            print(f"Saved {out}")


def plot_cumulative_rewards() -> None:
    """Cumulative / smoothed episode rewards for all algorithms (subplots)."""
    algos = ["dqn", "ppo", "a2c", "reinforce"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharey=False)
    found = False

    for ax, algo in zip(axes.ravel(), algos):
        path = LOGS / algo / "training_metrics.json"
        data = _load_json(path)
        rewards = (data or {}).get("episode_rewards") or []
        if not rewards:
            ax.set_title(f"{algo.upper()} (no data)")
            ax.text(0.5, 0.5, "Train first", ha="center", va="center")
            continue
        found = True
        smooth = _moving_average(rewards, window=max(5, len(rewards) // 20 or 1))
        ax.plot(rewards, color="#9BB7C9", alpha=0.35, linewidth=0.8, label="raw")
        ax.plot(smooth, color="#2EA884", linewidth=1.6, label="smoothed")
        ax.set_title(f"{algo.upper()} episode reward")
        ax.set_xlabel("Episode")
        ax.set_ylabel("Reward")
        ax.legend(loc="lower right", fontsize=8)

    if found:
        _save(fig, "cumulative_rewards.png")
    else:
        plt.close(fig)
        print("Skip cumulative rewards; no training_metrics.json found.")


def plot_dqn_objective_curves() -> None:
    data = _load_json(LOGS / "dqn" / "training_metrics.json")
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))

    rewards = (data or {}).get("episode_rewards") or []
    losses = (data or {}).get("losses") or []
    exploration = (data or {}).get("exploration_rates") or []

    if losses:
        axes[0].plot(losses, color="#D67E3A", linewidth=1.2)
    else:
        axes[0].text(0.5, 0.5, "No loss samples yet", ha="center", va="center")
    axes[0].set_title("DQN loss")
    axes[0].set_xlabel("Log step")

    if exploration:
        axes[1].plot(exploration, color="#4C8BF5", linewidth=1.2)
    else:
        axes[1].text(0.5, 0.5, "No exploration samples", ha="center", va="center")
    axes[1].set_title("Exploration rate (ε)")
    axes[1].set_xlabel("Log step")

    if rewards:
        axes[2].plot(_moving_average(rewards), color="#2EA884", linewidth=1.4)
    else:
        axes[2].text(0.5, 0.5, "No reward samples", ha="center", va="center")
    axes[2].set_title("Mean reward (smoothed)")
    axes[2].set_xlabel("Episode")

    _save(fig, "dqn_loss.png")


def plot_policy_entropy() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
    plotted = False

    for ax, algo in zip(axes, ("reinforce", "ppo", "a2c")):
        data = _load_json(LOGS / algo / "training_metrics.json") or {}
        entropy = data.get("entropies") or data.get("entropy") or []
        rewards = data.get("episode_rewards") or []
        if entropy:
            ax.plot(entropy, color="#D67E3A", linewidth=1.2, label="entropy")
            plotted = True
        if rewards and algo == "reinforce":
            ax2 = ax.twinx()
            ax2.plot(
                _moving_average(rewards),
                color="#2EA884",
                linewidth=1.0,
                alpha=0.7,
                label="reward",
            )
        ax.set_title(f"{algo.upper()} entropy")
        ax.set_xlabel("Episode / log step")
        if not entropy:
            ax.text(0.5, 0.5, "No entropy data", ha="center", va="center")

    if plotted:
        _save(fig, "policy_entropy.png")
    else:
        plt.close(fig)
        print("Skip policy entropy; no entropy series found.")


def plot_convergence() -> None:
    """Overlay smoothed rewards to compare convergence speed."""
    fig, ax = plt.subplots(figsize=(9, 4.5))
    colours = {
        "dqn": "#4C8BF5",
        "ppo": "#2EA884",
        "a2c": "#D67E3A",
        "reinforce": "#8E6CC9",
    }
    found = False
    for algo, colour in colours.items():
        data = _load_json(LOGS / algo / "training_metrics.json")
        rewards = (data or {}).get("episode_rewards") or []
        if not rewards:
            continue
        found = True
        smooth = _moving_average(rewards, window=max(5, len(rewards) // 15 or 1))
        # Normalise x to [0, 1] so different episode counts overlay.
        x = np.linspace(0, 1, len(smooth))
        ax.plot(x, smooth, color=colour, linewidth=1.6, label=algo.upper())

    if not found:
        plt.close(fig)
        print("Skip convergence plot; no training metrics found.")
        return

    ax.set_title("Convergence comparison (smoothed episode reward)")
    ax.set_xlabel("Training progress (normalised)")
    ax.set_ylabel("Smoothed episode reward")
    ax.legend()
    _save(fig, "convergence.png")


def main() -> None:
    summary_path = RESULTS / "evaluation_summary.json"
    summary = _load_json(summary_path)
    if summary:
        plot_reward_comparison(summary)
        plot_outcome_rates(summary)
    else:
        print(f"Missing {summary_path}; skipping comparison plots.")

    plot_generalisation()
    plot_experiment_tables()
    plot_cumulative_rewards()
    plot_dqn_objective_curves()
    plot_policy_entropy()
    plot_convergence()


if __name__ == "__main__":
    main()
