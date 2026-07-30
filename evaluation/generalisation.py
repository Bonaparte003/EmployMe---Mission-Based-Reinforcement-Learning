"""Generalisation evaluation across environment variants."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from evaluation.evaluate_models import _default_predictors, evaluate_policy

SCENARIOS = {
    "normal": {
        "initial_budget": 100.0,
        "demand_multiplier": 1.0,
        "motivation_multiplier": 1.0,
        "entrepreneurship_multiplier": 1.0,
    },
    "downturn": {
        "initial_budget": 100.0,
        "demand_multiplier": 0.60,
        "motivation_multiplier": 1.0,
        "entrepreneurship_multiplier": 1.0,
    },
    "limited_budget": {
        "initial_budget": 50.0,
        "demand_multiplier": 1.0,
        "motivation_multiplier": 1.0,
        "entrepreneurship_multiplier": 1.0,
    },
    "low_motivation": {
        "initial_budget": 100.0,
        "demand_multiplier": 1.0,
        "motivation_multiplier": 0.60,
        "entrepreneurship_multiplier": 1.0,
    },
    "entrepreneurship": {
        "initial_budget": 100.0,
        "demand_multiplier": 0.50,
        "motivation_multiplier": 1.0,
        "entrepreneurship_multiplier": 1.40,
    },
}


def run_generalisation(
    episodes: int = 30,
    output_path: str = "results/generalisation.json",
) -> dict:
    predictors = _default_predictors()
    if not predictors:
        raise FileNotFoundError("No trained models found under models/.")

    table: dict[str, dict[str, float]] = {}
    for algorithm, predict_fn in predictors.items():
        table[algorithm] = {}
        for scenario, kwargs in SCENARIOS.items():
            print(f"{algorithm} / {scenario}")
            metrics = evaluate_policy(
                predict_fn,
                episodes=episodes,
                env_kwargs=kwargs,
                seed_offset=2000,
            )
            table[algorithm][scenario] = metrics["mean_reward"]

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(table, handle, indent=2)

    print("\nGeneralisation mean rewards")
    header = (
        f"{'Algorithm':<12}"
        + "".join(f"{name:>16}" for name in SCENARIOS)
    )
    print(header)
    for algorithm, scores in table.items():
        row = f"{algorithm:<12}" + "".join(
            f"{scores[name]:16.2f}" for name in SCENARIOS
        )
        print(row)

    return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=30)
    args = parser.parse_args()
    run_generalisation(episodes=args.episodes)
