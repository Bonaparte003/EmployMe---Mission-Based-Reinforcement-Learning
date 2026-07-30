"""Run Stable-Baselines3 check_env against EmployMeEnv."""

from __future__ import annotations

from stable_baselines3.common.env_checker import check_env

from environment.custom_env import EmployMeEnv


def main() -> None:
    env = EmployMeEnv()
    check_env(env, warn=True)
    env.close()
    print("Environment validation passed.")


if __name__ == "__main__":
    main()
