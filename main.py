"""Validate EmployMeEnv with a random agent (terminal).

Stable-Baselines3 check_env is optional and lives in validate_sb3.py
because some hosts abort on Torch OpenMP shared-memory restrictions.
"""

from __future__ import annotations

from environment.custom_env import EmployMeEnv


def run_random_agent(steps: int = 100, seed: int = 42) -> None:
    env = EmployMeEnv()
    observation, info = env.reset(seed=seed)

    print(f"Observation shape: {observation.shape}")
    print(f"Observation space: {env.observation_space.shape}")
    assert observation.shape == env.observation_space.shape
    assert env.observation_space.contains(observation)

    total_reward = 0.0

    for step in range(steps):
        action = int(env.action_space.sample())
        observation, reward, terminated, truncated, info = env.step(action)
        total_reward += float(reward)

        print(
            f"Step={step} "
            f"Action={action} "
            f"Reward={reward:.2f} "
            f"Total={total_reward:.2f} "
            f"Info={{week={info['week']:.0f}, budget={info['budget']:.1f}, "
            f"employed={info['employed']:.0f}, businesses={info['businesses']:.0f}, "
            f"dropouts={info['dropouts']:.0f}}}"
        )

        if terminated or truncated:
            print(
                f"Episode ended at step {step} "
                f"(terminated={terminated}, truncated={truncated})"
            )
            break

    env.close()
    print(f"Random-agent total reward: {total_reward:.2f}")
    print("Random-agent validation completed successfully.")


if __name__ == "__main__":
    run_random_agent()
