"""Play a trained agent in the Three.js browser visualisation."""

from __future__ import annotations

import argparse
import asyncio
import webbrowser
from pathlib import Path
from typing import Any

import uvicorn
from colorama import Fore, Style

from environment.custom_env import EmployMeEnv, INTERVENTIONS
from training.reinforce_training import load_reinforce_policy
from visualisation.console import (
    INTERVENTION_PURPOSE,
    decision_rationale,
    episode_title,
    format_decision,
)
from visualisation.decisions import score_reinforce_action, score_sb3_action
from visualisation.web_server import StateHub, create_app


def _load_sb3_model(algorithm: str, path: str):
    if algorithm == "dqn":
        from stable_baselines3 import DQN

        return DQN.load(path)
    if algorithm == "ppo":
        try:
            from sb3_contrib import MaskablePPO

            return MaskablePPO.load(path)
        except Exception:
            from stable_baselines3 import PPO

            return PPO.load(path)
    if algorithm == "a2c":
        from stable_baselines3 import A2C

        return A2C.load(path)
    raise ValueError(f"Unknown algorithm: {algorithm}")


def _load_chooser(algorithm: str):
    alternatives: list[tuple[str, float]] = []

    if algorithm == "reinforce":
        path = Path("models/reinforce/best_model.pt")
        if not path.exists():
            raise FileNotFoundError(
                "Missing models/reinforce/best_model.pt. "
                "Train first: uv run python train_all.py"
            )
        policy, _ = load_reinforce_policy(path.as_posix())

        def choose_action(obs, env=None):
            nonlocal alternatives
            action, alternatives = score_reinforce_action(policy, obs, env=env)
            return action

    else:
        stem = Path(f"models/{algorithm}/best_model")
        if not stem.with_suffix(".zip").exists():
            raise FileNotFoundError(
                f"Missing {stem.with_suffix('.zip')}. "
                "Train first: uv run python train_all.py"
            )
        model = _load_sb3_model(algorithm, stem.as_posix())

        def choose_action(obs, env=None):
            nonlocal alternatives
            action, alternatives = score_sb3_action(
                model, obs, algorithm, env=env
            )
            return action

    return choose_action, lambda: alternatives


async def _play_async(
    algorithm: str,
    delay: float,
    seed: int,
    host: str,
    port: int,
    open_browser: bool,
) -> None:
    hub = StateHub()
    ready = asyncio.Event()
    started = False
    mode = "auto"  # "auto" | "paused"
    next_step_requested = False
    replay_requested = False

    def on_ready() -> None:
        nonlocal started
        if not started:
            started = True
            ready.set()

    app = create_app(hub, on_ready=on_ready)
    config = uvicorn.Config(
        app,
        host=host,
        port=port,
        log_level="warning",
        loop="asyncio",
    )
    server = uvicorn.Server(config)
    url = f"http://{host}:{port}/"

    async def run_episode() -> bool:
        try:
            await asyncio.wait_for(ready.wait(), timeout=3.0)
        except TimeoutError:
            ready.set()

        await asyncio.sleep(0.35)

        choose_action, get_alternatives = await asyncio.to_thread(
            _load_chooser, algorithm
        )
        env = EmployMeEnv(render_mode=None)
        observation, info = env.reset(seed=seed)
        total_reward = 0.0
        nonlocal replay_requested
        replay_requested = False

        episode_title(
            "play",
            f"EmployMe · {algorithm.upper()} · Three.js",
            detail=f"seed={seed} · {url}",
        )
        print(f"{Fore.WHITE}Starting state{Style.RESET_ALL}")
        print(
            f"  budget={info['budget']:.1f}  "
            f"employed={info['employed']:.0f}  "
            f"businesses={info['businesses']:.0f}  "
            f"dropouts={info['dropouts']:.0f}\n"
        )

        initial_state = env.to_json_state()
        initial_state["ui"] = {"mode": mode}
        await hub.publish({"type": "state", "payload": initial_state})

        async def apply_command(cmd: dict[str, Any]) -> None:
            nonlocal mode, next_step_requested, replay_requested
            action = cmd.get("action")
            if action == "pause":
                mode = "paused"
                next_step_requested = False
            elif action == "auto":
                mode = "auto"
                next_step_requested = False
            elif action == "next":
                # Always do exactly one step next; then go back to paused.
                mode = "paused"
                next_step_requested = True
            elif action == "replay":
                replay_requested = True
                # Ensure the running loop can exit promptly.
                next_step_requested = False
                mode = "paused"

        async def wait_for_step_permission() -> None:
            nonlocal mode, next_step_requested, replay_requested
            while True:
                # Drain any queued commands
                try:
                    while True:
                        cmd = hub.command_queue.get_nowait()
                        if isinstance(cmd, dict):
                            await apply_command(cmd)
                except asyncio.QueueEmpty:
                    pass

                if replay_requested:
                    return
                if mode == "auto":
                    return

                # mode == "paused"
                if next_step_requested:
                    next_step_requested = False
                    return

                # Block until the next relevant command arrives
                cmd = await hub.command_queue.get()
                if isinstance(cmd, dict):
                    await apply_command(cmd)

        while True:
            await wait_for_step_permission()
            if replay_requested:
                break

            action = await asyncio.to_thread(choose_action, observation, env)
            candidate_id = action // env.NUM_INTERVENTIONS
            intervention_id = action % env.NUM_INTERVENTIONS
            candidate_before = dict(env.candidates[candidate_id])
            market_mean = float(env.market_demand.mean())
            rationale = decision_rationale(
                intervention_id, candidate_before, market_mean
            )
            alternatives = get_alternatives()

            env.last_decision = {
                "who": f"Candidate {candidate_id + 1}",
                "what": INTERVENTIONS[intervention_id].replace("_", " "),
                "why": INTERVENTION_PURPOSE[intervention_id],
                "signals": rationale,
                "alternatives": alternatives[:3],
            }

            observation, reward, terminated, truncated, info = env.step(action)
            total_reward += float(reward)

            state = env.to_json_state()
            state["total_reward"] = total_reward
            state["ui"] = {"mode": mode}
            await hub.publish({"type": "state", "payload": state})

            format_decision(
                candidate_id=candidate_id,
                intervention_id=intervention_id,
                candidate=candidate_before,
                reward=float(reward),
                info=info,
                total_reward=float(total_reward),
                rationale=rationale,
                alternatives=alternatives,
            )

            if mode == "auto":
                await asyncio.sleep(delay)

            if terminated or truncated:
                state = env.to_json_state()
                state["total_reward"] = total_reward
                state["ui"] = {"mode": mode}
                await hub.publish({"type": "done", "payload": state})
                episode_title(
                    "play",
                    "Episode finished",
                    detail=f"total reward {total_reward:+.2f}",
                )
                print(
                    f"  employed={info['employed']:.0f}  "
                    f"businesses={info['businesses']:.0f}  "
                    f"dropouts={info['dropouts']:.0f}  "
                    f"budget left={info['budget']:.1f}\n"
                )
                break

        env.close()
        return replay_requested

    episode_title("play", "Three.js viewer", detail=url)
    if open_browser:
        asyncio.get_running_loop().call_later(0.7, lambda: webbrowser.open(url))

    serve_task = asyncio.create_task(server.serve())
    try:
        while True:
            did_replay = await run_episode()
            if did_replay:
                continue

            # Wait until the user presses Replay (so finished episodes can be replayed).
            while True:
                cmd = await hub.command_queue.get()
                if isinstance(cmd, dict) and cmd.get("action") == "replay":
                    break
    finally:
        server.should_exit = True
        await serve_task


def play(
    algorithm: str,
    delay: float = 0.8,
    seed: int = 500,
    host: str = "127.0.0.1",
    port: int = 8765,
    open_browser: bool = True,
) -> None:
    asyncio.run(
        _play_async(
            algorithm=algorithm,
            delay=delay,
            seed=seed,
            host=host,
            port=port,
            open_browser=open_browser,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--algorithm",
        choices=["dqn", "ppo", "a2c", "reinforce"],
        default="ppo",
    )
    parser.add_argument("--delay", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=500)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Do not auto-open the Three.js page",
    )
    args = parser.parse_args()
    play(
        args.algorithm,
        delay=args.delay,
        seed=args.seed,
        host=args.host,
        port=args.port,
        open_browser=not args.no_browser,
    )
