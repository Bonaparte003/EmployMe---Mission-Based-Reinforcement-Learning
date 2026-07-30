"""Automated tests for EmployMeEnv."""

from __future__ import annotations

import numpy as np

from environment.custom_env import EmployMeEnv


def test_reset_observation_shape():
    env = EmployMeEnv()
    observation, info = env.reset(seed=42)

    assert observation.shape == env.observation_space.shape
    assert observation.dtype == np.float32
    assert isinstance(info, dict)


def test_observation_is_valid():
    env = EmployMeEnv()
    observation, _ = env.reset(seed=42)

    assert env.observation_space.contains(observation)


def test_step_returns_expected_values():
    env = EmployMeEnv()
    env.reset(seed=42)

    observation, reward, terminated, truncated, info = env.step(0)

    assert env.observation_space.contains(observation)
    assert isinstance(reward, float)
    assert isinstance(terminated, bool)
    assert isinstance(truncated, bool)
    assert isinstance(info, dict)


def test_budget_does_not_become_negative():
    env = EmployMeEnv()
    env.reset(seed=42)

    for _ in range(100):
        env.step(1)

    assert env.budget >= 0.0


def test_action_decoding():
    env = EmployMeEnv()
    env.reset(seed=0)

    # Action 20 = Candidate 2, job matching
    _, reward, _, _, _ = env.step(20)
    assert env.last_candidate_id == 2
    assert env.last_intervention_id == 4
    assert isinstance(reward, float)


def test_dropout_not_double_counted():
    env = EmployMeEnv()
    env.reset(seed=1)
    candidate = env.candidates[0]
    candidate["dropout_risk"] = 0.99
    candidate["dropout_status"] = 0.0

    before = env.total_dropouts
    # Force dropout path multiple times after first dropout
    candidate["dropout_status"] = 1.0
    env.total_dropouts = before + 1
    env._advance_time()
    assert env.total_dropouts == before + 1


def test_json_serialization():
    env = EmployMeEnv()
    env.reset(seed=7)
    env.last_decision = {
        "who": "Candidate 1",
        "what": "assessment",
        "why": "baseline",
        "signals": "pending",
        "alternatives": [("C2 → training", 0.1)],
    }
    state = env.to_json_state()
    assert "candidates" in state
    assert len(state["candidates"]) == env.NUM_CANDIDATES
    assert "info" in state
    assert state["last_decision"]["who"] == "Candidate 1"
    assert state["last_decision"]["alternatives"][0]["label"] == "C2 → training"


def test_invalid_action_on_dropout():
    env = EmployMeEnv()
    env.reset(seed=2)
    env.candidates[0]["dropout_status"] = 1.0
    _, reward, _, _, info = env.step(0)  # assess dropout candidate
    assert reward <= -5.0
    assert "invalid_reason" in info


def test_repeat_business_action_penalised():
    env = EmployMeEnv()
    env.reset(seed=4)
    env.candidates[0]["business_status"] = 1.0
    env.budget = 100.0
    # entrepreneurship on candidate 0 = action 5
    _, reward, _, _, info = env.step(5)
    assert reward <= -5.0
    assert info.get("invalid_reason")


def test_failed_job_attempts_escalate():
    env = EmployMeEnv()
    env.reset(seed=9)
    candidate = env.candidates[0]
    candidate["assessment_completed"] = 1.0
    candidate["technical_skill"] = 0.05
    candidate["soft_skill"] = 0.05
    candidate["interview_readiness"] = 0.05
    candidate["experience"] = 0.05
    candidate["motivation"] = 0.05
    env.market_demand[:] = 0.0

    rewards = []
    for _ in range(3):
        # Force failure-prone job matching on candidate 0
        _, reward, _, _, _ = env.step(4)
        rewards.append(reward)
        if candidate["employment_status"] == 1.0:
            break

    if candidate["employment_status"] != 1.0:
        assert candidate["failed_job_attempts"] >= 1.0
        assert rewards[-1] < rewards[0]


def test_observation_excludes_internal_counters():
    env = EmployMeEnv()
    observation, _ = env.reset(seed=11)
    assert observation.shape == (env.NUM_CANDIDATES * 13 + 13,)


def test_episode_terminates():
    env = EmployMeEnv(max_weeks=10)
    env.reset(seed=3)
    done = False
    for _ in range(50):
        _, _, terminated, truncated, _ = env.step(env.action_space.sample())
        if terminated or truncated:
            done = True
            break
    assert done


def test_action_masks_block_employed_job_matching():
    env = EmployMeEnv()
    env.reset(seed=5)
    env.candidates[0]["employment_status"] = 1.0
    mask = env.action_masks()
    # Candidate 0 job matching = action 4
    assert mask[4] is np.False_ or mask[4] == False
    # Candidate 0 no_intervention = action 7 should remain legal
    assert mask[7]


def test_action_masks_block_dropout():
    env = EmployMeEnv()
    env.reset(seed=6)
    env.candidates[1]["dropout_status"] = 1.0
    mask = env.action_masks()
    base = 1 * env.NUM_INTERVENTIONS
    assert not mask[base : base + env.NUM_INTERVENTIONS].any()


def test_masked_play_never_selects_employed_hire():
    from environment.masking import masked_argmax

    env = EmployMeEnv()
    env.reset(seed=8)
    env.candidates[2]["employment_status"] = 1.0
    # Fake scores that heavily prefer illegal job matching on C3 (action 20)
    scores = np.zeros(env.action_space.n, dtype=np.float64)
    scores[20] = 100.0
    scores[23] = 1.0  # C3 no_intervention
    action = masked_argmax(scores, env.action_masks())
    assert action != 20
    assert env.is_action_legal(action // 8, action % 8)

def test_action_masks_block_maxed_interview_prep():
    env = EmployMeEnv()
    env.reset(seed=12)
    env.candidates[0]["interview_readiness"] = 1.0
    mask = env.action_masks()
    # Candidate 0 job interview prep = action 3
    assert not bool(mask[3])
    # Job matching should still be allowed
    assert bool(mask[4])


def test_maxed_interview_prep_is_invalid():
    env = EmployMeEnv()
    env.reset(seed=13)
    env.candidates[0]["interview_readiness"] = 0.96
    env.budget = 100.0
    _, reward, _, _, info = env.step(3)
    assert reward <= -4.0
    assert "maxed" in info.get("invalid_reason", "")


def test_coverage_bonus_for_neglected_candidate():
    env = EmployMeEnv()
    env.reset(seed=14)
    env.candidates[1]["weeks_since_attention"] = 10.0
    env.candidates[1]["assessment_completed"] = 0.0
    env.budget = 100.0
    # Assess candidate 1 = action 8
    _, reward, _, _, info = env.step(8)
    assert "invalid_reason" not in info
    assert reward > 1.5  # assessment + coverage bonus
    # Reset to 0 on help, then +1 in _advance_time for the unemployed week.
    assert env.candidates[1]["weeks_since_attention"] == 1.0


def test_action_masks_block_spam_job_matching():
    env = EmployMeEnv()
    env.reset(seed=15)
    env.candidates[0]["failed_job_attempts"] = 2.0
    mask = env.action_masks()
    assert not bool(mask[4])  # job matching blocked
    # Coaching still allowed if soft skill below cap
    env.candidates[0]["soft_skill"] = 0.5
    mask = env.action_masks()
    assert bool(mask[2])


def test_spam_job_matching_is_invalid():
    env = EmployMeEnv()
    env.reset(seed=16)
    env.candidates[0]["failed_job_attempts"] = 2.0
    env.budget = 100.0
    _, reward, _, _, info = env.step(4)
    assert reward <= -5.0
    assert "failed" in info.get("invalid_reason", "").lower()


def test_prep_unlocks_job_matching_after_fails():
    env = EmployMeEnv()
    env.reset(seed=17)
    env.candidates[0]["failed_job_attempts"] = 2.0
    env.candidates[0]["interview_readiness"] = 0.4
    env.budget = 100.0
    assert not env.is_action_legal(0, 4)
    # Job interview prep reduces fail counter
    _, _, _, _, info = env.step(3)
    assert "invalid_reason" not in info
    assert env.candidates[0]["failed_job_attempts"] < 2.0
    assert env.is_action_legal(0, 4)
