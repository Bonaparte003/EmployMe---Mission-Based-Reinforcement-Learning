"""EmployMe youth-employment programme simulation environment."""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

INTERVENTIONS = {
    0: "assessment",
    1: "technical_training",
    2: "soft_skills_coaching",
    3: "job_interview_prep",
    4: "job_matching",
    5: "entrepreneurship_support",
    6: "marketplace_onboarding",
    7: "no_intervention",
}

CANDIDATE_FEATURE_KEYS = [
    "technical_skill",
    "soft_skill",
    "interview_readiness",
    "experience",
    "motivation",
    "entrepreneurial_interest",
    "employment_status",
    "business_status",
    "dropout_risk",
    "weeks_unemployed",
    "retention_weeks",
    "assessment_completed",
    "dropout_status",
]


class EmployMeEnv(gym.Env):
    """Discrete youth-employment intervention environment.

    Action space: 5 candidates × 8 interventions = 40 discrete actions.
    Observation: flattened candidate features + market and programme globals.
    """

    metadata = {
        "render_modes": ["human", "rgb_array"],
        "render_fps": 4,
    }

    NUM_CANDIDATES = 5
    NUM_INTERVENTIONS = 8
    FEATURES_PER_CANDIDATE = 13
    GLOBAL_FEATURES = 13
    INITIAL_TRAINING_SLOTS = 8
    INITIAL_COACHING_SLOTS = 10
    SKILL_MAXED = 0.95
    SOFT_TECH_MAXED = 0.85
    MAX_PLACEMENT_FAILS = 2.0

    def __init__(
        self,
        render_mode: str | None = None,
        max_weeks: int = 40,
        initial_budget: float = 100.0,
        demand_multiplier: float = 1.0,
        motivation_multiplier: float = 1.0,
        entrepreneurship_multiplier: float = 1.0,
    ) -> None:
        super().__init__()

        self.render_mode = render_mode
        self.max_weeks = max_weeks
        self.initial_budget = float(initial_budget)
        self.demand_multiplier = float(demand_multiplier)
        self.motivation_multiplier = float(motivation_multiplier)
        self.entrepreneurship_multiplier = float(entrepreneurship_multiplier)

        self.action_space = spaces.Discrete(
            self.NUM_CANDIDATES * self.NUM_INTERVENTIONS
        )

        observation_size = (
            self.NUM_CANDIDATES * self.FEATURES_PER_CANDIDATE
            + self.GLOBAL_FEATURES
        )

        self.observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(observation_size,),
            dtype=np.float32,
        )

        self.candidates: list[dict[str, float]] = []
        self.current_week = 0
        self.budget = self.initial_budget

        self.market_demand = np.zeros(5, dtype=np.float32)

        self.training_slots = self.INITIAL_TRAINING_SLOTS
        self.coaching_slots = self.INITIAL_COACHING_SLOTS

        self.total_employed = 0
        self.total_businesses = 0
        self.total_dropouts = 0
        self.peak_employed = 0
        self.retention_sum = 0.0
        self.retention_count = 0

        self.last_action_text = ""
        self.last_reward = 0.0
        self.last_candidate_id = -1
        self.last_intervention_id = -1
        self.last_decision: dict[str, object] = {}
        self.last_invalid_reason = ""

        self._renderer = None

    def reset(
        self,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ):
        super().reset(seed=seed)

        self.current_week = 0
        self.budget = self.initial_budget
        self.training_slots = self.INITIAL_TRAINING_SLOTS
        self.coaching_slots = self.INITIAL_COACHING_SLOTS

        self.total_employed = 0
        self.total_businesses = 0
        self.total_dropouts = 0
        self.peak_employed = 0
        self.retention_sum = 0.0
        self.retention_count = 0

        self.last_action_text = ""
        self.last_reward = 0.0
        self.last_candidate_id = -1
        self.last_intervention_id = -1
        self.last_decision = {}
        self.last_invalid_reason = ""

        base_demand = self.np_random.uniform(0.3, 1.0, size=5).astype(np.float32)
        self.market_demand = np.clip(
            base_demand * self.demand_multiplier,
            0.0,
            1.0,
        ).astype(np.float32)

        self.candidates = [
            self._create_candidate() for _ in range(self.NUM_CANDIDATES)
        ]

        observation = self._get_observation()
        info = self._get_info()

        if self.render_mode == "human":
            self.render()

        return observation, info

    def _create_candidate(self) -> dict[str, float]:
        motivation = float(self.np_random.uniform(0.30, 0.90))
        motivation = float(
            np.clip(motivation * self.motivation_multiplier, 0.0, 1.0)
        )

        return {
            "technical_skill": float(self.np_random.uniform(0.15, 0.75)),
            "soft_skill": float(self.np_random.uniform(0.20, 0.80)),
            "interview_readiness": float(self.np_random.uniform(0.10, 0.60)),
            "experience": float(self.np_random.uniform(0.05, 0.60)),
            "motivation": motivation,
            "entrepreneurial_interest": float(
                self.np_random.uniform(0.10, 0.90)
            ),
            "employment_status": 0.0,
            "business_status": 0.0,
            "dropout_risk": float(self.np_random.uniform(0.05, 0.30)),
            "weeks_unemployed": 0.0,
            "retention_weeks": 0.0,
            "assessment_completed": 0.0,
            "dropout_status": 0.0,
            "failed_job_attempts": 0.0,
            "failed_biz_attempts": 0.0,
            "weeks_since_attention": 0.0,
        }

    def step(self, action: int):
        action = int(action)
        candidate_id = action // self.NUM_INTERVENTIONS
        intervention_id = action % self.NUM_INTERVENTIONS

        self.last_candidate_id = candidate_id
        self.last_intervention_id = intervention_id
        self.last_invalid_reason = ""
        self.last_action_text = (
            f"Candidate {candidate_id + 1}: "
            f"{INTERVENTIONS[intervention_id]}"
        )

        reward = self._apply_intervention(candidate_id, intervention_id)
        self._advance_time()

        terminated = self._is_terminal()
        truncated = self.current_week >= self.max_weeks

        if terminated or truncated:
            reward += self._terminal_bonus()

        observation = self._get_observation()
        info = self._get_info()
        if self.last_invalid_reason:
            info["invalid_reason"] = self.last_invalid_reason
        self.last_reward = float(reward)

        if self.render_mode == "human":
            self.render()

        return observation, float(reward), terminated, truncated, info

    def _invalid(self, reason: str, penalty: float = -5.0) -> float:
        """Mark an illegal / redundant action and return its penalty."""
        self.last_invalid_reason = reason
        return float(penalty)

    def is_action_legal(self, candidate_id: int, intervention_id: int) -> bool:
        """Return whether (candidate, intervention) would avoid an invalid penalty."""
        candidate = self.candidates[candidate_id]

        if candidate["dropout_status"] == 1.0:
            return False

        resolved = (
            candidate["employment_status"] == 1.0
            or candidate["business_status"] == 1.0
        )

        if intervention_id == 0:
            return self.budget >= 1.0 and candidate["assessment_completed"] == 0.0
        if intervention_id == 1:
            return (
                self.budget >= 5.0
                and self.training_slots > 0
                and not resolved
                and candidate["technical_skill"] < self.SOFT_TECH_MAXED
            )
        if intervention_id == 2:
            return (
                self.budget >= 3.0
                and self.coaching_slots > 0
                and not resolved
                and candidate["soft_skill"] < self.SOFT_TECH_MAXED
            )
        if intervention_id == 3:
            return (
                self.budget >= 2.0
                and not resolved
                and candidate["interview_readiness"] < self.SKILL_MAXED
            )
        if intervention_id == 4:
            return (
                self.budget >= 2.0
                and candidate["employment_status"] == 0.0
                and candidate["business_status"] == 0.0
                and candidate["failed_job_attempts"] < self.MAX_PLACEMENT_FAILS
            )
        if intervention_id == 5:
            return (
                self.budget >= 6.0
                and candidate["employment_status"] == 0.0
                and candidate["business_status"] == 0.0
                and candidate["failed_biz_attempts"] < self.MAX_PLACEMENT_FAILS
            )
        if intervention_id == 6:
            return (
                self.budget >= 3.0
                and candidate["employment_status"] == 0.0
                and candidate["business_status"] == 0.0
                and candidate["failed_biz_attempts"] < self.MAX_PLACEMENT_FAILS
            )
        if intervention_id == 7:
            return True
        return False

    def action_masks(self) -> np.ndarray:
        """Boolean mask over the flat Discrete(40) action space (True = legal)."""
        mask = np.zeros(self.action_space.n, dtype=bool)
        for candidate_id in range(self.NUM_CANDIDATES):
            for intervention_id in range(self.NUM_INTERVENTIONS):
                action = candidate_id * self.NUM_INTERVENTIONS + intervention_id
                mask[action] = self.is_action_legal(candidate_id, intervention_id)
        if not mask.any():
            mask[7] = True
        return mask

    def _terminal_bonus(self) -> float:
        """End-of-episode shaping: prefer placements + retention, punish dropouts."""
        employed = sum(
            1 for c in self.candidates if c["employment_status"] == 1.0
        )
        businesses = sum(
            1 for c in self.candidates if c["business_status"] == 1.0
        )
        dropouts = self.total_dropouts
        retention = (
            self.retention_sum / self.retention_count
            if self.retention_count > 0
            else 0.0
        )
        return float(
            4.0 * employed
            + 2.5 * businesses
            + 3.0 * retention
            - 3.0 * dropouts
        )

    def _apply_intervention(
        self,
        candidate_id: int,
        intervention_id: int,
    ) -> float:
        reward = -0.1
        candidate = self.candidates[candidate_id]

        if candidate["dropout_status"] == 1.0:
            return self._invalid("candidate already dropped out", -6.0)

        resolved = (
            candidate["employment_status"] == 1.0
            or candidate["business_status"] == 1.0
        )

        if intervention_id == 0:
            cost = 1.0
            if self.budget < cost:
                return self._invalid("insufficient budget for assessment")
            self.budget -= cost
            if candidate["assessment_completed"] == 1.0:
                return self._invalid("assessment already completed", -4.0)
            candidate["assessment_completed"] = 1.0
            reward += 1.5

        elif intervention_id == 1:
            cost = 5.0
            if self.budget < cost or self.training_slots <= 0:
                return self._invalid("no budget/slots for technical training")
            if resolved:
                return self._invalid("candidate already placed", -6.0)
            if candidate["technical_skill"] >= self.SOFT_TECH_MAXED:
                return self._invalid("technical skill already sufficient", -4.0)
            self.budget -= cost
            self.training_slots -= 1
            old_skill = candidate["technical_skill"]
            random_factor = float(self.np_random.uniform(0.8, 1.2))
            gain = 0.15 * candidate["motivation"] * random_factor
            candidate["technical_skill"] = min(1.0, old_skill + gain)
            actual_gain = candidate["technical_skill"] - old_skill
            reward += actual_gain * 12
            # Skill growth makes future job attempts more viable.
            candidate["failed_job_attempts"] = max(
                0.0, candidate["failed_job_attempts"] - 0.5
            )
            candidate["failed_biz_attempts"] = max(
                0.0, candidate["failed_biz_attempts"] - 0.35
            )

        elif intervention_id == 2:
            cost = 3.0
            if self.budget < cost or self.coaching_slots <= 0:
                return self._invalid("no budget/slots for coaching")
            if resolved:
                return self._invalid("candidate already placed", -6.0)
            if candidate["soft_skill"] >= self.SOFT_TECH_MAXED:
                return self._invalid("soft skill already sufficient", -4.0)
            self.budget -= cost
            self.coaching_slots -= 1
            old_skill = candidate["soft_skill"]
            gain = (
                0.12
                * candidate["motivation"]
                * float(self.np_random.uniform(0.8, 1.2))
            )
            candidate["soft_skill"] = min(1.0, old_skill + gain)
            reward += (candidate["soft_skill"] - old_skill) * 12
            candidate["failed_job_attempts"] = max(
                0.0, candidate["failed_job_attempts"] - 0.35
            )
            candidate["failed_biz_attempts"] = max(
                0.0, candidate["failed_biz_attempts"] - 0.35
            )

        elif intervention_id == 3:
            cost = 2.0
            if self.budget < cost:
                return self._invalid("insufficient budget for job interview prep")
            if resolved:
                return self._invalid("candidate already placed", -6.0)
            if candidate["interview_readiness"] >= self.SKILL_MAXED:
                return self._invalid("job interview prep already maxed", -4.0)
            self.budget -= cost
            old_readiness = candidate["interview_readiness"]
            gain = (
                0.18
                * candidate["motivation"]
                * float(self.np_random.uniform(0.8, 1.2))
            )
            candidate["interview_readiness"] = min(1.0, old_readiness + gain)
            reward += (candidate["interview_readiness"] - old_readiness) * 12
            candidate["failed_job_attempts"] = max(
                0.0, candidate["failed_job_attempts"] - 0.5
            )
            candidate["failed_biz_attempts"] = max(
                0.0, candidate["failed_biz_attempts"] - 0.35
            )

        elif intervention_id == 4:
            cost = 2.0
            if self.budget < cost:
                return self._invalid("insufficient budget for job matching")
            if candidate["employment_status"] == 1.0:
                return self._invalid("already employed", -6.0)
            if candidate["business_status"] == 1.0:
                return self._invalid("already running a business", -6.0)
            if candidate["failed_job_attempts"] >= self.MAX_PLACEMENT_FAILS:
                return self._invalid(
                    "too many failed hires — upskill before retrying", -5.0
                )
            self.budget -= cost

            if (
                candidate["assessment_completed"] == 1.0
                and candidate["interview_readiness"] >= 0.80
            ):
                reward += 0.75

            market_score = float(np.mean(self.market_demand))
            job_probability = (
                0.25 * candidate["technical_skill"]
                + 0.20 * candidate["soft_skill"]
                + 0.20 * candidate["interview_readiness"]
                + 0.15 * candidate["experience"]
                + 0.10 * candidate["motivation"]
                + 0.10 * market_score
            )
            if candidate["assessment_completed"] == 0.0:
                job_probability -= 0.20
                reward -= 1.0
            job_probability -= 0.08 * candidate["failed_job_attempts"]
            job_probability = float(np.clip(job_probability, 0.0, 0.95))

            hired = bool(self.np_random.random() < job_probability)
            if hired:
                candidate["employment_status"] = 1.0
                candidate["retention_weeks"] = 0.0
                candidate["failed_job_attempts"] = 0.0
                self.total_employed += 1
                self.peak_employed = max(self.peak_employed, self.total_employed)
                reward += 18.0
            else:
                candidate["failed_job_attempts"] += 1.0
                retry_penalty = 1.5 * candidate["failed_job_attempts"]
                reward -= 3.0 + retry_penalty
                candidate["motivation"] = max(
                    0.0, candidate["motivation"] - 0.05
                )

        elif intervention_id == 5:
            cost = 6.0
            if self.budget < cost:
                return self._invalid(
                    "insufficient budget for entrepreneurship support"
                )
            if candidate["business_status"] == 1.0:
                return self._invalid("business already launched", -6.0)
            if candidate["employment_status"] == 1.0:
                return self._invalid("already employed", -6.0)
            if candidate["failed_biz_attempts"] >= self.MAX_PLACEMENT_FAILS:
                return self._invalid(
                    "too many failed business attempts — upskill before retrying",
                    -5.0,
                )
            self.budget -= cost

            if candidate["assessment_completed"] == 0.0:
                reward -= 1.5

            probability = (
                0.40 * candidate["entrepreneurial_interest"]
                + 0.20 * candidate["motivation"]
                + 0.15 * candidate["soft_skill"]
                + 0.15 * candidate["technical_skill"]
                + 0.10 * float(candidate["assessment_completed"])
            ) * self.entrepreneurship_multiplier
            probability -= 0.10 * candidate["failed_biz_attempts"]
            probability = float(np.clip(probability, 0.0, 0.90))
            success = bool(self.np_random.random() < probability)
            if success:
                candidate["business_status"] = 1.0
                candidate["failed_biz_attempts"] = 0.0
                self.total_businesses += 1
                reward += 12.0
            else:
                candidate["failed_biz_attempts"] += 1.0
                reward -= 3.0 + 2.0 * candidate["failed_biz_attempts"]

        elif intervention_id == 6:
            cost = 3.0
            if self.budget < cost:
                return self._invalid(
                    "insufficient budget for marketplace onboarding"
                )
            if candidate["business_status"] == 1.0:
                return self._invalid("business already launched", -6.0)
            if candidate["employment_status"] == 1.0:
                return self._invalid("already employed", -6.0)
            if candidate["failed_biz_attempts"] >= self.MAX_PLACEMENT_FAILS:
                return self._invalid(
                    "too many failed business attempts — upskill before retrying",
                    -5.0,
                )
            self.budget -= cost

            if candidate["assessment_completed"] == 0.0:
                reward -= 1.0

            probability = (
                0.30 * candidate["technical_skill"]
                + 0.25 * candidate["soft_skill"]
                + 0.20 * candidate["motivation"]
                + 0.15 * candidate["entrepreneurial_interest"]
                + 0.10 * float(candidate["assessment_completed"])
            ) * self.entrepreneurship_multiplier
            probability -= 0.10 * candidate["failed_biz_attempts"]
            probability = float(np.clip(probability, 0.0, 0.90))
            success = bool(self.np_random.random() < probability)
            if success:
                candidate["business_status"] = 1.0
                candidate["failed_biz_attempts"] = 0.0
                self.total_businesses += 1
                reward += 10.0
            else:
                candidate["failed_biz_attempts"] += 1.0
                reward -= 2.0 + 1.5 * candidate["failed_biz_attempts"]

        elif intervention_id == 7:
            if resolved:
                # Waiting on an already-placed candidate is mild waste.
                reward -= 0.5
            elif candidate["dropout_risk"] > 0.65:
                reward -= 2.5
            else:
                reward -= 0.05
            reward += self._ignored_high_risk_penalty(exclude_id=candidate_id)

        # Coverage shaping for real (non-idle) successful interventions.
        if intervention_id != 7 and not self.last_invalid_reason:
            neglected = float(candidate.get("weeks_since_attention", 0.0))
            reward += min(1.2, 0.12 * neglected)
            if candidate["dropout_risk"] > 0.45:
                reward += 0.9 * float(candidate["dropout_risk"])
            candidate["weeks_since_attention"] = 0.0
            reward += self._ignored_high_risk_penalty(exclude_id=candidate_id)

        self.budget = max(0.0, float(self.budget))
        return float(reward)

    def _ignored_high_risk_penalty(self, exclude_id: int) -> float:
        """Penalise leaving other high-dropout-risk candidates unattended."""
        ignored = 0.0
        for other_id, other in enumerate(self.candidates):
            if other_id == exclude_id:
                continue
            if other["dropout_status"] == 1.0:
                continue
            if other["employment_status"] == 1.0 or other["business_status"] == 1.0:
                continue
            if other["dropout_risk"] > 0.65:
                ignored += float(other["dropout_risk"]) - 0.65
        return float(-min(1.5, 1.2 * ignored))

    def _advance_time(self) -> None:
        self.current_week += 1

        self.market_demand += self.np_random.normal(
            0.0, 0.03, size=5
        ).astype(np.float32)
        self.market_demand = np.clip(self.market_demand, 0.0, 1.0)

        for candidate in self.candidates:
            if candidate["dropout_status"] == 1.0:
                continue

            employed = candidate["employment_status"] == 1.0
            business = candidate["business_status"] == 1.0

            if employed:
                candidate["retention_weeks"] = min(
                    1.0,
                    candidate["retention_weeks"] + 1 / 8,
                )
                self.retention_sum += candidate["retention_weeks"]
                self.retention_count += 1

                preparation_score = (
                    candidate["technical_skill"]
                    + candidate["soft_skill"]
                    + candidate["motivation"]
                ) / 3
                job_loss_probability = max(
                    0.01,
                    0.15 - 0.12 * preparation_score,
                )
                if self.np_random.random() < job_loss_probability:
                    candidate["employment_status"] = 0.0
                    candidate["retention_weeks"] = 0.0
                    candidate["motivation"] = max(
                        0.0, candidate["motivation"] - 0.10
                    )
                    self.total_employed = max(0, self.total_employed - 1)

            elif not business:
                candidate["weeks_unemployed"] = min(
                    1.0,
                    candidate["weeks_unemployed"] + 1 / self.max_weeks,
                )
                candidate["motivation"] = max(
                    0.0, candidate["motivation"] - 0.01
                )
                candidate["dropout_risk"] = min(
                    1.0, candidate["dropout_risk"] + 0.015
                )
                candidate["weeks_since_attention"] = min(
                    float(self.max_weeks),
                    float(candidate.get("weeks_since_attention", 0.0)) + 1.0,
                )

            if (
                candidate["dropout_status"] == 0.0
                and candidate["employment_status"] == 0.0
                and candidate["business_status"] == 0.0
                and candidate["dropout_risk"] > 0.75
                and self.np_random.random() < 0.20
            ):
                candidate["dropout_status"] = 1.0
                self.total_dropouts += 1

    def _get_observation(self) -> np.ndarray:
        values: list[float] = []

        for candidate in self.candidates:
            values.extend(
                [
                    candidate["technical_skill"],
                    candidate["soft_skill"],
                    candidate["interview_readiness"],
                    candidate["experience"],
                    candidate["motivation"],
                    candidate["entrepreneurial_interest"],
                    candidate["employment_status"],
                    candidate["business_status"],
                    candidate["dropout_risk"],
                    candidate["weeks_unemployed"],
                    candidate["retention_weeks"],
                    candidate["assessment_completed"],
                    candidate["dropout_status"],
                ]
            )

        values.extend(self.market_demand.tolist())
        values.extend(
            [
                self.budget / max(self.initial_budget, 1e-8),
                self.training_slots / self.INITIAL_TRAINING_SLOTS,
                self.coaching_slots / self.INITIAL_COACHING_SLOTS,
                self.current_week / self.max_weeks,
                self.total_employed / self.NUM_CANDIDATES,
                self.total_businesses / self.NUM_CANDIDATES,
                self.total_dropouts / self.NUM_CANDIDATES,
                1.0,
            ]
        )

        observation = np.asarray(values, dtype=np.float32)
        return np.clip(observation, 0.0, 1.0)

    def _is_terminal(self) -> bool:
        resolved = 0
        for candidate in self.candidates:
            if (
                candidate["employment_status"] == 1.0
                or candidate["business_status"] == 1.0
                or candidate["dropout_status"] == 1.0
            ):
                resolved += 1

        all_resolved = resolved == self.NUM_CANDIDATES
        programme_failed = self.total_dropouts >= 4
        no_budget = self.budget <= 0.0
        return bool(all_resolved or programme_failed or no_budget)

    def _get_info(self) -> dict[str, float]:
        currently_employed = sum(
            1 for c in self.candidates if c["employment_status"] == 1.0
        )
        currently_business = sum(
            1 for c in self.candidates if c["business_status"] == 1.0
        )
        avg_motivation = float(
            np.mean([c["motivation"] for c in self.candidates])
        )
        retention_rate = (
            float(self.retention_sum / self.retention_count)
            if self.retention_count > 0
            else 0.0
        )
        resource_efficiency = float(self.budget / max(self.initial_budget, 1e-8))

        return {
            "week": float(self.current_week),
            "budget": float(self.budget),
            "employed": float(currently_employed),
            "businesses": float(currently_business),
            "dropouts": float(self.total_dropouts),
            "employment_rate": currently_employed / self.NUM_CANDIDATES,
            "retention_rate": retention_rate,
            "average_motivation": avg_motivation,
            "resource_efficiency": resource_efficiency,
            "business_rate": currently_business / self.NUM_CANDIDATES,
            "dropout_rate": self.total_dropouts / self.NUM_CANDIDATES,
        }

    def render(self):
        if self.render_mode is None:
            return None

        from environment.rendering import EmployMeRenderer

        if self._renderer is None:
            self._renderer = EmployMeRenderer(self)

        return self._renderer.render(mode=self.render_mode)

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    def to_json_state(self) -> dict[str, Any]:
        """Serialize environment state for frontend/API integration."""
        decision = dict(self.last_decision or {})
        alternatives = decision.get("alternatives") or []
        # JSON-friendly alternatives: list of {label, score}
        alt_payload = []
        for item in alternatives:
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                alt_payload.append({"label": str(item[0]), "score": float(item[1])})
            elif isinstance(item, dict):
                alt_payload.append(item)

        return {
            "week": self.current_week,
            "max_weeks": self.max_weeks,
            "budget": self.budget,
            "initial_budget": self.initial_budget,
            "training_slots": self.training_slots,
            "coaching_slots": self.coaching_slots,
            "initial_training_slots": self.INITIAL_TRAINING_SLOTS,
            "initial_coaching_slots": self.INITIAL_COACHING_SLOTS,
            "market_demand": self.market_demand.tolist(),
            "candidates": self.candidates,
            "last_action": self.last_action_text,
            "last_reward": self.last_reward,
            "last_invalid_reason": self.last_invalid_reason,
            "last_candidate_id": self.last_candidate_id,
            "last_intervention_id": self.last_intervention_id,
            "last_decision": {
                "who": decision.get("who", ""),
                "what": decision.get("what", ""),
                "why": decision.get("why", ""),
                "signals": decision.get("signals", ""),
                "alternatives": alt_payload,
            },
            "totals": {
                "employed": self.total_employed,
                "businesses": self.total_businesses,
                "dropouts": self.total_dropouts,
            },
            "info": self._get_info(),
        }
