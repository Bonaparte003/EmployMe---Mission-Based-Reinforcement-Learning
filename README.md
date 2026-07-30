# EmployMe

**Mission:** eradicate youth unemployment through **job creation** and **career guidance**.

Reinforcement learning for scarce-resource intervention allocation — who gets which help, each week, under real programme constraints.

<p align="center">
  <img src="assets/ui_preview.png" alt="EmployMe Three.js viewer — agent decision panel" width="900"/>
</p>

<p align="center"><em>Live demo: the agent picks who gets which intervention, with reasons, signals, and near alternatives.</em></p>

---

## 1 · Problem

Employment programmes have limited **budget**, **training places**, and **coaching capacity**.

Candidates need different help — skills, interviews, jobs, or enterprise — at different times.

Wrong allocation → wasted resources, stalled careers, **dropouts**.

**Question:** can an RL agent learn to allocate scarce interventions wisely across youth over a multi-week programme?

---

## 2 · Mission → Solution

| Pillar | In EmployMe |
|--------|-------------|
| **Career guidance** | Assessment, technical training, soft-skills coaching, interview prep |
| **Job creation** | Job matching, entrepreneurship support, marketplace onboarding |

**EmployMeEnv** is a Gymnasium simulation of that programme.  
The **agent** is the programme manager: one decision per week.

Same environment for **DQN, REINFORCE, PPO, A2C** → objective comparison.

---

## 3 · Environment setup

| Element | Design |
|---------|--------|
| Candidates | **5** youth profiles |
| Actions | **40** discrete (5 × 8 interventions) |
| Observation | **78** floats in `[0, 1]` |
| Horizon | Up to **40** weeks |
| Budget | **100** (default) |
| Capacity | **8** training slots · **10** coaching slots |

**Ends when:** all resolved · ≥4 dropouts · budget gone · or week 40.

**Slots** = remaining uses of Training Centre / Career Coaching for the whole episode (not money).

---

## 4 · Actions (guidance vs jobs)

### Career guidance
Assessment · Technical training · Soft-skills coaching · Interview prep

### Job creation
Job matching · Entrepreneurship support · Marketplace onboarding

### Control
No intervention

Encoding: `candidate = action // 8`, `intervention = action % 8`

---

## 5 · Reward system

**Objective:** more jobs & businesses, stronger retention, fewer dropouts — under budget & slots.

| Signal | Effect (approx.) |
|--------|------------------|
| Skill / readiness gain | gain × **12** |
| **Job success** | **+18** |
| Business / marketplace success | +12 / +10 |
| Illegal or spam actions | −4 to −6 |
| End bonus | +4×jobs + 2.5×biz + 3×retention − 3×dropouts |

Design idea: reward **assess → guide → place**, not spam applications.

---

## 6 · RL methods & why

| Algorithm | Family | Role here |
|-----------|--------|-----------|
| **DQN** | Value-based | Learn how good each action is (Q-values) |
| **REINFORCE** | Policy gradient | Learn from full-episode returns (custom PyTorch) |
| **A2C** | Actor–critic | Policy + value, frequent updates |
| **PPO** | Actor–critic | Stable clipped updates + **action masking** |

Four methods, **one** environment — fair head-to-head.

---

## 7 · Experiments run

**Pipeline:** train each YAML config → evaluate ≈30 episodes → `combined_score` → promote best → generalise on 5 scenarios.

| Scope | Count |
|-------|------:|
| Hyperparameter runs | **40** (10 × 4 algorithms) |
| Generalisation scenarios | **5** (each winner evaluated on all 5) |
| Config files | `experiments/{dqn,ppo,a2c,reinforce}.yaml` |

**Readout:** **PPO** → jobs + retention · **REINFORCE** → business + low dropout · **A2C** mid · **DQN** weakest placements  

---

### 7.1 DQN — 10 runs

| ID | LR | γ | Buffer | Batch | Expl. | Target | Reward | Score | Rationale |
|----|-----|------|--------|-------|-------|--------|--------|-------|-----------|
| dqn_01 | 1e-4 | 0.99 | 50k | 64 | 0.20 | 1000 | −12.7 | 0.250 | Baseline SB3-style defaults |
| **dqn_02** | **5e-4** | **0.99** | **50k** | **64** | **0.20** | **1000** | **54.9** | **0.362** | **Higher LR — faster Q updates (winner)** |
| dqn_03 | 5e-5 | 0.99 | 50k | 64 | 0.20 | 1000 | 32.1 | 0.296 | Very low LR — slower, safer learning |
| dqn_04 | 1e-4 | 0.95 | 50k | 64 | 0.20 | 1000 | 18.3 | 0.306 | Lower γ — prefer nearer-term rewards |
| dqn_05 | 1e-4 | 0.99 | 100k | 64 | 0.20 | 1000 | −12.7 | 0.250 | Larger replay — more history, less recency |
| dqn_06 | 1e-4 | 0.99 | 50k | 128 | 0.20 | 1000 | 29.7 | 0.294 | Larger batches — stabler gradient estimates |
| dqn_07 | 1e-4 | 0.99 | 50k | 64 | 0.35 | 1000 | −1.5 | 0.258 | Longer ε-decay — more exploration |
| dqn_08 | 1e-4 | 0.99 | 50k | 64 | 0.10 | 1000 | −0.3 | 0.264 | Shorter ε-decay — exploit earlier |
| dqn_09 | 1e-4 | 0.99 | 50k | 64 | 0.20 | 500 | −16.3 | 0.244 | Faster target sync — less target lag |
| dqn_10 | 3e-4 | 0.97 | 75k | 32 | 0.25 | 2000 | 50.7 | 0.339 | Mixed sweep (LR / γ / buffer / explore) |

---

### 7.2 PPO — 10 runs

| ID | LR | γ | n_steps | Batch | Epochs | Clip | Ent. | Reward | Score | Rationale |
|----|-----|------|---------|-------|--------|------|------|--------|-------|-----------|
| ppo_01 | 3e-4 | 0.99 | 1024 | 64 | 10 | 0.2 | 0.01 | 105.3 | 0.574 | Baseline MaskablePPO |
| ppo_02 | 1e-4 | 0.99 | 1024 | 64 | 10 | 0.2 | 0.01 | 114.4 | 0.572 | Lower LR — more stable updates |
| ppo_03 | 5e-4 | 0.99 | 1024 | 64 | 10 | 0.2 | 0.01 | 131.3 | 0.606 | Higher LR — aggressive policy steps |
| **ppo_04** | **3e-4** | **0.95** | **1024** | **64** | **10** | **0.2** | **0.01** | **112.3** | **0.628** | **Lower γ — nearer credit (winner / best jobs)** |
| ppo_05 | 3e-4 | 0.99 | 2048 | 64 | 10 | 0.2 | 0.01 | 110.7 | 0.605 | Longer rollouts — better advantage estimates |
| ppo_06 | 3e-4 | 0.99 | 512 | 64 | 10 | 0.2 | 0.01 | 55.7 | 0.487 | Shorter rollouts — higher update frequency |
| ppo_07 | 3e-4 | 0.99 | 1024 | 128 | 10 | 0.2 | 0.01 | 104.9 | 0.595 | Larger minibatches |
| ppo_08 | 3e-4 | 0.99 | 1024 | 64 | 20 | 0.1 | 0.01 | 113.9 | 0.583 | More epochs + tighter clip |
| ppo_09 | 3e-4 | 0.99 | 1024 | 64 | 10 | 0.3 | 0.02 | 115.9 | 0.625 | Wider clip + more entropy (explore) |
| ppo_10 | 2e-4 | 0.97 | 1024 | 64 | 8 | 0.2 | 0.005 | 117.8 | 0.615 | Mild γ drop + less entropy |

---

### 7.3 A2C — 10 runs

| ID | LR | γ | n_steps | Ent. | vf | GAE λ | Reward | Score | Rationale |
|----|-----|------|---------|------|-----|-------|--------|-------|-----------|
| a2c_01 | 7e-4 | 0.99 | 5 | 0.01 | 0.5 | 1.0 | 53.7 | 0.420 | Baseline A2C (short rollouts) |
| a2c_02 | 3e-4 | 0.99 | 5 | 0.01 | 0.5 | 1.0 | 42.1 | 0.315 | Lower LR |
| a2c_03 | 1e-3 | 0.99 | 5 | 0.01 | 0.5 | 1.0 | 46.8 | 0.337 | Higher LR |
| a2c_04 | 7e-4 | 0.95 | 5 | 0.01 | 0.5 | 1.0 | 50.0 | 0.356 | Lower γ — short-horizon bias |
| a2c_05 | 7e-4 | 0.99 | 10 | 0.01 | 0.5 | 1.0 | 39.1 | 0.318 | Medium rollouts |
| **a2c_06** | **7e-4** | **0.99** | **20** | **0.01** | **0.5** | **1.0** | **89.2** | **0.575** | **Longer rollouts — more signal/update (winner)** |
| a2c_07 | 7e-4 | 0.99 | 5 | 0.02 | 0.5 | 1.0 | 33.3 | 0.350 | More entropy — explore harder |
| a2c_08 | 7e-4 | 0.99 | 5 | 0.005 | 0.5 | 1.0 | 44.4 | 0.321 | Less entropy — exploit earlier |
| a2c_09 | 7e-4 | 0.99 | 5 | 0.01 | 0.25 | 0.95 | 57.8 | 0.390 | Weaker value loss + GAE &lt; 1 |
| a2c_10 | 5e-4 | 0.97 | 8 | 0.015 | 0.75 | 0.9 | 44.2 | 0.360 | Mixed (γ / steps / vf / GAE) |

---

### 7.4 REINFORCE — 10 runs

| ID | LR | γ | Hidden | Episodes | Reward | Score | Rationale |
|----|-----|------|--------|----------|--------|-------|-----------|
| reinforce_01 | 1e-3 | 0.99 | 128 | 3000 | 81.2 | 0.594 | Baseline custom policy gradient |
| reinforce_02 | 5e-4 | 0.99 | 128 | 3000 | 69.9 | 0.498 | Lower LR — reduce update variance |
| reinforce_03 | 2e-3 | 0.99 | 128 | 3000 | 69.6 | 0.479 | Higher LR — riskier steps |
| reinforce_04 | 1e-3 | 0.95 | 128 | 3000 | 111.1 | 0.639 | Lower γ — nearer returns help |
| reinforce_05 | 1e-3 | 0.99 | 64 | 3000 | 76.7 | 0.500 | Narrower net — less capacity |
| reinforce_06 | 1e-3 | 0.99 | 256 | 3000 | 71.1 | 0.505 | Wider net — more capacity |
| reinforce_07 | 3e-4 | 0.97 | 128 | 3000 | 108.0 | 0.603 | Slow LR + mid γ |
| reinforce_08 | 1.5e-3 | 0.99 | 192 | 3000 | 80.1 | 0.548 | Mid width + higher LR |
| **reinforce_09** | **1e-3** | **0.90** | **128** | **4000** | **99.6** | **0.656** | **Low γ + more episodes (winner / best biz)** |
| reinforce_10 | 8e-4 | 0.99 | 128 | 5000 | 85.6 | 0.576 | Longer training only |

---

### 7.5 Generalisation scenarios (5)

Each promoted model re-evaluated under held-out env knobs (mean reward):

| Scenario | What changes | Why run it | DQN | PPO | A2C | REINFORCE |
|----------|--------------|------------|-----|-----|-----|-----------|
| normal | defaults | Baseline transfer check | 54.1 | 99.4 | 81.8 | **104.2** |
| downturn | weaker job market | Survive labour-demand shock | 53.6 | 85.7 | 73.3 | **96.2** |
| limited_budget | budget 50 | Scarcer money → harder allocation | 41.9 | 57.2 | 50.0 | **73.8** |
| low_motivation | motivation ×0.6 | Harder guidance / skill gains | 32.7 | **94.3** | 57.9 | 84.2 |
| entrepreneurship | weak jobs, strong biz path | Prefer enterprise job creation | 56.7 | 87.5 | 80.7 | **106.8** |

---

### 7.6 Winners & final eval

| Algo | Best run | Mean reward | Emp. | Biz. | Drop. | Score |
|------|----------|-------------|------|------|-------|-------|
| DQN | `dqn_02` | 54.9 | 0.00 | 0.11 | 0.34 | 0.362 |
| **PPO** | `ppo_04` | 112.3 | **0.49** | 0.00 | 0.13 | 0.628 |
| A2C | `a2c_06` | 89.2 | 0.33 | 0.17 | 0.21 | 0.575 |
| **REINFORCE** | `reinforce_09` | 99.6 | 0.31 | **0.43** | **0.05** | **0.656** |

Promoted checkpoints: `models/*/best_model*` · raw tables: `results/*_experiment_table.csv`

---


## 8 · Results

PPO leads on mean episode reward; REINFORCE places more candidates into business and keeps dropouts lowest.

<p align="center">
  <img src="assets/reward_comparison.png" alt="Mean episode reward by algorithm" width="720"/>
</p>

<p align="center">
  <img src="assets/outcome_rates.png" alt="Employment, business, and dropout rates" width="720"/>
</p>

### Learning curves

<p align="center">
  <img src="assets/convergence.png" alt="Convergence comparison across algorithms" width="720"/>
</p>

<p align="center">
  <img src="assets/cumulative_rewards.png" alt="Per-algorithm episode rewards (raw and smoothed)" width="900"/>
</p>

### Training diagnostics

<p align="center">
  <img src="assets/dqn_loss.png" alt="DQN loss, exploration rate, and mean reward" width="900"/>
</p>

<p align="center">
  <img src="assets/policy_entropy.png" alt="Policy entropy for REINFORCE, PPO, and A2C" width="900"/>
</p>

### Generalisation

Mean reward across held-out scenarios:

<p align="center">
  <img src="assets/generalisation_results.png" alt="Generalisation heatmap by scenario" width="720"/>
</p>

---

## 9 · Demo

```bash
uv sync
uv run python play.py --algorithm ppo
```

Opens the Three.js viewer at `http://127.0.0.1:8765` and streams decisions over WebSocket.

**Watch for:** assess → train/coach → place · budget & slots falling · at-risk youth prioritised · WHO / WHAT / WHY panel.

Algorithms: `dqn`, `ppo`, `a2c`, `reinforce`. Checkpoints under `models/*/best_model*`.

---

## 10 · Takeaways

1. Youth unemployment allocation is a real scarce-resource RL problem — not a grid world.  
2. Same env, four methods: value-based vs policy / actor–critic.  
3. Tuning matters: 10 runs each; winners differ by pathway (jobs vs business).  
4. Policy ships to a product surface: `to_json_state()` → WebSocket → Three.js.

---

# For markers / developers

## Quick start

```bash
uv sync
uv run python main.py
uv run pytest
uv run python play.py --algorithm ppo
```

Requires Python 3.11–3.12 and [uv](https://docs.astral.sh/uv/).

## Train / experiments / evaluation

```bash
uv run python prepare_submission.py

# or step-by-step
uv run python train_all.py --timesteps 100000 --reinforce-episodes 3000
uv run python run_experiments.py --algorithm all --timesteps 100000 --promote-best
uv run python -m evaluation.evaluate_models --episodes 50
uv run python -m evaluation.generalisation --episodes 30
uv run python -m visualisation.plots
```

| Path | Contents |
|------|----------|
| `models/{dqn,ppo,a2c,reinforce}/best_model*` | Demo / best checkpoints |
| `logs/<algo>/training_metrics.json` | Reward / loss / entropy curves |
| `results/*` | Metrics, tables, generalisation |
| `assets/*.png` | Report / README figures |

## Project layout

```text
EmployMe/
├── pyproject.toml · uv.lock · README.md
├── main.py · play.py · train_all.py · run_experiments.py
├── environment/ · training/ · evaluation/ · visualisation/
├── web/ · experiments/ · models/ · logs/ · results/ · assets/ · tests/
```

## API

`EmployMeEnv.to_json_state()` serialises programme state for a frontend or mobile client. `play.py` streams that payload over WebSocket to the Three.js UI.
