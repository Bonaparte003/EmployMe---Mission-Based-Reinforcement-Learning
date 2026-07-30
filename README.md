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

## 7 · Experiments

- **10 hyperparameter configs × 4 algorithms = 40 runs**
- Evaluate → promote winners by mission-weighted `combined_score`
- Stress-test: downturn · limited budget · low motivation · entrepreneurship

**Winners in practice**
- **PPO** → strongest **employment** & retention  
- **REINFORCE** → strongest **business** path, lowest dropouts  
- **A2C** → mid; **DQN** → weakest placements without train-time masking  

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
