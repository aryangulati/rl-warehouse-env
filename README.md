# WarehouseBot-v0 — RL Environment Engineering, End to End

**I built the environment, not just the agent.** A custom reinforcement-learning
environment from scratch — state/action design, stochastic dynamics, reward
shaping, wrappers, a vectorized env, contract tests, and a held-out evaluation
harness — plus a Q-learning agent written from scratch. Zero dependencies.

`Python 3.10+` · `Zero dependencies` · `Gymnasium-style API` · `MIT License`

### ▶ Live demo: [aryangulati.github.io/rl-warehouse-env](https://aryangulati.github.io/rl-warehouse-env/)
Train the agent live in your browser — same MDP as the Python code below.

**Task:** a warehouse robot must pick up a package at (1,6) and deliver it to
the dock at (7,7) on an 8×8 floor with shelves (blocked), spill zones (−8),
and 10% floor slip (stochastic dynamics).

![WarehouseBot-v0 map with the trained greedy path](assets/warehouse.svg)
*The environment and the trained greedy path: 14 steps, return +56 with no slip
(the optimal route). Figures are generated from a real training run by
[`scripts/make_assets.py`](scripts/make_assets.py).*

![Learned value heatmap and greedy policy, before and after pickup](assets/policy_value.svg)
*What the agent learned: cell colour is max Q(s, a), arrows are the greedy
action. The `has_package` bit flips the whole policy — same cell, different
goal. That is what makes the task Markovian.*

![Training curves: episode return and success rate](assets/training_curve.svg)
*Training (3,000 episodes, seed 42, rolling mean over 100 episodes). Rolling
success hits 100% by episode 184; the random policy manages 1.5%.*

## Verified results (seed 42, `python3 train.py --episodes 3000`)

| Policy | Success (200 held-out seeds) | Mean return | Mean steps |
|---|---|---|---|
| Trained Q-learning (greedy) | **100%** | **+52.49** | **15.93** |
| Random baseline | 1.5% | −135.90 | 79.83 |

All 7 environment contract tests pass (`python3 tests/test_env.py`). Training
takes <1s. The optimal route is 14 steps; 15.93 with 10% slip shows the policy
is near-optimal under stochastic dynamics. Full numbers in
[`results/metrics.json`](results/metrics.json).

## Quickstart

```bash
git clone <this-repo> && cd rl-warehouse-env
python3 tests/test_env.py            # env contract tests (7 tests)
python3 train.py --episodes 3000     # train + evaluate, writes results/
python3 train.py --no-shaping        # reward-shaping ablation
python3 scripts/make_assets.py       # regenerate the README figures
```

No installs needed — Python 3.10+ standard library only. The API mirrors
Gymnasium exactly, so swapping in `gymnasium.Env` later is a one-line change:

```python
obs, info = env.reset(seed=42)
obs, reward, terminated, truncated, info = env.step(action)
```

## Architecture

```
src/warehouse_env.py   Core MDP: state/action spaces, dynamics, rewards,
                       slip, termination vs truncation, seeded RNG, render
src/wrappers.py        PotentialShapingWrapper (Ng et al. 1999),
                       MonitorWrapper (episode stats),
                       SyncVectorEnv (N envs in lockstep, auto-reset)
src/agent.py           Tabular Q-learning from scratch; bootstraps on
                       truncation, not on termination
train.py               Training loop + held-out evaluation vs random
scripts/make_assets.py Regenerates assets/*.svg from a real training run
                       (hand-written SVG, stdlib only)
tests/test_env.py      Contract, reproducibility, bump, pickup→delivery,
                       truncation, shaping, vector-env tests
assets/                README figures (SVG)
results/               metrics.json + trained q_table.json
```

## Environment-design decisions

1. **Observation design** — `(row, col, has_package)` = 128 states. The
   `has_package` bit makes the task Markovian: without it, the same cell
   needs two different policies (go to package vs go to dock).
2. **Reward design** — −1/step prices efficiency, −3 bump and −8 hazard
   price safety, +20/+50 keep the two-stage goal legible. Shaping is
   *potential-based* (`F = γΦ(s′) − Φ(s)`), so it speeds learning without
   changing the optimal policy.
3. **Termination ≠ truncation** — delivery terminates (no bootstrap);
   the 80-step time limit truncates (bootstrap). Mixing these up is a
   classic silent bug; there's a test pinning it down.
4. **Stochastic dynamics** — 10% slip models floor friction and forces a
   robust policy instead of an open-loop path. Seeded RNG makes every
   run reproducible.
5. **Wrappers over edits** — shaping, monitoring, and vectorization wrap
   the core MDP without touching it, the same pattern production RL
   stacks (Gymnasium/SB3) use.
6. **Honest evaluation** — greedy policy on 200 *held-out* seeds vs a
   random baseline, reporting success, return, and length together
   (return alone can hide timeouts).

## 60-second demo script

1. "I built the environment, not just the agent — state, dynamics, rewards,
   and the failure modes are all designed." *(show the warehouse figure)*
2. Run `python3 train.py` — 100% success vs 1.5% random, in under a second.
3. Show the policy/value figure — "this is what the agent believes about
   every cell, before and after carrying the package."
4. Point at the training curve — "rolling success hits 100% by episode 184,
   under 10% slip, so the policy is robust, not memorized."
5. "Zero dependencies, 7 contract tests, Gymnasium API, reproducible
   figures. Next step would be DQN/PPO on a pixel observation."

## Extensions

- Pixel/egocentric observation + DQN; continuous control version
- Domain randomization (random shelf layouts) for generalization
- Multi-robot cooperative variant; curriculum over slip/hazard density

## License

MIT — see [LICENSE](LICENSE). Built by Aryan Gulati.
