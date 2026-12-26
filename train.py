"""Train Q-learning on WarehouseBot-v0 and evaluate vs a random baseline.

Usage:  python3 train.py --episodes 3000 --seed 42
Writes: results/metrics.json, results/q_table.json
"""
import argparse
import json
import os
import random
import statistics
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from agent import QLearningAgent          # noqa: E402
from warehouse_env import WarehouseEnv    # noqa: E402
from wrappers import MonitorWrapper, PotentialShapingWrapper  # noqa: E402


def evaluate(policy, episodes=200, seed=10_000):
    """Greedy rollouts on held-out seeds (never used in training)."""
    env = WarehouseEnv()
    returns, lengths, successes = [], [], 0
    for i in range(episodes):
        obs, _ = env.reset(seed=seed + i)
        total, steps = 0.0, 0
        while True:
            obs, r, term, trunc, _ = env.step(policy(obs))
            total, steps = total + r, steps + 1
            if term or trunc:
                successes += int(term)
                break
        returns.append(total)
        lengths.append(steps)
    return {"success_rate": successes / episodes,
            "mean_return": round(statistics.mean(returns), 2),
            "mean_length": round(statistics.mean(lengths), 2),
            "episodes": episodes}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=3000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-shaping", action="store_true",
                   help="ablation: train on the raw sparse reward")
    args = p.parse_args()

    base = WarehouseEnv()
    env = MonitorWrapper(base if args.no_shaping
                         else PotentialShapingWrapper(base))
    agent = QLearningAgent(env.observation_space_n, seed=args.seed)

    for ep in range(args.episodes):
        obs, _ = env.reset(seed=args.seed + ep)
        while True:
            action = agent.act(obs)
            nxt, r, term, trunc, _ = env.step(action)
            agent.update(obs, action, r, nxt, terminated=term)
            obs = nxt
            if term or trunc:
                break
        agent.decay_epsilon()

    rng = random.Random(0)
    metrics = {
        "config": {"episodes": args.episodes, "seed": args.seed,
                   "shaping": not args.no_shaping, "slip": base.slip,
                   "alpha": agent.alpha, "gamma": agent.gamma},
        "trained_greedy": evaluate(lambda s: agent.act(s, greedy=True)),
        "random_baseline": evaluate(lambda s: rng.randrange(4)),
        "last_100_train": {
            "success_rate": round(statistics.mean(
                e["success"] for e in env.episodes[-100:]), 3),
            "mean_return": round(statistics.mean(
                e["return"] for e in env.episodes[-100:]), 2)},
    }
    os.makedirs("results", exist_ok=True)
    with open("results/metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    agent.save("results/q_table.json")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
