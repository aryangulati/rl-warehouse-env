"""Tabular Q-learning from scratch (no RL libraries).

Q(s,a) <- Q(s,a) + alpha * [ r + gamma * max_a' Q(s',a') * (1-terminated)
                             - Q(s,a) ]

Note the bootstrap mask: on *termination* (delivery) there is no future
value; on *truncation* (time limit) we still bootstrap, because the task
did not actually end -- a classic environment/agent interface bug.
"""
from __future__ import annotations

import json
import random


class QLearningAgent:
    def __init__(self, n_states: int, n_actions: int = 4, alpha: float = 0.15,
                 gamma: float = 0.97, epsilon: float = 1.0,
                 epsilon_min: float = 0.02, epsilon_decay: float = 0.995,
                 seed: int = 0):
        self.q = [[0.0] * n_actions for _ in range(n_states)]
        self.alpha, self.gamma = alpha, gamma
        self.epsilon, self.epsilon_min = epsilon, epsilon_min
        self.epsilon_decay = epsilon_decay
        self.rng = random.Random(seed)

    def act(self, state: int, greedy: bool = False) -> int:
        if not greedy and self.rng.random() < self.epsilon:
            return self.rng.randrange(len(self.q[state]))
        best = max(self.q[state])
        return self.rng.choice([a for a, v in enumerate(self.q[state])
                                 if v == best])  # random tie-break

    def update(self, s, a, r, s_next, terminated: bool) -> float:
        target = r if terminated else r + self.gamma * max(self.q[s_next])
        td_error = target - self.q[s][a]
        self.q[s][a] += self.alpha * td_error
        return td_error

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def save(self, path: str):
        with open(path, "w") as f:
            json.dump({"q_table": self.q}, f)

    @classmethod
    def load(cls, path: str) -> "QLearningAgent":
        with open(path) as f:
            q = json.load(f)["q_table"]
        agent = cls(len(q), len(q[0]), epsilon=0.0)
        agent.q = q
        return agent
