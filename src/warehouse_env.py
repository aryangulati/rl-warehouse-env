"""WarehouseBot-v0: a custom RL environment built from scratch.

No Gymnasium dependency, but the API mirrors Gymnasium exactly:
    obs, info = env.reset(seed=42)
    obs, reward, terminated, truncated, info = env.step(action)

MDP design (the environment-engineering decisions):
  State/obs : (row, col, has_package)          -> 8*8*2 = 128 states
  Actions   : 0=up, 1=down, 2=left, 3=right    -> Discrete(4)
  Dynamics  : deterministic moves, shelves/walls block, optional
              stochastic "slip" (intended action succeeds w.p. 1-slip,
              otherwise a random perpendicular move) to model floor friction.
  Reward    : -1/step (efficiency), -3 wall bump, -8 hazard (spill zone),
              +20 pickup, +50 delivery (terminal). Optional potential-based
              shaping (see wrappers.py) that provably preserves the optimal
              policy (Ng et al., 1999).
  Episode   : terminates on delivery, truncates at max_steps (time limit is
              truncation, NOT termination -- bootstrapping must differ).
"""
from __future__ import annotations

import random
from dataclasses import dataclass


@dataclass(frozen=True)
class Discrete:
    n: int

    def sample(self, rng: random.Random) -> int:
        return rng.randrange(self.n)

    def contains(self, x) -> bool:
        return isinstance(x, int) and 0 <= x < self.n


class WarehouseEnv:
    metadata = {"render_modes": ["ansi"]}

    SIZE = 8
    START = (0, 0)
    PACKAGE = (1, 6)
    DOCK = (7, 7)
    SHELVES = frozenset({(1, 2), (1, 3), (3, 1), (3, 4), (3, 5),
                         (5, 2), (5, 6), (6, 4)})
    HAZARDS = frozenset({(4, 3), (6, 1)})          # spill zones
    ACTIONS = ((-1, 0), (1, 0), (0, -1), (0, 1))   # up, down, left, right
    ACTION_NAMES = ("up", "down", "left", "right")

    def __init__(self, slip: float = 0.10, max_steps: int = 80):
        assert 0.0 <= slip < 1.0
        self.slip = slip
        self.max_steps = max_steps
        self.action_space = Discrete(4)
        self.observation_space_n = self.SIZE * self.SIZE * 2
        self._rng = random.Random()
        self._pos = self.START
        self._has_package = False
        self._steps = 0

    # -- state encoding: tabular agents need a flat index -------------------
    def encode(self, pos=None, has_package=None) -> int:
        r, c = self._pos if pos is None else pos
        hp = self._has_package if has_package is None else has_package
        return (r * self.SIZE + c) * 2 + int(hp)

    def decode(self, state: int):
        hp = bool(state % 2)
        cell = state // 2
        return (cell // self.SIZE, cell % self.SIZE), hp

    @property
    def state(self) -> int:
        return self.encode()

    # -- Gymnasium-style API -------------------------------------------------
    def reset(self, seed: int | None = None):
        if seed is not None:
            self._rng.seed(seed)          # reproducible dynamics
        self._pos, self._has_package, self._steps = self.START, False, 0
        return self.state, {"pos": self._pos, "has_package": False}

    def step(self, action: int):
        assert self.action_space.contains(action), f"invalid action {action}"
        self._steps += 1

        executed = action
        if self._rng.random() < self.slip:  # stochastic dynamics
            perpendicular = (2, 3) if action in (0, 1) else (0, 1)
            executed = self._rng.choice(perpendicular)

        dr, dc = self.ACTIONS[executed]
        nxt = (self._pos[0] + dr, self._pos[1] + dc)
        reward, events = -1.0, []

        if not (0 <= nxt[0] < self.SIZE and 0 <= nxt[1] < self.SIZE) \
                or nxt in self.SHELVES:
            reward -= 2.0                  # total -3 for a bump; stay put
            events.append("bump")
        else:
            self._pos = nxt

        if self._pos in self.HAZARDS:
            reward -= 8.0
            events.append("hazard")

        if not self._has_package and self._pos == self.PACKAGE:
            self._has_package = True
            reward += 20.0
            events.append("pickup")

        terminated = self._has_package and self._pos == self.DOCK
        if terminated:
            reward += 50.0
            events.append("delivered")

        truncated = not terminated and self._steps >= self.max_steps
        info = {"pos": self._pos, "has_package": self._has_package,
                "steps": self._steps, "events": events,
                "executed_action": executed, "slipped": executed != action}
        return self.state, reward, terminated, truncated, info

    def render(self) -> str:
        rows = []
        for r in range(self.SIZE):
            row = ""
            for c in range(self.SIZE):
                cell = (r, c)
                if cell == self._pos:
                    row += "R" if not self._has_package else "B"  # robot / carrying
                elif cell in self.SHELVES:
                    row += "#"
                elif cell in self.HAZARDS:
                    row += "!"
                elif cell == self.PACKAGE and not self._has_package:
                    row += "P"
                elif cell == self.DOCK:
                    row += "D"
                else:
                    row += "."
            rows.append(row)
        return "\n".join(rows)
