"""Environment wrappers: composable layers around the core MDP.

This is where environment engineering lives in production RL stacks --
the core dynamics stay untouched while logging, shaping, and batching
are added as wrappers (same pattern as Gymnasium wrappers).
"""
from __future__ import annotations

from warehouse_env import WarehouseEnv


class PotentialShapingWrapper:
    """Potential-based reward shaping: F = gamma*Phi(s') - Phi(s).

    Phi(s) = -Manhattan distance to the current target (package, then dock).
    Guaranteed not to change the optimal policy, but turns a sparse
    +20/+50 signal into a dense learning signal.
    """

    def __init__(self, env: WarehouseEnv, scale: float = 0.5, gamma: float = 0.97):
        self.env, self.scale, self.gamma = env, scale, gamma
        self.action_space = env.action_space
        self.observation_space_n = env.observation_space_n

    def _potential(self) -> float:
        target = self.env.DOCK if self.env._has_package else self.env.PACKAGE
        r, c = self.env._pos
        return -self.scale * (abs(r - target[0]) + abs(c - target[1]))

    def reset(self, seed=None):
        obs, info = self.env.reset(seed=seed)
        self._phi = self._potential()
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        phi_next = 0.0 if terminated else self._potential()
        shaped = reward + self.gamma * phi_next - self._phi
        self._phi = phi_next
        info = {**info, "raw_reward": reward}
        return obs, shaped, terminated, truncated, info

    def render(self):
        return self.env.render()


class MonitorWrapper:
    """Records episode return/length/success without touching rewards."""

    def __init__(self, env):
        self.env = env
        self.action_space = env.action_space
        self.observation_space_n = env.observation_space_n
        self.episodes = []

    def reset(self, seed=None):
        self._ret, self._len = 0.0, 0
        return self.env.reset(seed=seed)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self._ret += info.get("raw_reward", reward)
        self._len += 1
        if terminated or truncated:
            self.episodes.append({"return": self._ret, "length": self._len,
                                  "success": bool(terminated)})
        return obs, reward, terminated, truncated, info

    def render(self):
        return self.env.render()


class SyncVectorEnv:
    """Run N copies of the env in lockstep (auto-reset on done).

    The throughput trick behind every serious RL training stack:
    collect experience from many environments per step.
    """

    def __init__(self, n: int, **env_kwargs):
        self.envs = [WarehouseEnv(**env_kwargs) for _ in range(n)]

    def reset(self, seed: int = 0):
        return [env.reset(seed=seed + i)[0] for i, env in enumerate(self.envs)]

    def step(self, actions):
        results = []
        for env, action in zip(self.envs, actions):
            obs, r, term, trunc, info = env.step(action)
            if term or trunc:
                info = {**info, "final_obs": obs}
                obs, _ = env.reset()       # auto-reset, Gymnasium-style
            results.append((obs, r, term, trunc, info))
        return results
