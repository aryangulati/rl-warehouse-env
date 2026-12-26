"""Environment contract tests -- the part interviewers actually probe.

Run: python3 -m pytest tests/ -q     (or: python3 tests/test_env.py)
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from warehouse_env import WarehouseEnv              # noqa: E402
from wrappers import PotentialShapingWrapper, SyncVectorEnv  # noqa: E402


def test_reset_step_contract():
    env = WarehouseEnv()
    obs, info = env.reset(seed=1)
    assert 0 <= obs < env.observation_space_n
    obs, r, term, trunc, info = env.step(1)
    assert isinstance(r, float) and isinstance(term, bool)


def test_seed_reproducibility():
    trajectories = []
    for _ in range(2):
        env = WarehouseEnv(slip=0.5)
        obs, _ = env.reset(seed=7)
        traj = [env.step(a)[0] for a in [1, 3, 1, 3, 0, 2, 1, 3]]
        trajectories.append(traj)
    assert trajectories[0] == trajectories[1]


def test_wall_bump_stays_put_and_penalizes():
    env = WarehouseEnv(slip=0.0)
    env.reset(seed=0)
    _, r, _, _, info = env.step(0)          # up into the wall from (0,0)
    assert info["pos"] == (0, 0) and r == -3.0 and "bump" in info["events"]


def test_pickup_then_delivery_terminates():
    env = WarehouseEnv(slip=0.0)
    env.reset(seed=0)
    # BFS-free hand route: right x6 along row 0, down to package (1,6),
    # then down/right to dock (7,7) avoiding shelves/hazards.
    route = [3] * 6 + [1] * 4 + [3] + [1] * 3
    events, terminated = [], False
    for a in route:
        _, _, terminated, _, info = env.step(a)
        events += info["events"]
    assert "pickup" in events and "delivered" in events and terminated


def test_truncation_is_not_termination():
    env = WarehouseEnv(slip=0.0, max_steps=3)
    env.reset(seed=0)
    for _ in range(3):
        _, _, term, trunc, _ = env.step(2)  # bump left wall forever
    assert trunc and not term


def test_shaping_wrapper_preserves_raw_reward():
    env = PotentialShapingWrapper(WarehouseEnv(slip=0.0))
    env.reset(seed=0)
    _, shaped, _, _, info = env.step(3)
    assert info["raw_reward"] == -1.0 and shaped != info["raw_reward"]


def test_vector_env_auto_resets():
    venv = SyncVectorEnv(4, slip=0.0, max_steps=2)
    assert len(venv.reset(seed=0)) == 4
    venv.step([3, 3, 3, 3])
    results = venv.step([3, 3, 3, 3])       # hits truncation -> auto-reset
    assert all(trunc for _, _, _, trunc, _ in results)


if __name__ == "__main__":
    for name, fn in sorted(dict(globals()).items()):
        if name.startswith("test_"):
            fn()
            print(f"PASS {name}")
