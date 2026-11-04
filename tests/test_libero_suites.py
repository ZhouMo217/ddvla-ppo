"""CPU tests for joint four-suite training helpers (``ddvla_ppo.libero_suites`` and per-task normalization)."""

import sys
import types

import numpy as np
import pytest
import torch

pytest.importorskip("libero")

from ddvla_ppo import libero_suites  # noqa: E402
from ddvla_ppo.libero_suites import LIBERO_130_TASK_IDS, SUITES, suite_of_instruction, suite_of_task_name  # noqa: E402

LIMITS = {"libero_spatial": 256, "libero_object": 320, "libero_goal": 320, "libero_10": 512}


def test_libero_130_filter_selects_exactly_our_40_tasks_in_suite_order():
    sys.path.insert(0, "RLinf")
    from rlinf.envs.sim.libero.utils import get_benchmark_overridden

    bench = get_benchmark_overridden("libero_130")()
    picked = [bench.get_task(i) for i in LIBERO_130_TASK_IDS]
    assert [suite_of_task_name(t.name) for t in picked] == [s for s in SUITES for _ in range(10)]
    assert all(len(bench.get_task_init_states(i)) == 50 for i in LIBERO_130_TASK_IDS)


def test_suite_of_instruction_matches_policy_prompt_form():
    from libero.libero import benchmark

    for suite in SUITES:
        for task in benchmark.task_maps[suite].values():
            # RLinf passes task.language; the policy lower-cases it into the prompt.
            assert suite_of_instruction(task.language) == suite
            assert suite_of_instruction(f"  {task.language.upper()} ") == suite


class StubEnv:
    auto_reset = False

    def __init__(self, task_ids):
        from libero.libero import benchmark

        names = [t.name for s in SUITES for t in benchmark.task_maps[s].values()]
        self.task_suite = types.SimpleNamespace(get_task=lambda i: types.SimpleNamespace(name=names[i]))
        self.task_ids = np.array(task_ids)
        self.num_envs = len(task_ids)
        self.cfg = {"max_episode_steps": 512, "max_episode_steps_by_suite": LIMITS}
        self.elapsed_steps = np.zeros(self.num_envs, dtype=np.int32)

    def step(self, actions=None, auto_reset=True, _skip_obs_wrap=False):
        self.elapsed_steps += 1
        trunc = torch.as_tensor(self.elapsed_steps >= self.cfg["max_episode_steps"])
        return None, None, torch.zeros(self.num_envs, dtype=torch.bool), trunc, {}


class Cfg(dict):
    get = dict.get

    def __getattr__(self, k):
        return self[k]


@pytest.fixture
def suite_env(monkeypatch):
    fake = types.ModuleType("rlinf.envs.sim.libero.libero_env")
    fake.LiberoEnv = type("LiberoEnv", (StubEnv,), {})
    monkeypatch.setitem(sys.modules, "rlinf.envs.sim.libero.libero_env", fake)
    libero_suites.install_suite_limits()
    return fake.LiberoEnv


def test_per_suite_truncation(suite_env):
    # One env per suite: indices into our 40-task list (spatial, object, goal, long).
    env = suite_env([0, 10, 20, 30])
    env.cfg = Cfg(env.cfg)
    first = {}
    for t in range(1, 513):
        _, _, _, trunc, _ = env.step(None, auto_reset=False)
        for i in np.flatnonzero(trunc.numpy()):
            first.setdefault(i, t)
    assert first == {0: 256, 1: 320, 2: 320, 3: 512}


def test_max_episode_steps_must_be_largest_limit(suite_env):
    env = suite_env([0])
    env.cfg = Cfg({**env.cfg, "max_episode_steps": 320})
    with pytest.raises(AssertionError, match="largest per-suite limit"):
        env.step(None, auto_reset=False)


def test_per_task_unnormalization_matches_single_suite_path():
    pytest.importorskip("prismatic")
    from libero.libero import benchmark

    from ddvla_ppo.policy import DDVLAForRLActionPrediction as P

    rng = np.random.default_rng(0)
    stats = {}
    for s in SUITES:
        lo = rng.uniform(-1, 0, 7)
        stats[f"{s}_no_noops"] = {"action": {"q01": lo, "q99": lo + rng.uniform(0.5, 2, 7), "mask": [True] * 6 + [False]}}

    class Fake:
        vocab_size, action_dim, num_action_chunks = 32000, 7, 8
        bin_centers = np.linspace(-1, 1, 256)
        norm_stats = stats
        _group_by_unnorm_key = P._group_by_unnorm_key
        _tokens_to_env_actions = P._tokens_to_env_actions

        def __init__(self, by_task, key=None):
            self._unnorm_by_task, self.unnorm_key = by_task, key

        def _unnormalize_actions(self, normalized, unnorm_key):
            st = self.norm_stats[unnorm_key]["action"]
            lo, hi, m = np.asarray(st["q01"]), np.asarray(st["q99"]), np.asarray(st["mask"])
            return np.where(m, 0.5 * (normalized + 1) * (hi - lo) + lo, normalized)

    langs = [list(benchmark.task_maps[s].values())[0].language for s in SUITES]
    order = [3, 0, 2, 1, 0, 3]
    tokens = torch.as_tensor(rng.integers(32000 - 256, 32000, (len(order), 56)))
    joint = Fake(True)._tokens_to_env_actions(tokens, [langs[i] for i in order])
    for row, i in enumerate(order):
        single = Fake(False, f"{SUITES[i]}_no_noops")._tokens_to_env_actions(tokens[row : row + 1])
        assert torch.equal(joint[row : row + 1], single)
