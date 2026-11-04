"""CPU tests for the evaluation scheduling patches in ``ddvla_ppo.libero_speed``.

A stub stands in for RLinf's ``LiberoEnv``: it keeps the same eval reset pool contract
(``_eval_reset_pool``, ``start_idx``, ``_get_ordered_reset_state_ids``, metrics reset to 0 on reset),
so the patches are exercised without MuJoCo.
"""

import sys
import types

import numpy as np
import pytest

NUM_TASKS, TRIALS = 10, 50


class StubVenv:
    def __init__(self, n):
        self.n, self.steps, self.render_calls = n, 0, []

    def step(self, actions, id=None):
        self.steps += 1
        k = self.n if id is None else len(id)
        return [{"o": self.steps}] * k, np.zeros(k), np.zeros(k, dtype=bool), [{}] * k

    def set_camera_rendering(self, enabled, id=None):
        self.render_calls.append(enabled)


class StubEnv:
    is_eval = True

    def __init__(self, num_envs, pool):
        self.num_envs = num_envs
        self.env = StubVenv(num_envs)
        self.cfg = {"num_steps_wait": 10}
        self._eval_reset_pool = np.array(pool)
        self.start_idx = 0
        ids = self._get_ordered_reset_state_ids(num_envs)
        self.task_ids, _ = self._get_task_and_trial_ids_from_reset_state_ids(ids)
        self._elapsed_steps = np.full(num_envs, 7)
        self.current_raw_obs = [{"o": 0}] * num_envs
        self.assigned = list(ids)

    def _get_task_and_trial_ids_from_reset_state_ids(self, ids):
        ids = np.asarray(ids)
        return ids // TRIALS, ids % TRIALS

    def _get_ordered_reset_state_ids(self, n):
        pool = self._eval_reset_pool
        out = np.full(n, -1)
        end = min(self.start_idx + n, len(pool))
        out[: end - self.start_idx] = pool[self.start_idx : end]
        self.start_idx = end
        return out

    def _handle_eval_auto_reset(self, dones, final_obs, infos):
        idx = np.flatnonzero(dones)
        new = self._get_ordered_reset_state_ids(len(idx))
        valid = new >= 0
        tasks, _ = self._get_task_and_trial_ids_from_reset_state_ids(new[valid])
        self.task_ids[idx[valid]] = tasks
        self._elapsed_steps[idx[valid]] = 0
        self.assigned.extend(new[valid])
        return final_obs, infos, None

    def chunk_step(self, chunk_actions):
        obs = None
        for _ in range(chunk_actions.shape[1]):
            obs, *_ = self.env.step(chunk_actions[:, 0])
        return [{"task_descriptions": ["t"] * self.num_envs, "obs": obs}], None, None, None, None

    def reset(self, env_idx=None, reset_state_ids=None):
        for _ in range(self.cfg["num_steps_wait"]):
            self.env.step(np.zeros((self.num_envs, 7)))
        return {}, {}


@pytest.fixture
def patched(monkeypatch):
    fake = types.ModuleType("rlinf.envs.sim.libero.libero_env")
    fake.LiberoEnv = type("LiberoEnv", (StubEnv,), {})
    for name in ("rlinf", "rlinf.envs", "rlinf.envs.sim", "rlinf.envs.sim.libero"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "rlinf.envs.sim.libero.libero_env", fake)
    policy = types.ModuleType("ddvla_ppo.policy")

    class P:
        num_action_chunks, action_dim = 8, 7

        def predict_action_batch(self, env_obs, *a, **k):
            return "forward", {}

    policy.DDVLAForRLActionPrediction = P
    monkeypatch.setitem(sys.modules, "ddvla_ppo.policy", policy)
    from ddvla_ppo import libero_speed

    libero_speed.install_eval_sched()
    libero_speed.install()
    return fake.LiberoEnv, P


def interleaved_pool():
    return [t * TRIALS + trial for trial in range(TRIALS) for t in range(NUM_TASKS)]


def run_to_exhaustion(env, rng):
    while env.start_idx < len(env._eval_reset_pool):
        dones = rng.random(env.num_envs) < 0.3
        env._elapsed_steps[:] = 7
        env._handle_eval_auto_reset(dones, None, {})


def test_task_affinity_keeps_each_state_once_and_avoids_task_switches(patched):
    Env, _ = patched
    rng = np.random.default_rng(0)
    env = Env(24, interleaved_pool())
    switches = 0
    while env.start_idx < len(env._eval_reset_pool):
        dones = rng.random(env.num_envs) < 0.3
        before = env.task_ids.copy()
        env._elapsed_steps[:] = 7
        env._handle_eval_auto_reset(dones, None, {})
        switches += int((env.task_ids != before).sum())
    assert sorted(env.assigned) == sorted(interleaved_pool())
    # Unpatched, the interleaved pool switches task on nearly every reset (426 of 476 resets here).
    assert switches < 100


def test_idle_skip_only_after_pool_used_and_all_envs_done(patched):
    Env, P = patched
    env = Env(4, list(range(6)))
    actions = np.zeros((4, 8, 7))
    env._handle_eval_auto_reset(np.array([True, True, False, False]), None, {})  # pool now used up
    steps = env.env.steps
    env.chunk_step(actions)
    assert env.env.steps == steps + 8  # envs 2, 3 (and the two just reset) still running
    env._elapsed_steps[:] = 7
    env._handle_eval_auto_reset(np.ones(4, dtype=bool), None, {})  # all finish, nothing left
    steps = env.env.steps
    out = env.chunk_step(actions)
    assert env.env.steps == steps  # simulator skipped
    obs = out[0][-1]
    assert obs["task_descriptions"] == ["__ddvla_idle__"] * 4
    actions_out, result = P().predict_action_batch(obs)
    assert tuple(actions_out.shape) == (4, 8, 7) and result == {}
    assert P().predict_action_batch({"task_descriptions": ["pick"]})[0] == "forward"


def test_fast_settle_renders_only_last_wait_step(patched):
    Env, _ = patched
    env = Env(4, list(range(8)))
    env.reset()
    assert env.env.render_calls == [False, True]
    assert env.env.step.__func__ is StubVenv.step  # instance override removed
