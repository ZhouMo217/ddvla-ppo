"""Faster LIBERO resets for evaluation/rollout (enabled when ``DDVLA_FAST_SETTLE=1``).

After placing an initial state, RLinf's ``LiberoEnv.reset`` runs ``num_steps_wait`` settling steps
(LIBERO's dummy actions) and renders both cameras on every one of them, although only the last
observation is used. Rendering is ~95% of a step with OSMesa (~270 of 285 ms), so we switch camera
rendering off for the reset envs during settling and back on for the last step. Physics and the
returned observation are unchanged.
"""


def install() -> None:
    import rlinf.envs.sim.libero.libero_env as libero_env

    Env = libero_env.LiberoEnv
    if getattr(Env, "_ddvla_fast_settle", False):
        return
    orig_reset = Env.reset

    def reset(self, env_idx=None, reset_state_ids=None):
        n = int(self.cfg.get("num_steps_wait", 15))
        venv = self.env
        if n <= 1 or not hasattr(venv, "set_camera_rendering"):
            return orig_reset(self, env_idx=env_idx, reset_state_ids=reset_state_ids)
        orig_step = venv.step
        calls = [0]

        def step(actions, id=None):
            if calls[0] == 0:
                venv.set_camera_rendering(False, id)
            if calls[0] == n - 1:
                venv.set_camera_rendering(True, id)
            calls[0] += 1
            return orig_step(actions, id)

        venv.step = step
        try:
            return orig_reset(self, env_idx=env_idx, reset_state_ids=reset_state_ids)
        finally:
            del venv.step  # back to the class method
            if 0 < calls[0] < n:
                venv.set_camera_rendering(True)

    Env.reset = reset
    Env._ddvla_fast_settle = True


# ---------------------------------------------------------------------------------------------------------
# Evaluation scheduling (enabled when ``DDVLA_EVAL_FAST_SCHED=1``).
#
# 1. Task affinity. RLinf hands the next initial state of the worker's pool to whichever env finished,
#    and the pool is interleaved over tasks, so nearly every auto-reset changes the env's task and
#    rebuilds the MuJoCo env (2-4 s, during which the worker's other envs wait). We only permute the
#    *remaining* pool so that each finished env gets a state of its current task when one is left; the
#    set of evaluated states is unchanged (each exactly once).
# 2. Idle skip. Once a worker's pool is used up and all its envs finished, RLinf still steps and renders
#    them until ``max_steps_per_rollout_epoch`` and runs the policy on them. We then skip the simulator
#    (return the last observation, no reward, not done) and tag the observation so the policy returns
#    zero actions without a forward pass. Recorded episodes are unaffected: no env is running.
# ---------------------------------------------------------------------------------------------------------

IDLE_TASK = "__ddvla_idle__"


def install_eval_sched() -> None:
    import numpy as np
    import rlinf.envs.sim.libero.libero_env as libero_env

    Env = libero_env.LiberoEnv
    if getattr(Env, "_ddvla_eval_sched", False):
        return
    orig_auto_reset = Env._handle_eval_auto_reset
    orig_chunk_step = Env.chunk_step

    def auto_reset(self, dones, final_obs, infos):
        env_idx = np.flatnonzero(np.asarray(dones))
        pool, s = self._eval_reset_pool, self.start_idx
        if len(env_idx) and s < len(pool):
            rest = pool[s:].copy()
            rest_tasks, _ = self._get_task_and_trial_ids_from_reset_state_ids(rest)
            free = np.ones(len(rest), dtype=bool)
            order = []
            for e in env_idx[: len(rest)]:
                same = np.flatnonzero(free & (rest_tasks == self.task_ids[e]))
                j = same[0] if len(same) else np.flatnonzero(free)[0]
                free[j] = False
                order.append(j)
            order.extend(np.flatnonzero(free))
            pool[s:] = rest[order]
        out = orig_auto_reset(self, dones, final_obs, infos)
        idle = getattr(self, "_ddvla_idle_mask", None)
        if idle is None:
            idle = self._ddvla_idle_mask = np.zeros(self.num_envs, dtype=bool)
        # Envs given a new initial state had their metrics reset (elapsed steps 0); the rest have none left.
        idle[env_idx[self._elapsed_steps[env_idx] != 0]] = True
        return out

    def chunk_step(self, chunk_actions):
        idle = getattr(self, "_ddvla_idle_mask", None)
        all_idle = (
            self.is_eval
            and idle is not None
            and idle.all()
            and self.start_idx >= len(self._eval_reset_pool)
        )
        if not all_idle:
            return orig_chunk_step(self, chunk_actions)
        venv = self.env
        n = self.num_envs

        def fake_step(actions, id=None):
            return list(self.current_raw_obs), np.zeros(n), np.zeros(n, dtype=bool), [{} for _ in range(n)]

        venv.step = fake_step
        venv.set_camera_rendering = lambda enabled, id=None: None
        try:
            out = orig_chunk_step(self, chunk_actions)
        finally:
            del venv.step, venv.set_camera_rendering
        obs_list = out[0]
        if isinstance(obs_list, (list, tuple)) and obs_list and isinstance(obs_list[-1], dict):
            obs_list[-1]["task_descriptions"] = [IDLE_TASK] * n
        return out

    Env._handle_eval_auto_reset = auto_reset
    Env.chunk_step = chunk_step
    Env._ddvla_eval_sched = True

    from ddvla_ppo.policy import DDVLAForRLActionPrediction as P

    orig_predict = P.predict_action_batch

    def predict(self, env_obs, *args, **kwargs):
        tasks = env_obs.get("task_descriptions")
        if tasks is not None and len(tasks) and all(t == IDLE_TASK for t in tasks):
            import torch

            return torch.zeros(len(tasks), self.num_action_chunks, self.action_dim), {}
        return orig_predict(self, env_obs, *args, **kwargs)

    P.predict_action_batch = predict
