"""Training-speed patches for RLinf embodied PPO on LIBERO (each enabled by its own environment variable).

Measured on the 8-GPU Spatial run (one epoch = 512 episodes, ~945 s): rollout 485 s (of which the per-rollout-epoch
reset ``env/bootstrap_step`` is 200 s), training 418 s, weight sync 43 s.

``DDVLA_PARALLEL_RECONF=1`` -- parallel env rebuild.
    In training every reset rebuilds all of a worker's MuJoCo envs (``LiberoEnv._reconfigure``), and
    ``ReconfigureSubprocEnv.reconfigure_env_fns`` does it one subprocess at a time (send, wait, next). We send the
    rebuild command to all subprocesses first and then collect the replies. Same envs, same order of operations
    inside each subprocess; only the waiting overlaps.

``DDVLA_TRAIN_IDLE_SKIP=1`` -- skip finished training rollouts.
    With ``auto_reset: False`` an env whose episode ended keeps stepping, rendering and running the policy until
    ``max_steps_per_rollout_epoch``; all those slots are loss-masked. Once *every* env of a worker has finished,
    we skip the simulator (return the last observation, success status unchanged so the relative reward is 0)
    and the policy forward (reuse the worker's previous policy output, zero actions). Only loss-masked slots are
    affected; their content never reaches the loss.

``DDVLA_COMPACT_TRAIN=1`` -- train only on valid slots.
    RLinf trains on every slot of the rollout, ~55% of which are loss-masked on Spatial (after success). Their
    loss terms are exactly zero (``masked_mean_ratio`` multiplies by the mask and divides by the micro-batch
    size, a constant), so we drop them before the mini-batch split, padding each rank with masked slots to a
    common size (FSDP needs the same number of micro-batches on every rank). The number of optimizer steps and
    the micro-batch size are unchanged, and the loss of each micro-batch is rescaled so the gradient of a
    mini-batch is still sum(valid terms) / (micro_batch_size * original micro-batches per mini-batch), i.e. the
    same normalization as without compaction. Which valid slots share a mini-batch is a different random split.
"""

import math
import os

import numpy as np

IDLE_TASK = "__ddvla_train_idle__"
LOSS_METRICS = ("actor/policy_loss", "actor/policy_loss_abs", "actor/total_loss", "critic/value_loss")


# ---------------------------------------------------------------------------------------------------------------
# Parallel env rebuild
# ---------------------------------------------------------------------------------------------------------------
def install_parallel_reconfigure() -> None:
    from rlinf.envs.sim.libero.venv import ReconfigureSubprocEnv

    if getattr(ReconfigureSubprocEnv, "_ddvla_parallel_reconf", False):
        return

    def reconfigure_env_fns(self, env_fns, id=None):
        self._assert_is_not_closed()
        id = self._wrap_id(id)
        if self.is_async:
            self._assert_id(id)
        for j, i in enumerate(id):
            self.workers[i].parent_remote.send(["reconfigure", env_fns[j]])
        for i in id:
            self.workers[i].parent_remote.recv()

    ReconfigureSubprocEnv.reconfigure_env_fns = reconfigure_env_fns
    ReconfigureSubprocEnv._ddvla_parallel_reconf = True


# ---------------------------------------------------------------------------------------------------------------
# Idle skip for finished training rollouts
# ---------------------------------------------------------------------------------------------------------------
def install_train_idle_skip() -> None:
    import rlinf.envs.sim.libero.libero_env as libero_env

    Env = libero_env.LiberoEnv
    if getattr(Env, "_ddvla_train_idle_skip", False):
        return
    orig_reset = Env.reset
    orig_chunk_step = Env.chunk_step

    def reset(self, env_idx=None, reset_state_ids=None):
        out = orig_reset(self, env_idx=env_idx, reset_state_ids=reset_state_ids)
        finished = getattr(self, "_ddvla_finished", None)
        if finished is None or len(finished) != self.num_envs:
            finished = self._ddvla_finished = np.zeros(self.num_envs, dtype=bool)
        finished[np.arange(self.num_envs) if env_idx is None else np.asarray(env_idx)] = False
        return out

    def chunk_step(self, chunk_actions):
        finished = getattr(self, "_ddvla_finished", None)
        skip = (not self.is_eval) and (not self.auto_reset) and finished is not None and bool(finished.all())
        if not skip:
            out = orig_chunk_step(self, chunk_actions)
            if not self.is_eval and finished is not None:
                _obs, _rew, terms, truncs, _infos = out
                finished |= (terms.any(dim=1) | truncs.any(dim=1)).cpu().numpy().astype(bool)
            return out

        venv = self.env
        n = self.num_envs
        # Keep each env's success status: with the relative reward this gives reward 0, as for a finished env
        # that stays successful.
        status = np.asarray(self.success_once, dtype=bool).copy()

        def fake_step(actions, id=None):
            return list(self.current_raw_obs), np.zeros(n), status.copy(), [{} for _ in range(n)]

        venv.step = fake_step
        venv.set_camera_rendering = lambda enabled, id=None: None
        try:
            out = orig_chunk_step(self, chunk_actions)
        finally:
            del venv.step, venv.set_camera_rendering
        obs_list = out[0]
        if isinstance(obs_list, (list, tuple)) and obs_list and isinstance(obs_list[-1], dict):
            obs_list[-1]["task_descriptions"] = [IDLE_TASK] * n
        self._ddvla_idle_chunks = getattr(self, "_ddvla_idle_chunks", 0) + 1
        return out

    Env.reset = reset
    Env.chunk_step = chunk_step
    Env._ddvla_train_idle_skip = True

    # Evaluation processes have their own idle handling (libero_speed.install_eval_sched).
    if os.environ.get("DDVLA_EVAL_FAST_SCHED") == "1":
        return

    from ddvla_ppo.policy import DDVLAForRLActionPrediction as P

    orig_predict = P.predict_action_batch

    def predict(self, env_obs, *args, **kwargs):
        tasks = env_obs.get("task_descriptions")
        cached = getattr(self, "_ddvla_last_predict", None)
        if cached is not None and tasks is not None and len(tasks) and all(t == IDLE_TASK for t in tasks):
            import torch

            actions, result = cached
            if actions.shape[0] == len(tasks):
                return torch.zeros_like(actions), _clone(result)
        actions, result = orig_predict(self, env_obs, *args, **kwargs)
        self._ddvla_last_predict = (actions, result)
        return actions, result

    P.predict_action_batch = predict


def _clone(x):
    import torch

    if isinstance(x, torch.Tensor):
        return x.clone()
    if isinstance(x, dict):
        return {k: _clone(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(_clone(v) for v in x)
    return x


# ---------------------------------------------------------------------------------------------------------------
# Compacted training batch
# ---------------------------------------------------------------------------------------------------------------
def compact_indices(valid: np.ndarray, target: int, rng: np.random.Generator) -> np.ndarray:
    """Indices of all valid slots plus the first ``target - n_valid`` masked slots, randomly permuted."""
    valid = np.asarray(valid, dtype=bool)
    v = np.flatnonzero(valid)
    m = np.flatnonzero(~valid)
    pad = target - len(v)
    if pad < 0 or pad > len(m):
        raise ValueError(f"cannot compact {len(valid)} slots with {len(v)} valid to {target}")
    idx = np.concatenate([v, m[:pad]])
    return idx[rng.permutation(len(idx))]


def compact_plan(max_valid: int, n_slots: int, num_minibatches: int, micro_batch_size: int) -> int:
    """Micro-batches per mini-batch after compaction (at least 1, at most the original count)."""
    orig = n_slots // num_minibatches // micro_batch_size
    m = math.ceil(max_valid / (num_minibatches * micro_batch_size))
    return int(min(max(m, 1), orig))


def _index_nested(d, idx):
    import torch

    out = {}
    for k, v in d.items():
        if isinstance(v, torch.Tensor):
            out[k] = v[idx]
        elif isinstance(v, dict):
            out[k] = _index_nested(v, idx)
        else:
            out[k] = v
    return out


def _globals_using(fn, name: str, depth: int = 12):
    """Globals dict of the function in ``fn``'s wrapper chain whose code reads global ``name``.

    The actor class reaches Ray workers pickled by value, so the original method's globals are a copy rather than
    its module's ``__dict__``; patching the module attribute would not reach it.
    """
    seen = set()
    stack = [fn]
    while stack and depth > 0:
        f = stack.pop()
        if id(f) in seen or not hasattr(f, "__code__"):
            continue
        seen.add(id(f))
        depth -= 1
        if name in f.__code__.co_names and name in f.__globals__:
            return f.__globals__
        if getattr(f, "__wrapped__", None) is not None:
            stack.append(f.__wrapped__)
        for cell in f.__closure__ or ():
            try:
                v = cell.cell_contents
            except ValueError:
                continue
            if callable(v) and hasattr(v, "__code__"):
                stack.append(v)
    raise RuntimeError(f"no function in the run_training chain reads global {name!r}")


def install_compact_train() -> None:
    import torch
    from omegaconf import open_dict, read_write
    from rlinf.workers.actor import embodied_fsdp_actor_worker as W

    Actor = W.EmbodiedFSDPActor
    if getattr(Actor, "_ddvla_compact_train", False):
        return
    orig_run = Actor.run_training

    def set_gbs(cfg_actor, value):
        with read_write(cfg_actor), open_dict(cfg_actor):
            cfg_actor.global_batch_size = value

    def run_training(self, *args, **kwargs):
        g = _globals_using(orig_run, "process_nested_dict_for_train")
        orig_process = g["process_nested_dict_for_train"]
        cfg_actor = self.cfg.actor
        world = self._world_size
        mbs = int(cfg_actor.micro_batch_size)
        orig_gbs = int(cfg_actor.global_batch_size)
        orig_ga = int(self.gradient_accumulation)
        state = {}

        # run_training flattens and shuffles the rollout with process_nested_dict_for_train, then reads
        # cfg.actor.global_batch_size for the mini-batch split and self.gradient_accumulation for is_last (gradient
        # sync on the last micro-batch of a mini-batch) and the loss divisor. We compact right after the flatten and
        # set both to the compacted sizes; the loss is rescaled through the grad scaler (see module docstring).
        def process(nested_dict, shuffle_id):
            out = orig_process(nested_dict, shuffle_id)
            mask = out.get("loss_mask")
            per_rank = orig_gbs // world
            if mask is None or int(mask.shape[0]) % per_rank:
                return out
            n = int(mask.shape[0])
            num_mb = n // per_rank
            valid = mask.reshape(n, -1).bool().any(dim=1).cpu().numpy()
            t = torch.tensor([int(valid.sum())], device=self.device, dtype=torch.int64)
            torch.distributed.all_reduce(t, op=torch.distributed.ReduceOp.MAX)
            m = compact_plan(int(t.item()), n, num_mb, mbs)
            target = num_mb * m * mbs
            seed = int(cfg_actor.seed) + 7919 * int(self._rank) + 104729 * int(getattr(self, "version", 0) or 0)
            idx = torch.from_numpy(compact_indices(valid, target, np.random.default_rng(seed)))
            state.update(m=m, n=n, target=target)
            set_gbs(cfg_actor, m * mbs * world)
            self.gradient_accumulation = m
            return _index_nested(out, idx)

        scaler = self.grad_scaler
        orig_scale = scaler.scale

        def scale(loss):
            if "m" in state:
                loss = loss * (state["m"] / orig_ga)
            return orig_scale(loss)

        g["process_nested_dict_for_train"] = process
        scaler.scale = scale
        try:
            metrics = orig_run(self, *args, **kwargs)
        finally:
            g["process_nested_dict_for_train"] = orig_process
            del scaler.scale  # back to the class method
            set_gbs(cfg_actor, orig_gbs)
            self.gradient_accumulation = orig_ga
        if isinstance(metrics, dict) and "m" in state:
            # Loss metrics are means of per-micro-batch losses; rescale to the uncompacted micro-batch count so
            # curves stay comparable. Ratio, clip and KL metrics are masked means and need no change.
            for k in LOSS_METRICS:
                if k in metrics:
                    metrics[k] = metrics[k] * state["m"] / orig_ga
            metrics["actor/compact_micro_batches"] = float(state["m"])
            metrics["actor/compact_fraction"] = state["target"] / state["n"]
        return metrics

    Actor.run_training = run_training
    Actor._ddvla_compact_train = True
