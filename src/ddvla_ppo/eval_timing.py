"""Per-chunk timing of LIBERO evaluation (enabled when ``DDVLA_EVAL_TIMING_DIR`` is set).

Each env worker process appends one JSON line per evaluation chunk to
``<DDVLA_EVAL_TIMING_DIR>/timing-<pid>.jsonl``:

- ``wait``: seconds the env worker waited for the policy's actions (inference + transfer + the rollout
  worker waiting on other env workers);
- ``step``: seconds in ``LiberoEnv.chunk_step`` excluding auto-reset (physics + the last-step render);
- ``reset``: seconds in eval auto-reset (settling steps with rendering, reconfiguring envs on task change);
- ``n_done``: envs whose episode ended in this chunk; ``n_reset``: envs given a new initial state;
- ``n_idle``: envs with no initial state left (stepping for nothing).

``python -m ddvla_ppo.eval_timing <dir>`` summarizes.
"""

import json
import os
import sys
import time

import numpy as np


def install() -> None:
    import rlinf.envs.sim.libero.libero_env as libero_env
    from rlinf.workers.env import env_worker

    if getattr(libero_env, "_ddvla_timing", False):
        return
    out_dir = os.environ["DDVLA_EVAL_TIMING_DIR"]
    os.makedirs(out_dir, exist_ok=True)
    state = {"wait": 0.0, "chunk": 0}

    Env = libero_env.LiberoEnv
    orig_reset = Env._handle_eval_auto_reset

    def timed_reset(self, dones, final_obs, infos):
        t = time.perf_counter()
        before = self.start_idx
        out = orig_reset(self, dones, final_obs, infos)
        # Accumulate on the env object: the EnvWorker patch may come from the driver with its own closure.
        self._ddvla_reset_time = getattr(self, "_ddvla_reset_time", 0.0) + time.perf_counter() - t
        done_idx = np.flatnonzero(np.asarray(dones))
        if not hasattr(self, "_ddvla_idle_mask"):
            self._ddvla_idle_mask = np.zeros(self.num_envs, dtype=bool)
        # Envs given a new initial state had their metrics reset (elapsed steps 0); the rest stay idle.
        reset_now = self._elapsed_steps[done_idx] == 0
        newly_done = done_idx[~self._ddvla_idle_mask[done_idx]]
        self._ddvla_idle_mask[done_idx[~reset_now]] = True
        self._ddvla_n_done = getattr(self, "_ddvla_n_done", 0) + len(newly_done)
        self._ddvla_n_reset = getattr(self, "_ddvla_n_reset", 0) + int(self.start_idx - before)
        self._ddvla_idle = int(self._ddvla_idle_mask.sum())
        return out

    Env._handle_eval_auto_reset = timed_reset

    W = env_worker.EnvWorker
    orig_recv = W.recv_from
    orig_eval_step = W.env_evaluate_step

    def timed_recv(self, *args, **kwargs):
        t = time.perf_counter()
        out = orig_recv(self, *args, **kwargs)
        if kwargs.get("tag") == "eval_rollout_results":
            state["wait"] += time.perf_counter() - t
        return out

    def timed_eval_step(self, raw_actions, stage_id):
        env = self.eval_env_list[stage_id]
        env._ddvla_reset_time, env._ddvla_n_done, env._ddvla_n_reset = 0.0, 0, 0
        t = time.perf_counter()
        out = orig_eval_step(self, raw_actions, stage_id)
        total = time.perf_counter() - t
        reset_time = env._ddvla_reset_time
        row = {
            "pid": os.getpid(),
            "chunk": state["chunk"],
            "t": time.time(),
            "wait": round(state["wait"], 4),
            "step": round(total - reset_time, 4),
            "reset": round(reset_time, 4),
            "n_done": env._ddvla_n_done,
            "n_reset": env._ddvla_n_reset,
            "n_idle": int(getattr(env, "_ddvla_idle", 0)),
            "num_envs": int(env.num_envs),
        }
        # Path at write time: Ray may ship this patched class from the driver, so install-time pid is wrong.
        with open(os.path.join(out_dir, f"timing-{os.getpid()}.jsonl"), "a") as f:
            f.write(json.dumps(row) + "\n")
        state["wait"] = 0.0
        state["chunk"] += 1
        return out

    W.recv_from = timed_recv
    W.env_evaluate_step = timed_eval_step
    libero_env._ddvla_timing = True
    _install_policy_timing(out_dir)


def _install_policy_timing(out_dir: str) -> None:
    """Rollout side: time input preparation (CPU image/text processing + H2D) and the whole predict call."""
    import torch

    from ddvla_ppo.policy import DDVLAForRLActionPrediction as P

    orig_prepare = P._prepare_inputs
    orig_predict = P.predict_action_batch
    acc = {"prepare": 0.0}

    def prepare(self, env_obs):
        t = time.perf_counter()
        out = orig_prepare(self, env_obs)
        torch.cuda.synchronize()
        acc["prepare"] += time.perf_counter() - t
        return out

    def predict(self, *args, **kwargs):
        acc["prepare"] = 0.0
        t = time.perf_counter()
        out = orig_predict(self, *args, **kwargs)
        torch.cuda.synchronize()
        total = time.perf_counter() - t
        row = {"pid": os.getpid(), "t": time.time(), "predict": round(total, 4), "prepare": round(acc["prepare"], 4)}
        with open(os.path.join(out_dir, f"rollout-{os.getpid()}.jsonl"), "a") as f:
            f.write(json.dumps(row) + "\n")
        return out

    P._prepare_inputs = prepare
    P.predict_action_batch = predict


def summarize(run_dir: str) -> None:
    files = [os.path.join(run_dir, f) for f in sorted(os.listdir(run_dir)) if f.startswith("timing-")]
    rollout = [json.loads(line) for f in sorted(os.listdir(run_dir)) if f.startswith("rollout-") for line in open(os.path.join(run_dir, f))]
    if rollout:
        n_r = len(rollout)
        print(f"rollout: {n_r} predict calls, mean predict {sum(r['predict'] for r in rollout) / n_r:.3f} s, "
              f"of which prepare {sum(r['prepare'] for r in rollout) / n_r:.3f} s")
    workers = [[json.loads(line) for line in open(f)] for f in files]
    n = min(len(w) for w in workers)
    # Per chunk: the slowest worker sets the pace (all workers move in lockstep through the rollout).
    agg = {k: 0.0 for k in ("wait", "step", "reset")}
    busy_until = 0
    for w in workers:
        for r in w[:n]:
            for k in agg:
                agg[k] += r[k]
    for i in range(n):
        if any(w[i]["n_idle"] < w[i]["num_envs"] for w in workers):
            busy_until = i + 1
    total = sum(agg.values())
    span = workers[0][n - 1]["t"] - workers[0][0]["t"] if n > 1 else 0.0
    print(f"{len(workers)} env workers, {n} chunks, wall {span:.0f} s ({span / max(n - 1, 1):.2f} s/chunk)")
    for k, v in agg.items():
        print(f"  {k:6s} {v / len(workers):8.1f} s per worker  ({100 * v / total:4.1f}%)")
    all_idle = n - busy_until
    print(f"  chunks after every env went idle: {all_idle} of {n}")
    for frac in (0.5, 0.9, 1.0):
        thr = [w[0]["num_envs"] * frac for w in workers]
        first = next((i for i in range(n) if all(w[i]["n_idle"] >= t for w, t in zip(workers, thr))), None)
        print(f"  {int(frac * 100)}% of envs idle from chunk {first}")
    # Time split by phase: before the first idle env vs after.
    for lo, hi, name in ((0, n // 3, "first third"), (n // 3, 2 * n // 3, "middle third"), (2 * n // 3, n, "last third")):
        s = {k: sum(r[k] for w in workers for r in w[lo:hi]) / len(workers) for k in agg}
        print(f"  {name:12s} chunks {lo}-{hi}: " + " ".join(f"{k}={v:.0f}s" for k, v in s.items()))


if __name__ == "__main__":
    summarize(sys.argv[1])
