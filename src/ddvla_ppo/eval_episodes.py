"""Per-episode LIBERO evaluation records (enabled when ``DDVLA_EVAL_EPISODES_DIR`` is set).

RLinf's evaluation only reports aggregated metrics. Its LIBERO env calls
``record_completed_episode_task_stats`` once per finished eval episode and returns which episodes count
(each ``(task_id, trial_id)`` at most once). We wrap that call and append one JSON line per counted
episode, so results can be reported per suite, task and initial state (plan §8.3). Each env worker
process writes its own file; ``python -m ddvla_ppo.eval_summary`` merges them.

Row fields: suite (``DDVLA_EVAL_SUITE``), task_id, trial_id (initial-state index), success (success at
any step, RLinf's ``success_once``), episode_len (env steps taken).
"""

import json
import os

import numpy as np
import torch


def _as_numpy(x):
    return x.cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)


def install() -> None:
    import rlinf.envs.sim.libero.libero_env as libero_env

    if getattr(libero_env, "_ddvla_episode_log", False):
        return
    original = libero_env.record_completed_episode_task_stats
    out_dir = os.environ["DDVLA_EVAL_EPISODES_DIR"]
    suite = os.environ.get("DDVLA_EVAL_SUITE", "")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"episodes-{os.getpid()}.jsonl")

    def wrapper(env_idx, final_info, task_ids, trial_ids, num_envs, *args, **kwargs):
        count_mask = original(env_idx, final_info, task_ids, trial_ids, num_envs, *args, **kwargs)
        episode = final_info.get("episode") or {}
        if "success_once" in episode and count_mask.any():
            success = _as_numpy(episode["success_once"])
            length = _as_numpy(episode["episode_len"]) if "episode_len" in episode else None
            with open(path, "a") as f:
                for eid in np.flatnonzero(count_mask):
                    row = {
                        "suite": suite,
                        "task_id": int(task_ids[eid]),
                        "trial_id": int(trial_ids[eid]),
                        "success": bool(success[eid]),
                        "episode_len": int(length[eid]) if length is not None else None,
                    }
                    f.write(json.dumps(row) + "\n")
        return count_mask

    libero_env.record_completed_episode_task_stats = wrapper
    libero_env._ddvla_episode_log = True
