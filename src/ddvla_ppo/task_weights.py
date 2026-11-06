"""Task-weighted reset sampling for LIBERO training envs: ``env.train.task_weights``.

RLinf's ``LiberoEnv`` draws training reset states uniformly over all (task, init state) pairs left by
``task_id_filter`` (which deduplicates ids, so repeating a task there does not up-weight it). From E0 50k on
libero_spatial, about 9 of the ~16 failures per 500 episodes come from task 4 (41-42/50, every other task 47-50/50),
so uniform sampling spends most rollouts on tasks that already succeed. With

    env.train.task_weights: [1, 1, 1, 1, 5, 1, 1, 1, 1, 1]

the task of each reset is drawn with these weights (one entry per task in sorted ``task_id_filter`` order, or per
suite task without a filter) and the init state uniformly within that task. ``null`` or absent keeps RLinf's
sampling unchanged; eval envs and ``specific_reset_id`` are never affected.
"""

import numpy as np


def weighted_reset_state_ids(generator, task_ids, trial_bins, cumsum_bins, weights, num_reset_states):
    """Reset state ids (global index over all tasks' init states) drawn task-first with ``weights``."""
    task_ids = np.asarray(task_ids, dtype=int)
    weights = np.asarray([float(w) for w in weights], dtype=float)
    if weights.shape != task_ids.shape:
        raise ValueError(f"task_weights has {weights.size} entries, expected one per task ({task_ids.size})")
    if (weights < 0).any() or weights.sum() <= 0:
        raise ValueError(f"task_weights must be non-negative with a positive sum, got {weights.tolist()}")
    bins = np.asarray(trial_bins, dtype=int)
    starts = np.asarray(cumsum_bins, dtype=int) - bins
    chosen = generator.choice(task_ids, size=(num_reset_states,), p=weights / weights.sum())
    return starts[chosen] + generator.integers(0, bins[chosen])


def install() -> None:
    from rlinf.envs.sim.libero.libero_env import LiberoEnv

    if getattr(LiberoEnv._get_random_reset_state_ids, "_ddvla_task_weights", False):
        return
    original = LiberoEnv._get_random_reset_state_ids

    def _get_random_reset_state_ids(self, num_reset_states):
        weights = self.cfg.get("task_weights", None)
        if weights is None or self.is_eval or self.specific_reset_id is not None:
            return original(self, num_reset_states)
        if self.task_id_filter is not None:
            task_ids = sorted({int(t) for t in self.task_id_filter})
        else:
            task_ids = list(range(len(self.trial_id_bins)))
        return weighted_reset_state_ids(
            self._generator, task_ids, self.trial_id_bins, self.cumsum_trial_id_bins, list(weights), num_reset_states
        )

    _get_random_reset_state_ids._ddvla_task_weights = True
    LiberoEnv._get_random_reset_state_ids = _get_random_reset_state_ids
