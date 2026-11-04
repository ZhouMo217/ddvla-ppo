"""Which LIBERO suite a task belongs to, for training on several suites at once.

Joint training runs RLinf's ``libero_130`` suite (all LIBERO tasks in one benchmark) filtered to our four
suites with ``task_id_filter``. Two things still depend on the original suite of each task:

- the episode step limit (dVLA-RL: Spatial 256, Object 320, Goal 320, Long 512), see ``install_suite_limits``;
- the normalization statistics: the SFT checkpoint stores one ``<suite>_no_noops`` entry per suite for
  actions and proprio, see ``DDVLAForRLActionPrediction`` with ``unnorm_by_task``.

Within our four suites every task name and every language instruction is unique, so either identifies
the suite. ``libero_90`` is excluded: its tasks are not in our SFT data.
"""

import functools

import numpy as np

SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
#: Indices of our 40 tasks inside RLinf's ``libero_130`` (checked 2026-11-04 against LIBERO's task maps).
LIBERO_130_TASK_IDS = [*range(0, 30), *range(120, 130)]


@functools.lru_cache(maxsize=None)
def _maps() -> tuple[dict[str, str], dict[str, str]]:
    from libero.libero import benchmark

    by_name, by_language = {}, {}
    for suite in SUITES:
        for name, task in benchmark.task_maps[suite].items():
            by_name[name] = suite
            by_language[task.language.strip().lower()] = suite
    assert len(by_name) == len(by_language) == 10 * len(SUITES), "task names / instructions are not unique"
    return by_name, by_language


def suite_of_task_name(name: str) -> str:
    return _maps()[0][name]


def suite_of_instruction(instruction: str) -> str:
    """Suite of a LIBERO instruction, as passed to the policy (case and surrounding spaces ignored)."""
    return _maps()[1][instruction.strip().lower()]


def install_suite_limits() -> None:
    """Per-suite truncation for ``LiberoEnv`` when ``cfg.max_episode_steps_by_suite`` is set.

    RLinf truncates at one scalar ``max_episode_steps``. With the per-suite map present, ``max_episode_steps``
    must be the largest limit (checked), so RLinf never truncates earlier than we do, and we replace the
    returned truncations by ``elapsed >= limit(task of each env)``. Only the ``auto_reset=False`` path of
    ``step`` is patched; ``chunk_step`` always calls it that way and handles resets itself.
    """
    import rlinf.envs.sim.libero.libero_env as libero_env
    import torch

    Env = libero_env.LiberoEnv
    if getattr(Env, "_ddvla_suite_limits", False):
        return
    orig_step = Env.step

    def limits(self) -> np.ndarray:
        by_suite = self.cfg.get("max_episode_steps_by_suite", None)
        cache = getattr(self, "_ddvla_task_limit", None)
        if cache is None:
            cache = self._ddvla_task_limit = {}
            assert int(self.cfg.max_episode_steps) == max(int(v) for v in by_suite.values()), (
                f"max_episode_steps ({self.cfg.max_episode_steps}) must equal the largest per-suite limit {dict(by_suite)}"
            )
        out = np.empty(self.num_envs, dtype=np.int64)
        for i, tid in enumerate(self.task_ids):
            if tid not in cache:
                cache[tid] = int(by_suite[suite_of_task_name(self.task_suite.get_task(int(tid)).name)])
            out[i] = cache[tid]
        return out

    def step(self, actions=None, auto_reset=True, _skip_obs_wrap=False):
        if self.cfg.get("max_episode_steps_by_suite", None) is None:
            return orig_step(self, actions, auto_reset=auto_reset, _skip_obs_wrap=_skip_obs_wrap)
        assert not (auto_reset and self.auto_reset), "per-suite limits support chunk_step (auto_reset=False) only"
        obs, reward, terminations, truncations, infos = orig_step(
            self, actions, auto_reset=auto_reset, _skip_obs_wrap=_skip_obs_wrap
        )
        truncations = torch.as_tensor(self.elapsed_steps >= limits(self))
        return obs, reward, terminations, truncations, infos

    Env.step = step
    Env._ddvla_suite_limits = True
