"""Evaluation entry: register ``ddvla`` in the driver, then run RLinf's ``evaluations/eval_embodied_agent.py``.

Same reason as ``train_embodied``: the driver validates ``rollout.model.model_type`` before any Ray worker
imports ``RLINF_EXT_MODULE``. Arguments are passed through to Hydra unchanged.

If ``DDVLA_RAY_TMPDIR`` is set, Ray is kept private to this run: RLinf first calls ``ray.init(address="auto")``,
which attaches to any Ray cluster already running on the machine (e.g. a concurrent evaluation). We make that
attempt fail so RLinf falls back to starting a local instance, and start it in ``DDVLA_RAY_TMPDIR`` so its
bootstrap file and sockets do not collide with another run's.
"""

import os
import runpy

from ddvla_ppo import rlinf_ext


def use_private_ray(temp_dir: str) -> None:
    import ray

    original_init = ray.init

    def private_init(*args, address=None, **kwargs):
        if address is not None:
            raise ConnectionError(f"private Ray for this run (DDVLA_RAY_TMPDIR); not attaching to {address}")
        kwargs.setdefault("_temp_dir", temp_dir)
        return original_init(*args, **kwargs)

    ray.init = private_init


if __name__ == "__main__":
    rlinf_ext.register()
    if os.environ.get("DDVLA_RAY_TMPDIR"):
        use_private_ray(os.environ["DDVLA_RAY_TMPDIR"])
    # EMBODIED_PATH is <RLinf>/examples/embodiment.
    repo = os.path.dirname(os.path.dirname(os.path.abspath(os.environ["EMBODIED_PATH"])))
    runpy.run_path(os.path.join(repo, "evaluations", "eval_embodied_agent.py"), run_name="__main__")
