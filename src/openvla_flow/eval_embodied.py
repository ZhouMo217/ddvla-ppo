"""Evaluation entry for ``model_type: openvla_flow``.

Same role as ``ddvla_ppo.eval_embodied``: register the model type in the driver (RLinf validates
``rollout.model.model_type`` before any Ray worker imports ``RLINF_EXT_MODULE``), optionally keep
Ray private to this run, then run RLinf's evaluation entry.
"""

import os
import runpy

from openvla_flow import rlinf_ext

if __name__ == "__main__":
    rlinf_ext.register()
    if os.environ.get("DDVLA_RAY_TMPDIR"):
        from ddvla_ppo.eval_embodied import use_private_ray

        use_private_ray(os.environ["DDVLA_RAY_TMPDIR"])
    # EMBODIED_PATH is <RLinf>/examples/embodiment.
    repo = os.path.dirname(os.path.dirname(os.path.abspath(os.environ["EMBODIED_PATH"])))
    runpy.run_path(os.path.join(repo, "evaluations", "eval_embodied_agent.py"), run_name="__main__")
