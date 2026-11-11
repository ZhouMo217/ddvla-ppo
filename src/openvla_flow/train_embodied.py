"""Training entry for ``model_type: openvla_flow``.

Same role as ``ddvla_ppo.train_embodied``: register the model type in the driver (RLinf validates
``actor.model.model_type`` before any worker starts, and ``RLINF_EXT_MODULE`` only reaches the
workers), optionally start a private Ray, then run RLinf's embodied training entry.
"""

import os
import runpy

from openvla_flow import rlinf_ext

if __name__ == "__main__":
    rlinf_ext.register()
    if os.environ.get("DDVLA_RAY_TMPDIR"):
        from ddvla_ppo.eval_embodied import use_private_ray

        use_private_ray(os.environ["DDVLA_RAY_TMPDIR"])
    embodied = os.environ["EMBODIED_PATH"]
    runpy.run_path(os.path.join(embodied, "train_embodied_agent.py"), run_name="__main__")
