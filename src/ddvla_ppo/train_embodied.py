"""Training entry: register ``ddvla`` in the driver, then run RLinf's ``train_embodied_agent.py``.

RLinf imports ``RLINF_EXT_MODULE`` only inside Ray workers, but the driver validates
``actor.model.model_type`` in ``validate_cfg`` before any worker starts, so the model type has to be
registered here as well. Arguments are passed through unchanged (Hydra reads ``sys.argv``).

If ``DDVLA_RAY_TMPDIR`` is set (``scripts/launch/launch.sh`` always sets it), training starts its own Ray instead of
attaching to whatever cluster is on the machine. On 2026-11-05 a smoke run launched while two evaluations were running
attached to one evaluation's private cluster and died when that evaluation finished and cleaned up its Ray.
"""

import os
import runpy

from ddvla_ppo import rlinf_ext

if __name__ == "__main__":
    rlinf_ext.register()
    if os.environ.get("DDVLA_RAY_TMPDIR"):
        from ddvla_ppo.eval_embodied import use_private_ray

        use_private_ray(os.environ["DDVLA_RAY_TMPDIR"])
    embodied = os.environ["EMBODIED_PATH"]
    runpy.run_path(os.path.join(embodied, "train_embodied_agent.py"), run_name="__main__")
