"""Evaluation entry: register ``ddvla`` in the driver, then run RLinf's ``evaluations/eval_embodied_agent.py``.

Same reason as ``train_embodied``: the driver validates ``rollout.model.model_type`` before any Ray worker
imports ``RLINF_EXT_MODULE``. Arguments are passed through to Hydra unchanged.
"""

import os
import runpy

from ddvla_ppo import rlinf_ext

if __name__ == "__main__":
    rlinf_ext.register()
    # EMBODIED_PATH is <RLinf>/examples/embodiment.
    repo = os.path.dirname(os.path.dirname(os.path.abspath(os.environ["EMBODIED_PATH"])))
    runpy.run_path(os.path.join(repo, "evaluations", "eval_embodied_agent.py"), run_name="__main__")
