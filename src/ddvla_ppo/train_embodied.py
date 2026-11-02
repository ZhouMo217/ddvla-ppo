"""Training entry: register ``ddvla`` in the driver, then run RLinf's ``train_embodied_agent.py``.

RLinf imports ``RLINF_EXT_MODULE`` only inside Ray workers, but the driver validates
``actor.model.model_type`` in ``validate_cfg`` before any worker starts, so the model type has to be
registered here as well. Arguments are passed through unchanged (Hydra reads ``sys.argv``).
"""

import os
import runpy

from ddvla_ppo import rlinf_ext

if __name__ == "__main__":
    rlinf_ext.register()
    embodied = os.environ["EMBODIED_PATH"]
    runpy.run_path(os.path.join(embodied, "train_embodied_agent.py"), run_name="__main__")
