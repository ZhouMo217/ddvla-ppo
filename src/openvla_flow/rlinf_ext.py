"""RLinf extension module: ``export RLINF_EXT_MODULE=openvla_flow.rlinf_ext``.

RLinf imports this module in every Ray worker and calls ``register()``, so ``model_type:
openvla_flow`` is available wherever the model is built (a registration in the driver alone does
not reach workers).

The DDVLA line's extension is registered as well: its generic patches (KL-adaptive lr, per-suite
episode limits, task weights, training speedups) are model-independent and the flow runs use them.
"""


def register() -> None:
    from rlinf.models import register_model

    from openvla_flow.build import build_openvla_flow

    register_model("openvla_flow", build_openvla_flow, category="embodied")

    from ddvla_ppo import rlinf_ext as ddvla_ext

    ddvla_ext.register()
