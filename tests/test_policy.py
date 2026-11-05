"""CPU tests for the pieces of ``ddvla_ppo.policy`` that do not need the 7B model.

The model-level behavior (sequence assembly, padding, proprio token, end-to-end rollout/recompute) is
checked on GPU against DDVLA by ``scripts/smoke/ab_parity_{dump,compare}.py``.
"""

import numpy as np
import pytest

pytest.importorskip("rlinf")
pytest.importorskip("prismatic")

from ddvla_ppo.policy import normalize_proprio, to_libero_gripper  # noqa: E402


def test_gripper_matches_ddvla_normalize_then_invert():
    # DDVLA: y = sign(2x - 1) (normalize_gripper_action, binarize) then y = -y (invert_gripper_action).
    raw = np.array([[0.0, 0.1, 0.49, 0.51, 0.9, 1.0]]).T * np.ones((1, 7))
    out = to_libero_gripper(raw)
    np.testing.assert_array_equal(out[:, -1], [1.0, 1.0, 1.0, -1.0, -1.0, -1.0])
    np.testing.assert_array_equal(out[:, :-1], raw[:, :-1])
    assert raw[0, -1] == 0.0, "input must not be modified in place"


def test_normalize_proprio_bounds_q99_and_clip():
    stats = {"q01": [0.0, -1.0], "q99": [2.0, 1.0], "mask": [True, False]}
    out = normalize_proprio(np.array([[1.0, 5.0], [3.0, -0.5]]), stats)
    np.testing.assert_allclose(out, [[0.0, 1.0], [1.0, -0.5]], atol=1e-6)


def test_register_ddvla_model_type():
    from ddvla_ppo import rlinf_ext
    from rlinf.config import EMBODIED_MODEL, SupportedModel
    from rlinf.models import _MODEL_REGISTRY

    if "ddvla" not in _MODEL_REGISTRY:
        rlinf_ext.register()
    assert SupportedModel("ddvla") in EMBODIED_MODEL
    from ddvla_ppo.policy import build_ddvla

    assert _MODEL_REGISTRY["ddvla"] is build_ddvla


def test_detach_critic_input_blocks_value_gradient_to_backbone():
    import torch

    from ddvla_ppo.policy import DDVLAForRLActionPrediction

    def grads(detach: bool):
        # Bypass the 7B constructor: _values only needs value_head and the flag.
        policy = DDVLAForRLActionPrediction.__new__(DDVLAForRLActionPrediction)
        torch.nn.Module.__init__(policy)
        policy.value_head = torch.nn.Linear(4, 1)
        policy._detach_critic_input = detach
        hidden = torch.randn(3, 4, requires_grad=True)
        policy._values(hidden).sum().backward()
        return hidden.grad, policy.value_head.weight.grad

    hidden_grad, head_grad = grads(detach=True)
    assert hidden_grad is None and head_grad is not None
    hidden_grad, head_grad = grads(detach=False)
    assert hidden_grad is not None and head_grad is not None
