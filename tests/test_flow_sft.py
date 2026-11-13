"""CPU tests for the environment-A SFT glue (``openvla_flow.sft``).

These exercise the pieces that ``scripts/launch/sft_finetune_entry.py`` swaps into DDVLA's
``finetune.py``: the constructor ``init_module`` uses, the parameter grouping that gives the
backbone and the head separate learning rates, and the flow loss on a synthetic batch.
"""

import os

import pytest
import torch

from openvla_flow.head import FlowHeadConfig
from openvla_flow.sft import (
    _PARAM_IDS,
    FlowActionHeadSFT,
    grouped_adamw,
    head_config,
    record_module_class,
)


@pytest.fixture(autouse=True)
def clear_param_registry():
    """The registry keys tensors by ``id``; drop entries from heads whose tensors are gone."""
    _PARAM_IDS["head"].clear()
    _PARAM_IDS["proprio"].clear()
    yield


def test_sft_head_constructor_matches_init_module():
    """``finetune.py`` passes (input_dim, hidden_dim, action_dim); hidden_dim is the VLM width."""
    head = FlowActionHeadSFT(input_dim=64, hidden_dim=64, action_dim=7)
    assert isinstance(head.config, FlowHeadConfig)
    assert head.config.input_dim == 64
    assert head.action_horizon == 8 and head.action_dim == 7
    assert id(next(head.parameters())) in _PARAM_IDS["head"]


def test_grouped_adamw_separates_backbone_and_head():
    backbone = torch.nn.Linear(4, 4)
    head = FlowActionHeadSFT(input_dim=8, hidden_dim=8, action_dim=7)
    projector = record_module_class(torch.nn.Linear)(3, 3)
    os.environ["BACKBONE_LR"] = "1e-5"
    os.environ["HEAD_LR"] = "1e-4"
    try:
        optimizer = grouped_adamw(
            [*backbone.parameters(), *head.parameters(), *projector.parameters()], lr=1e-4
        )
    finally:
        os.environ.pop("BACKBONE_LR", None)
        os.environ.pop("HEAD_LR", None)
    rates = {round(group["lr"], 12) for group in optimizer.param_groups}
    assert rates == {1e-5, 1e-4}
    sizes = sorted(len(group["params"]) for group in optimizer.param_groups)
    assert sizes == [2, 2, len(list(head.parameters()))]  # backbone w+b, projector w+b, the head


def test_head_config_reads_env_overrides(monkeypatch):
    monkeypatch.setenv("FLOW_ACTION_HORIZON", "4")
    monkeypatch.setenv("FLOW_DENOISE_STEPS", "6")
    cfg = head_config(4096, 7)
    assert cfg.action_horizon == 4 and cfg.num_inference_timesteps == 6


def test_frozen_backbone_still_trains_the_head(monkeypatch):
    """BACKBONE_LR=0 freezes the VLM forward only; the head loss must keep its graph."""
    from openvla_flow.sft import run_flow_forward_pass

    class FakeOutput:
        def __init__(self, hidden):
            self.hidden_states = (hidden,)

    class FakeVLA(torch.nn.Module):
        def __init__(self, hidden_size=64):
            super().__init__()
            self.embed = torch.nn.Embedding(16, hidden_size)
            self.frozen = torch.nn.Parameter(torch.zeros(1), requires_grad=False)

        def forward(self, input_ids, attention_mask, pixel_values, labels=None, output_hidden_states=False, **_):
            return FakeOutput(self.embed(input_ids % 16) + 0.5 * pixel_values.mean())

    head = FlowActionHeadSFT(input_dim=64, hidden_dim=64, action_dim=7)
    monkeypatch.setenv("BACKBONE_LR", "0")
    batch = 2
    input_ids = torch.randint(0, 16, (batch, 60))
    loss, _ = run_flow_forward_pass(
        vla=FakeVLA(),
        action_head=head,
        noisy_action_projector=None,
        proprio_projector=None,
        batch={
            "input_ids": input_ids,
            "attention_mask": torch.ones_like(input_ids),
            "pixel_values": torch.zeros(batch, 3, 2, 2),
            "labels": input_ids,
            "actions": torch.randn(batch, 8, 7),
            "proprio": torch.randn(batch, 8),
        },
        action_tokenizer=None,
        device_id="cpu",
        use_l1_regression=True,
        use_diffusion=False,
        use_proprio=True,
        use_film=False,
        num_patches=5,
    )
    assert loss.requires_grad, "the head loss lost its graph when the backbone was frozen"
    loss.backward()
    assert all(p.grad is not None for p in head.action_decoder.parameters())


def test_flow_forward_pass_runs_on_a_fake_vla():
    """The patched ``run_forward_pass`` takes the prefix hidden states and returns the flow loss."""
    from openvla_flow.sft import run_flow_forward_pass

    class FakeOutput:
        def __init__(self, hidden):
            self.hidden_states = (hidden,)

    class FakeVLA(torch.nn.Module):
        """Consumes the 56 action slots and the STOP token, returns a hidden state per token."""

        def __init__(self, hidden_size: int = 64, chunk: int = 8, action_dim: int = 7):
            super().__init__()
            self.hidden_size = hidden_size
            self.action_len = chunk * action_dim
            self.embed = torch.nn.Embedding(16, hidden_size)

        def forward(self, input_ids, attention_mask, pixel_values, labels=None, output_hidden_states=False, **_):
            batch = input_ids.shape[0]
            hidden = self.embed(input_ids % 16) + 0.5 * pixel_values.mean()
            return FakeOutput(hidden)

        def named_parameters(self, *args, **kwargs):
            return self.embed.named_parameters(*args, **kwargs)

    vla = FakeVLA()
    head = FlowActionHeadSFT(input_dim=64, hidden_dim=64, action_dim=7)
    batch = 2
    num_patches = 5
    text_len = 60
    # The real LLM input carries the 56 action slots and the STOP token; keep the fake longer than that.
    input_ids = torch.randint(0, 16, (batch, text_len))
    output_hidden_states = True
    loss, metrics = run_flow_forward_pass(
        vla=vla,
        action_head=head,
        noisy_action_projector=None,
        proprio_projector=None,
        batch={
            "input_ids": input_ids,
            "attention_mask": torch.ones_like(input_ids),
            "pixel_values": torch.zeros(batch, 3, 2, 2),
            "labels": input_ids,
            "actions": torch.randn(batch, 8, 7),
            "proprio": torch.randn(batch, 8),
        },
        action_tokenizer=None,
        device_id="cpu",
        use_l1_regression=True,
        use_diffusion=False,
        use_proprio=True,
        use_film=False,
        num_patches=num_patches,
    )
    assert torch.isfinite(loss) and loss.requires_grad
    assert set(metrics) == {"loss_value", "flow_mse"}
