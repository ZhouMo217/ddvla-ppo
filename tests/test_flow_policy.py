"""CPU tests for the flow policy's rollout <-> actor plumbing (no VLM).

Only the observation encoder is faked; ``predict_action_batch`` and ``default_forward`` are the
real methods. The property under test is the one PPO depends on: the Gaussian that rollout samples
from must be exactly reproducible from the recorded flow chain, so ``approx_kl == 0`` after a
zero-update step.
"""

import pytest
import torch
from torch import nn

from ddvla_ppo.policy import DDVLAForRLActionPrediction
from openvla_flow.head import FlowActionHead, FlowHeadConfig
from openvla_flow.policy import OpenVLAFlowForRLActionPrediction

TINY = dict(
    input_dim=32,
    action_dim=7,
    action_horizon=8,
    state_dim=8,
    hidden_size=16,
    num_layers=2,
    num_attention_heads=4,
    attention_head_dim=8,
    dropout=0.0,
    num_target_vision_tokens=4,
    num_inference_timesteps=4,
)


class FakeFlowPolicy:
    """Just enough of the RLinf policy to run its rollout and actor methods on CPU."""

    predict_action_batch = OpenVLAFlowForRLActionPrediction.predict_action_batch
    default_forward = OpenVLAFlowForRLActionPrediction.default_forward
    _prefix_values = OpenVLAFlowForRLActionPrediction._prefix_values
    _state_features = OpenVLAFlowForRLActionPrediction._state_features
    _has_noise_net = OpenVLAFlowForRLActionPrediction._has_noise_net
    _flat_logprob = OpenVLAFlowForRLActionPrediction._flat_logprob
    get_logprob_norm = staticmethod(OpenVLAFlowForRLActionPrediction.get_logprob_norm)
    _values = DDVLAForRLActionPrediction._values

    def __init__(self, batch: int = 3, seq: int = 11, explore: bool = True, joint: bool = False):
        torch.manual_seed(0)
        self.flow_head = FlowActionHead(FlowHeadConfig(**TINY)).eval()
        self.noise_method = "flow_noise" if explore else "none"
        self.joint_logprob = joint
        if explore:
            from rlinf.models.embodiment.modules.explore_noise_net import ExploreNoiseNet

            self.reinflow_noise_net = ExploreNoiseNet(
                in_dim=TINY["hidden_size"],
                out_dim=TINY["action_dim"],
                hidden_dims=[8],
                activation_type="tanh",
                noise_logvar_range=[0.08, 0.16],
                noise_scheduler_type="learn",
            ).eval()
        self.denoise_steps = TINY["num_inference_timesteps"]
        self.action_dim = TINY["action_dim"]
        self.num_action_chunks = TINY["action_horizon"]
        self.action_length = self.action_dim * self.num_action_chunks
        self.value_head = nn.Linear(TINY["input_dim"], 1)
        self._detach_critic_input = False
        self.logprob_scale = 1.0
        self.hidden = torch.randn(batch, seq, TINY["input_dim"])
        self.mask = torch.ones(batch, seq, dtype=torch.bool)
        self.state = torch.randn(batch, TINY["state_dim"])

    # the real methods only need these three to reach the flow head
    def _prepare_inputs(self, env_obs):
        return {"input_ids": None, "attention_mask": None, "pixel_values": None, "proprio": None}

    def _encode_prefix(self, *args, **kwargs):
        return self.hidden, self.mask, self.state

    def _to_env_actions(self, normalized, task_descriptions):
        return normalized


@pytest.mark.parametrize("explore", [True, False])
def test_rollout_shapes(explore):
    policy = FakeFlowPolicy(explore=explore)
    actions, result = policy.predict_action_batch({"task_descriptions": ["pick the bowl"]}, do_sample=explore)
    assert actions.shape == (3, TINY["action_horizon"], TINY["action_dim"])
    assert result["prev_logprobs"].shape == (3, 8 * 7)
    assert result["prev_values"].shape == (3, 1)
    chains = result["forward_inputs"]["chains"]
    assert chains.shape == (3, TINY["num_inference_timesteps"] + 1, 8, 7)
    inds = result["forward_inputs"]["denoise_inds"]
    assert inds.shape == (3, TINY["num_inference_timesteps"])
    assert inds.min() >= 0 and inds.max() < TINY["num_inference_timesteps"]
    if not explore:
        assert torch.equal(result["prev_logprobs"], torch.zeros_like(result["prev_logprobs"]))
        assert torch.equal(chains[:, 0], chains[:, 1]) is False  # Euler still moves


def test_joint_logprob_injects_every_step_and_recomputes_exactly():
    """joint_logprob=True: every step carries noise, and rollout == actor replay bitwise (fp32)."""
    policy = FakeFlowPolicy(explore=True, joint=True)
    _, result = policy.predict_action_batch({"task_descriptions": ["pick the bowl"]}, do_sample=True)
    inds = result["forward_inputs"]["denoise_inds"]
    steps = TINY["num_inference_timesteps"]
    assert torch.equal(inds, torch.arange(steps)[None].expand(3, -1))
    output = policy.default_forward(result["forward_inputs"], compute_logprobs=True, compute_values=True)
    assert torch.equal(output["logprobs"], result["prev_logprobs"])
    # The decision log-prob is the mean over the initial term and the steps, so it stays O(1) per
    # element instead of growing with the step count.
    assert (result["prev_logprobs"].abs().mean() < 5).all()


def test_actor_reproduces_rollout_logprobs():
    policy = FakeFlowPolicy(explore=True)
    _, result = policy.predict_action_batch({"task_descriptions": ["pick the bowl"]}, do_sample=True)
    output = policy.default_forward(result["forward_inputs"], compute_logprobs=True, compute_values=True)
    diff = (output["logprobs"] - result["prev_logprobs"]).abs().max().item()
    assert torch.equal(output["logprobs"], result["prev_logprobs"]), (
        f"rollout and actor evaluated the same denoise step differently (max diff {diff})"
    )
    assert output["values"].shape == (3, 1)


def test_exploration_touches_exactly_one_step():
    policy = FakeFlowPolicy(explore=True)
    _, result = policy.predict_action_batch({"task_descriptions": ["pick the bowl"]}, do_sample=True)
    chains = result["forward_inputs"]["chains"]
    inds = result["forward_inputs"]["denoise_inds"]
    # Every other step is the deterministic Euler iterate: replay the head and compare.
    with torch.no_grad():
        state_features = policy.flow_head.encode_state(policy.state)
        for step in range(policy.denoise_steps):
            mean, _ = policy.flow_head.denoise_step(
                policy.hidden,
                chains[:, step],
                torch.full((3,), step),
                state_features,
                policy.mask,
            )
            changed = ~torch.isclose(chains[:, step + 1], mean, atol=0, rtol=0).all(dim=(1, 2))
            assert torch.equal(changed, inds[:, step] == step)


def test_logprob_scale_is_sum_over_the_chunk():
    """chunk_level sums 8x7 gaussians; a std below 1/sqrt(2 pi) makes the sum positive.

    This is the number PPO's ratio exponentiates, so its magnitude (tens, not units) is worth
    asserting: it is why the first lr smoke measures |ratio - 1| instead of trusting the DDVLA lr.
    """
    policy = FakeFlowPolicy(explore=True)
    _, result = policy.predict_action_batch({"task_descriptions": ["pick the bowl"]}, do_sample=True)
    logprob = result["prev_logprobs"]
    assert torch.isfinite(logprob).all()
    assert (logprob.abs() < 1000).all()
    # 56 elements with std in [0.08, 0.16]: per-element log-prob is around +1, and chunk_level sums
    # them, so one decision's log-prob is O(50) -- the ratio exponentiates that number.
    assert (logprob.sum(dim=1) > 20).all()
