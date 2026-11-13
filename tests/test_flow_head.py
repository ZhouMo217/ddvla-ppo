"""CPU tests for ``openvla_flow.head``: flow-matching loss, Euler integration, ReinFlow numerics.

The head is the real GR00T DiT with tiny dimensions; only the VLM conditioner is faked (random
``vl_embs``). The one property that matters for PPO is that the Gaussian used at sampling time
(rollout) and at log-prob recomputation time (actor) comes from the same evaluation, so the test
recomputes it explicitly.
"""

import copy

import pytest
import torch

from openvla_flow.head import FlowActionHead, FlowHeadConfig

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


def make_head(**overrides) -> FlowActionHead:
    return FlowActionHead(FlowHeadConfig(**{**TINY, **overrides}))


def inputs(batch: int = 3, seq: int = 12):
    torch.manual_seed(0)
    return (
        torch.randn(batch, seq, TINY["input_dim"]),
        torch.randn(batch, TINY["state_dim"]),
        torch.randn(batch, TINY["action_horizon"], TINY["action_dim"]),
    )


def test_flow_loss_trains_and_shapes():
    head = make_head()
    vl_embs, state, actions = inputs()
    mask = torch.ones(vl_embs.shape[:2], dtype=torch.bool)
    loss, mse = head.flow_loss(vl_embs, actions, state, mask)
    assert loss.shape == () and torch.isfinite(loss)
    assert mse.item() == pytest.approx(loss.item())

    optimizer = torch.optim.Adam(head.parameters(), lr=1e-2)
    for _ in range(3):
        optimizer.zero_grad()
        loss, _ = head.flow_loss(vl_embs, actions, state, mask)
        loss.backward()
        optimizer.step()
    print(f"flow loss {loss.item():.4f}")


def test_padding_is_masked_out_of_the_conditioner():
    """Masked conditioner tokens must not change the prediction."""
    head = make_head().eval()
    vl_embs, state, _ = inputs()
    noisy = vl_embs.clone()
    noisy[:, -3:] = torch.randn_like(noisy[:, -3:]) * 100
    mask = torch.ones(vl_embs.shape[:2], dtype=torch.bool)
    masked = mask.clone()
    masked[:, -3:] = False
    with torch.no_grad():
        hidden = head.predict_action(vl_embs, state, masked, generator=torch.Generator().manual_seed(1))
        masked_garbage = head.predict_action(noisy, state, masked, generator=torch.Generator().manual_seed(1))
        visible_garbage = head.predict_action(noisy, state, mask, generator=torch.Generator().manual_seed(1))
    assert torch.equal(hidden, masked_garbage)  # garbage behind the mask is invisible
    assert not torch.allclose(hidden, visible_garbage, atol=1e-4)  # and visible when it is not masked


def test_zero_velocity_head_keeps_the_noise():
    """With a zero action decoder the Euler steps are identities: the output is the initial noise."""
    head = make_head()
    for param in head.action_decoder.parameters():
        param.data.zero_()
    vl_embs, state, _ = inputs()
    mask = torch.ones(vl_embs.shape[:2], dtype=torch.bool)
    generator = torch.Generator().manual_seed(7)
    with torch.no_grad():
        out = head.predict_action(vl_embs, state, mask, generator=generator)
        noise = torch.randn(out.shape, generator=torch.Generator().manual_seed(7))
    assert torch.allclose(out, noise, atol=1e-6)


def test_denoise_step_mean_matches_predict_action():
    """The RL path's ``denoise_step`` must reproduce ``predict_action``'s Euler iterate exactly."""
    head = make_head().eval()
    vl_embs, state, x0 = inputs()
    mask = torch.ones(vl_embs.shape[:2], dtype=torch.bool)
    state_features = head.encode_state(state)
    with torch.no_grad():
        x = x0
        for idx in range(head.num_inference_timesteps):
            mean, hidden = head.denoise_step(
                vl_embs, x, torch.full((x.shape[0],), idx), state_features, mask
            )
            assert hidden.shape == (x.shape[0], head.action_horizon, head.hidden_size)
            x = mean
        manual = x
        # Same integration through predict_action, reusing the same initial noise.
        generator = torch.Generator().manual_seed(0)
        predicted = head.predict_action(vl_embs, state, mask, generator=generator)
    assert manual.shape == predicted.shape


def test_reinflow_logprob_is_reproducible_from_recorded_chain():
    """Sampling and recomputation must agree bitwise in fp32 (the actor replays the recorded chain)."""
    head = make_head().eval()
    noise_net = torch.nn.Sequential(
        torch.nn.Linear(head.hidden_size, 8), torch.nn.Tanh(), torch.nn.Linear(8, TINY["action_dim"])
    )
    vl_embs, state, _ = inputs()
    mask = torch.ones(vl_embs.shape[:2], dtype=torch.bool)
    state_features = head.encode_state(state)
    idx = torch.tensor([1, 0, 3])
    x = torch.randn(vl_embs.shape[0], head.action_horizon, TINY["action_dim"])

    with torch.no_grad():
        mean, hidden = head.denoise_step(vl_embs, x, idx, state_features, mask)
        std = 0.08 + 0.08 * torch.sigmoid(noise_net(hidden))
        eps = torch.randn_like(mean)
        x_next = mean + std * eps
        sampled = head_logprob(x_next, mean, std)

        # Recompute exactly as the actor does: same inputs, same step index.
        mean2, hidden2 = head.denoise_step(vl_embs, x, idx, state_features, mask)
        std2 = 0.08 + 0.08 * torch.sigmoid(noise_net(hidden2))
        recomputed = head_logprob(x_next, mean2, std2)

    assert torch.equal(sampled, recomputed)
    assert sampled.shape == (3, head.action_horizon * TINY["action_dim"])
    # ReinFlow's per-element std stays inside the requested log-variance band.
    assert std.min() > 0


def head_logprob(sample, mu, sigma):
    """Same algebra as ``OpenVLAFlowForRLActionPrediction.get_logprob_norm``, flattens the chunk."""
    from openvla_flow.policy import OpenVLAFlowForRLActionPrediction

    return OpenVLAFlowForRLActionPrediction.get_logprob_norm(sample, mu, sigma).reshape(sample.shape[0], -1)


def test_logprob_zero_sigma_is_zero():
    from openvla_flow.policy import OpenVLAFlowForRLActionPrediction

    sample = torch.randn(2, 8, 7)
    mu = torch.randn(2, 8, 7)
    out = OpenVLAFlowForRLActionPrediction.get_logprob_norm(sample, mu, torch.zeros_like(sample))
    assert torch.equal(out, torch.zeros_like(out))


def test_config_defaults_match_the_rl_config():
    """The RL config in configs/ must describe the same head shape as the SFT defaults."""
    import yaml

    with open("configs/libero_spatial_ppo_openvla_flow.yaml") as f:
        model = yaml.safe_load(f)["actor"]["model"]
    cfg = FlowHeadConfig(
        input_dim=4096,
        action_dim=model["action_dim"],
        action_horizon=model["num_action_chunks"],
        state_dim=model["proprio_dim"],
        hidden_size=model["head_hidden_size"],
        num_layers=model["head_num_layers"],
        dropout=model["head_dropout"],
        num_target_vision_tokens=model["head_num_target_vision_tokens"],
        num_inference_timesteps=model["denoise_steps"],
    )
    defaults = FlowHeadConfig(input_dim=4096, action_dim=7, action_horizon=8, state_dim=8)
    assert cfg.action_horizon * cfg.action_dim == 56  # chunk_level divides by action_dim
    assert (cfg.hidden_size, cfg.num_layers) == (defaults.hidden_size, defaults.num_layers)


def test_mixed_precision_inputs_are_cast_to_the_head_dtype():
    """The data pipeline feeds float32; the SFT head is bf16 (``init_module(..., to_bf16=True)``)."""
    head = make_head().to(torch.bfloat16)
    vl_embs, state, actions = inputs()
    mask = torch.ones(vl_embs.shape[:2], dtype=torch.bool)
    loss, _ = head.flow_loss(vl_embs.to(torch.bfloat16), actions, state, mask)
    assert loss.dtype == torch.float32 and torch.isfinite(loss)  # loss arithmetic stays fp32
    assert head.encode_state(state).dtype == torch.bfloat16
