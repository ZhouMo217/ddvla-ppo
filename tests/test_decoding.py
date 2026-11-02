"""CPU tests for ``ddvla_ppo.decoding``.

A tiny bidirectional transformer stands in for DDVLA: it sees the per-sample observation and the
current action tokens and returns logits over the full 32064-id vocabulary, so the action-bin and
text-id handling is exercised with the real id layout.
"""

import importlib.util
import pathlib
import sys

import pytest
import torch
from torch import nn

from ddvla_ppo.decoding import (
    DecodeConfig,
    _scaled_logits,
    decode,
    num_masked_after_step,
    recompute_logprobs,
    step_inputs,
)

REPO = pathlib.Path(__file__).resolve().parents[1]
FULL_VOCAB = 32064
L = 56  # 8-step chunk x 7-dim action


class ToyBidirectional(nn.Module):
    def __init__(self, batch_size: int, d: int = 32, seed: int = 0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.emb = nn.Embedding(FULL_VOCAB, d)
        self.pos = nn.Parameter(torch.randn(L, d, generator=g) * 0.1)
        layer = nn.TransformerEncoderLayer(d, nhead=4, dim_feedforward=64, dropout=0.0, batch_first=True)
        self.enc = nn.TransformerEncoder(layer, num_layers=2, enable_nested_tensor=False)
        self.head = nn.Linear(d, FULL_VOCAB)
        self.value = nn.Linear(d, 1)
        self.obs = torch.randn(batch_size, d, generator=g)
        self.eval()

    def logits_fn(self, tokens: torch.Tensor, obs: torch.Tensor | None = None):
        obs = self.obs[: tokens.shape[0]] if obs is None else obs
        h = self.enc(self.emb(tokens) + self.pos + obs[:, None])
        return self.head(h), self.value(h[:, 0])


def _load_ddvla_parallel_decode():
    pkg_dir = REPO / "third_party/DiscreteDiffusionVLA/prismatic/discrete_flow"
    if not pkg_dir.is_dir():
        pytest.skip(f"DDVLA checkout not found at {pkg_dir}")
    spec = importlib.util.spec_from_file_location(
        "_ddvla_discrete_flow", pkg_dir / "__init__.py", submodule_search_locations=[str(pkg_dir)]
    )
    pkg = importlib.util.module_from_spec(spec)
    sys.modules["_ddvla_discrete_flow"] = pkg
    spec.loader.exec_module(pkg)
    return importlib.import_module("_ddvla_discrete_flow.parallel_decode")


@pytest.mark.parametrize(
    "num_steps, expected",
    # K=12 step 8: 56 * cos(pi/3) is 27.999998 in float32 (DDVLA's arithmetic), so floor gives 27, not 28.
    [(2, [17, 39]), (4, [5, 12, 18, 21]), (12, [1, 1, 3, 3, 4, 5, 5, 7, 6, 7, 7, 7])],
)
def test_schedule_fixed_counts(num_steps, expected):
    masked = [L] + num_masked_after_step(L, num_steps)
    assert [a - b for a, b in zip(masked, masked[1:])] == expected


@pytest.mark.parametrize("num_steps", [1, 2, 4, 12])
@pytest.mark.parametrize("action_vocab_only", [True, False])
def test_decode_path_invariants(num_steps, action_vocab_only):
    cfg = DecodeConfig(num_steps=num_steps, action_vocab_only=action_vocab_only)
    model = ToyBidirectional(batch_size=4)
    out = decode(model.logits_fn, 4, L, cfg, generator=torch.Generator().manual_seed(1))

    assert torch.all((out.fixed_step >= 0) & (out.fixed_step < num_steps))
    masked = [L] + num_masked_after_step(L, num_steps)
    for step in range(num_steps):
        assert torch.all((out.fixed_step == step).sum(dim=1) == masked[step] - masked[step + 1])
    assert torch.all(out.tokens < cfg.vocab_size)
    if action_vocab_only:
        assert torch.all(out.tokens >= cfg.vocab_size - cfg.n_action_bins)
    assert torch.all(out.logprobs <= 0) and torch.all(torch.isfinite(out.logprobs))
    assert out.first_aux.shape == (4, 1)


def test_step_inputs_rebuild_rollout_inputs():
    """The inputs rebuilt from (tokens, fixed_step) are exactly what the model saw during decode."""
    cfg = DecodeConfig(num_steps=4)
    model = ToyBidirectional(batch_size=3)
    seen = []

    def recording_fn(tokens):
        seen.append(tokens.clone())
        return model.logits_fn(tokens)

    out = decode(recording_fn, 3, L, cfg, generator=torch.Generator().manual_seed(2))
    assert len(seen) == cfg.num_steps
    for step, x in enumerate(seen):
        assert torch.equal(step_inputs(out.tokens, out.fixed_step, step, cfg.mask_token_id), x)


@pytest.mark.parametrize("num_steps", [1, 2, 4, 12])
@pytest.mark.parametrize("action_vocab_only", [True, False])
@pytest.mark.parametrize("temperature", [1.0, 1.6])
def test_zero_update_recompute_matches_rollout(num_steps, action_vocab_only, temperature):
    """Same parameters, same path: recomputed log-probs equal the recorded ones (ratio == 1)."""
    cfg = DecodeConfig(num_steps=num_steps, action_vocab_only=action_vocab_only, temperature=temperature)
    model = ToyBidirectional(batch_size=4)
    out = decode(model.logits_fn, 4, L, cfg, generator=torch.Generator().manual_seed(3))
    with torch.no_grad():
        recomputed, aux, _ = recompute_logprobs(model.logits_fn, out.tokens, out.fixed_step, cfg)
    assert torch.equal(recomputed, out.logprobs)
    assert torch.equal(aux, out.first_aux)


def test_last_step_only_recompute():
    cfg = DecodeConfig(num_steps=2)
    model = ToyBidirectional(batch_size=4)
    out = decode(model.logits_fn, 4, L, cfg, generator=torch.Generator().manual_seed(4))
    with torch.no_grad():
        last, aux, _ = recompute_logprobs(model.logits_fn, out.tokens, out.fixed_step, cfg, steps=[1])
    last_mask = out.fixed_step == 1
    assert torch.equal(last[last_mask], out.logprobs[last_mask])
    assert torch.all(last[~last_mask] == 0)
    assert aux is None


def test_recompute_has_gradient_and_rollout_does_not():
    cfg = DecodeConfig(num_steps=2)
    model = ToyBidirectional(batch_size=2)
    out = decode(model.logits_fn, 2, L, cfg, generator=torch.Generator().manual_seed(5))
    assert not out.logprobs.requires_grad
    recomputed, aux, _ = recompute_logprobs(model.logits_fn, out.tokens, out.fixed_step, cfg)
    (recomputed.sum() + aux.sum()).backward()
    assert model.head.weight.grad is not None and model.head.weight.grad.abs().sum() > 0
    assert model.value.weight.grad.abs().sum() > 0


def test_batch_matches_single_sample_recompute():
    cfg = DecodeConfig(num_steps=2)
    model = ToyBidirectional(batch_size=4)
    out = decode(model.logits_fn, 4, L, cfg, generator=torch.Generator().manual_seed(6))
    with torch.no_grad():
        batched, _, _ = recompute_logprobs(model.logits_fn, out.tokens, out.fixed_step, cfg)
        for i in range(4):
            single, _, _ = recompute_logprobs(
                lambda t, i=i: model.logits_fn(t, obs=model.obs[i : i + 1]),
                out.tokens[i : i + 1],
                out.fixed_step[i : i + 1],
                cfg,
            )
            torch.testing.assert_close(single, batched[i : i + 1], rtol=0, atol=1e-5)


@pytest.mark.parametrize("num_steps", [2, 4, 12])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_matches_ddvla_parallel_decode(num_steps, seed):
    """With DDVLA's own settings (full text vocab, T=1), batch=1 output equals DDVLA's decode."""
    ddvla = _load_ddvla_parallel_decode()
    cfg = DecodeConfig(num_steps=num_steps, action_vocab_only=False)
    model = ToyBidirectional(batch_size=1, seed=seed)

    def ddvla_fn(tokens):
        logits, aux = model.logits_fn(tokens)
        return logits[..., : cfg.vocab_size], aux

    with torch.no_grad():
        torch.manual_seed(100 + seed)
        ref_iters, _ = ddvla.decode(
            init_ids=torch.full((1, L), cfg.mask_token_id, dtype=torch.long),
            tokens_to_logits=ddvla_fn,
            mask_token_id=cfg.mask_token_id,
            num_iter=num_steps,
            choice_temperature=1.0,
            mask_scheduling_method="cosine",
            use_remask=False,
        )
        torch.manual_seed(100 + seed)
        out = decode(model.logits_fn, 1, L, cfg)
    assert torch.equal(out.tokens, ref_iters[:, -1])


@pytest.mark.parametrize("action_vocab_only", [True, False])
def test_recompute_entropy(action_vocab_only):
    """Entropy is finite, non-negative, and bounded by log of the support size."""
    cfg = DecodeConfig(num_steps=2, action_vocab_only=action_vocab_only)
    model = ToyBidirectional(batch_size=2)
    out = decode(model.logits_fn, 2, L, cfg, generator=torch.Generator().manual_seed(7))
    with torch.no_grad():
        _, _, entropy = recompute_logprobs(model.logits_fn, out.tokens, out.fixed_step, cfg, return_entropy=True)
    support = cfg.n_action_bins if action_vocab_only else cfg.vocab_size
    assert torch.all(torch.isfinite(entropy)) and torch.all(entropy >= 0)
    assert torch.all(entropy <= torch.log(torch.tensor(float(support))) + 1e-4)


@pytest.mark.parametrize("action_vocab_only", [True, False])
def test_greedy_one_step_is_parallel_argmax(action_vocab_only):
    """K=1 greedy (E-1 evaluation): every position takes its argmax in one pass, independent of the RNG."""
    cfg = DecodeConfig(num_steps=1, action_vocab_only=action_vocab_only, greedy=True)
    model = ToyBidirectional(batch_size=4)
    outs = [decode(model.logits_fn, 4, L, cfg, generator=torch.Generator().manual_seed(s)) for s in (0, 1)]
    assert torch.equal(outs[0].tokens, outs[1].tokens)
    assert torch.all(outs[0].fixed_step == 0)
    with torch.no_grad():
        logits, _ = model.logits_fn(torch.full((4, L), cfg.mask_token_id))
        expected = _scaled_logits(logits, cfg).argmax(dim=-1)
    assert torch.equal(outs[0].tokens, expected)


@pytest.mark.parametrize("num_steps", [1, 2])
def test_greedy_recompute_matches_rollout(num_steps):
    cfg = DecodeConfig(num_steps=num_steps, greedy=True)
    model = ToyBidirectional(batch_size=4)
    out = decode(model.logits_fn, 4, L, cfg, generator=torch.Generator().manual_seed(5))
    with torch.no_grad():
        recomputed, _, _ = recompute_logprobs(model.logits_fn, out.tokens, out.fixed_step, cfg)
    assert torch.equal(recomputed, out.logprobs)
