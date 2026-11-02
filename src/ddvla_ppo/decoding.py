"""DDVLA-style masked discrete-diffusion decoding with path log-prob recording.

Decoding follows DDVLA's LIBERO configuration (``prismatic/discrete_flow/parallel_decode.py``
with ``use_remask=False``, no token critic, cosine schedule): every step samples all still-masked
positions, then keeps the lowest-confidence ones masked, where confidence is the sampled token's
log-probability plus Gumbel noise. Without remasking each position is fixed exactly once, so the
input of every step can be rebuilt from the final tokens and the step at which each position was
fixed (dVLA-RL, Algorithm 1, line 27). ``recompute_logprobs`` relies on this.

The position-selection probability is not part of the recorded log-prob (dVLA-RL §4.2): the PPO
objective uses only the token-generation terms of the positions newly fixed at each step.
"""

import math
from dataclasses import dataclass
from typing import Any, Callable, Optional

import torch
import torch.nn.functional as F

#: ``logits_fn(action_tokens) -> (logits, aux)``. ``action_tokens`` is ``[B, L]`` with masked
#: positions set to ``mask_token_id``; ``logits`` is ``[B, L, V]`` with ``V >= vocab_size``; ``aux``
#: is passed through untouched (e.g. hidden states for the value head) and is only kept from the
#: first, fully masked step.
LogitsFn = Callable[[torch.Tensor], tuple[torch.Tensor, Any]]


@dataclass(frozen=True)
class DecodeConfig:
    """Decoding hyper-parameters; rollout and recompute must use the same instance."""

    num_steps: int = 2
    #: Text vocabulary size seen by the sampler. DDVLA slices logits to
    #: ``text_config.vocab_size - pad_to_multiple_of`` (32000), which excludes ``<PAD>`` and ``<mask>``.
    vocab_size: int = 32000
    #: Action bins occupy the last ``n_action_bins`` ids below ``vocab_size``.
    n_action_bins: int = 256
    mask_token_id: int = 32001
    #: If True, sample only among action-bin ids. If False, keep DDVLA's behavior of sampling over the
    #: whole text vocabulary (non-action ids are later clipped to the extreme bin by the action decoder).
    action_vocab_only: bool = True
    #: Softmax temperature of token sampling. DDVLA samples at 1.0.
    temperature: float = 1.0
    #: Scale of the Gumbel noise on position confidence, annealed by ``1 - (step + 1) / num_steps``.
    choice_temperature: float = 1.0
    #: If True, take the argmax token at every position instead of sampling (evaluation only; the
    #: position choice keeps its Gumbel noise). With ``num_steps=1`` this is OpenVLA-OFT's discrete-token
    #: decoding: one parallel pass, argmax per position.
    greedy: bool = False


@dataclass
class DecodeOutput:
    """Result of one decoding call for a batch of ``B`` sequences of ``L`` action tokens."""

    #: ``[B, L]`` final action token ids.
    tokens: torch.Tensor
    #: ``[B, L]`` int64, step in ``[0, num_steps)`` at which each position was fixed.
    fixed_step: torch.Tensor
    #: ``[B, L]`` float32, log-prob of each final token at the step it was fixed.
    logprobs: torch.Tensor
    #: ``aux`` returned by ``logits_fn`` on the first, fully masked step.
    first_aux: Any


def num_masked_after_step(length: int, num_steps: int) -> list[int]:
    """Positions still masked after each step, matching DDVLA's cosine schedule arithmetic.

    The last entry is 0: the final step fills every remaining position.
    """
    assert length >= 2 and num_steps >= 1, (
        f"expected length >= 2 and num_steps >= 1, found length={length}, num_steps={num_steps}"
    )
    counts = []
    for step in range(num_steps - 1):
        ratio = torch.tensor(float(step + 1) / num_steps)
        mask_ratio = torch.clamp(torch.cos(math.pi / 2.0 * ratio), 1e-6, 1.0)
        mask_len = int(torch.floor(torch.tensor(float(length)) * mask_ratio).item())
        counts.append(min(max(mask_len, 1), length - 1))
    counts.append(0)
    return counts


def _scaled_logits(logits: torch.Tensor, cfg: DecodeConfig) -> torch.Tensor:
    logits = logits[..., : cfg.vocab_size].float()
    if cfg.action_vocab_only:
        logits = logits.clone()
        logits[..., : cfg.vocab_size - cfg.n_action_bins] = -torch.inf
    return logits / cfg.temperature


def _gumbel_like(x: torch.Tensor, generator: Optional[torch.Generator]) -> torch.Tensor:
    u = torch.rand(x.shape, generator=generator, device=x.device, dtype=x.dtype)
    return -torch.log(-torch.log(u + 1e-20) + 1e-20)


@torch.no_grad()
def decode(
    logits_fn: LogitsFn,
    batch_size: int,
    length: int,
    cfg: DecodeConfig,
    device: torch.device | str = "cpu",
    generator: Optional[torch.Generator] = None,
) -> DecodeOutput:
    """Sample action tokens by masked denoising and record the path needed for PPO.

    Args:
        logits_fn: Model call on the current action tokens, see ``LogitsFn``.
        batch_size: Number of sequences ``B``.
        length: Action tokens per sequence ``L`` (chunk size times action dim).
        cfg: Decoding hyper-parameters.
        device: Device of the token tensors passed to ``logits_fn``.
        generator: Optional RNG for both token sampling and Gumbel noise.

    Returns:
        DecodeOutput with final tokens, per-position fixing step and log-prob.
    """
    masked_after = num_masked_after_step(length, cfg.num_steps)
    cur = torch.full((batch_size, length), cfg.mask_token_id, dtype=torch.long, device=device)
    fixed_step = torch.full_like(cur, -1)
    logprobs = torch.zeros(batch_size, length, dtype=torch.float32, device=device)
    first_aux = None

    for step in range(cfg.num_steps):
        logits, aux = logits_fn(cur)
        if step == 0:
            first_aux = aux
        scaled = _scaled_logits(logits, cfg)
        probs = F.softmax(scaled, dim=-1)
        if cfg.greedy:
            sampled = scaled.argmax(dim=-1)
        else:
            sampled = torch.multinomial(
                probs.reshape(-1, probs.shape[-1]), 1, generator=generator
            ).view(batch_size, length)

        unknown = fixed_step < 0
        sampled = torch.where(unknown, sampled, cur)
        token_logp = F.log_softmax(scaled, dim=-1).gather(-1, sampled.unsqueeze(-1)).squeeze(-1)

        if step == cfg.num_steps - 1:
            newly_fixed = unknown
        else:
            ratio = float(step + 1) / cfg.num_steps
            confidence = torch.log(probs.gather(-1, sampled.unsqueeze(-1)).squeeze(-1) + 1e-20)
            confidence = confidence + cfg.choice_temperature * (1.0 - ratio) * _gumbel_like(
                confidence, generator
            )
            # Fixed positions are never re-masked.
            confidence = torch.where(unknown, confidence, torch.full_like(confidence, torch.inf))
            k = masked_after[step]
            threshold = confidence.sort(dim=1).values[:, k : k + 1]
            stay_masked = confidence < threshold
            newly_fixed = unknown & ~stay_masked

        fixed_step = torch.where(newly_fixed, torch.full_like(fixed_step, step), fixed_step)
        logprobs = torch.where(newly_fixed, token_logp, logprobs)
        cur = torch.where(newly_fixed, sampled, cur)

    assert torch.all(fixed_step >= 0), "every position must be fixed after the last step"
    return DecodeOutput(tokens=cur, fixed_step=fixed_step, logprobs=logprobs, first_aux=first_aux)


def step_inputs(tokens: torch.Tensor, fixed_step: torch.Tensor, step: int, mask_token_id: int) -> torch.Tensor:
    """Rebuild the action-token input of ``step``: positions fixed before it, the rest masked."""
    return torch.where(fixed_step < step, tokens, torch.full_like(tokens, mask_token_id))


def recompute_logprobs(
    logits_fn: LogitsFn,
    tokens: torch.Tensor,
    fixed_step: torch.Tensor,
    cfg: DecodeConfig,
    steps: Optional[list[int]] = None,
    return_entropy: bool = False,
) -> tuple[torch.Tensor, Any, Optional[torch.Tensor]]:
    """Teacher-forced log-prob of a recorded path under the current parameters.

    Args:
        logits_fn: Model call, see ``LogitsFn``; gradients flow through it.
        tokens: ``[B, L]`` final tokens from ``decode``.
        fixed_step: ``[B, L]`` fixing step from ``decode``.
        cfg: The same decoding config used at rollout.
        steps: Denoising steps to evaluate; defaults to all. Positions fixed at other steps get 0.
        return_entropy: Also return the entropy of each position's sampling distribution at the
            step it was fixed.

    Returns:
        ``([B, L] float32 per-position log-probs, aux of step 0 or None if step 0 was skipped,
        [B, L] float32 entropy or None)``.
    """
    steps = list(range(cfg.num_steps)) if steps is None else steps
    out = torch.zeros(tokens.shape, dtype=torch.float32, device=tokens.device)
    entropy = torch.zeros_like(out) if return_entropy else None
    first_aux = None
    for step in steps:
        logits, aux = logits_fn(step_inputs(tokens, fixed_step, step, cfg.mask_token_id))
        if step == 0:
            first_aux = aux
        logp = F.log_softmax(_scaled_logits(logits, cfg), dim=-1)
        token_logp = logp.gather(-1, tokens.unsqueeze(-1)).squeeze(-1)
        here = fixed_step == step
        out = torch.where(here, token_logp, out)
        if return_entropy:
            # Excluded ids have p = 0 and logp = -inf; their 0 * -inf term is defined as 0.
            step_entropy = -(logp.exp() * logp).nan_to_num(nan=0.0).sum(dim=-1)
            entropy = torch.where(here, step_entropy, entropy)
    return out, first_aux, entropy
