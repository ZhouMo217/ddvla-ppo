import numpy as np
import pytest
import torch

from ddvla_ppo.train_speed import compact_indices, compact_plan


def test_compact_indices_keeps_all_valid_and_pads_with_masked():
    rng = np.random.default_rng(0)
    valid = rng.random(2048) < 0.45
    target = 4 * compact_plan(int(valid.sum()), 2048, 4, 8) * 8
    idx = compact_indices(valid, target, np.random.default_rng(1))
    assert len(idx) == target and len(set(idx.tolist())) == target
    assert set(np.flatnonzero(valid)) <= set(idx.tolist())
    assert (~valid[idx]).sum() == target - valid.sum()


def test_compact_plan_bounds():
    assert compact_plan(921, 2048, 4, 8) == 29  # ceil(921 / 32)
    assert compact_plan(0, 2048, 4, 8) == 1
    assert compact_plan(2048, 2048, 4, 8) == 64  # nothing to drop


def test_compact_indices_rejects_impossible_target():
    with pytest.raises(ValueError):
        compact_indices(np.array([True, True, False]), 1, np.random.default_rng(0))


def test_compacted_loss_scale_matches_original():
    """Sum over micro-batches of loss/GA (RLinf) equals the compacted sum of loss/m * (m/GA)."""
    from rlinf.utils.utils import masked_mean_ratio

    torch.manual_seed(0)
    n, mbs, num_mb = 512, 8, 1  # one mini-batch of 512 slots per rank
    vals = torch.randn(n, 1)
    mask = torch.rand(n, 1) < 0.45
    ratio = torch.rand(n, 1) * 0.9 + 0.1
    ga = n // num_mb // mbs
    orig = sum(
        masked_mean_ratio(vals[i : i + mbs], mask[i : i + mbs], ratio[i : i + mbs]) / ga for i in range(0, n, mbs)
    )
    valid = mask[:, 0].numpy()
    m = compact_plan(int(valid.sum()), n, num_mb, mbs)
    idx = torch.from_numpy(compact_indices(valid, num_mb * m * mbs, np.random.default_rng(0)))
    v, k, r = vals[idx], mask[idx], ratio[idx]
    comp = sum(masked_mean_ratio(v[i : i + mbs], k[i : i + mbs], r[i : i + mbs]) / m * (m / ga) for i in range(0, len(idx), mbs))
    assert torch.allclose(orig, comp, atol=1e-6)


def test_globals_using_follows_wrappers_and_copied_globals():
    import functools
    import types

    from ddvla_ppo.train_speed import _globals_using

    def inner(self):
        return helper()  # noqa: F821 - resolved from the copied globals below

    copied = {"helper": lambda: 1, "__builtins__": __builtins__}
    inner = types.FunctionType(inner.__code__, copied, "inner")  # like a by-value pickled method

    @functools.wraps(inner)
    def timed(self):
        return inner(self)

    def outer(self):
        return timed(self)

    assert _globals_using(outer, "helper") is copied
