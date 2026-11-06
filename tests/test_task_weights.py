import numpy as np
import pytest

from ddvla_ppo.task_weights import weighted_reset_state_ids


def _setup():
    bins = [50] * 10
    return bins, np.cumsum(bins)


def test_weighted_sampling_frequencies_and_ranges():
    bins, cum = _setup()
    weights = [1, 1, 1, 1, 5, 1, 1, 1, 1, 1]
    ids = weighted_reset_state_ids(np.random.default_rng(0), list(range(10)), bins, cum, weights, 140_000)
    task = ids // 50
    freq = np.bincount(task, minlength=10) / ids.size
    assert abs(freq[4] - 5 / 14) < 0.01
    assert np.all(np.abs(np.delete(freq, 4) - 1 / 14) < 0.01)
    # every init state of task 4 is reachable, nothing outside its range
    t4 = ids[task == 4]
    assert t4.min() == 200 and t4.max() == 249


def test_filter_subset_and_zero_weight():
    bins, cum = _setup()
    ids = weighted_reset_state_ids(np.random.default_rng(1), [2, 7], bins, cum, [0, 1], 1000)
    assert set(np.unique(ids // 50)) == {7}


def test_bad_weights():
    bins, cum = _setup()
    with pytest.raises(ValueError):
        weighted_reset_state_ids(np.random.default_rng(0), list(range(10)), bins, cum, [1] * 9, 4)
    with pytest.raises(ValueError):
        weighted_reset_state_ids(np.random.default_rng(0), list(range(10)), bins, cum, [0] * 10, 4)
