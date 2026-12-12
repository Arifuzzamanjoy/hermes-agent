import pytest

from evolution.core.stats import paired_bootstrap


def test_identical_scores_give_a_zero_interval():
    diff = paired_bootstrap([0.5, 0.6, 0.7], [0.5, 0.6, 0.7], resamples=200)
    assert (diff.mean, diff.low, diff.high) == (0.0, 0.0, 0.0)
    assert not diff.excludes_zero


def test_consistent_gain_excludes_zero_and_is_reproducible():
    before = [0.40, 0.55, 0.30, 0.62, 0.48, 0.51, 0.45, 0.38, 0.60, 0.52]
    after = [b + 0.1 + 0.01 * (i % 3) for i, b in enumerate(before)]
    diff = paired_bootstrap(before, after, resamples=2000, seed=3)
    assert diff.excludes_zero and diff.low > 0.09
    assert diff == paired_bootstrap(before, after, resamples=2000, seed=3)


def test_noisy_difference_straddles_zero():
    before = [0.5, 0.5, 0.5, 0.5, 0.5, 0.5]
    after = [0.7, 0.3, 0.6, 0.4, 0.8, 0.2]
    diff = paired_bootstrap(before, after, resamples=2000)
    assert diff.low < 0 < diff.high


def test_mismatched_lengths_are_rejected():
    with pytest.raises(ValueError):
        paired_bootstrap([0.1], [0.1, 0.2])
    with pytest.raises(ValueError):
        paired_bootstrap([], [])
