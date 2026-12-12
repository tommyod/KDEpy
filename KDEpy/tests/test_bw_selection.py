#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Tests for the bandwidth selection.
"""

import numpy as np
import pytest

from KDEpy.bw_selection import _bw_methods, improved_sheather_jones


@pytest.fixture(scope="module")
def data() -> np.ndarray:
    return np.random.randn(100, 1)


@pytest.mark.parametrize("method", _bw_methods.values())
def test_equal_weights_dont_changed_bw(data, method):
    weights = np.ones_like(data).squeeze() * 2
    bw_no_weights = method(data, weights=None)
    bw_weighted = method(data, weights=weights)
    np.testing.assert_almost_equal(bw_no_weights, bw_weighted)


def test_isj_bw_weights_single_zero_weighted_point(data):
    data_with_outlier = np.concatenate((data.copy(), np.array([[1000]])))
    weights = np.ones_like(data_with_outlier).squeeze()
    weights[-1] = 0

    np.testing.assert_array_almost_equal(
        improved_sheather_jones(data),
        improved_sheather_jones(data_with_outlier, weights),
    )


# multiple runs to allow a good spread of catching errors
@pytest.mark.parametrize("execution_number", range(5))
def test_isj_bw_weights_same_as_resampling(data, execution_number):
    sample_weights = np.random.randint(low=1, high=100, size=len(data))
    data_resampled = np.repeat(data, repeats=sample_weights).reshape((-1, 1))
    np.testing.assert_array_almost_equal(
        improved_sheather_jones(data_resampled),
        improved_sheather_jones(data, sample_weights),
    )


@pytest.mark.parametrize("scale", [1e-4, 1e-2, 1e2, 1e4])
def test_isj_scales_with_data(scale):
    x = np.random.default_rng(0).standard_normal((1000, 1))
    assert improved_sheather_jones(scale * x) == pytest.approx(scale * improved_sheather_jones(x), rel=1e-6)


@pytest.mark.parametrize("n", [10000, 100000])
def test_isj_close_to_amise_optimum_on_normal_data(n):
    x = np.random.default_rng(0).standard_normal((n, 1))
    assert improved_sheather_jones(x) == pytest.approx((4 / 3) ** 0.2 * n**-0.2, rel=0.1)


@pytest.mark.parametrize("offset, scale", [(1e8, 1e-2), (1.7e9, 1.0)])
def test_isj_does_not_depend_on_location(offset, scale):
    x = np.random.default_rng(0).standard_normal((1000, 1))
    expected = scale * improved_sheather_jones(x)
    # Adding the offset keeps only about six significant digits of each point
    assert improved_sheather_jones(offset + scale * x) == pytest.approx(expected, rel=1e-3)


def test_isj_regression_value():
    # Pins the current result, so future changes to ISJ are deliberate
    x = np.random.default_rng(0).standard_normal((1000, 1))
    assert improved_sheather_jones(x) == pytest.approx(0.2789797875221029, rel=1e-6)


def test_isj_tiny_range_does_not_crash():
    x = (np.arange(100.0) * 5e-324).reshape(-1, 1)
    assert improved_sheather_jones(x) > 0


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_isj_non_finite_data_raises(bad):
    with pytest.raises(ValueError, match="finite data"):
        improved_sheather_jones(np.array([[0.0], [bad], [1.0]]))


def test_isj_zero_range_raises():
    with pytest.raises(ValueError, match="nonzero range"):
        improved_sheather_jones(np.full((50, 1), 2.0))


@pytest.mark.parametrize(
    "data, weights",
    [(np.empty((0, 1)), None), (np.array([[1.0], [2.0]]), np.array([0.0, 0.0]))],
)
def test_isj_no_positive_weight_raises(data, weights):
    with pytest.raises(ValueError, match="positive weight"):
        improved_sheather_jones(data, weights)


if __name__ == "__main__":
    # --durations=10  <- May be used to show potentially slow tests
    pytest.main(args=[__file__, "--doctest-modules", "-v", "--durations=15"])
