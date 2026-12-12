#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Test the kernel functions K. Every kernel function is a radial basis function,
i.e. it's a composition of a norm and a function defined on positive reals.
"""

import itertools

import numpy as np
import pytest
import scipy
from scipy.integrate import quad

from KDEpy.BaseKDE import BaseKDE
from KDEpy.kernel_funcs import gauss_integral, trig_integral


class TestKernelHelperFunctions:
    @pytest.mark.parametrize(
        "dim, expected",
        [
            (0, 1.25331),
            (1, 1),
            (2, 1.25331),
            (3, 2),
            (4, 3.75994),
            (5, 8),
            (6, 18.7997),
        ],
    )
    def test_gauss_integral(self, dim, expected):
        """
        Test that the results of the gauss integral are equal to those obtained
        using WolframAlpha for small test cases.
        """
        assert np.allclose(gauss_integral(dim), expected, rtol=10e-5)

    @pytest.mark.parametrize("dim, expected", [(2, (0.29454, 0.12060)), (3, (0.23032, 0.074080))])
    def test_trig_integral(self, dim, expected):
        """
        Test that the results of the trig integral are equal to those obtained
        using WolframAlpha for small test cases.
        """
        assert np.allclose(trig_integral(dim), expected, rtol=10e-5)


class TestKernelFunctions:
    @pytest.mark.parametrize("fname, function", list(BaseKDE._available_kernels.items()))
    def test_integral_unity(self, fname, function):
        """
        Verify that all available kernel functions have an integral evaluating
        to unity in 1D. This is a basic requirement of the kernel functions.
        """

        if function.finite_support:
            a, b = -function.support, function.support
        else:
            a, b = -5 * function.var, 5 * function.var

        def function_float(x):
            return function(x)[0]

        integral, _ = quad(function_float, a=a, b=b)
        assert np.isclose(integral, 1)

    @pytest.mark.parametrize(
        "p, kernel_name",
        itertools.product([0.5, 1, 1.5, 2, 13, np.inf], ["triweight", "gaussian"]),
    )
    def test_integral_unity_2D_many_p_norms(self, p, kernel_name):
        """
        Verify that the triweight (random choice) has area 1 under
        several p-norms when p >= 1 in 2D. This gives confidence that the
        normalization under any p-norm is correct.
        """

        function = BaseKDE._available_kernels[kernel_name]
        a, b = -function.support, function.support

        # Perform integration 2D
        def function_float(x1, x2):
            return function([[x1, x2]], norm=p)[0]

        opts = {"epsabs": 10e-2, "epsrel": 10e-2}
        ans, _ = scipy.integrate.nquad(function_float, [[a, b], [a, b]], opts=opts)

        assert np.allclose(ans, 1, rtol=10e-4, atol=10e-4)

    @pytest.mark.skip(reason="Slow test.")
    @pytest.mark.parametrize("p", [0.5, 1, 1.5, 2, 10, 50, np.inf])
    def test_integral_unity_3D_many_p_norms(self, p):
        """
        Verify that the triweight (random choice) has area 1 under
        several p-norms when p >= 1 in 3D. This gives confidence that the
        normalization under any p-norm is correct.
        """
        function = BaseKDE._available_kernels["triweight"]
        a, b = -function.support, function.support

        # Perform integration 2D
        def function_float(x1, x2, x3):
            return function([[x1, x2, x3]], norm=p)[0]

        opts = {"epsabs": 10e-1, "epsrel": 10e-1}
        ans, _ = scipy.integrate.nquad(function_float, [[a, b], [a, b], [a, b]], opts=opts)

        assert np.allclose(ans, 1, rtol=10e-2, atol=10e-2)

    @pytest.mark.parametrize(
        "fname, function, p",
        [
            (a[0], a[1], b)
            for (a, b) in list(itertools.product(BaseKDE._available_kernels.items(), [0.5, 1, 2, 5.5, np.inf]))
        ],
    )
    def test_integral_unity_2D_p_norm(self, fname, function, p):
        """
        Verify that all available kernel functions have an integral evaluating
        to unity in 2D using various p-norms.
        """
        if fname in ("logistic", "sigmoid", "box"):
            return

        if function.finite_support:
            a, b = -function.support, function.support
        else:
            a, b = -6, 6

        # Perform integration 2D
        def function_float(x1, x2):
            return function([[x1, x2]], norm=p)[0]

        opts = {"epsabs": 10e-1, "epsrel": 10e-1}
        ans, _ = scipy.integrate.nquad(function_float, [[a, b], [a, b]], opts=opts)

        assert np.allclose(ans, 1, rtol=10e-3, atol=10e-3)

    @pytest.mark.skip(reason="Slow test.")
    @pytest.mark.parametrize(
        "fname, function, p",
        [
            (a[0], a[1], b)
            for (a, b) in list(itertools.product(BaseKDE._available_kernels.items(), [1, 2, 5.5, np.inf]))
        ],
    )
    def test_integral_unity_3D_p_norm(self, fname, function, p):
        """
        Verify that all available kernel functions have an integral evaluating
        to unity in 3D using various p-norms.
        """
        if fname in ("logistic", "sigmoid", "box"):
            return

        if function.finite_support:
            a, b = -function.support, function.support
        else:
            a, b = -4, 4

        # Perform integration 2D
        def function_float(x1, x2, x3):
            return function([[x1, x2, x3]], norm=p)[0]

        opts = {"epsabs": 10e-1, "epsrel": 10e-1}
        ans, _ = scipy.integrate.nquad(function_float, [[a, b], [a, b], [a, b]], opts=opts)

        assert np.allclose(ans, 1, rtol=10e-2, atol=10e-2)

    @pytest.mark.parametrize("fname, function", list(BaseKDE._available_kernels.items()))
    def test_monotonic_decreasing(self, fname, function):
        """
        Verify that all available kernel functions decrease away from 0.
        """

        if function.finite_support:
            x = np.linspace(-function.support, function.support)
        else:
            x = np.linspace(-5 * function.var, 5 * function.var)
        y = function(x)
        diffs_left = np.diff(y[x <= 0])
        diffs_right = np.diff(y[x >= 0])
        assert np.all(diffs_right <= 0)
        assert np.all(diffs_left >= 0)

    @pytest.mark.parametrize("fname, function", list(BaseKDE._available_kernels.items()))
    def test_non_negative(self, fname, function):
        """
        Verify that all available kernel functions are non-negative.
        """

        if function.finite_support:
            x = np.linspace(-function.support, function.support)
        else:
            x = np.linspace(-5 * function.var, 5 * function.var)
        y = function(x)
        assert np.all(y >= 0)

    @pytest.mark.parametrize("fname, function", list(BaseKDE._available_kernels.items()))
    def test_standard_deviation_equals_one(self, fname, function):
        """
        Verify that the standard devaiation equals unity on a single data point.
        """

        if function.finite_support:
            a, b = -function.support, function.support
        else:
            a, b = -10, 10

        x = np.linspace(a, b, num=2**11)

        # Scale so that standard deviation should be 10 instead of one
        # Since 1**1 = 1, but 10**2 = 100
        DESIRED_STD = 10
        y = function(x) / DESIRED_STD
        x = x * DESIRED_STD

        # Find the std: sqrt(integral(  f(x) [x - E[f(x)]]  dx))
        zeroth_moment = 0
        dx = x[1] - x[0]
        second_moment = np.sum(dx * y * (x - zeroth_moment) ** 2)
        standard_deviation = np.sqrt(second_moment)

        assert np.allclose(standard_deviation, DESIRED_STD, rtol=1e-03)


@pytest.mark.parametrize("kernel_name", ["gaussian", "exp", "logistic", "sigmoid"])
@pytest.mark.parametrize("bw", [1e-3, 1.0, 1e4])
def test_practical_support_is_proportional_to_bw(kernel_name, bw):
    import KDEpy.kernel_funcs as kf

    kernel = getattr(kf, kernel_name)
    assert kernel.practical_support(bw) / bw == pytest.approx(kernel.practical_support(1.0), rel=1e-9)


@pytest.mark.parametrize("kernel_name", ["gaussian", "exp", "logistic", "sigmoid"])
def test_practical_support_with_tiny_tolerance(kernel_name):
    import KDEpy.kernel_funcs as kf

    kernel = getattr(kf, kernel_name)
    radius = kernel.practical_support(1.0, atol=1e-16)
    assert kernel.evaluate(radius)[0] <= 1e-16 * kernel.evaluate(0.0)[0] * 1.01


@pytest.mark.parametrize("bw", [2000.0, 1e4])
def test_automatic_grid_integrates_to_one_for_very_large_bandwidth(bw):
    from KDEpy import FFTKDE

    x, y = FFTKDE(bw=bw).fit(np.array([0.0, 1.0, 2.0])).evaluate(2**12)
    assert np.sum(y) * (x[1] - x[0]) == pytest.approx(1.0, abs=1e-3)


@pytest.mark.parametrize("bw", [1e-2, 1.0, 1e3])
def test_treekde_matches_naivekde_across_bandwidths(bw):
    from KDEpy import NaiveKDE, TreeKDE

    data = np.random.default_rng(0).standard_normal(200) * bw
    x = np.linspace(-6 * bw, 6 * bw, 301)
    tree = TreeKDE(bw=bw).fit(data).evaluate(x)
    naive = NaiveKDE(bw=bw).fit(data).evaluate(x)
    assert np.max(np.abs(tree - naive)) < 1e-3 * np.max(naive)


def test_treekde_matches_naivekde_in_2d_with_wide_kernel():
    from KDEpy import NaiveKDE, TreeKDE

    data = np.random.default_rng(1).standard_normal((100, 2)) * 50
    grid = np.random.default_rng(2).uniform(-200, 200, size=(200, 2))
    tree = TreeKDE(bw=50).fit(data).evaluate(grid)
    naive = NaiveKDE(bw=50).fit(data).evaluate(grid)
    assert np.max(np.abs(tree - naive)) < 1e-3 * np.max(naive)


def test_treekde_default_eps_is_accurate_at_unit_bandwidth():
    # Passing eps straight through as a relative tolerance truncates too early
    from KDEpy import NaiveKDE, TreeKDE

    data = np.random.default_rng(3).standard_normal(1000)
    x = np.linspace(-5, 5, 501)
    tree = TreeKDE(bw=1.0).fit(data).evaluate(x)
    naive = NaiveKDE(bw=1.0).fit(data).evaluate(x)
    assert np.max(np.abs(tree - naive)) < 1e-4 * np.max(naive)


@pytest.mark.parametrize("atol", [0.0, -1e-3, 1.0, 2.0])
def test_practical_support_rejects_invalid_tolerance(atol):
    from KDEpy.kernel_funcs import gaussian

    with pytest.raises(ValueError, match="atol"):
        gaussian.practical_support(1.0, atol=atol)


if __name__ == "__main__":
    # --durations=10  <- May be used to show potentially slow tests
    pytest.main(args=[__file__, "--doctest-modules", "-v", "--durations=15"])
