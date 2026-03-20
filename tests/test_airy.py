"""
Tests for mlx_airy.airy against scipy.special.airy.

Author: Sheng-Kai Huang, 2026
"""

import numpy as np
import mlx.core as mx
import pytest
from scipy.special import airy as scipy_airy

from mlx_airy import airy


# --------------------------------------------------------------------------- #
#  Helpers
# --------------------------------------------------------------------------- #
def _compare(x_np, rtol=1e-4, atol=1e-7):
    """Run airy on x_np and compare all four outputs with scipy."""
    ref_ai, ref_aip, ref_bi, ref_bip = scipy_airy(x_np.astype(np.float64))

    x_mx = mx.array(x_np.astype(np.float32))
    ai, aip, bi, bip = airy(x_mx)
    mx.eval(ai, aip, bi, bip)

    np.testing.assert_allclose(np.array(ai), ref_ai.astype(np.float32), rtol=rtol, atol=atol,
                               err_msg="Ai mismatch")
    np.testing.assert_allclose(np.array(aip), ref_aip.astype(np.float32), rtol=rtol, atol=atol,
                               err_msg="Ai' mismatch")
    np.testing.assert_allclose(np.array(bi), ref_bi.astype(np.float32), rtol=rtol, atol=atol,
                               err_msg="Bi mismatch")
    np.testing.assert_allclose(np.array(bip), ref_bip.astype(np.float32), rtol=rtol, atol=atol,
                               err_msg="Bi' mismatch")


# --------------------------------------------------------------------------- #
#  Tests
# --------------------------------------------------------------------------- #
class TestAiryOrigin:
    """Test known values at x = 0."""

    def test_ai_zero(self):
        ai, aip, bi, bip = airy(mx.array([0.0]))
        mx.eval(ai, aip, bi, bip)
        np.testing.assert_allclose(np.array(ai), 0.35502805, rtol=1e-5)
        np.testing.assert_allclose(np.array(aip), -0.25881940, rtol=1e-5)
        np.testing.assert_allclose(np.array(bi), 0.61492663, rtol=1e-5)
        np.testing.assert_allclose(np.array(bip), 0.44828836, rtol=1e-5)


class TestTaylorRegion:
    """Test the Taylor series region |x| < 5."""

    def test_small_positive(self):
        x = np.array([0.5, 1.0, 2.0, 3.0, 4.0], dtype=np.float32)
        _compare(x)

    def test_small_negative(self):
        x = np.array([-0.5, -1.0, -2.0, -3.0, -4.0], dtype=np.float32)
        _compare(x)

    def test_near_zero(self):
        x = np.array([-0.01, -0.001, 0.0, 0.001, 0.01], dtype=np.float32)
        _compare(x, rtol=1e-3)


class TestAsymptoticPositive:
    """Test asymptotic expansion for x >= 5."""

    def test_moderate(self):
        x = np.array([5.0, 6.0, 8.0, 10.0], dtype=np.float32)
        _compare(x, rtol=1e-3, atol=1e-10)

    def test_large(self):
        """For large x, Ai is exponentially small; test Bi instead."""
        x = np.array([5.0, 7.0, 10.0], dtype=np.float32)
        ref_ai, ref_aip, ref_bi, ref_bip = scipy_airy(x.astype(np.float64))

        ai, aip, bi, bip = airy(mx.array(x))
        mx.eval(ai, aip, bi, bip)

        # Bi should match well
        np.testing.assert_allclose(np.array(bi), ref_bi.astype(np.float32),
                                   rtol=1e-3, err_msg="Bi large-x mismatch")


class TestAsymptoticNegative:
    """Test asymptotic expansion for x <= -5."""

    def test_moderate_neg(self):
        x = np.array([-5.0, -6.0, -8.0, -10.0], dtype=np.float32)
        _compare(x, rtol=1e-3)

    def test_large_neg(self):
        x = np.array([-10.0, -15.0, -20.0], dtype=np.float32)
        _compare(x, rtol=5e-3)


class TestBeyondChebyshev:
    """Test asymptotic region beyond Chebyshev segments (|x| > 30)."""

    def test_very_large_positive(self):
        x = np.array([31.0, 40.0, 50.0], dtype=np.float32)
        _compare(x, rtol=1e-3, atol=1e-30)

    def test_very_large_negative(self):
        x = np.array([-31.0, -40.0, -50.0], dtype=np.float32)
        _compare(x, rtol=1e-2, atol=1e-4)

    def test_boundary_30(self):
        """Test around the Chebyshev/asymptotic boundary."""
        x = np.array([29.0, 29.5, 30.5, 31.0], dtype=np.float32)
        _compare(x, rtol=1e-3, atol=1e-15)


class TestBroadRange:
    """Test across a broad range of x values."""

    def test_linspace(self):
        x = np.linspace(-12.0, 12.0, 200).astype(np.float32)
        _compare(x, rtol=5e-3, atol=1e-6)

    def test_wide_range(self):
        x = np.linspace(-25.0, 25.0, 500).astype(np.float32)
        _compare(x, rtol=5e-3, atol=1e-6)


class TestScalar:
    """Test scalar input."""

    def test_scalar(self):
        ai, aip, bi, bip = airy(mx.array(1.0))
        mx.eval(ai, aip, bi, bip)
        ref = scipy_airy(1.0)
        np.testing.assert_allclose(np.array(ai).item(), ref[0], rtol=1e-4)


class TestBatchDim:
    """Test that batched inputs work."""

    def test_2d(self):
        x_np = np.array([[0.0, 1.0], [-1.0, 2.0]], dtype=np.float32)
        x_mx = mx.array(x_np)
        ai, aip, bi, bip = airy(x_mx)
        mx.eval(ai, aip, bi, bip)
        assert np.array(ai).shape == (2, 2)


class TestDifferentialEquation:
    """Verify y'' - xy = 0 numerically using finite differences."""

    def test_ai_satisfies_ode(self):
        """Check that Ai''(x) ~ x * Ai(x) via finite differences."""
        x_np = np.linspace(-4.0, 4.0, 100).astype(np.float32)
        h = x_np[1] - x_np[0]

        ai, _, _, _ = airy(mx.array(x_np))
        mx.eval(ai)
        y = np.array(ai)

        # Second derivative via central differences
        y_pp = (y[2:] - 2 * y[1:-1] + y[:-2]) / h**2
        rhs = x_np[1:-1] * y[1:-1]

        # Should satisfy y'' = x*y
        mask = np.abs(rhs) > 1e-6
        if mask.sum() > 0:
            rel = np.abs((y_pp[mask] - rhs[mask]) / rhs[mask])
            assert np.median(rel) < 0.05, f"ODE residual too large: median {np.median(rel)}"
