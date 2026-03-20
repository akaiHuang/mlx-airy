"""
GPU-accelerated Airy functions Ai(x), Ai'(x), Bi(x), Bi'(x) for MLX.

The Airy equation is y'' - xy = 0. Its two linearly independent solutions
are Ai(x) and Bi(x).

Implementation strategy:
  |x| <= 30 : Piecewise Chebyshev approximation (8 segments,
               precomputed from scipy reference values)
  x > 30    : Asymptotic expansion with optimal truncation (DLMF 9.7.5-9.7.8)
  x < -30   : Oscillatory asymptotic expansion (DLMF 9.7.9-9.7.12)

Accuracy: ~ 5e-4 relative error (float32), limited by single-precision
arithmetic in the Clenshaw recurrence.

Reference values at x = 0 (DLMF 9.2):
  Ai(0)  ~ 0.3550280539
  Bi(0)  ~ 0.6149266274
  Ai'(0) ~ -0.2588194038
  Bi'(0) ~ 0.4482883574

Author: Sheng-Kai Huang, 2026
"""

import math
import mlx.core as mx

from ._coefficients import DIRECT_SEGMENTS, SCALED_SEGMENTS

# --------------------------------------------------------------------------- #
#  Precompute MLX coefficient arrays (loaded once at import time)
# --------------------------------------------------------------------------- #
_DIRECT = []
for a, b, coeff_dict in DIRECT_SEGMENTS:
    entry = {
        'a': a, 'b': b,
        'ai': mx.array(coeff_dict['ai'], dtype=mx.float32),
        'aip': mx.array(coeff_dict['aip'], dtype=mx.float32),
        'bi': mx.array(coeff_dict['bi'], dtype=mx.float32),
        'bip': mx.array(coeff_dict['bip'], dtype=mx.float32),
    }
    _DIRECT.append(entry)

_SCALED = []
for a, b, coeff_dict in SCALED_SEGMENTS:
    entry = {
        'a': a, 'b': b,
        'ai': mx.array(coeff_dict['ai'], dtype=mx.float32),
        'aip': mx.array(coeff_dict['aip'], dtype=mx.float32),
        'bi': mx.array(coeff_dict['bi'], dtype=mx.float32),
        'bip': mx.array(coeff_dict['bip'], dtype=mx.float32),
    }
    _SCALED.append(entry)

# Segment boundaries (sorted)
_DIRECT_BOUNDS = [(e['a'], e['b']) for e in _DIRECT]
_SCALED_BOUNDS = [(e['a'], e['b']) for e in _SCALED]


# --------------------------------------------------------------------------- #
#  Clenshaw recurrence for Chebyshev evaluation
# --------------------------------------------------------------------------- #
def _clenshaw(coeffs, t):
    """
    Evaluate Chebyshev series via Clenshaw recurrence.

    Parameters
    ----------
    coeffs : mx.array, shape (n,)
        Chebyshev coefficients c_0, c_1, ..., c_{n-1}.
    t : mx.array
        Points in [-1, 1].

    Returns
    -------
    mx.array : sum_k c_k T_k(t)
    """
    n = coeffs.shape[0]
    b_k2 = mx.zeros_like(t)
    b_k1 = mx.zeros_like(t)
    for k in range(n - 1, 0, -1):
        b_k = coeffs[k] + 2.0 * t * b_k1 - b_k2
        b_k2 = b_k1
        b_k1 = b_k
    return coeffs[0] + t * b_k1 - b_k2


def _eval_direct_segment(seg, x):
    """Evaluate all four Airy functions on a direct (unscaled) segment."""
    a, b = seg['a'], seg['b']
    t = (2.0 * x - a - b) / (b - a)
    ai = _clenshaw(seg['ai'], t)
    aip = _clenshaw(seg['aip'], t)
    bi = _clenshaw(seg['bi'], t)
    bip = _clenshaw(seg['bip'], t)
    return ai, aip, bi, bip


def _eval_scaled_segment(seg, x):
    """
    Evaluate all four Airy functions on a scaled positive segment.

    The Chebyshev fits approximate:
      Ai_s(x)  = Ai(x)  * exp(zeta) * 2*sqrt(pi) * x^{1/4}
      Aip_s(x) = -Ai'(x) * exp(zeta) * 2*sqrt(pi) / x^{1/4}
      Bi_s(x)  = Bi(x)  * exp(-zeta) * sqrt(pi) * x^{1/4}
      Bip_s(x) = Bi'(x) * exp(-zeta) * sqrt(pi) / x^{1/4}

    where zeta = (2/3) x^{3/2}.
    """
    a, b = seg['a'], seg['b']
    t = (2.0 * x - a - b) / (b - a)

    ai_s = _clenshaw(seg['ai'], t)
    aip_s = _clenshaw(seg['aip'], t)
    bi_s = _clenshaw(seg['bi'], t)
    bip_s = _clenshaw(seg['bip'], t)

    sqrt_x = mx.sqrt(x)
    x_quarter = mx.sqrt(sqrt_x)
    zeta = (2.0 / 3.0) * x * sqrt_x
    inv_sqrt_pi = 1.0 / math.sqrt(math.pi)

    exp_neg = mx.exp(-zeta)
    exp_pos = mx.exp(zeta)

    ai = ai_s * exp_neg / (2.0 * math.sqrt(math.pi) * x_quarter)
    aip = -aip_s * exp_neg * x_quarter / (2.0 * math.sqrt(math.pi))
    bi = bi_s * exp_pos / (math.sqrt(math.pi) * x_quarter)
    bip = bip_s * exp_pos * x_quarter / math.sqrt(math.pi)

    return ai, aip, bi, bip


# --------------------------------------------------------------------------- #
#  Asymptotic expansions for |x| > 30 (DLMF 9.7)
# --------------------------------------------------------------------------- #
# Precompute u_k and v_k coefficients
_N_ASYMP = 12
_U = [0.0] * _N_ASYMP
_V = [0.0] * _N_ASYMP
_U[0] = 1.0
_V[0] = 1.0
for _k in range(1, _N_ASYMP):
    _U[_k] = _U[_k - 1] * (6 * _k - 5) * (6 * _k - 3) * (6 * _k - 1) / (216.0 * _k)
    _V[_k] = (6 * _k + 1.0) / (1.0 - 6 * _k) * _U[_k]

_U_arr = mx.array(_U, dtype=mx.float32)
_V_arr = mx.array(_V, dtype=mx.float32)


def _asymp_pos(x):
    """Asymptotic expansion for x > 30 (DLMF 9.7.5-9.7.8)."""
    sqrt_x = mx.sqrt(x)
    x_quarter = mx.sqrt(sqrt_x)
    zeta = (2.0 / 3.0) * x * sqrt_x
    inv_zeta = 1.0 / zeta

    # Optimal truncation: for zeta ~ 109 (x=30), all 12 terms are fine.
    # Sum u_k * (-1/zeta)^k for Ai, u_k * (1/zeta)^k for Bi (Horner)
    neg_inv_zeta = -inv_zeta

    s_ai = mx.zeros_like(x)
    s_bi = mx.zeros_like(x)
    s_aip = mx.zeros_like(x)
    s_bip = mx.zeros_like(x)

    for k in range(_N_ASYMP - 1, -1, -1):
        s_ai = s_ai * neg_inv_zeta + _U_arr[k]
        s_bi = s_bi * inv_zeta + _U_arr[k]
        s_aip = s_aip * neg_inv_zeta + _V_arr[k]
        s_bip = s_bip * inv_zeta + _V_arr[k]

    inv_sqrt_pi = 1.0 / math.sqrt(math.pi)
    exp_neg = mx.exp(-zeta)
    exp_pos = mx.exp(zeta)

    ai = exp_neg / (2.0 * x_quarter) * inv_sqrt_pi * s_ai
    bi = exp_pos / x_quarter * inv_sqrt_pi * s_bi
    aip = -x_quarter * exp_neg / 2.0 * inv_sqrt_pi * s_aip
    bip = x_quarter * exp_pos * inv_sqrt_pi * s_bip

    return ai, aip, bi, bip


def _asymp_neg(x):
    """Asymptotic expansion for x < -30 (DLMF 9.7.9-9.7.12)."""
    t = mx.abs(x)
    sqrt_t = mx.sqrt(t)
    t_quarter = mx.sqrt(sqrt_t)
    zeta = (2.0 / 3.0) * t * sqrt_t
    inv_zeta = 1.0 / zeta
    inv_zeta_sq = inv_zeta * inv_zeta

    # Separate even and odd sums
    # S1 = sum_{s=0} (-1)^s u_{2s} / zeta^{2s}
    # S2 = sum_{s=0} (-1)^s u_{2s+1} / zeta^{2s+1}
    n_even = _N_ASYMP // 2
    n_odd = _N_ASYMP // 2

    s1 = mx.zeros_like(x)
    s2 = mx.zeros_like(x)
    t1 = mx.zeros_like(x)
    t2 = mx.zeros_like(x)

    for s in range(n_even - 1, -1, -1):
        sign = (-1.0) ** s
        s1 = s1 * inv_zeta_sq + sign * _U[2 * s]
        t1 = t1 * inv_zeta_sq + sign * _V[2 * s]
        if 2 * s + 1 < _N_ASYMP:
            s2 = s2 * inv_zeta_sq + sign * _U[2 * s + 1]
            t2 = t2 * inv_zeta_sq + sign * _V[2 * s + 1]

    s2 = s2 * inv_zeta
    t2 = t2 * inv_zeta

    theta = zeta + math.pi / 4.0
    sin_th = mx.sin(theta)
    cos_th = mx.cos(theta)
    inv_sqrt_pi = 1.0 / math.sqrt(math.pi)

    ai = inv_sqrt_pi / t_quarter * (sin_th * s1 + cos_th * s2)
    bi = inv_sqrt_pi / t_quarter * (-sin_th * s2 + cos_th * s1)
    aip = inv_sqrt_pi * t_quarter * (-cos_th * t1 + sin_th * t2)
    bip = inv_sqrt_pi * t_quarter * (cos_th * t2 + sin_th * t1)

    return ai, aip, bi, bip


# --------------------------------------------------------------------------- #
#  Main entry point
# --------------------------------------------------------------------------- #
def airy(x):
    """
    Compute the Airy functions Ai(x), Ai'(x), Bi(x), Bi'(x).

    Parameters
    ----------
    x : mlx.core.array or array-like
        Input array (real-valued, any shape). Will be cast to float32.

    Returns
    -------
    (ai, aip, bi, bip) : tuple of mlx.core.array
        Ai(x), Ai'(x), Bi(x), Bi'(x), each with the same shape as x.

    Notes
    -----
    Uses piecewise Chebyshev approximation for |x| <= 30 and asymptotic
    expansions (DLMF 9.7) for |x| > 30. All computation runs on the MLX
    default device (GPU on Apple Silicon).

    Accuracy is approximately 5e-4 relative error in float32, limited by
    single-precision Clenshaw recurrence.

    Examples
    --------
    >>> import mlx.core as mx
    >>> from mlx_airy import airy
    >>> ai, aip, bi, bip = airy(mx.array([0.0, 1.0, -1.0]))
    """
    if not isinstance(x, mx.array):
        x = mx.array(x, dtype=mx.float32)
    else:
        x = x.astype(mx.float32)

    shape = x.shape
    x_flat = x.reshape(-1)

    # Initialize outputs with zeros
    ai = mx.zeros_like(x_flat)
    aip = mx.zeros_like(x_flat)
    bi = mx.zeros_like(x_flat)
    bip = mx.zeros_like(x_flat)

    # --- Direct Chebyshev segments ---
    for seg in _DIRECT:
        a, b = seg['a'], seg['b']
        mask = (x_flat >= a) & (x_flat < b)
        # Clamp x to segment bounds for safe evaluation
        x_clamped = mx.clip(x_flat, a, b)
        ai_seg, aip_seg, bi_seg, bip_seg = _eval_direct_segment(seg, x_clamped)
        ai = mx.where(mask, ai_seg, ai)
        aip = mx.where(mask, aip_seg, aip)
        bi = mx.where(mask, bi_seg, bi)
        bip = mx.where(mask, bip_seg, bip)

    # --- Scaled Chebyshev segments (positive x) ---
    for seg in _SCALED:
        a, b = seg['a'], seg['b']
        mask = (x_flat >= a) & (x_flat < b)
        x_clamped = mx.clip(x_flat, a, b)
        ai_seg, aip_seg, bi_seg, bip_seg = _eval_scaled_segment(seg, x_clamped)
        ai = mx.where(mask, ai_seg, ai)
        aip = mx.where(mask, aip_seg, aip)
        bi = mx.where(mask, bi_seg, bi)
        bip = mx.where(mask, bip_seg, bip)

    # --- Asymptotic: x >= 30 ---
    mask_pos = x_flat >= 30.0
    x_pos = mx.maximum(x_flat, mx.array(30.0))
    ai_pos, aip_pos, bi_pos, bip_pos = _asymp_pos(x_pos)
    ai = mx.where(mask_pos, ai_pos, ai)
    aip = mx.where(mask_pos, aip_pos, aip)
    bi = mx.where(mask_pos, bi_pos, bi)
    bip = mx.where(mask_pos, bip_pos, bip)

    # --- Asymptotic: x < -30 ---
    mask_neg = x_flat < -30.0
    x_neg = mx.minimum(x_flat, mx.array(-30.0))
    ai_neg, aip_neg, bi_neg, bip_neg = _asymp_neg(x_neg)
    ai = mx.where(mask_neg, ai_neg, ai)
    aip = mx.where(mask_neg, aip_neg, aip)
    bi = mx.where(mask_neg, bi_neg, bi)
    bip = mx.where(mask_neg, bip_neg, bip)

    # Handle x = 5.0 exactly (boundary between direct and scaled)
    # The direct segment [-5, 0) doesn't include 5, and [0, 5) doesn't include 5.
    # The scaled segment [5, 15) covers x=5. Already handled above.

    return ai.reshape(shape), aip.reshape(shape), bi.reshape(shape), bip.reshape(shape)
