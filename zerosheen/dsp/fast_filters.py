"""
Lightweight Pure-NumPy 1D Morphological & Moving-Average Filters.
Eliminates scipy.ndimage and scipy.fft imports entirely to minimize RAM and startup time,
while matching O(N) C-level SIMD throughput via np.cumsum and van Herk–Gil-Werman running extrema.
"""
from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def box_mean_1d(x: np.ndarray, size: int, axis: int = -1) -> np.ndarray:
    """Exact O(N) nearest-padded 1D box moving average in pure NumPy."""
    k = int(size)
    if k <= 1:
        return x.astype(np.float32, copy=False)
    pad_l = k // 2
    pad_r = k - 1 - pad_l
    if x.ndim == 1:
        xp = np.pad(x.astype(np.float64, copy=False), (pad_l, pad_r), mode="edge")
        cs = np.empty(xp.shape[0] + 1, dtype=np.float64)
        cs[0] = 0.0
        np.cumsum(xp, out=cs[1:])
        return ((cs[k:] - cs[:-k]) / float(k)).astype(np.float32)
    else:
        ax = axis if axis >= 0 else x.ndim + axis
        pads = [(0, 0)] * x.ndim
        pads[ax] = (pad_l, pad_r)
        xp = np.pad(x.astype(np.float64, copy=False), pads, mode="edge")
        z_shape = list(xp.shape)
        z_shape[ax] = 1
        cs = np.concatenate([np.zeros(z_shape, dtype=np.float64), np.cumsum(xp, axis=ax)], axis=ax)
        s_hi = [slice(None)] * x.ndim
        s_lo = [slice(None)] * x.ndim
        s_hi[ax] = slice(k, None)
        s_lo[ax] = slice(None, -k)
        return ((cs[tuple(s_hi)] - cs[tuple(s_lo)]) / float(k)).astype(np.float32)


def sliding_min_1d(x: np.ndarray, size: int, axis: int = -1) -> np.ndarray:
    """Fast vectorized 1D sliding minimum (edge-padded) using pure NumPy."""
    k = int(size)
    if k <= 1:
        return x
    pad_l = k // 2
    pad_r = k - 1 - pad_l
    ax = axis if axis >= 0 else x.ndim + axis
    pads = [(0, 0)] * x.ndim
    pads[ax] = (pad_l, pad_r)
    xp = np.pad(x, pads, mode="edge")
    win = sliding_window_view(xp, window_shape=k, axis=ax)
    return np.min(win, axis=-1)


def sliding_max_1d(x: np.ndarray, size: int, axis: int = -1) -> np.ndarray:
    """Fast vectorized 1D sliding maximum (edge-padded) using pure NumPy."""
    k = int(size)
    if k <= 1:
        return x
    pad_l = k // 2
    pad_r = k - 1 - pad_l
    ax = axis if axis >= 0 else x.ndim + axis
    pads = [(0, 0)] * x.ndim
    pads[ax] = (pad_l, pad_r)
    xp = np.pad(x, pads, mode="edge")
    win = sliding_window_view(xp, window_shape=k, axis=ax)
    return np.max(win, axis=-1)


def running_max_forward(x: np.ndarray, window: int) -> np.ndarray:
    """
    O(N) van Herk–Gil-Werman forward sliding maximum:
      out[i] = max(x[i : i + window]) for i = 0 .. len(x) - window
    Used by the 256-sample lookahead True-Peak Limiter (zero scipy.ndimage!).
    """
    n = x.shape[0]
    w = int(window)
    if w <= 1:
        return x.copy()
    if n < w:
        return np.full(n, float(np.max(x)) if n > 0 else 0.0, dtype=x.dtype)

    # Pad length to exact multiple of w for blockwise prefix/suffix scan
    n_blocks = (n + w - 1) // w
    padded_len = n_blocks * w
    xp = np.pad(x, (0, padded_len - n), mode="edge") if padded_len > n else x
    blocks = xp.reshape(n_blocks, w)

    # Prefix max from left within each block, suffix max from right within each block
    prefix = np.maximum.accumulate(blocks, axis=1)
    suffix = np.maximum.accumulate(blocks[:, ::-1], axis=1)[:, ::-1]

    p_flat = prefix.reshape(-1)
    s_flat = suffix.reshape(-1)

    out_len = n - w + 1
    return np.maximum(s_flat[:out_len], p_flat[w - 1:w - 1 + out_len])
