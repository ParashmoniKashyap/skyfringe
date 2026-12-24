"""Choosing an image grid that suits the observed baselines."""
from math import ceil

import numpy as np
from scipy.fft import next_fast_len

from ._core import check_pixel, vectors


def _baselines(u, v):
    u, v = vectors(u=u, v=v)
    length = np.hypot(u, v)
    if length.size == 0 or not np.all(np.isfinite(length)) or length.min() <= 0:
        raise ValueError("u and v must be finite and must not contain a zero-length baseline")
    return length.min(), length.max()


def suggest_grid(u, v, *, cells=3.0, sampling=2.5, min_field=0.0):
    """
    (npix, pixel) of a square image that represents the (u, v) points well.

    cells     : Fourier cells across the shortest baseline (sets the field of view).
    sampling  : how much finer than the Nyquist limit of the longest baseline the
                pixels are.
    min_field : smallest acceptable field of view in radians, e.g. the primary beam.

    npix is the next even size with a fast Fourier transform, not just a power of two.
    """
    shortest, longest = _baselines(u, v)
    pixel = 1.0 / (2.0 * sampling * longest)
    half = int(ceil(max(cells / shortest, min_field) / pixel / 2.0))
    return 2 * next_fast_len(half, real=True), pixel


def check_grid(u, v, npix, pixel, *, min_field=0.0):
    """Raise ValueError if an image of npix pixels cannot represent the (u, v) points."""
    pixel = check_pixel(pixel)
    shortest, longest = _baselines(u, v)
    field = npix * pixel
    if longest * pixel > 0.25:
        raise ValueError("pixels too large: need at most {:.6g} rad, got {:.6g}".format(
            0.25 / longest, pixel))
    if field * shortest < 0.6:
        raise ValueError("field of view too small: need at least {:.6g} rad, got {:.6g}".format(
            0.6 / shortest, field))
    if field < min_field:
        raise ValueError("field of view {:.6g} rad is smaller than min_field {:.6g}".format(
            field, min_field))


def sky_offsets(rows, columns, pixel, *, first_row="south"):
    """
    2D arrays (east, north): offset of every pixel centre from the sky centre.

    Use them to paint a model image, e.g. np.exp(-(east**2 + north**2) / 2 / width**2).
    """
    if first_row not in ("south", "north"):
        raise ValueError("first_row must be 'south' or 'north', got {!r}".format(first_row))
    east = (columns // 2 - np.arange(columns)) * pixel
    north = (np.arange(rows) - rows // 2) * pixel
    if first_row == "north":
        north = -north
    return np.meshgrid(east, north)
