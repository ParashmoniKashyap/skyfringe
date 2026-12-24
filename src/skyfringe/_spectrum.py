"""
Fourier transforms that calculate only what the (u, v) points need.

Spectra are stored as [v cell, u cell].
"""
import numpy as np
from scipy import fft as sp_fft

BLOCK = 64              # rows transformed at a time, to stay in the CPU cache
SMALL = 2 ** 18         # array elements per thread below which threads do not pay off


def grain(length):
    """Fewest transforms of this length that are worth a thread of their own."""
    return max(16, SMALL // length)


def _store(result, target):
    if not np.may_share_memory(result, target):
        target[...] = result


def of_image(image, columns, workers):
    """
    Spectrum of a real image, for every v cell and the u cells 0 ... columns-1.

    Rows without any flux at the top and bottom are skipped, and so are the
    u cells beyond the longest baseline.
    """
    rows = image.shape[0]
    kind = np.complex64 if image.dtype == np.float32 else np.complex128
    spec = np.zeros((rows, columns), dtype=kind)
    first, stop = 0, rows
    while first < stop and not image[first].any():
        first += 1
    while stop > first and not image[stop - 1].any():
        stop -= 1
    if first == stop:
        return spec

    def along_u(a, b):
        for i in range(first + a, first + b, BLOCK):
            j = min(i + BLOCK, first + b)
            spec[i:j] = sp_fft.rfft(image[i:j], axis=1)[:, :columns]

    def along_v(a, b):
        part = spec[:, a:b]
        _store(sp_fft.fft(part, axis=0, overwrite_x=True), part)

    workers.split(along_u, stop - first, grain(image.shape[1]))
    workers.split(along_v, columns, grain(rows))
    return spec


def of_symmetric(quadrant, half, columns, rows, workers):
    """
    Spectrum of an image that is mirror-symmetric in both directions.

    `quadrant` holds the pixels from the centre outwards; pixels up to `half`
    that it does not contain are empty. The spectrum is real and symmetric too,
    so cosine transforms of one quadrant replace the full 2D transform.
    """
    ny, nx = quadrant.shape
    spec = np.zeros((half + 1, columns), dtype=quadrant.dtype)

    def along_u(a, b):
        for i in range(a, b, BLOCK):
            j = min(i + BLOCK, b)
            padded = np.zeros((j - i, half + 1), dtype=quadrant.dtype)
            padded[:, :nx] = quadrant[i:j]
            spec[i:j] = sp_fft.dct(padded, type=1, axis=1, overwrite_x=True)[:, :columns]

    def along_v(a, b):
        part = spec[:, a:b]
        _store(sp_fft.dct(part, type=1, axis=0, overwrite_x=True), part)

    workers.split(along_u, ny, grain(half))
    workers.split(along_v, columns, grain(half))
    return spec[:rows]
