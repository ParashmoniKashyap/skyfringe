"""Axisymmetric models given as a radial brightness profile."""
from math import ceil, cos

import numpy as np

from . import _engine, _spectrum
from ._core import Request, check_pixel, real_type
from ._platform import Workers


def _central_pixel(intensity, rmin, dr, edge):
    """
    Mean brightness between rmin and edge (half a pixel).

    The profile is linear between its samples, so the integral of I(r) r dr is
    known exactly; nothing is assumed about how fine the sampling is.
    """
    r = rmin + dr * np.arange(intensity.size)
    inside = r < edge
    nodes = np.append(r[inside], min(edge, r[-1]))
    values = np.append(intensity[inside], np.interp(nodes[-1], r, intensity))
    a, b, fa, fb = nodes[:-1], nodes[1:], values[:-1], values[1:]
    integral = np.sum((b - a) * (fa * (2 * a + b) + fb * (a + 2 * b))) / 6.0
    return 2.0 * integral / (edge ** 2 - rmin ** 2)


def _quadrant(intensity, rmin, dr, npix, pixel, inc, dtype, workers):
    intensity = np.ascontiguousarray(intensity, dtype=np.float64)
    if intensity.ndim != 1 or intensity.size < 2:
        raise ValueError("intensity must be a 1D array with at least 2 values")
    if npix != int(npix) or npix < 2 or npix % 2:
        raise ValueError("npix must be a positive even number, got {}".format(npix))
    if not dr > 0 or not 0 <= rmin < pixel / 2:
        raise ValueError("need dr > 0 and 0 <= rmin < pixel/2, got dr={}, rmin={}, pixel={}".format(
            dr, rmin, pixel))
    squeeze = abs(cos(inc))
    if squeeze < 1e-6:
        raise ValueError("an exactly edge-on disk (inc = 90 deg) has no thickness to image")
    size = min(int(ceil((rmin + dr * intensity.size) / pixel)), int(npix) // 2)
    quadrant = np.zeros((size + 1, size + 1), dtype=dtype)
    loops = _engine.loops()
    workers.split(lambda a, b: loops.paint(quadrant, intensity, float(rmin), float(dr),
                                           pixel / squeeze, pixel, a, b),
                  size + 1, _spectrum.grain(size + 1))
    quadrant[0, 0] = _central_pixel(intensity, rmin, dr, pixel / 2)
    quadrant *= pixel ** 2                  # Jy/sr -> Jy/pixel
    return quadrant


def _run(intensity, rmin, dr, npix, pixel, u, v, data, want_vis,
         inc, pa, dra, ddec, threads, precision):
    pixel = check_pixel(pixel)
    request = Request(u, v, data, pa, dra, ddec, want_vis)
    with Workers(threads) as workers:
        quadrant = _quadrant(intensity, rmin, dr, npix, pixel, inc, real_type(precision), workers)
        npix = int(npix)
        columns, rows = request.cells_needed(npix, npix, pixel, workers)
        spec = _spectrum.of_symmetric(quadrant, npix // 2, columns, rows, workers)
        return request.read(_engine.loops().read_symmetric, spec, npix,
                            npix * pixel, npix * pixel, workers)


def profile_visibilities(intensity, rmin, dr, npix, pixel, u, v, *, inc=0.0, pa=0.0,
                         dra=0.0, ddec=0.0, threads=None, precision="double"):
    """
    Complex visibilities of a flat, axisymmetric source.

    intensity : brightness in Jy/sr at the radii rmin, rmin + dr, rmin + 2 dr, ...
    rmin, dr  : in radians; rmin must be smaller than half a pixel.
    npix      : size of the (square) image that is transformed; see suggest_grid().
    inc       : inclination in radians; pa is the position angle of the major axis.
    The other arguments are those of image_visibilities().
    """
    return _run(intensity, rmin, dr, npix, pixel, u, v, None, True,
                inc, pa, dra, ddec, threads, precision)[0]


def profile_chisq(intensity, rmin, dr, npix, pixel, u, v, re, im, weight, *, inc=0.0, pa=0.0,
                  dra=0.0, ddec=0.0, threads=None, precision="double"):
    """Sum of weight * |model - data|^2. For the arguments see profile_visibilities()."""
    return _run(intensity, rmin, dr, npix, pixel, u, v, (re, im, weight), False,
                inc, pa, dra, ddec, threads, precision)[1]


def profile_compare(intensity, rmin, dr, npix, pixel, u, v, re, im, weight, *, inc=0.0, pa=0.0,
                    dra=0.0, ddec=0.0, threads=None, precision="double"):
    """(visibilities, chi-square) from a single transform."""
    return _run(intensity, rmin, dr, npix, pixel, u, v, (re, im, weight), True,
                inc, pa, dra, ddec, threads, precision)


def profile_image(intensity, rmin, dr, npix, pixel, *, inc=0.0, threads=None):
    """The image in Jy/pixel that the profile functions transform (major axis north-south)."""
    pixel = check_pixel(pixel)
    with Workers(threads) as workers:
        quadrant = _quadrant(intensity, rmin, dr, npix, pixel, inc, np.float64, workers)
    size, half = quadrant.shape[0] - 1, int(npix) // 2
    offset = np.abs(np.arange(int(npix)) - half)
    padded = np.zeros((half + 1, half + 1))
    padded[:size + 1, :size + 1] = quadrant
    return padded[np.ix_(offset, offset)]
