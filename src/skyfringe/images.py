"""Model images: visibilities and chi-square."""
import numpy as np

from . import _engine, _spectrum
from ._core import Request, check_pixel, real_type
from ._platform import Workers

_ROW_SIGN = {"south": -1.0, "north": 1.0}


def _run(image, pixel, u, v, data, want_vis, pa, dra, ddec, first_row, threads, precision):
    image = np.ascontiguousarray(image, dtype=real_type(precision))
    if image.ndim != 2 or min(image.shape) < 2 or image.shape[0] % 2 or image.shape[1] % 2:
        raise ValueError("the image must be 2D with an even number of rows and columns, "
                         "got shape {}".format(image.shape))
    if first_row not in _ROW_SIGN:
        raise ValueError("first_row must be 'south' or 'north', got {!r}".format(first_row))
    pixel = check_pixel(pixel)
    rows, columns = image.shape
    request = Request(u, v, data, pa, dra, ddec, want_vis)
    with Workers(threads) as workers:
        needed, _ = request.cells_needed(rows, columns, pixel, workers)
        spec = _spectrum.of_image(image, needed, workers)
        return request.read(_engine.loops().read_general, spec, rows,
                            columns * pixel, _ROW_SIGN[first_row] * rows * pixel, workers)


def image_visibilities(image, pixel, u, v, *, pa=0.0, dra=0.0, ddec=0.0,
                       first_row="south", threads=None, precision="double"):
    """
    Complex visibilities of an image at the given (u, v) points.

    image     : 2D array in Jy/pixel. Column 0 is the east edge, the sky centre is
                the centre of pixel (rows/2, columns/2). Both sizes must be even.
    pixel     : pixel size in radians.
    u, v      : baseline coordinates in wavelengths.
    pa        : rotation of the image, east of north, in radians.
    dra, ddec : shift of the source to the east and to the north, in radians.
    first_row : "south" if image[0] is the southern edge (FITS, RADMC-3D,
                matplotlib origin="lower"), "north" otherwise.
    threads   : CPU threads; default OMP_NUM_THREADS or all available CPUs.
    precision : "double" or "single".
    """
    return _run(image, pixel, u, v, None, True, pa, dra, ddec, first_row, threads, precision)[0]


def image_chisq(image, pixel, u, v, re, im, weight, *, pa=0.0, dra=0.0, ddec=0.0,
                first_row="south", threads=None, precision="double"):
    """Sum of weight * |model - data|^2. For the arguments see image_visibilities()."""
    return _run(image, pixel, u, v, (re, im, weight), False, pa, dra, ddec,
                first_row, threads, precision)[1]


def image_compare(image, pixel, u, v, re, im, weight, *, pa=0.0, dra=0.0, ddec=0.0,
                  first_row="south", threads=None, precision="double"):
    """(visibilities, chi-square) from a single transform of the image."""
    return _run(image, pixel, u, v, (re, im, weight), True, pa, dra, ddec,
                first_row, threads, precision)
