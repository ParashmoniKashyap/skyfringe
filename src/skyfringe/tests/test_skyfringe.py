"""python -m pytest --pyargs skyfringe"""
import multiprocessing
import warnings

import numpy as np
import pytest

import skyfringe as sf
from skyfringe import _engine

PIXEL = 1e-7


def engines():
    names = ["numpy"]
    try:
        _engine._load_numba()
        names.append("numba")
    except Exception:
        pass
    return names


@pytest.fixture(params=engines())
def engine(request):
    sf.set_engine(request.param)
    yield request.param
    sf.set_engine("auto")


def points(n, reach=0.3, seed=0):
    return np.random.default_rng(seed).uniform(-reach / PIXEL, reach / PIXEL, (2, n))


def direct_sum(image, u, v, first_row="south"):
    """The Fourier sum written out, without any FFT or interpolation."""
    east, north = sf.sky_offsets(*image.shape, PIXEL, first_row=first_row)
    return np.array([np.sum(image * np.exp(2j * np.pi * (a * east + b * north))) for a, b in zip(u, v)])


@pytest.mark.parametrize("first_row", ["south", "north"])
@pytest.mark.parametrize("shape", [(32, 32), (30, 44)])
def test_exact_on_fourier_cells(engine, shape, first_row):
    image = np.random.default_rng(1).random(shape)
    k, m = np.meshgrid(np.arange(-shape[1] // 2, shape[1] // 2 + 1),
                       np.arange(-shape[0] // 2, shape[0] // 2 + 1))
    u, v = k.ravel() / (shape[1] * PIXEL), m.ravel() / (shape[0] * PIXEL)
    expected = direct_sum(image, u, v, first_row)
    found = sf.image_visibilities(image, PIXEL, u, v, first_row=first_row)
    assert np.allclose(found, expected, rtol=0, atol=1e-9 * image.sum())


def test_gaussian_between_cells(engine):
    n, width = 512, 6 * PIXEL
    east, north = sf.sky_offsets(n, n, PIXEL)
    image = np.exp(-(east ** 2 + north ** 2) / (2 * width ** 2))
    u, v = points(2000, 0.1)
    expected = image.sum() * np.exp(-2 * np.pi ** 2 * width ** 2 * (u ** 2 + v ** 2))
    limit = 1.4e-3 * image.sum()            # of linear interpolation on this grid
    assert np.allclose(sf.image_visibilities(image, PIXEL, u, v), expected, rtol=0, atol=limit)


def slow_reference(image, u, v, pa, dra, ddec, first_row):
    """Interpolation between directly summed Fourier cells, one point at a time."""
    rows, columns = image.shape
    out = []
    for a, b in zip(u, v):
        x = (a * np.cos(pa) - b * np.sin(pa)) * columns * PIXEL
        y = (a * np.sin(pa) + b * np.cos(pa)) * rows * PIXEL
        k, m = np.floor(x), np.floor(y)
        cells = direct_sum(image, np.array([k, k, k + 1, k + 1]) / (columns * PIXEL),
                           np.array([m, m + 1, m, m + 1]) / (rows * PIXEL), first_row)
        share = np.outer([k + 1 - x, x - k], [m + 1 - y, y - m]).ravel()
        phase = np.angle(np.sum(share * cells)) + 2 * np.pi * (a * dra + b * ddec)
        out.append(np.sum(share * np.abs(cells)) * np.exp(1j * phase))
    return np.array(out)


@pytest.mark.parametrize("first_row", ["south", "north"])
@pytest.mark.parametrize("shape", [(64, 64), (50, 72)])
def test_matches_slow_reference(engine, shape, first_row):
    image = np.random.default_rng(9).random(shape)
    u, v = points(300)
    where = dict(pa=0.4, dra=2.3 * PIXEL, ddec=-3.1 * PIXEL, first_row=first_row)
    expected = slow_reference(image, u, v, **where)
    found = sf.image_visibilities(image, PIXEL, u, v, **where)
    assert np.allclose(found, expected, rtol=0, atol=1e-11 * image.sum())


def test_shift_and_rotation(engine):
    n = 256
    east, north = sf.sky_offsets(n, n, PIXEL)
    blob = lambda x, y: np.exp(-((east - x) ** 2 + (north - y) ** 2) / (2 * (5 * PIXEL) ** 2))
    u, v = points(500, 0.05)
    shifted = sf.image_visibilities(blob(0, 0), PIXEL, u, v, dra=7 * PIXEL, ddec=-4 * PIXEL)
    assert np.allclose(shifted, sf.image_visibilities(blob(7 * PIXEL, -4 * PIXEL), PIXEL, u, v),
                       rtol=0, atol=5e-3 * blob(0, 0).sum())
    # a source to the north, turned by 90 degrees east of north, lies to the east
    turned = sf.image_visibilities(blob(0, 9 * PIXEL), PIXEL, u, v, pa=np.pi / 2)
    assert np.allclose(turned, sf.image_visibilities(blob(9 * PIXEL, 0), PIXEL, u, v),
                       rtol=0, atol=1e-9 * blob(0, 0).sum())


@pytest.mark.parametrize("threads", [1, 3])
def test_chisq_and_compare_agree(engine, threads):
    image = np.random.default_rng(2).random((128, 128))
    u, v = points(90000)
    re, im, weight = np.random.default_rng(3).random((3, u.size))
    vis = sf.image_visibilities(image, PIXEL, u, v, threads=threads)
    expected = np.sum(weight * ((vis.real - re) ** 2 + (vis.imag - im) ** 2))
    assert sf.image_chisq(image, PIXEL, u, v, re, im, weight, threads=threads) == pytest.approx(expected, rel=1e-12)
    again, chisq = sf.image_compare(image, PIXEL, u, v, re, im, weight, threads=threads)
    assert np.array_equal(again, vis) and chisq == pytest.approx(expected, rel=1e-12)


def test_empty_rows_and_empty_image(engine):
    image = np.zeros((64, 64))
    u, v = points(200)
    assert np.all(sf.image_visibilities(image, PIXEL, u, v) == 0)
    image[40, 20] = 2.0
    k, m = np.arange(-9, 10), np.arange(9, -10, -1)
    u, v = k / (64 * PIXEL), m / (64 * PIXEL)
    assert np.allclose(sf.image_visibilities(image, PIXEL, u, v), direct_sum(image, u, v))


@pytest.mark.parametrize("inc", [0.0, 0.9])
def test_profile_equals_its_image(engine, inc):
    intensity = np.exp(-np.arange(900) / 200.0) * 1e10
    grid = (intensity, 1e-10, PIXEL / 20, 128, PIXEL)
    u, v = points(5000)
    data = np.random.default_rng(4).random((3, u.size))
    where = dict(pa=0.7, dra=3 * PIXEL, ddec=PIXEL)
    image = sf.profile_image(*grid, inc=inc)
    expected, chisq = sf.image_compare(image, PIXEL, u, v, *data, **where)
    found = sf.profile_visibilities(*grid, u, v, inc=inc, **where)
    assert np.allclose(found, expected, rtol=0, atol=1e-11 * image.sum())
    assert sf.profile_chisq(*grid, u, v, *data, inc=inc, **where) == pytest.approx(chisq, rel=1e-10)
    again, same = sf.profile_compare(*grid, u, v, *data, inc=inc, **where)
    assert np.array_equal(again, found) and same == pytest.approx(chisq, rel=1e-10)


def test_central_pixel_is_exact(engine):
    dr, rmin, edge = PIXEL / 14, PIXEL / 50, PIXEL / 2
    intensity = 1.0 / (rmin + dr * np.arange(400)) ** 0.8
    r = np.linspace(rmin, edge, 2000001)
    f = np.interp(r, rmin + dr * np.arange(400), intensity) * r
    truth = 2 * np.sum((f[1:] + f[:-1]) / 2 * np.diff(r)) / (edge ** 2 - rmin ** 2)
    found = sf.profile_image(intensity, rmin, dr, 64, PIXEL)[32, 32] / PIXEL ** 2
    assert found == pytest.approx(truth, rel=1e-9)


def test_single_precision(engine):
    image = np.random.default_rng(5).random((128, 128))
    u, v = points(3000)
    double = sf.image_visibilities(image, PIXEL, u, v)
    single = sf.image_visibilities(image, PIXEL, u, v, precision="single")
    assert np.allclose(single, double, rtol=0, atol=1e-5 * abs(double).max())


def test_input_errors(engine):
    good, (u, v) = np.ones((8, 8)), points(10)
    for image in (np.ones((7, 8)), np.ones(8)):
        with pytest.raises(ValueError, match="even number"):
            sf.image_visibilities(image, PIXEL, u, v)
    with pytest.raises(ValueError, match="equal length"):
        sf.image_visibilities(good, PIXEL, u, v[:-1])
    with pytest.raises(ValueError, match="longest baseline"):
        sf.image_visibilities(good, PIXEL, [0.6 / PIXEL], [0.0])
    with pytest.raises(ValueError, match="finite"):
        sf.image_visibilities(good, PIXEL, [np.nan, 1.0], [0.0, 1.0])
    with pytest.raises(ValueError, match="first_row"):
        sf.image_visibilities(good, PIXEL, u, v, first_row="lower")
    with pytest.raises(ValueError, match="threads"):
        sf.image_visibilities(good, PIXEL, u, v, threads=0)
    with pytest.raises(ValueError, match="rmin"):
        sf.profile_image(np.ones(9), PIXEL, PIXEL, 8, PIXEL)


def test_suggested_grid_passes_its_check():
    u, v = points(1000, seed=6)
    npix, pixel = sf.suggest_grid(u, v)
    assert npix % 2 == 0
    sf.check_grid(u, v, npix, pixel)
    with pytest.raises(ValueError, match="too large"):
        sf.check_grid(u, v, npix, 2 * pixel)
    with pytest.raises(ValueError, match="too small"):
        sf.check_grid(u, v, npix // 20, pixel)


def _in_child(args):
    return sf.image_chisq(*args, threads=2)


@pytest.mark.skipif("fork" not in multiprocessing.get_all_start_methods(), reason="no fork here")
def test_fork_after_use(engine):
    """DRive forks worker processes between likelihood calls."""
    image = np.random.default_rng(7).random((512, 512))
    u, v = points(60000)
    args = (image, PIXEL, u, v, *np.random.default_rng(8).random((3, u.size)))
    expected = sf.image_chisq(*args, threads=2)
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)      # "multi-threaded ... fork()"
        with multiprocessing.get_context("fork").Pool(2) as pool:
            found = pool.map_async(_in_child, [args] * 4).get(timeout=120)
    assert found == [expected] * 4
