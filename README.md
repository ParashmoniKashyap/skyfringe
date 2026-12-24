# skyfringe

skyfringe calculates what an interferometer such as ALMA would measure for a model of the
sky. You give it a model image, or a radial brightness profile of a disk, and the (u, v)
points of your observation. It returns

* the **visibilities** of the model at those points, and/or
* the **chi-square** between the model and your data.

It is pure Python: there is nothing to compile, and it runs on Python 3.10 and newer.

Contents:
[Installation](#installation) ·
[Quick start](#quick-start) ·
[Units and orientation](#units-and-orientation) ·
[Your own data](#your-own-data) ·
[Choosing the image size](#choosing-the-image-size) ·
[Model images](#model-images) ·
[Radial profiles](#radial-profiles) ·
[Fitting](#fitting) ·
[RADMC-3D and DRive](#radmc-3d-and-drive) ·
[Speed](#speed) ·
[Error messages](#error-messages) ·
[All functions](#all-functions)

## Installation

From this folder:

```bash
pip install .
```

On another machine, such as a server without administrator rights, copy the single file
`dist/skyfringe-1.0.0-py3-none-any.whl` there and run

```bash
pip install skyfringe-1.0.0-py3-none-any.whl
```

The same file works on every operating system and every supported Python version.
NumPy and SciPy are required. pip also installs Numba, which makes skyfringe faster, on the
Python versions that Numba supports. Without Numba the results are the same.

Check the installation:

```bash
python -c "import skyfringe; print(skyfringe.engine_info())"
```

`'engine': 'numba'` means that the fast version is active.

## Quick start

This complete example invents an observation, calculates a model and compares the two.

```python
import numpy as np
import skyfringe as sf

arcsec = np.pi / 180 / 3600                       # one arcsecond in radians

# 1. (u, v) points in units of the wavelength
rng = np.random.default_rng(1)
length = rng.uniform(2e4, 1e6, 5000)
angle = rng.uniform(0, 2 * np.pi, 5000)
u, v = length * np.cos(angle), length * np.sin(angle)

# 2. an image grid that suits these points
npix, pixel = sf.suggest_grid(u, v)

# 3. a model image in Jy/pixel: a Gaussian of 0.3" width with a total flux of 0.1 Jy
east, north = sf.sky_offsets(npix, npix, pixel)
image = np.exp(-(east**2 + north**2) / (2 * (0.3 * arcsec)**2))
image *= 0.1 / image.sum()

# 4. visibilities of the model
vis = sf.image_visibilities(image, pixel, u, v)
print(vis.real, vis.imag)

# 5. chi-square against data (here: the model itself plus noise)
sigma = 1e-3                                      # noise of Re and of Im, in Jy
re = vis.real + rng.normal(0, sigma, u.size)
im = vis.imag + rng.normal(0, sigma, u.size)
weight = np.full(u.size, 1 / sigma**2)
chisq = sf.image_chisq(image, pixel, u, v, re, im, weight)
print(chisq / (2 * u.size))                       # close to 1
```

## Units and orientation

| Quantity | Unit |
|---|---|
| `u`, `v` | wavelengths (not metres, not kilo-wavelengths) |
| `pixel`, `dra`, `ddec`, `rmin`, `dr` | radians |
| `pa`, `inc` | radians |
| `image` | Jy/pixel |
| `intensity` (radial profile) | Jy/sr |
| visibilities, `re`, `im` | Jy |
| `weight` | 1/Jy², normally 1/sigma² of the real or the imaginary part |

**Image orientation**

* `image[row, column]`: column 0 is the **east** edge, so east is on the left.
* Row 0 is the **south** edge. This is how FITS and RADMC-3D images are stored, and how
  matplotlib shows them with `origin="lower"`. If row 0 of your image is the north edge,
  pass `first_row="north"`.
* The centre of the sky is the centre of pixel `[rows // 2, columns // 2]`, counted from 0.
* The number of rows and of columns must be even. They may differ from each other.

**Rotation and shift**

* `pa` rotates the model from north towards east.
* `dra` > 0 moves the model to the east, `ddec` > 0 to the north.
* The model is rotated first and then shifted, so `dra` and `ddec` are always offsets on
  the sky.

**Definition of the visibilities**

    V(u, v) = sum of image * exp(+2 pi i (u * east + v * north))

    chi-square = sum of weight * ((Re V - re)^2 + (Im V - im)^2)

If your data use the opposite sign in the exponent, change the sign of `im`. A wrong sign
shows up as a model that is turned by 180 degrees.

## Your own data

skyfringe works with plain arrays, so any file format is fine. For a text table with the
columns u [m], v [m], Re [Jy], Im [Jy], weight:

```python
u_m, v_m, re, im, weight = np.loadtxt("uvtable.txt", unpack=True)

wavelength = 1.3e-3                               # in metres
u, v = u_m / wavelength, v_m / wavelength
```

If you have the frequency instead, `wavelength = 299792458.0 / frequency_in_Hz`.

Use one call per spectral channel, because u and v in wavelengths change with frequency.
Remove flagged points, or set their `weight` to 0.

## Choosing the image size

The pixels must be small enough for the longest baseline, and the image large enough for
the shortest one. `suggest_grid` works out both:

```python
npix, pixel = sf.suggest_grid(u, v)
print(npix, "pixels of", pixel / arcsec, "arcsec")
```

You can ask for more accuracy at the cost of speed:

```python
npix, pixel = sf.suggest_grid(u, v,
                              cells=5,            # larger image (default 3)
                              sampling=4,         # smaller pixels (default 2.5)
                              min_field=20 * arcsec)   # at least this field of view
```

If the image comes from another program, `check_grid` raises an error that says what is
wrong when the grid does not suit the data. It returns nothing if all is well:

```python
sf.check_grid(u, v, npix, pixel)
```

The source should be well inside the image, with empty sky around it. Do both steps once,
before a fit, and not in every iteration.

To see whether a grid is accurate enough, repeat a calculation with larger `cells` and
`sampling`. The visibilities should change by much less than the noise.

## Model images

There are three functions with the same arguments. They differ in what they return:

```python
vis = sf.image_visibilities(image, pixel, u, v)
chisq = sf.image_chisq(image, pixel, u, v, re, im, weight)
vis, chisq = sf.image_compare(image, pixel, u, v, re, im, weight)
```

Use `image_compare` when you need both results: it takes about as long as one of the others.

Optional arguments, which must be given by name:

| Argument | Default | Meaning |
|---|---|---|
| `pa` | 0 | rotation from north towards east |
| `dra`, `ddec` | 0 | shift to the east and to the north |
| `first_row` | `"south"` | which edge of the sky `image[0]` is: `"south"` or `"north"` |
| `threads` | all CPUs | number of CPU threads, see [Speed](#speed) |
| `precision` | `"double"` | `"single"` is good to about 5 digits |

For example, the image turned by 30 degrees and moved by 0.1" to the west:

```python
vis = sf.image_visibilities(image, pixel, u, v,
                            pa=np.radians(30), dra=-0.1 * arcsec, threads=4)
```

It is faster to calculate an image once and use `pa`, `dra` and `ddec` than to calculate a
new image for every orientation.

## Radial profiles

For a flat disk whose brightness depends only on the radius, give the profile instead of an
image. This is several times faster.

```python
rmin = 1e-4 * arcsec                              # first radius
dr = 1e-3 * arcsec                                # step between radii
radius = rmin + dr * np.arange(3000)              # out to 3"

# a disk with a gap, in Jy/sr
intensity = 1e10 * np.exp(-(radius / (0.5 * arcsec))**2)
intensity[(radius > 0.3 * arcsec) & (radius < 0.4 * arcsec)] *= 0.1

npix, pixel = sf.suggest_grid(u, v)
vis = sf.profile_visibilities(intensity, rmin, dr, npix, pixel, u, v,
                              inc=np.radians(45), pa=np.radians(60))
```

* `intensity[i]` is the brightness at the radius `rmin + i * dr`, with straight lines in
  between and nothing beyond the last radius. Let the profile run out to where it is faint.
* `dr` should be clearly smaller than a pixel, and small enough to follow the shape of the
  profile. `rmin` must be smaller than half a pixel.
* `inc` is the inclination: 0 is face-on. Exactly 90 degrees is not possible.
* `pa` is the position angle of the major axis, from north towards east.

`dra`, `ddec`, `threads` and `precision` work as they do for images. `profile_chisq` and
`profile_compare` return the chi-square, and both results:

```python
chisq = sf.profile_chisq(intensity, rmin, dr, npix, pixel, u, v, re, im, weight,
                         inc=np.radians(45), pa=np.radians(60))
```

To look at the image that belongs to a profile (before the rotation by `pa`):

```python
picture = sf.profile_image(intensity, rmin, dr, npix, pixel, inc=np.radians(45))

import matplotlib.pyplot as plt                   # pip install matplotlib
half = npix / 2 * pixel / arcsec
plt.imshow(picture, origin="lower", extent=(half, -half, -half, half))
plt.xlabel("east offset [arcsec]")
plt.ylabel("north offset [arcsec]")
plt.savefig("disk.png")
```

## Fitting

For Gaussian noise the log-likelihood is `-0.5 * chisq`, up to a constant. This is a complete
fit of an inclined Gaussian disk with [emcee](https://emcee.readthedocs.io)
(`pip install emcee`). Save it as `fit.py` and run `python fit.py`.

```python
import os
os.environ["OMP_NUM_THREADS"] = "1"               # one thread per process, see below

from multiprocessing import Pool

import emcee
import numpy as np
import skyfringe as sf

arcsec = np.pi / 180 / 3600
u_m, v_m, re, im, weight = np.loadtxt("uvtable.txt", unpack=True)
u, v = u_m / 1.3e-3, v_m / 1.3e-3

npix, pixel = sf.suggest_grid(u, v)               # once, not in every step
rmin, dr = 1e-4 * arcsec, 2e-3 * arcsec
radius = rmin + dr * np.arange(1500)

LOW = np.array([7.0, 0.05, 0.0, 0.0])             # log10 brightness, width ["],
HIGH = np.array([13.0, 1.00, 80.0, 180.0])        # inclination and PA [deg]


def log_probability(p):
    if np.any(p < LOW) or np.any(p > HIGH):
        return -np.inf
    intensity = 10**p[0] * np.exp(-radius**2 / (2 * (p[1] * arcsec)**2))
    return -0.5 * sf.profile_chisq(intensity, rmin, dr, npix, pixel, u, v, re, im, weight,
                                   inc=np.radians(p[2]), pa=np.radians(p[3]))


if __name__ == "__main__":
    walkers = 16
    guess = np.array([10.0, 0.3, 30.0, 90.0])
    start = guess + 1e-2 * np.random.randn(walkers, 4)
    with Pool() as pool:
        sampler = emcee.EnsembleSampler(walkers, 4, log_probability, pool=pool)
        sampler.run_mcmc(start, 1000, progress=True)
    samples = sampler.get_chain(discard=500, flat=True)
    for name, x in zip(("log10 I0", "width", "inc", "pa"), samples.T):
        print(name, np.median(x), "+/-", x.std())
```

**Threads or processes?** Do not use more threads in total than there are CPUs.

* One model at a time: leave `threads` alone, or set it to the number of CPUs.
* Several processes (`Pool`, or `mpirun -n 8 python fit.py`): one thread each. Set
  `OMP_NUM_THREADS=1` as above, or pass `threads=1`.

Keep the line `if __name__ == "__main__":`, and define the likelihood at the top level of the
file. Python 3.14 needs both for `Pool` on Linux.

## RADMC-3D and DRive

RADMC-3D writes images in erg/s/cm²/Hz/sr. Convert them to Jy/pixel first:

    image = image_cgs * 1e23 * pixel**2

with `pixel` in radians: the pixel size in cm divided by the distance in cm.

DRive does this for you. `drive.diskrender.radmc_tools.get_visibility` calls skyfringe for
every wavelength channel:

    vis, uvdata_model, chisq = get_visibility(image, uvdata, dpc=101, vis=True, chi2=True, nthreads=4)

`nthreads` is passed on as `threads`. Ask only for what you need: `vis=False` returns just the
chi-square, which is what a fit uses.

## Speed

* The very first call compiles the inner loops, which takes about a second, more on a slow
  computer. The result is kept on disk for later runs. When you measure times, make one call
  first and leave it out.
* Small and even image sizes with small prime factors are fastest. `suggest_grid` picks them.
* `threads` helps with large images (above about 1000 x 1000) and many (u, v) points (above
  about 40 000). For small problems one thread is just as fast.
* If `threads` is not given, skyfringe uses the environment variable `SKYFRINGE_THREADS`, then
  `OMP_NUM_THREADS`, and otherwise all CPUs that the process may use.

`engine_info()` shows what is in use. The engine is chosen automatically, depending on whether
Numba works with your Python version:

```python
print(sf.engine_info())
sf.set_engine("numpy")                            # use plain NumPy, e.g. to compare
sf.set_engine("auto")                             # back to the automatic choice
```

The environment variable `SKYFRINGE_ENGINE` (`auto`, `numba` or `numpy`) does the same without
changing your program.

## Error messages

| Message | What to do |
|---|---|
| the longest baseline (...) needs pixels smaller than ... | Use smaller pixels, for example from `suggest_grid`. Check that `u` and `v` are in wavelengths and `pixel` is in radians. |
| the image must be 2D with an even number of rows and columns | Add or remove one row or column. For a cube, pass one channel at a time. |
| expected 1D arrays of equal length | `u`, `v`, `re`, `im` and `weight` need one value per point. |
| u and v must be finite numbers | Remove NaN and infinite values from the table. |
| need dr > 0 and 0 <= rmin < pixel/2 | Start the profile closer to the centre, or use larger pixels. |
| pixels too large / field of view too small | `check_grid`: use the grid from `suggest_grid`. |
| u and v ... must not contain a zero-length baseline | Remove points with u = v = 0 before `suggest_grid` or `check_grid`. |

If the chi-square is NaN, the image or the data contain a NaN.

## All functions

| Function | Returns |
|---|---|
| `image_visibilities(image, pixel, u, v, ...)` | visibilities |
| `image_chisq(image, pixel, u, v, re, im, weight, ...)` | chi-square |
| `image_compare(image, pixel, u, v, re, im, weight, ...)` | visibilities, chi-square |
| `profile_visibilities(intensity, rmin, dr, npix, pixel, u, v, ...)` | visibilities |
| `profile_chisq(intensity, rmin, dr, npix, pixel, u, v, re, im, weight, ...)` | chi-square |
| `profile_compare(intensity, rmin, dr, npix, pixel, u, v, re, im, weight, ...)` | visibilities, chi-square |
| `profile_image(intensity, rmin, dr, npix, pixel, inc=, threads=)` | image in Jy/pixel |
| `suggest_grid(u, v, cells=, sampling=, min_field=)` | npix, pixel |
| `check_grid(u, v, npix, pixel, min_field=)` | nothing, or an error |
| `sky_offsets(rows, columns, pixel, first_row=)` | east, north offsets of all pixels |
| `engine_info()` | dictionary with the engine, threads and versions |
| `set_engine(name)` | name of the engine now in use |

`help(skyfringe.image_visibilities)` shows the same information in Python.

To run the tests: `pip install pytest`, then `python -m pytest --pyargs skyfringe`.

Licence and credits: see the files LICENSE and NOTICE.
