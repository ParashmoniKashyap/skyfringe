"""
skyfringe - synthetic interferometer visibilities from model images and radial profiles.

    from skyfringe import image_visibilities, image_chisq
    chisq = image_chisq(image, pixel, u, v, re, im, weight, threads=4)

Needs only NumPy and SciPy, and is faster when Numba is installed. The model is
Fourier transformed, and its amplitude and phase are interpolated bilinearly at
the (u, v) points. README.md explains how to use it.
"""
from ._engine import engine_info, set_engine
from .grids import check_grid, sky_offsets, suggest_grid
from .images import image_chisq, image_compare, image_visibilities
from .profiles import profile_chisq, profile_compare, profile_image, profile_visibilities

__version__ = "1.0.0"

__all__ = ["image_visibilities", "image_chisq", "image_compare",
           "profile_visibilities", "profile_chisq", "profile_compare", "profile_image",
           "suggest_grid", "check_grid", "sky_offsets", "engine_info", "set_engine"]
