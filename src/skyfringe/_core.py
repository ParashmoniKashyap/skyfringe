"""Input checks and the steps shared by images and radial profiles."""
from math import cos, sin, isfinite

import numpy as np

from . import _engine

_NONE = np.zeros(0)
_NO_VIS = np.zeros(0, dtype=np.complex128)


def real_type(precision):
    try:
        return {"double": np.float64, "single": np.float32}[precision]
    except KeyError:
        raise ValueError("precision must be 'double' or 'single', got {!r}".format(precision)) from None


def vectors(**named):
    """Contiguous double-precision copies (or views) of 1D inputs of equal length."""
    out = [np.ascontiguousarray(a, dtype=np.float64) for a in named.values()]
    shapes = {name: a.shape for name, a in zip(named, out)}
    if any(np.ndim(a) != 1 for a in named.values()) or len(set(shapes.values())) != 1:
        shapes = {name: np.shape(a) for name, a in named.items()}
        raise ValueError("expected 1D arrays of equal length, got {}".format(shapes))
    return out


def check_pixel(pixel):
    if not (isfinite(pixel) and pixel > 0):
        raise ValueError("pixel must be a positive size in radians, got {}".format(pixel))
    return float(pixel)


class Request:
    """The (u, v) points, optional data to compare with, and the geometry."""

    def __init__(self, u, v, data, pa, dra, ddec, want_vis):
        if data is None:
            self.u, self.v = vectors(u=u, v=v)
            self.re = self.im = self.weight = _NONE
        else:
            self.u, self.v, self.re, self.im, self.weight = vectors(
                u=u, v=v, re=data[0], im=data[1], weight=data[2])
        self.score = data is not None
        self.want_vis = want_vis
        self.cos, self.sin = (cos(pa), sin(pa)) if pa else (1.0, 0.0)
        self.dra, self.ddec = float(dra), float(ddec)
        self.reach = (0.0, 0.0)

    def cells_needed(self, rows, columns, pixel, workers):
        """How many u and v cells the points reach. Refuses points outside the grid."""
        loops = _engine.loops()
        found = workers.split(lambda a, b: loops.extent(self.u, self.v, self.cos, self.sin, a, b),
                              self.u.size, 80000)
        if not isfinite(sum(f[2] for f in found)):
            raise ValueError("u and v must be finite numbers")
        reach_u, reach_v = max(f[0] for f in found), max(f[1] for f in found)
        limit = 0.5 / pixel
        if max(reach_u, reach_v) > limit * (1 + 1e-12):
            raise ValueError(
                "the longest baseline ({:.6g} wavelengths) needs pixels smaller than {:.6g} rad, "
                "but the image has {:.6g} rad pixels".format(
                    max(reach_u, reach_v), 0.5 / max(reach_u, reach_v), pixel))
        return (min(int(reach_u * columns * pixel) + 2, columns // 2 + 1),
                min(int(reach_v * rows * pixel) + 2, rows // 2 + 1))

    def read(self, loop, spec, rows, cells_u, cells_v, workers):
        vis = np.empty(self.u.size, dtype=np.complex128) if self.want_vis else _NO_VIS
        parts = workers.split(
            lambda a, b: loop(spec, rows, self.u, self.v, self.cos, self.sin, cells_u, cells_v,
                              self.dra, self.ddec, vis, self.want_vis,
                              self.re, self.im, self.weight, self.score, a, b),
            self.u.size, _engine.loops().GRAIN)
        return (vis if self.want_vis else None), (float(sum(parts)) if self.score else None)
