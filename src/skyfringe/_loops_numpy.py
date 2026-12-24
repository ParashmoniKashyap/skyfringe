"""The same functions as _loops_numba.py, written with NumPy only."""
import numpy as np

NAME = "numpy"
GRAIN = 2 ** 62         # one thread: many short NumPy steps only wait for each other (GIL)
BATCH = 8192            # points per step: small enough to stay in the CPU cache


def extent(u, v, c, s, start, stop):
    u, v = u[start:stop], v[start:stop]
    if u.size == 0:
        return 0.0, 0.0, 0.0
    x, y = np.abs(u * c - v * s), np.abs(u * s + v * c)
    return x.max(), y.max(), x.sum() + y.sum()


def _finish(z, part, u, v, dra, ddec, vis, keep, re, im, weight, score):
    if dra != 0.0 or ddec != 0.0:
        angle = 2.0 * np.pi * (u * dra + v * ddec)
        turn = np.empty(angle.size, dtype=np.complex128)
        turn.real, turn.imag = np.cos(angle), np.sin(angle)
        z = z * turn
    if keep:
        vis[part] = z
    if not score:
        return 0.0
    return float(np.sum(weight[part] * ((z.real - re[part]) ** 2 + (z.imag - im[part]) ** 2)))


def read_general(spec, rows, u, v, c, s, cells_u, cells_v, dra, ddec,
                 vis, keep, re, im, weight, score, start, stop):
    flat, width, chisq = spec.ravel(), spec.shape[1], 0.0
    for first in range(start, stop, BATCH):
        part = slice(first, min(first + BATCH, stop))
        pu, pv = u[part], v[part]
        x = pu * (c * cells_u) - pv * (s * cells_u)
        y = pu * (s * cells_v) + pv * (c * cells_v)
        side = np.copysign(1.0, x)              # -1 where the mirrored half is needed
        x *= side
        y *= side
        low_x, low_y = np.floor(x), np.floor(y)
        x -= low_x
        y -= low_y
        k, m = low_x.astype(np.intp), low_y.astype(np.intp)
        # The sky centre is pixel (rows/2, columns/2): neighbouring cells alternate in sign.
        parity = 1.0 - 2.0 * ((k + m) & 1)
        m += rows * (m < 0)
        m_next = m + 1
        m_next[m_next == rows] = 0
        k_next = np.minimum(k + 1, width - 1)
        here, there = m * width, m_next * width
        both = x * y
        corners = ((here + k, 1.0 - x - y + both, 1.0), (there + k, y - both, -1.0),
                   (here + k_next, x - both, -1.0), (there + k_next, both, 1.0))
        z, size = 0.0, 0.0
        for index, share, sign in corners:
            corner = flat[index]
            corner = corner * share
            size = size + np.sqrt(corner.real ** 2 + corner.imag ** 2)
            z = z + corner if sign > 0 else z - corner
        norm = np.sqrt(z.real ** 2 + z.imag ** 2)
        empty = norm == 0.0
        if empty.any():
            z[empty] = parity[empty]            # take the phase of zero to be zero
            norm[empty] = 1.0
        z *= size * parity / norm
        z.imag *= side
        chisq += _finish(z, part, pu, pv, dra, ddec, vis, keep, re, im, weight, score)
    return chisq


def read_symmetric(spec, rows, u, v, c, s, cells_u, cells_v, dra, ddec,
                   vis, keep, re, im, weight, score, start, stop):
    last_m, last_k, chisq = spec.shape[0] - 1, spec.shape[1] - 1, 0.0
    for first in range(start, stop, BATCH):
        part = slice(first, min(first + BATCH, stop))
        pu, pv = u[part], v[part]
        x = np.abs((pu * c - pv * s) * cells_u)
        y = np.abs((pu * s + pv * c) * cells_v)
        k, m = x.astype(np.int64), y.astype(np.int64)
        fx, fy = x - k, y - m
        k_next, m_next = np.minimum(k + 1, last_k), np.minimum(m + 1, last_m)
        terms = ((1.0 - fx) * (1.0 - fy) * spec[m, k], (1.0 - fx) * fy * spec[m_next, k],
                 fx * (1.0 - fy) * spec[m, k_next], fx * fy * spec[m_next, k_next])
        z = sum(np.abs(t) for t in terms)
        z = np.where(sum(terms) < 0.0, -z, z)
        chisq += _finish(z, part, pu, pv, dra, ddec, vis, keep, re, im, weight, score)
    return chisq


def paint(quadrant, intensity, rmin, dr, step_x, step_y, start, stop):
    radius = rmin + dr * np.arange(intensity.size)
    xx = (np.arange(quadrant.shape[1]) * step_x) ** 2
    for first in range(start, stop, 32):
        rows = np.arange(first, min(first + 32, stop))
        r = np.sqrt(xx + (rows[:, None] * step_y) ** 2)
        quadrant[rows[0]:rows[-1] + 1] = np.interp(r, radius, intensity, right=0.0)
