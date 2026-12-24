"""Inner loops compiled by Numba. _loops_numpy.py holds the same functions without it."""
from math import floor, sqrt, cos, sin, pi

from numba import njit

NAME = "numba"
GRAIN = 20000           # (u, v) points per thread below which threads do not pay off


def compiled(function):
    try:
        return njit(nogil=True, cache=True, error_model="numpy")(function)
    except RuntimeError:            # no writable place for the on-disk cache
        return njit(nogil=True, error_model="numpy")(function)


@compiled
def extent(u, v, c, s, start, stop):
    """Largest |u| and |v| after rotation, and a sum that is finite only if all points are."""
    top_u = top_v = total = 0.0
    for i in range(start, stop):
        x = abs(u[i] * c - v[i] * s)
        y = abs(u[i] * s + v[i] * c)
        total += x + y
        if x > top_u:
            top_u = x
        if y > top_v:
            top_v = y
    return top_u, top_v, total


@compiled
def read_general(spec, rows, u, v, c, s, cells_u, cells_v, dra, ddec,
                 vis, keep, re, im, weight, score, start, stop):
    last = spec.shape[1] - 1
    moved = dra != 0.0 or ddec != 0.0
    chisq = 0.0
    for i in range(start, stop):
        x = (u[i] * c - v[i] * s) * cells_u
        y = (u[i] * s + v[i] * c) * cells_v
        mirrored = x < 0.0
        if mirrored:
            x = -x
            y = -y
        k = int(x)
        fx = x - k
        k_next = k + 1 if k < last else last
        low = floor(y)
        fy = y - low
        m = int(low)
        if m < 0:
            m += rows
        m_next = m + 1
        if m_next == rows:
            m_next = 0

        a = spec[m, k]
        b = spec[m_next, k]
        d = spec[m, k_next]
        e = spec[m_next, k_next]
        wa = (1.0 - fx) * (1.0 - fy)
        wb = (1.0 - fx) * fy
        wd = fx * (1.0 - fy)
        we = fx * fy
        # The sky centre is pixel (rows/2, columns/2): neighbouring cells alternate in sign.
        zr = wa * a.real - wb * b.real - wd * d.real + we * e.real
        zi = wa * a.imag - wb * b.imag - wd * d.imag + we * e.imag
        size = (wa * sqrt(a.real * a.real + a.imag * a.imag)
                + wb * sqrt(b.real * b.real + b.imag * b.imag)
                + wd * sqrt(d.real * d.real + d.imag * d.imag)
                + we * sqrt(e.real * e.real + e.imag * e.imag))
        norm = sqrt(zr * zr + zi * zi)
        if norm > 0.0:
            size /= norm
            if (k + m) & 1:
                size = -size
            zr *= size
            zi *= size
        else:
            zr = size
            zi = 0.0
        if mirrored:
            zi = -zi

        if moved:
            angle = 2.0 * pi * (u[i] * dra + v[i] * ddec)
            pr = cos(angle)
            pi_ = sin(angle)
            zr, zi = zr * pr - zi * pi_, zr * pi_ + zi * pr
        if keep:
            vis[i] = complex(zr, zi)
        if score:
            dr = zr - re[i]
            di = zi - im[i]
            chisq += weight[i] * (dr * dr + di * di)
    return chisq


@compiled
def read_symmetric(spec, rows, u, v, c, s, cells_u, cells_v, dra, ddec,
                   vis, keep, re, im, weight, score, start, stop):
    last_k = spec.shape[1] - 1
    last_m = spec.shape[0] - 1
    moved = dra != 0.0 or ddec != 0.0
    chisq = 0.0
    for i in range(start, stop):
        x = abs((u[i] * c - v[i] * s) * cells_u)
        y = abs((u[i] * s + v[i] * c) * cells_v)
        k = int(x)
        m = int(y)
        fx = x - k
        fy = y - m
        k_next = k + 1 if k < last_k else last_k
        m_next = m + 1 if m < last_m else last_m
        a = (1.0 - fx) * (1.0 - fy) * spec[m, k]
        b = (1.0 - fx) * fy * spec[m_next, k]
        d = fx * (1.0 - fy) * spec[m, k_next]
        e = fx * fy * spec[m_next, k_next]
        zr = abs(a) + abs(b) + abs(d) + abs(e)
        if a + b + d + e < 0.0:
            zr = -zr
        zi = 0.0
        if moved:
            angle = 2.0 * pi * (u[i] * dra + v[i] * ddec)
            zi = zr * sin(angle)
            zr = zr * cos(angle)
        if keep:
            vis[i] = complex(zr, zi)
        if score:
            dr = zr - re[i]
            di = zi - im[i]
            chisq += weight[i] * (dr * dr + di * di)
    return chisq


@compiled
def paint(quadrant, intensity, rmin, dr, step_x, step_y, start, stop):
    """Linear interpolation of the radial profile on one quadrant of the image."""
    cells = intensity.shape[0] - 1
    for row in range(start, stop):
        yy = (row * step_y) ** 2
        for col in range(quadrant.shape[1]):
            x = col * step_x
            f = (sqrt(x * x + yy) - rmin) / dr
            if f >= cells:
                break                       # further out only gets emptier
            if f < 0.0:
                f = 0.0
            j = int(f)
            quadrant[row, col] = intensity[j] + (f - j) * (intensity[j + 1] - intensity[j])
