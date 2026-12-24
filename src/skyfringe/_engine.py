"""
Chooses the inner loops: Numba when it works with this Python, otherwise NumPy.

Numba usually needs a few months to support a new Python release. Until then
skyfringe keeps working, only slower, and speeds up by itself once Numba is there.
"""
import os

import numpy as np

from . import _loops_numpy, _platform

_loops = None
_reason = ""


def _load_numba():
    from . import _loops_numba
    # compile and run one function, to catch installations that import but do not work
    one = np.ones(1)
    if _loops_numba.extent(one, one, 1.0, 0.0, 0, 1) != (1.0, 1.0, 2.0):
        raise RuntimeError("Numba gave a wrong result")
    return _loops_numba


def set_engine(name="auto"):
    """Select "numba", "numpy" or "auto" (the default). Returns the engine now in use."""
    global _loops, _reason
    if name == "numpy":
        _loops, _reason = _loops_numpy, "selected by the user"
    elif name == "numba":
        _loops, _reason = _load_numba(), "selected by the user"
    elif name == "auto":
        try:
            _loops, _reason = _load_numba(), "Numba is available"
        except Exception as error:      # missing, too old for this Python, broken LLVM, ...
            _loops = _loops_numpy
            _reason = "Numba cannot be used: {}: {}".format(type(error).__name__, error)
    else:
        raise ValueError("engine must be 'auto', 'numba' or 'numpy', got {!r}".format(name))
    return _loops.NAME


def loops():
    if _loops is None:
        set_engine(os.environ.get("SKYFRINGE_ENGINE", "auto").lower())
    return _loops


def engine_info():
    """What skyfringe is using on this machine, and why."""
    engine = loops().NAME
    return {"python": "{}.{}".format(*_platform.PYTHON), "engine": engine, "reason": _reason,
            "threads": _platform.default_threads(), "gil": _platform.gil_enabled(),
            "numpy": np.__version__}
