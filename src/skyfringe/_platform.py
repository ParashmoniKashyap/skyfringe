"""Everything that depends on the Python version or the machine lives here."""
import os
import sys
from concurrent.futures import ThreadPoolExecutor

PYTHON = sys.version_info[:2]

if PYTHON < (3, 10):
    raise ImportError("skyfringe needs Python 3.10 or newer, this is {}.{}".format(*PYTHON))

# Number of CPUs this process may use (batch systems often grant fewer than exist).
if PYTHON >= (3, 13):
    _available_cpus = os.process_cpu_count
elif hasattr(os, "sched_getaffinity"):          # Linux, Python 3.10 - 3.12
    def _available_cpus():
        return len(os.sched_getaffinity(0))
else:                                           # macOS / Windows, Python 3.10 - 3.12
    _available_cpus = os.cpu_count


def gil_enabled():
    """False only on the free-threaded builds that exist since Python 3.13."""
    return sys._is_gil_enabled() if PYTHON >= (3, 13) else True


def default_threads():
    """SKYFRINGE_THREADS, else OMP_NUM_THREADS, else all CPUs available to the process."""
    for name in ("SKYFRINGE_THREADS", "OMP_NUM_THREADS"):
        value = os.environ.get(name, "").split(",")[0].strip()
        if value.isdigit() and int(value) > 0:
            return int(value)
    return _available_cpus() or 1


class Workers:
    """
    Threads for the duration of one calculation.

    No thread outlives the call, so programs that fork afterwards
    (multiprocessing.Pool, MPI launchers) are safe on every Python version.
    """

    def __init__(self, threads=None):
        self.threads = default_threads() if threads is None else int(threads)
        if self.threads < 1:
            raise ValueError("threads must be at least 1, got {}".format(threads))
        self._pool = None

    def __enter__(self):
        if self.threads > 1:
            self._pool = ThreadPoolExecutor(self.threads - 1)
        return self

    def __exit__(self, *exc):
        if self._pool is not None:
            self._pool.shutdown(wait=True)
            self._pool = None

    def split(self, task, total, grain):
        """Run task(start, stop) over range(total); pieces hold at least about `grain` items."""
        pieces = min(self.threads, max(1, total // grain))
        if pieces == 1 or self._pool is None:
            return [task(0, total)]
        edges = [total * i // pieces for i in range(pieces + 1)]
        futures = [self._pool.submit(task, a, b) for a, b in zip(edges[:-2], edges[1:-1])]
        mine = task(edges[-2], edges[-1])
        return [f.result() for f in futures] + [mine]
