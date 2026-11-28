"""CPU and memory limits of the container, and thread-pool settings derived from them.

In a pod, os.process_cpu_count() and most libraries see the whole node (96 hardware threads on the prod nodes), not the
CPU quota (12). Thread pools sized to the node are throttled by the quota; torch alone ran 48 spinning OpenMP threads.
Imported by the package __init__, before numpy, numba or torch load, so that their pools start at the right size.
"""

import contextlib
import os

# native thread pools that read these at load time; polars reads the cgroup quota itself
THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS")
WORKER_ENV = dict.fromkeys(THREAD_VARS + ("POLARS_MAX_THREADS",), "1")  # worker processes: one thread each


def cpu_limit():
    """CPUs this process may use: the cgroup v2 quota in a container, else the CPUs it may run on."""
    try:
        quota, period = open("/sys/fs/cgroup/cpu.max").read().split()
        if quota != "max":
            return max(1, int(quota) // int(period))
    except OSError, ValueError:
        pass
    return os.process_cpu_count() or 1


def memory_limit_gb():
    """cgroup v2 memory limit in GB, or None."""
    try:
        mem = open("/sys/fs/cgroup/memory.max").read().strip()
        return None if mem == "max" else int(mem) / 2**30
    except OSError, ValueError:
        return None


def workers(per_worker_gb, reserve_gb):
    """One worker per CPU, but no more than the memory limit holds."""
    n, mem = cpu_limit(), memory_limit_gb()
    if mem is not None:
        n = min(n, max(1, int((mem - reserve_gb) // per_worker_gb)))
    return n


def limit_threads():
    """Size native thread pools to the CPU limit (keeps values that are already set, e.g. by the DAG)."""
    n = str(cpu_limit())
    for v in THREAD_VARS:
        os.environ.setdefault(v, n)


@contextlib.contextmanager
def worker_env():
    """Environment for spawned worker processes (one thread each); the parent's values are restored afterwards."""
    old = {k: os.environ.get(k) for k in WORKER_ENV}
    os.environ.update(WORKER_ENV)
    try:
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
