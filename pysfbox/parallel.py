"""Process pool for independent input files (`pysfbox -j[N]`).

Four rules, all aimed at running well on a shared cluster node as well as
on a laptop (1 Dec 2026):

1. Count the CPUs this job may use, not the whole machine
   (`available_cpus`): a Slurm allocation (`SLURM_CPUS_PER_TASK`, else a
   plain `SLURM_JOB_CPUS_PER_NODE`), capped by the CPUs this process is
   bound to (`os.sched_getaffinity`, Linux) -- under `srun -n16` every task
   sees the job's 16 CPUs in the variables but is bound to one -- else the
   affinity alone, else `os.cpu_count()`.
2. Default worker count (`default_workers`): inside a Slurm job use every
   allocated CPU (the allocation is ours); on a personal machine leave one
   core free for the user.
3. Workers start with the 'spawn' method (a fresh interpreter: no inherited
   BLAS/OpenMP state, which is unsafe to fork after initialisation) and
   with ONE BLAS/OpenMP thread each (`make_pool`), so W workers do not
   start W x C threads. A thread variable the user has set is respected.
4. A worker that dies (killed by the out-of-memory killer, a segfault)
   fails the pool loudly (`BrokenProcessPool`) instead of hanging it until
   the job's wall time: the pool is a `concurrent.futures`
   `ProcessPoolExecutor`, not a `multiprocessing.Pool` (which silently
   replaces the dead worker and waits forever for its task).

Pure standard library; nothing here changes what a worker computes.
"""

import os
import re
import sys
from contextlib import contextmanager

# the thread-count variables of the BLAS/OpenMP libraries NumPy may sit on
# (OpenBLAS, MKL, Apple Accelerate/vecLib, OpenMP, numexpr)
THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
               "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")


def _slurm_cpus(env):
    """CPUs of this Slurm job on this node, or None. `SLURM_CPUS_PER_TASK`
    (set by `--cpus-per-task`) first; else `SLURM_JOB_CPUS_PER_NODE` when it
    names one count for every node ('16' or '16(x2)'). A mixed list
    ('16,8(x2)') does not say which entry is this node -> None."""
    v = env.get("SLURM_CPUS_PER_TASK", "").strip()
    if v.isdigit() and int(v) > 0:
        return int(v)
    v = env.get("SLURM_JOB_CPUS_PER_NODE", "").strip()
    m = re.fullmatch(r"(\d+)(\(x\d+\))?", v)
    if m and int(m.group(1)) > 0:
        return int(m.group(1))
    return None


def _affinity_cpus():
    """Number of CPUs this process may run on (Linux), or None."""
    try:
        return len(os.sched_getaffinity(0)) or None
    except (AttributeError, OSError):       # macOS/Windows: not available
        return None


def available_cpus(env=None):
    """(n, source): the CPUs this job may use and where that number came
    from -- 'slurm allocation', 'affinity' or 'cpu_count'. A Slurm count
    larger than the process's affinity is capped by the affinity (a task
    of a multi-task `srun` step, or a bound process inside the job)."""
    env = os.environ if env is None else env
    slurm, bound = _slurm_cpus(env), _affinity_cpus()
    if slurm is not None:
        if bound is not None and bound < slurm:
            return bound, "affinity, below the slurm allocation"
        return slurm, "slurm allocation"
    if bound is not None:
        return bound, "affinity"
    return max(1, os.cpu_count() or 1), "cpu_count"


def in_slurm_job(env=None):
    """True inside a Slurm job (batch script, salloc or srun)."""
    env = os.environ if env is None else env
    return bool(env.get("SLURM_JOB_ID"))


def default_workers(env=None):
    """(workers, source) for a bare `-j`: all allocated CPUs inside a Slurm
    job, one fewer than available on a personal machine (leave a core free
    for the user)."""
    env = os.environ if env is None else env
    n, source = available_cpus(env)
    if in_slurm_job(env):
        return max(1, n), source
    return max(1, n - 1), source


def resolve_workers(spec, env=None):
    """Worker count for a `-j[N]` flag: `spec` is the text after '-j'
    ('' = the default). Returns (workers, note) with `note` the one stderr
    line that says how many workers run and why."""
    n_avail, source = available_cpus(env)
    if spec:
        try:
            workers = int(spec)
        except ValueError:
            workers = 0
        if workers < 1:
            raise ValueError(f"-j{spec}: the worker count must be a whole "
                             f"number >= 1 (or a bare -j for the default)")
        note = f"{workers} workers (source: -j{spec}"
        if workers > n_avail:
            note += f"; more than the {n_avail} CPUs available ({source})"
        return workers, note + ")"
    workers, source = default_workers(env)
    return workers, f"{workers} workers (source: {source})"


# macOS Accelerate gets TWO threads per worker, not one. Accelerate splits
# a multithreaded matrix-vector/matrix product (numpy matmul) into exactly
# two chunks once N*M exceeds ~1.9e6, and the chunked sum rounds
# differently from the single-threaded one: 0.1-3 % of the output entries
# differ by 1-22 ulp. Every thread count >= 2 gives the same bits as the
# default (measured on 80 shapes), so VECLIB_MAXIMUM_THREADS=2 keeps a -j
# worker BYTE-IDENTICAL to the serial run (with 1, a 3-D 49k-site input
# under -j differed at 1e-9..6e-8 relative, and a stiff N = 10000
# adsorption input took another solver path). Undocumented library
# behaviour, so it is guarded: tests/parallel_guards.py compares a W @ P
# above the threshold in a worker-env subprocess with the parent's, bit for
# bit. The cost of the second thread was at noise level (-j8, -j13 on 14
# cores). OpenBLAS/MKL split by thread count, so there one thread per
# worker stays the right choice and -j agrees with serial to the
# convergence floor.
_VECLIB_WORKER_THREADS = "2"


def worker_env(env=None):
    """{variable: value} that `make_pool` adds for its workers: '1' for
    every thread variable the user has not set -- except
    VECLIB_MAXIMUM_THREADS on macOS, '2' (Accelerate's matmul then rounds
    exactly as in the serial run; see _VECLIB_WORKER_THREADS)."""
    env = os.environ if env is None else env
    out = {k: "1" for k in THREAD_VARS if k not in env}
    if sys.platform == "darwin" and "VECLIB_MAXIMUM_THREADS" in out:
        out["VECLIB_MAXIMUM_THREADS"] = _VECLIB_WORKER_THREADS
    return out


@contextmanager
def make_pool(workers):
    """A `concurrent.futures.ProcessPoolExecutor(workers)` with the 'spawn'
    start method and one BLAS/OpenMP thread per worker (thread variables
    the user set are kept). The variables are placed in os.environ for the
    life of the pool -- spawned workers copy the parent's environment when
    they start, before they import NumPy -- and removed again when the pool
    closes. The parent's own BLAS is already loaded, so its thread count
    does not change.

    A worker that dies raises `BrokenProcessPool` in the parent (a
    `multiprocessing.Pool` would hang). On any exception in the parent's
    block (that one, a worker's re-raised error, Ctrl-C) the queued tasks
    are cancelled and the workers terminated, so nothing keeps running
    after the command has failed."""
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor
    if sys.platform == "win32":     # ProcessPoolExecutor's Windows limit
        workers = min(workers, 61)
    added = worker_env()
    os.environ.update(added)
    pool = None
    try:
        pool = ProcessPoolExecutor(
            workers, mp_context=multiprocessing.get_context("spawn"))
        yield pool
    except BaseException:
        if pool is not None:
            procs = list((getattr(pool, "_processes", None) or {}).values())
            pool.shutdown(wait=False, cancel_futures=True)
            for p in procs:                 # running tasks: stop them too
                if p.is_alive():
                    p.terminate()
            pool = None
        raise
    finally:
        if pool is not None:
            pool.shutdown(wait=True)
        for k in added:
            os.environ.pop(k, None)


def run_file_worker(path):
    """Worker of the `-j` file pool: run one input file, return
    (path, error-or-None) so one failing file does not stop the pool. It
    lives here, not in `__main__.py`: a 'spawn' worker cannot import a
    package's `__main__` module, so functions defined there cannot be sent
    to it."""
    from .runner import run_file
    try:
        run_file(path)
        return path, None
    except Exception as e:                          # keep the pool going
        return path, f"{type(e).__name__}: {e}"


def note(text):
    """Print one parallel-setup line on stderr (stdout carries the run log)."""
    print(f"pysfbox: {text}", file=sys.stderr)
