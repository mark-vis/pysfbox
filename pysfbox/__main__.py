"""Command-line entry point:
  pysfbox input.in [input2.in ...]         run each file (one process, in order)
  pysfbox -j[N] f1.in f2.in ...            run files in parallel (N workers;
                                           default: every CPU of a Slurm
                                           allocation, else the available
                                           CPUs minus one)

Workers are fresh processes ('spawn') with one BLAS/OpenMP thread each
(unless OMP_NUM_THREADS etc. are set); see pysfbox/parallel.py.

`python -m pysfbox ...` is the same runner from a source checkout.
"""

import sys

from .runner import run_file
from . import parallel


def main(argv=None):
    args = (argv or sys.argv)[1:]
    if not args or args[0] in ("-h", "--help"):
        print(__doc__)
        print("Runs Scheutjens-Fleer SCF on Namics-format input files;")
        print("writes .kal/.pro output files next to each input file.")
        # help that was asked for succeeds; no arguments is a usage error
        return 0 if args else 1

    # -j / -jN : run independent input files in parallel across processes.
    # Each file is a self-contained calculation writing its own .kal/.pro, so
    # they parallelise cleanly. Default worker count, start method and BLAS
    # thread pinning: pysfbox/parallel.py (Slurm-allocation aware).
    if args and args[0].startswith("-j"):
        files = args[1:]
        try:
            workers, line = parallel.resolve_workers(args[0][2:])
        except ValueError as e:
            parallel.note(str(e))
            return 2
        if len(files) < workers:
            line += f"; {len(files)} used for {len(files)} files"
        parallel.note(line)
        workers = min(workers, len(files))
        if workers > 1:
            return _run_parallel(files, workers)
        args = files       # one worker: the plain loop below
        if not args:
            return 0

    for path in args:
        print(f"== {path}")
        run_file(path)
    return 0


def _run_parallel(files, workers):
    """The -j pool: one file per task, results reported as they finish. A
    failing file is reported and the others run on; a worker that dies (a
    kill, the out-of-memory killer) fails the files it had not finished,
    instead of hanging the run."""
    from concurrent.futures import as_completed
    from concurrent.futures.process import BrokenProcessPool
    print(f"== running {len(files)} files on {workers} workers")
    failed = []
    with parallel.make_pool(workers) as pool:
        futures = {pool.submit(parallel.run_file_worker, path): path
                   for path in files}
        for fut in as_completed(futures):
            path = futures[fut]
            try:
                _, err = fut.result()
            except BrokenProcessPool:
                err = ("a worker process died (killed, out of memory?); "
                       "this file was not finished")
            if err:
                failed.append(path)
                print(f"== FAIL {path}: {err}")
            else:
                print(f"== done {path}")
    if failed:
        print(f"== {len(failed)} of {len(files)} files failed: "
              + ", ".join(failed))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
