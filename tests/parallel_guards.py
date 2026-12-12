"""Guards for pysfbox/parallel.py, the process pool of `-j` (1 Dec 2026,
cluster-aware parallelism). Fast; also run by tests/run_tests.py as the
'parallel_guards' case.

    python tests/parallel_guards.py

1. Worker arithmetic with faked Slurm variables and affinity: a Slurm
   allocation wins and is used whole; outside Slurm one core stays free;
   an explicit -jN is taken as given (with a note when it exceeds the
   available CPUs).
2. The workers see one BLAS/OpenMP thread per variable (on macOS
   VECLIB_MAXIMUM_THREADS 2, see 2b), a variable the user set keeps its
   value, the parent's environment is restored after the pool, and the
   workers are fresh interpreters (spawn: a module attribute the parent
   set is absent in the worker; a fork would inherit it).
2b. (11 Dec 2026) macOS Accelerate: a W @ P above the two-chunk threshold
   (200 x 20000) computed in a subprocess with worker_env's environment is
   bit-identical to the parent's. Accelerate splits a multithreaded
   matmul into two chunks there, and a single-threaded one rounds
   differently (1-22 ulp on 0.1-3 % of the entries); undocumented library
   behaviour, so this guards the VECLIB_MAXIMUM_THREADS=2 choice. The
   single-threaded control is printed as info, not checked (it measures
   the library, not PySFBox). Skipped off macOS.
3. A worker that dies (os._exit, standing in for the out-of-memory killer)
   raises BrokenProcessPool in the parent instead of hanging the pool (a
   multiprocessing.Pool hangs there).
4. `-j2` on two small inputs and a 3-D box (BRIDGING below: (A)200 between
   two frozen cubes, 32 x 24 x 24 sites, above Accelerate's two-chunk
   matmul threshold, so it carries 2b end to end; ~9 s serial) writes
   .kal/.pro byte-identical to running each file on its own (with
   VECLIB_MAXIMUM_THREADS 1 in the workers its .kal/.pro differ; the 3-D
   box on macOS only: OpenBLAS/MKL -j agrees with serial to the
   convergence floor, not bit for bit); `-j0`/`-jx` exit 2 with a one-line message.
5. The CLI's -h / --help return 0, no arguments returns 1 (9 Dec 2026).
"""
import filecmp
import os
import shutil
import signal
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from pysfbox import parallel  # noqa: E402

FAILS = []
JOB_TIMEOUT = 120       # s; the -j2 run takes ~3 s


def _kill_tree(p):
    """Kill a subprocess started with start_new_session=True and its
    workers (the whole process group on POSIX; the process on Windows)."""
    if hasattr(os, "killpg"):
        os.killpg(p.pid, signal.SIGKILL)
    else:
        p.kill()


def check(cond, what):
    print(f"  {'ok  ' if cond else 'FAIL'}  {what}", flush=True)
    if not cond:
        FAILS.append(what)


def child_report(_):
    """Runs in a pool worker: its thread variables, and whether it
    inherited the parent's memory (the marker set in child_environment)."""
    return ({k: os.environ.get(k) for k in parallel.THREAD_VARS},
            getattr(parallel, "_GUARD_PARENT_MARK", None))


def worker_arithmetic():
    print("worker arithmetic")
    real = parallel._affinity_cpus
    try:
        parallel._affinity_cpus = lambda: 12           # a bound process
        S = {"SLURM_JOB_ID": "1", "SLURM_CPUS_PER_TASK": "8"}
        check(parallel.available_cpus(S) == (8, "slurm allocation"),
              "SLURM_CPUS_PER_TASK below the affinity is used")
        S1 = {"SLURM_JOB_ID": "1", "SLURM_JOB_CPUS_PER_NODE": "16"}
        parallel._affinity_cpus = lambda: 1            # a task of srun -n16
        check(parallel.default_workers(S1)
              == (1, "affinity, below the slurm allocation"),
              "a Slurm count above the affinity is capped by the affinity")
        parallel._affinity_cpus = lambda: 12
        check(parallel.default_workers(S) == (8, "slurm allocation"),
              "inside a Slurm job every allocated CPU is a worker")
        S2 = {"SLURM_JOB_ID": "1", "SLURM_JOB_CPUS_PER_NODE": "16(x2)"}
        parallel._affinity_cpus = lambda: 32           # binding not enforced
        check(parallel.default_workers(S2) == (16, "slurm allocation"),
              "SLURM_JOB_CPUS_PER_NODE '16(x2)' -> 16")
        parallel._affinity_cpus = lambda: 12
        S3 = {"SLURM_JOB_ID": "1", "SLURM_JOB_CPUS_PER_NODE": "16,8(x2)"}
        check(parallel.default_workers(S3) == (12, "affinity"),
              "a mixed per-node list falls back to affinity, used whole")
        check(parallel.default_workers({}) == (11, "affinity"),
              "outside Slurm: affinity minus one")
        check(parallel.default_workers({"SLURM_CPUS_PER_TASK": "x"})
              == (11, "affinity"), "a malformed Slurm value is ignored")
        parallel._affinity_cpus = lambda: None         # macOS/Windows
        n = max(1, os.cpu_count() or 1)
        check(parallel.default_workers({}) == (max(1, n - 1), "cpu_count"),
              "no affinity: cpu_count minus one")
        parallel._affinity_cpus = lambda: 1
        check(parallel.default_workers({}) == (1, "affinity"),
              "one CPU still gives one worker")
        parallel._affinity_cpus = lambda: 4
        w, note = parallel.resolve_workers("6", {})
        check(w == 6 and "-j6" in note and "more than the 4" in note,
              f"explicit -j6 kept, with an oversubscription note: {note!r}")
        parallel._affinity_cpus = lambda: 12
        w, note = parallel.resolve_workers("", S)
        check(w == 8 and note == "8 workers (source: slurm allocation)",
              f"bare -j note: {note!r}")
        try:
            parallel.resolve_workers("0", {})
            check(False, "-j0 refused")
        except ValueError:
            check(True, "-j0 refused")
    finally:
        parallel._affinity_cpus = real


def child_environment():
    print("worker environment")
    before = dict(os.environ)
    saved = os.environ.get("OMP_NUM_THREADS")
    os.environ["OMP_NUM_THREADS"] = "3"                # the user's choice
    parallel._GUARD_PARENT_MARK = "parent"             # not in a spawn child
    try:
        with parallel.make_pool(2) as pool:
            reports = list(pool.map(child_report, range(2)))
    finally:
        del parallel._GUARD_PARENT_MARK
        if saved is None:
            os.environ.pop("OMP_NUM_THREADS")
        else:
            os.environ["OMP_NUM_THREADS"] = saved
    for env, mark in reports:
        check(env["OMP_NUM_THREADS"] == "3",
              "a thread variable the user set is kept in the worker")
        want = {k: ("2" if k == "VECLIB_MAXIMUM_THREADS"
                     and sys.platform == "darwin" else "1")
                for k in parallel.THREAD_VARS}
        check(all(env[k] == want[k] for k in parallel.THREAD_VARS
                  if k != "OMP_NUM_THREADS" and k not in before),
              "the other thread variables are 1 in the worker "
              f"(VECLIB 2 on macOS): {env}")
        check(mark is None, "workers are fresh interpreters (spawn), "
              f"not forks of the parent (marker {mark!r})")
    check(dict(os.environ) == before, "parent environment restored")


MATMUL = '''
import sys
import numpy as np
r = np.random.default_rng(12345)
W = np.exp(r.normal(0, 3, 200)); P = r.random((200, 20000)) ** 3
np.save(sys.argv[1], W @ P)
'''


def accelerate_matmul():
    print("worker matmul == parent matmul (macOS Accelerate)", flush=True)
    if sys.platform != "darwin":
        print("  SKIP  not macOS (OpenBLAS/MKL split by thread count; -j "
              "and serial agree to the convergence floor there)")
        return
    import numpy as np
    tmp = tempfile.mkdtemp(prefix="parallel_guards_")
    try:
        script = os.path.join(tmp, "matmul.py")
        with open(script, "w") as f:
            f.write(MATMUL)
        base = {k: v for k, v in os.environ.items()
                if k not in parallel.THREAD_VARS}

        def run(extra, name):
            out = os.path.join(tmp, name + ".npy")
            subprocess.run([sys.executable, script, out], check=True,
                           env=dict(base, **extra), timeout=60)
            return np.load(out)
        parent = run({}, "parent")
        worker = run(parallel.worker_env(env=base), "worker")
        n_bad = int((parent != worker).sum())
        check(n_bad == 0, "W @ P (200 x 20000) in a worker_env process == "
              f"the default-threaded parent bit for bit ({n_bad} entries "
              "differ)")
        single = run(dict(parallel.worker_env(env=base),
                          VECLIB_MAXIMUM_THREADS="1"), "single")
        print(f"  info  single-threaded Accelerate differs in "
              f"{int((parent != single).sum())} of {parent.size} entries "
              "(the reason the workers get 2 threads)", flush=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# a 3-D box above Accelerate's two-chunk matmul threshold (200 segments x
# 18k sites): free (A)200 adsorbing on two frozen cubes
BRIDGING = """lat : 3d : gradients : 3
lat : 3d : geometry : flat
lat : 3d : n_layers_x : 32
lat : 3d : n_layers_y : 24
lat : 3d : n_layers_z : 24
lat : 3d : lowerbound_x : mirror
lat : 3d : upperbound_x : mirror
lat : 3d : lowerbound_y : mirror
lat : 3d : upperbound_y : mirror
lat : 3d : lowerbound_z : mirror
lat : 3d : upperbound_z : mirror
lat : 3d : lattice_type : simple_cubic
mon : S1 : freedom : frozen
mon : S1 : frozen_range : 7,8,8;14,17,17
mon : S2 : freedom : frozen
mon : S2 : frozen_range : 19,8,8;26,17,17
mon : A : freedom : free
mon : W : freedom : free
mon : A : chi_W : 0.45
mon : A : chi_S1 : -2.0
mon : A : chi_S2 : -2.0
mol : pol : composition : (A)200
mol : pol : freedom : free
mol : pol : phibulk : 0.02
mol : W : composition : (W)1
mol : W : freedom : solvent
newton : 3d : tolerance : 1e-7
output : kal : append : false
kal : mol : pol : theta
kal : mol : pol : theta_exc
kal : sys : NN : grand_potential
kal : sys : NN : free_energy
output : pro : append : false
pro : mol : pol : phi
start
"""


CRASH = '''
import os, sys
sys.path.insert(0, sys.argv[1])
from pysfbox import parallel
from concurrent.futures.process import BrokenProcessPool
if __name__ == "__main__":
    try:
        with parallel.make_pool(2) as pool:
            list(pool.map(os._exit, [9, 9]))
    except BrokenProcessPool:
        print("BROKEN")
'''


def worker_death():
    print("a dying worker fails the pool", flush=True)
    tmp = tempfile.mkdtemp(prefix="parallel_guards_")
    script = os.path.join(tmp, "crash.py")
    with open(script, "w") as f:
        f.write(CRASH)
    p = subprocess.Popen([sys.executable, script, ROOT],
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                         text=True, start_new_session=True)
    try:
        out, _ = p.communicate(timeout=60)
        check("BROKEN" in out, "BrokenProcessPool raised in the parent")
    except subprocess.TimeoutExpired:
        _kill_tree(p)
        p.communicate()
        check(False, "a dead worker does not hang the pool (60 s timeout)")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def byte_identical():
    print("-j2 == one file at a time", flush=True)
    # the 3-D box only on macOS: its byte identity rests on
    # VECLIB_MAXIMUM_THREADS=2 (Accelerate's two-chunk matmul); OpenBLAS/MKL
    # split by thread count, so there -j and serial agree to the
    # convergence floor only, not bit for bit
    names = ("brush_in_good_solvent.in", "adsorption_small.in")
    if sys.platform == "darwin":
        names += ("bridging_cubes.in",)
    tmp = tempfile.mkdtemp(prefix="parallel_guards_")
    try:
        dirs = {}
        for label in ("seq", "par"):
            d = dirs[label] = os.path.join(tmp, label)
            os.makedirs(d)
            for n in names[:2]:
                shutil.copy(os.path.join(HERE, n), d)
            if len(names) > 2:
                with open(os.path.join(d, names[2]), "w") as f:
                    f.write(BRIDGING)
        env = dict(os.environ, PYTHONPATH=ROOT, PYSFBOX_NO_PROGRESS="1")
        cmd = [sys.executable, "-m", "pysfbox"]
        for n in names:
            subprocess.run(cmd + [n], cwd=dirs["seq"], env=env, check=True,
                           capture_output=True)
        # own process group + timeout: a pool whose workers cannot unpickle
        # their task (a worker function in pysfbox/__main__.py under spawn)
        # HANGS rather than fails; kill the whole group then
        p = subprocess.Popen(cmd + ["-j2"] + list(names), cwd=dirs["par"],
                             env=env, stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, text=True,
                             start_new_session=True)
        try:
            _, err = p.communicate(timeout=JOB_TIMEOUT)
        except subprocess.TimeoutExpired:
            _kill_tree(p)
            _, err = p.communicate()
            check(False, f"-j2 run finished within {JOB_TIMEOUT} s")
        check(p.returncode == 0, "-j2 run succeeded")
        check("2 workers (source: -j2)" in err,
              f"-j2 prints its worker note: {err.strip()!r}")
        outs = sorted(f for f in os.listdir(dirs["seq"])
                      if f.endswith((".kal", ".pro")))
        check(len(outs) >= len(names), f"outputs written: {outs}")
        for f in outs:
            par = os.path.join(dirs["par"], f)
            check(os.path.exists(par) and filecmp.cmp(
                os.path.join(dirs["seq"], f), par, shallow=False),
                f"{f} byte-identical")
        for flag in ("-j0", "-jx"):
            r = subprocess.run(cmd + [flag] + list(names), cwd=dirs["par"],
                               env=env, capture_output=True, text=True,
                               timeout=JOB_TIMEOUT)
            check(r.returncode == 2 and "worker count" in r.stderr
                  and "Traceback" not in r.stderr,
                  f"{flag} exits 2 with a message: {r.stderr.strip()!r}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def cli_help():
    import contextlib
    import io
    from pysfbox.__main__ import main
    for argv, want in ((["pysfbox", "-h"], 0), (["pysfbox", "--help"], 0),
                       (["pysfbox"], 1)):
        with contextlib.redirect_stdout(io.StringIO()):
            got = main(argv)
        check(got == want, f"{' '.join(argv)} returns {got} (want {want})")


if __name__ == "__main__":
    cli_help()
    worker_arithmetic()
    child_environment()
    accelerate_matmul()
    worker_death()
    byte_identical()
    if FAILS:
        print(f"FAIL: {len(FAILS)} parallel guard(s) failed")
        sys.exit(1)
    print("all parallel guards passed")
