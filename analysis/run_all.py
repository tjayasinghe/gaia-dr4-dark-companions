"""Run every fit and test of the paper for all eight stars.

    python analysis/run_all.py [--jobs 4] [--out results] [stars ...]

About two and a half hours of processor time: 30 to 40 minutes with five jobs.  With --calibration, 2,000 simulated systems and
300 companions planted in real data (fitted twice, and twice more with ideal errors) are fitted as well, which takes longer than all the rest.  Stars are named by the first four digits of
their Gaia DR4 number (see README.md).  Results go to the folder given by --out.
"""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
STARS = ["4384", "1289", "4544", "4360", "5614", "2283", "5703", "5626"]  # the slowest first


def tasks(star):
    """(name, command, name of the task that has to be finished first)"""
    fit = "fit " + star
    yield fit, ["fit_star.py", star], None
    yield "plot data " + star, ["plot_data.py", star], fit
    after = "plot data " + star  # it adds two numbers to the results file that the other tests read
    for part in ("surveys", "joint", "gaia"):
        yield "%s test %s" % (part, star), ["extra_tests.py", star, part], after
    yield "visit error " + star, ["visit_error.py", star], after
    yield "scatter " + star, ["scatter.py", star], after
    yield "halves " + star, ["halves.py", star], after
    for part in ("priors", "seed27", "seed104", "seed242") + (
        ("special",) if star in ("5626", "4384", "5703", "4360") else ()
    ):
        yield "%s %s" % (part, star), ["assumptions.py", star, part], after


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--jobs", type=int, default=4, help="processes at the same time")
    a.add_argument("--out", default=str(HERE.parent / "results"), help="folder for the results")
    a.add_argument("--calibration", action="store_true", help="also test the lower limits on simulated systems")
    a.add_argument("stars", nargs="*", default=STARS)
    a = a.parse_args()
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, RESULTS=str(out), OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    todo = [t for s in a.stars or STARS for t in tasks(s)]
    if a.calibration:
        for seed in range(1, 11):
            todo += [("calibration %s %d" % (s, seed), ["calibration.py", s, "25", str(seed)], None) for s in STARS]
        for seed in ([], ["1"], ["2"], ["strict"]):
            todo += [
                (" ".join(["planted", str(k), *seed]), ["planted.py", str(k), "10", *seed], None) for k in range(10)
            ]
    running, done, failed, start = [], set(), [], time.time()
    while todo or running:
        for r in running[:]:
            if r[1].poll() is not None:
                running.remove(r)
                done.add(r[0])
                if r[1].returncode:
                    failed.append(r[0])
                state = "FAILED" if r[1].returncode else "done"
                print("%6.0f s  %-20s %s" % (time.time() - start, r[0], state), flush=True)
        todo = [t for t in todo if t[2] not in failed]
        ready = [t for t in todo if t[2] is None or t[2] in done]
        for t in ready[: a.jobs - len(running)]:
            todo.remove(t)
            running.append(
                (t[0], subprocess.Popen([sys.executable, *t[1]], cwd=HERE, env=env, stdout=subprocess.DEVNULL))
            )
        time.sleep(0.5)
    if a.calibration and not failed:
        for script in ("calibration.py", "planted.py"):
            subprocess.run([sys.executable, script, "pool"], cwd=HERE, env=env, check=True)
    sys.exit("failed: " + ", ".join(failed) if failed else 0)


if __name__ == "__main__":
    main()
