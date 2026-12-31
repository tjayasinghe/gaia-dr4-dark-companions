"""Compare two folders of results, number by number.   python analysis/check.py results results_rerun

Prints the largest relative difference in each file.  Run times are left out.
"""

import json
import sys
from pathlib import Path

import numpy as np


def numbers(x, path=""):
    if isinstance(x, dict):
        for k, v in x.items():
            if k != "seconds":
                yield from numbers(v, path + "/" + k)
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from numbers(v, path + "/%d" % i)
    elif isinstance(x, (int, float)) and not isinstance(x, bool):
        yield path, float(x)


def main():
    a, b = (Path(p) for p in sys.argv[1:3])
    worst, missing = 0.0, []
    for f in sorted(a.glob("*.json")):
        if not (b / f.name).exists():
            missing.append(f.name)
            continue
        p, q = (dict(numbers(json.loads((d / f.name).read_text()))) for d in (a, b))
        if p.keys() != q.keys():
            print("%-28s different entries: %s" % (f.name, sorted(p.keys() ^ q.keys())[:5]))
        d = {k: abs(p[k] - q[k]) / max(abs(p[k]), abs(q[k]), 1e-9) for k in p.keys() & q.keys()}
        k = max(d, key=d.get)
        worst = max(worst, d[k])
        print("%-28s %5d numbers, largest relative difference %.1e  %s" % (f.name, len(d), d[k], k))
    for f in sorted(a.glob("*.npz")):
        if not (b / f.name).exists():
            missing.append(f.name)
            continue
        p, q = np.load(a / f.name), np.load(b / f.name)
        same = all(np.allclose(p[k], q[k], rtol=1e-6, atol=1e-9) for k in p.files if p[k].dtype.kind == "f")
        print("%-28s %s" % (f.name, "same" if same else "different"))
    print("largest difference: %.1e; not found in the second folder: %s" % (worst, missing or "none"))


if __name__ == "__main__":
    main()
