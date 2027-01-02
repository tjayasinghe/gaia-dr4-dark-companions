"""Does one half of the Gaia visits predict the other?  halves.py short_id [number of simulations]   -> results/halves_<id>.json

The visits are numbered in time.  The orbit that fits the odd visits best (100 d to 82 yr, eccentricity below 0.99), with the position, motion and parallax
fitted to the same visits, predicts the even ones, and the reverse.  Three numbers are kept: chi-squared of each predicted half, and the increase of
chi-squared when one orbit has to fit both halves.  The same is done with simulated data: orbits drawn from the joint fit of the star, with its dates,
scan angles and errors.  For each number the script gives the share of the simulations in which it is at least as high as for the star."""

from common import *
from fast import Fast
import json, time

s, number = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 200
t0 = time.time()
g = all_blocks(s)[0]
odd = visits(g["t"]) % 2 == 0  # the first visit has the number 0
L = np.linalg.cholesky(cov(g))
NET = qmc.Sobol(3, seed=11).random_base2(16)
lnP, E0, PH = np.log(100 / 365.25) + np.log(300) * NET[:, 0], 0.99 * NET[:, 1], NET[:, 2]
EDGES = np.log([0.27, 0.6, 1.2, 2.5, 5, 10, 20, 83])


def best(b, extra=()):
    """The orbit with the lowest chi-squared: the best of a net in each of seven ranges of period, each improved with a simplex search."""
    m = Fast([b])
    C = next(iter(grid(m, np.exp(-lnP), E0, PH)))
    start = [k[C[k].argmin()] for k in (np.flatnonzero((lnP >= a) & (lnP < z)) for a, z in zip(EDGES, EDGES[1:]))]
    start = [np.r_[lnP[k], E0[k], PH[k]] for k in start] + [np.r_[np.log(o[0]), o[1], o[2] / o[0]] for o in extra]
    f = lambda q: (
        float(m.solve(np.exp(q[0]), q[1], q[2] * np.exp(q[0]))[0][0])
        if 0.27 < np.exp(q[0]) < 82.2 and 0 <= q[1] < 0.99
        else 1e9
    )
    out = []
    for q in start:
        for _ in range(2):
            o = minimize(f, q, method="Nelder-Mead", options=dict(xatol=1e-4, fatol=1e-3, maxiter=600))
            q = o.x
        out.append((float(o.fun), float(np.exp(q[0])), float(q[1]), float(q[2] * np.exp(q[0]))))
    return min(out)


def table(b, P, e, tp):
    """Values and the derivatives by the nine linear parameters, in units of the errors."""
    E = kepler(2 * np.pi * (b["t"] - tp) / P, e)
    X, Y = np.cos(E) - e, np.sqrt(1 - e * e) * np.sin(E)
    D = np.column_stack([design5(b), X * b["north"], X * b["east"], Y * b["north"], Y * b["east"], b["y"]])
    return np.linalg.solve(np.linalg.cholesky(cov(b)), D)


def halves(b, known=()):
    """Chi-squared of the even visits predicted from the odd ones, the reverse, and the cost of one orbit for both; and the two orbits."""
    A, Z = cut(b, odd), cut(b, ~odd)
    oa, oz = best(A, known), best(Z, known)
    both = best(b, [oa[1:], oz[1:], *known])
    out = []
    for o, u, v in ((oa, A, Z), (oz, Z, A)):
        D, Q = table(u, *o[1:]), table(v, *o[1:])
        x = np.linalg.lstsq(D[:, :9], D[:, 9], rcond=None)[0]
        out.append(float(np.square(Q[:, 9] - Q[:, :9] @ x).sum()))
    return [*out, both[0] - oa[0] - oz[0]], (oa, oz)


real, orbits = halves(g)
d = np.load(OUT / ("draws_%s.npz" % s))
rng = np.random.default_rng(7)
sim = []
for k in rng.choice(len(d["P"]), number, replace=False):
    o = float(d["P"][k]), float(d["e"][k]), float(d["tp"][k])
    E = kepler(2 * np.pi * (g["t"] - o[2]) / o[0], o[1])
    X, Y = np.cos(E) - o[1], np.sqrt(1 - o[1] ** 2) * np.sin(E)
    plx, a, b, f, h = d["b"][k]
    y = plx * g["plx"] + g["north"] * (a * X + f * Y) + g["east"] * (b * X + h * Y) + L @ rng.standard_normal(len(L))
    sim.append(halves(dict(g, y=y))[0])
sim = np.array(sim)
names = ("even_from_odd", "odd_from_even", "one_orbit_for_both")
single = [
    float(
        np.square(
            (lambda D, Q: Q[:, 5] - Q[:, :5] @ np.linalg.lstsq(D[:, :5], D[:, 5], rcond=None)[0])(
                *(np.linalg.solve(np.linalg.cholesky(cov(q)), np.column_stack([design5(q), q["y"]])) for q in h)
            )
        ).sum()
    )
    for h in ((cut(g, odd), cut(g, ~odd)), (cut(g, ~odd), cut(g, odd)))
]
R = dict(star=s, transits=[int(odd.sum()), int((~odd).sum())], simulations=number)
for i, n in enumerate(names):
    R[n] = dict(
        chi2=real[i],
        simulated=[float(v) for v in np.percentile(sim[:, i], [2.5, 16, 50, 84, 97.5])],
        share_as_high=float((sim[:, i] >= real[i]).mean()),
    )
    if i < 2:
        R[n].update(
            values=R["transits"][1 - i], single_star=single[i], orbit=dict(zip(("chi2", "P", "e", "tp"), orbits[i]))
        )
R["seconds"] = time.time() - t0
(OUT / ("halves_%s.json" % s)).write_text(json.dumps(R, indent=1))
print(
    s,
    {n: (round(R[n]["chi2"], 1), [round(v, 1) for v in R[n]["simulated"]], R[n]["share_as_high"]) for n in names},
    R["transits"],
    "%.0f s" % R["seconds"],
    flush=True,
)
