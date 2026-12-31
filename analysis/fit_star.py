"""All tests for one star.  fit_star.py short_id   -> data/<id>.json and data/draws_<id>.npz (joint fit, with the star's distance)"""

from common import *
from fast import Fast
import json, time, warnings

warnings.filterwarnings("ignore")

s = sys.argv[1]
t_start = time.time()
M = module(s)
B = all_blocks(s, M)
g = B[0]
assert g["name"] == "gaia"
prior = star_prior(s, M)
R = dict(star=s, source_id=str(SOURCE_ID[s]))
full = np.ones(len(g["t"]), bool)
save = lambda: (OUT / (s + ".json")).write_text(json.dumps(R, indent=1))
c5, _, x5 = single(g)
w2, share, red = worst_visits(g)
R.update(
    transits=len(g["t"]),
    first=float(g["t"].min() + T0),
    last=float(g["t"].max() + T0),
    visits=int(visits(g["t"]).max() + 1),
    median_error=float(np.median(sigma(g))),
    chi2_single=c5,
    reduced_single=red,
    top_visit_share=share,
    worst_visits=[(a, n) for a, n, _ in w2],
    ground_values={b["name"]: len(b["y"]) for b in B[1:]},
)


def fits(tag, keep, joint, need=4000):
    m = Fast([cut(g, keep)] + (B[1:] if joint else []))
    D, E = sample(m, prior, M1=R.get("M1"), need=need)
    if "M1" not in R:
        R["M1"] = quant(D["m1"], D["w"])[3]
        R["M1_range"] = quant(D["m1"], D["w"])[2:]
    o = dict(n_gaia=int(keep.sum()))
    for nm, d in (("dist", D), ("pos", E)):
        o[nm] = dict(
            f=quant(d["f"], d["w"]),
            m2=quant(d["m2"], d["w"]),
            P=quant(d["P"], d["w"]),
            e=quant(d["e"], d["w"]),
            plx=quant(d["plx"], d["w"]),
            a=quant(d["a"], d["w"]),
            i=quant(np.degrees(d["i"]), d["w"]),
            above={str(x): float(d["w"][d["m2"] > x].sum()) for x in (1.4, 2.0, 3.0, 5.0)},
            **{k: d[k] for k in ("neff", "neff_orbits", "orbits", "lost", "best", "net", "box")},
        )
    R[tag] = o
    save()
    return m, D, E


mj, D, E = fits("joint", full, True)
bo = best_orbit(mj, D)
R["joint"].update(chi2=bo[0], n=int(sum(len(b["y"]) for b in B)), best=dict(P=bo[1], e=bo[2], tp=bo[3] + T0))
mg, Dg, Eg = fits("gaia", full, False)
bg = best_orbit(mg, Eg)
R["gaia"].update(chi2=bg[0], reduced=bg[0] / (len(g["t"]) - 12), best=dict(P=bg[1], e=bg[2], tp=bg[3] + T0))
np.savez_compressed(
    OUT / ("draws_%s.npz" % s),
    **{
        k: v[np.random.default_rng(1).choice(len(D["w"]), 20000, p=D["w"])]
        for k, v in D.items()
        if isinstance(v, np.ndarray) and k not in ("w", "lv")
    },
)
np.savez_compressed(
    OUT / ("draws_gaia_%s.npz" % s),
    **{
        k: v[np.random.default_rng(1).choice(len(Dg["w"]), 20000, p=Dg["w"])]
        for k, v in Dg.items()
        if isinstance(v, np.ndarray) and k not in ("w", "lv")
    },
)
# what the velocity should do
for a, b in ((2027.0, 2028.0), (2027.0, 2029.0)):
    d = np.abs(rv(D, b) - rv(D, a))
    R["dv_%g_%g" % (a, b)] = quant(d, D["w"])[2:]
nx = D["tp"] + T0 + D["P"] * np.ceil((2027 - T0 - D["tp"]) / D["P"])
R["next_periastron"] = quant(nx, D["w"])[2:]
R["K1"] = quant(
    2 * np.pi * 4.740470463 * D["a"] / D["plx"] * np.sin(D["i"]) / D["P"] / np.sqrt(1 - D["e"] ** 2), D["w"]
)[2:]
# companion held at 1.4 and 3 solar masses, positions only, star at its median mass
M1 = R["M1"]
fm = lambda x: x**3 / (M1 + x) ** 2
R["hold"] = {str(x): hold(mj, E, fm(x)) - bo[0] for x in (1.4, 2.0, 3.0)}
R["hold_gaia"] = {str(x): hold(mg, Eg, fm(x)) - bg[0] for x in (1.4, 2.0, 3.0)}
save()
# their visit and periastron tests, with and without the ground data
for nm, best, joint in (("joint", bo, True), ("gaia", bg, False)):
    for i, (_, _, keep) in enumerate(w2):
        fits("%s_minus%d" % (nm, i + 1), keep, joint)
    yr = g["t"] + T0
    pe = np.arange(-300, 300) * best[1] + best[3] + T0
    pe = pe[(pe > yr.min() - 0.15) & (pe < yr.max() + 0.15)]
    keep = np.all([np.abs(yr - p) > 0.15 for p in pe], axis=0) if len(pe) else full
    R[nm + "_periastra"] = dict(dates=pe.tolist(), removed=int((~keep).sum()))
    if (~keep).any():
        fits(nm + "_minusperi", keep, joint)
# scan-angle terms: an orbit against a single star with odd harmonics, and an orbit plus 3 and 5 psi
L = np.linalg.cholesky(cov(g))
wh = lambda v: np.linalg.solve(L, v)
psi = np.arctan2(g["east"], g["north"])
n = len(g["y"])


def harmonics(hs, orbit=None):
    F = np.column_stack([design5(g)] + [f(h * psi) for h in hs for f in (np.sin, np.cos)])
    if orbit:
        E_ = kepler(2 * np.pi * (g["t"] - orbit[2]) / orbit[0], orbit[1])
        X, Y = np.cos(E_) - orbit[1], np.sqrt(1 - orbit[1] ** 2) * np.sin(E_)
        F = np.column_stack([F, X * g["north"], X * g["east"], Y * g["north"], Y * g["east"]])
    A, y = wh(F), wh(g["y"])
    r = y - A @ np.linalg.lstsq(A, y, rcond=None)[0]
    return float(r @ r)


R["scan_angle_only"] = {str(h): harmonics(range(3, h + 1, 2)) for h in (3, 5, 7, 9)}
f = lambda q: harmonics((3, 5), (np.exp(q[0]), q[1], q[2])) if 0.27 < np.exp(q[0]) < 200 and 0 <= q[1] < 0.99 else 1e9
R["orbit_plus_3psi_5psi"] = min(
    float(
        minimize(
            f,
            [np.log(bg[1] * a), min(max(bg[2] + b, 0), 0.97), bg[3]],
            method="Nelder-Mead",
            options=dict(maxiter=1500),
        ).fun
    )
    for a in (0.8, 1.0, 1.3)
    for b in (-0.1, 0.0, 0.05)
)
save()
# do the ground positions see the motion that Gaia alone predicts?  chi-squared about Gaia's single-star path, and about the best of 10,000 orbits drawn from Gaia alone
rng = np.random.default_rng(3)
j = rng.choice(len(Dg["w"]), 10000, p=Dg["w"])
q = {k: Dg[k][j] for k in ("P", "e", "tp", "b")}
Li = np.linalg.inv(L)
FG = Li @ g["F"]
S5 = np.linalg.inv(FG.T @ FG)
Eg_ = kepler(2 * np.pi * (g["t"][:, None] - q["tp"]) / q["P"], q["e"])
X, Y = np.cos(Eg_) - q["e"], np.sqrt(1 - q["e"] ** 2) * np.sin(Eg_)
b = q["b"].T
mod = (
    np.outer(g["plx"], b[0]) + g["east"][:, None] * (b[2] * X + b[4] * Y) + g["north"][:, None] * (b[1] * X + b[3] * Y)
)
lin = S5 @ FG.T @ (Li @ (g["y"][:, None] - mod))
R["detection"] = {}
tot = np.zeros((2, 10000))
for bl in B[1:]:
    Ci = np.linalg.inv(cov(bl)) if len(bl["y"]) < 3000 else None
    if Ci is None:
        U, w = bl["U"], 1 / bl["sig"] ** 2
        K = np.linalg.inv(np.eye(U.shape[1]) + U.T @ (U * w[:, None]))
        app = lambda r: r * w[:, None] - (U * w[:, None]) @ (K @ (U.T @ (r * w[:, None])))
    else:
        app = lambda r: Ci @ r
    r0 = (bl["y"] - design5(bl) @ x5)[:, None]
    c0 = float((r0 * app(r0)).sum())
    c = np.empty(10000)
    for i in range(0, 10000, 1000):
        k = slice(i, i + 1000)
        T, it = np.unique(bl["t"], return_inverse=True)
        E_ = kepler(2 * np.pi * (T[:, None] - q["tp"][k]) / q["P"][k], q["e"][k])
        X, Y = (np.cos(E_) - q["e"][k])[it], (np.sqrt(1 - q["e"][k] ** 2) * np.sin(E_))[it]
        bb = b[:, k]
        r = (
            bl["y"][:, None]
            - bl["F"] @ lin[:, k]
            - np.outer(bl["plx"], bb[0])
            - bl["east"][:, None] * (bb[2] * X + bb[4] * Y)
            - bl["north"][:, None] * (bb[1] * X + bb[3] * Y)
        )
        c[k] = (r * app(r)).sum(0)
    tot[0] += c0
    tot[1] += c
    R["detection"][bl["name"]] = dict(line=c0, best=float(c.min()), median=float(np.median(c)), values=len(bl["y"]))
R["detection"]["all"] = dict(
    line=float(tot[0, 0]),
    best=float(tot[1].min()),
    median=float(np.median(tot[1])),
    average=float(-2 * (np.logaddexp.reduce(-0.5 * tot[1]) - np.log(10000))),
)
R["seconds"] = time.time() - t_start
save()
J = R["joint"]
print(
    s,
    "done in %.0f s; joint chi2 %.1f of %d; M2 %.1f, 3-sigma %.2f; f 3-sigma pos %.2f dist %.2f; neff orbits %.0f"
    % (
        R["seconds"],
        J["chi2"],
        J["n"],
        J["dist"]["m2"][3],
        J["dist"]["m2"][0],
        J["pos"]["f"][0],
        J["dist"]["f"][0],
        J["dist"]["neff_orbits"],
    ),
    flush=True,
)
