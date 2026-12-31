"""How often does a lower limit lie above the truth?  calibration.py short_id number seed   -> results/calibration_<id>_<seed>.npz
calibration.py pool   -> results/calibration.json (counts) and calibration.csv (every system), from all of these files, which are then removed

Simulated binaries with a companion of 1.4 to 3 solar masses, with the dates, scan angles and errors (shared ones included) of a star in the paper, are fitted
like the star itself.  Periods are even in ln P between 5 and 20 yr, eccentricities even between 0 and 0.9, orientations random; the star's distance and mass
come from its brightness.  As in the visit test, only systems with a reduced single-star chi-squared above 3 are kept."""

from common import *
import fast
from fast import Fast, nodes
import copy, json, time


def pool():
    """Counts over all simulated systems, for each star and together."""
    R = {}
    load = lambda p: {k: v for k, v in np.load(p).items()}  # read now, so that the files can be removed
    rows = {q: [load(p) for p in sorted(OUT.glob("calibration_%s_*.npz" % q))] for q in ORDER}
    for q in [*ORDER, "all"]:
        z = [v for w in rows.values() for v in w] if q == "all" else rows[q]
        o = np.concatenate([v["rows"] for v in z]).astype(float)
        R[q] = dict(systems=len(o), kept=len(o) / float(sum(v["drawn"] for v in z)))
        for name, j in (("dist", 5), ("pos", 16)):  # with the star's brightness, positions only
            F, Z = o[:, j : j + 5], o[:, j + 5 : j + 10]
            n = lambda v: int(v.sum())
            R[q][name] = dict(
                f_below={x: n(F[:, i] > o[:, 0]) for i, x in enumerate(("3s", "2s", "1s", "median"))},
                m2_below={x: n(Z[:, i] > o[:, 2]) for i, x in enumerate(("3s", "2s", "1s", "median"))},
                f_3s_above_1=n(F[:, 0] > 1),
                m2_3s_above={x: n(Z[:, 0] > float(x)) for x in ("2.35", "3")},
                least_neff=float(o[:, j + 10].min()),
            )
    (OUT / "calibration.json").write_text(json.dumps(R, indent=1))
    names = "f_true M1 M2_true P_true e_true".split()
    names += [
        "%s_%s_%s" % (v, x, k)
        for k in ("brightness", "positions")
        for v, xs in (("f", "3s 2s 16 50 84"), ("M2", "3s 2s 16 50 84"), ("neff", "orbits"))
        for x in xs.split()
    ]
    T = [pd.DataFrame(v["rows"], columns=names).assign(star=q) for q, w in rows.items() for v in w]
    T = pd.concat(T).set_index("star").drop(columns=["neff_orbits_brightness", "neff_orbits_positions"])
    T.to_csv(OUT / "calibration.csv", float_format="%.4g", lineterminator="\n")
    for p in OUT.glob("calibration_*_*.npz"):
        p.unlink()
    print(json.dumps(R["all"], indent=1))


if sys.argv[1] == "pool":
    pool()
    sys.exit()


def kepler_fast(M, e):
    """As kepler() in common.py, but stopping at an error far below that of any measurement (each step is of third order)."""
    M = (M + np.pi) % (2 * np.pi) - np.pi
    E = M + np.sign(M) * 0.85 * e
    for _ in range(60):
        S, C = np.sin(E), np.cos(E)
        d = (E - e * S - M) / (1 - e * C)
        d = d * (1 - e * C) / (1 - e * C - 0.5 * d * e * S)
        E = E - d
        if np.abs(d).max() < 1e-4:
            break
    return E


fast.kepler = kepler_fast
s = sys.argv[1]
number, seed = int(sys.argv[2]), int(sys.argv[3])
t0 = time.time()
rng = np.random.default_rng(seed)
M = module(s)
B = all_blocks(s, M)
prior = star_prior(s, M)
base = Fast(B)


def weigh(b):
    """The function v -> C^-1 v for the errors of a block."""
    if len(b["y"]) < 1500:
        C = np.linalg.inv(cov(b))
        return lambda v: C @ v
    w, U = 1 / b["sig"] ** 2, b["U"]
    K = np.linalg.inv(np.eye(U.shape[1]) + U.T @ (U * w[:, None]))
    return lambda v: v * w[:, None] - (U * w[:, None]) @ (K @ (U.T @ (v * w[:, None])))


def noise(b, n):
    if "C" in b:
        return np.linalg.cholesky(b["C"]) @ rng.standard_normal((len(b["y"]), n))
    return b["sig"][:, None] * rng.standard_normal((len(b["y"]), n)) + b["U"] @ rng.standard_normal(
        (b["U"].shape[1], n)
    )


def with_values(Y):
    """The solver of fast.py for each column of simulated values (one array per block)."""
    T = len(base.t)
    N = 5 + 2 * T
    A, R, yy, j = np.zeros((N, N)), np.zeros((N, Y[0].shape[1])), 0, 0
    for b, y in zip(B, Y):
        t, S = nodes(b["t"], most=np.inf if b["name"] == "gaia" else 60)
        D = np.column_stack([b["F"], b["plx"], S * b["east"][:, None], S * b["north"][:, None]])
        W = weigh(b)
        n = len(t)
        ix = np.r_[np.arange(5), 5 + j + np.arange(n), 5 + T + j + np.arange(n)]
        V = W(D)
        A[np.ix_(ix, ix)] += D.T @ V
        R[ix] += V.T @ y
        yy = yy + (y * W(y)).sum(0)
        j += n
    q = 1 / np.sqrt(np.diag(A)[:4])
    f = np.linalg.inv(A[:4, :4] * q[:, None] * q) * q[:, None] * q
    yy = yy - np.einsum("ik,ij,jk->k", R[:4], f, R[:4])
    R = R[4:] - A[4:, :4] @ f @ R[:4]
    for k in range(R.shape[1]):
        m = copy.copy(base)
        m.yp, m.yE, m.yN, m.yy = R[0, k], R[1 : 1 + T, k], R[1 + T :, k], yy[k]
        yield m


# the same numbers as Fast for the real measurements
m = next(with_values([b["y"][:, None] for b in B]))
x = (np.array([6.0, 11.0]), np.array([0.3, 0.8]), np.array([1.0, 2.0]))
assert np.abs(m.solve(*x)[0] - base.solve(*x)[0]).max() < 1e-3

# true systems
g = B[0]
p = np.linspace(0.05, 5, 20000)
ln, mass = prior(p)
w = np.exp(ln - ln.max())
n = 40 * number
plx = rng.choice(p, n, p=w / w.sum())
m1 = np.interp(plx, p, mass)
m2, P, e = rng.uniform(1.4, 3, n), np.exp(rng.uniform(np.log(5), np.log(20), n)), rng.uniform(0, 0.9, n)
tp, ci, om, Om = P * rng.random(n), rng.uniform(-1, 1, n), *(rng.uniform(0, 2 * np.pi, n) for _ in range(2))
f = m2**3 / (m1 + m2) ** 2
a = plx * (f * P**2) ** (1 / 3)
c, d, C, S = np.cos(om), np.sin(om), np.cos(Om), np.sin(Om)
ti = a * np.array([c * C - d * S * ci, c * S + d * C * ci, -d * C - c * S * ci, -d * S + c * C * ci])  # A, B, F, G


def path(b, k):
    E = kepler(2 * np.pi * (b["t"][:, None] - tp[k]) / P[k], e[k])
    X, Y = np.cos(E) - e[k], np.sqrt(1 - e[k] ** 2) * np.sin(E)
    A_, B_, F_, G_ = ti[:, k]
    return b["plx"][:, None] * plx[k] + b["east"][:, None] * (B_ * X + G_ * Y) + b["north"][:, None] * (A_ * X + F_ * Y)


y = path(g, np.arange(n)) + noise(g, n)
Q = np.linalg.solve(np.linalg.cholesky(cov(g)), np.column_stack([design5(g), y]))
r = Q[:, 5:] - Q[:, :5] @ np.linalg.lstsq(Q[:, :5], Q[:, 5:], rcond=None)[0]
good = np.flatnonzero((r**2).sum(0) / (len(g["y"]) - 5) > 3)
k = good[:number]
assert len(k) == number
Y = [y[:, k]] + [path(b, k) + noise(b, number) for b in B[1:]]
out = []
for i, m in zip(k, with_values(Y)):
    row = [f[i], m1[i], m2[i], P[i], e[i]]
    for D in sample(
        m, prior, M1=float(m1[i]), need=1000, first=15, k2=15, kmax=18
    ):  # with the star's brightness, positions only
        row += [*quant(D["f"], D["w"]), *quant(D["m2"], D["w"]), D["neff_orbits"]]
    out.append(row)
np.savez_compressed(
    OUT / ("calibration_%s_%d.npz" % (s, seed)),
    rows=np.array(out, np.float32),
    drawn=good[number - 1] + 1,
    single=(r**2).sum(0)[k] / (len(g["y"]) - 5),
)
print("%s, seed %d: %d systems in %.0f s" % (s, seed, number, time.time() - t0), flush=True)
