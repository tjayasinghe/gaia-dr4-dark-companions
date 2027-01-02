"""One analysis for all eight stars, from the data files published with each Skydex entry.

Follows El-Badry et al. (arXiv:2612.41239), sections 2 and 3: priors flat in 1/P (100 to 30,000 d), eccentricity (0 to 0.99) and periastron phase; the
nine linear parameters set to their best values (likelihood maximised, not integrated), then drawn from their Gaussian; parallax zero point uncertain by 0.005 mas;
3-sigma limit = 0.135th percentile; visits = Gaia epochs separated by gaps of more than four days.
Each star's own fit_orbit.py supplies the data blocks (with that star's survey errors) and the fast solver.
"""

import importlib.util, os, sys
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np, pandas as pd
from scipy.optimize import minimize
from scipy.stats import qmc

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(os.environ.get("RESULTS", ROOT / "results")).resolve()  # where the results are written and read
T0 = 2017.5
SOURCE_ID = {
    "1289": 1289291943235160448,
    "5614": 5614271989676116352,
    "2283": 2283891946759932032,
    "4544": 4544223936318264448,
    "4384": 4384027428613452672,
    "4360": 4360749599221880320,
    "5703": 5703765158055858944,
    "5626": 5626179528799058176,
}
ORDER = ["2283", "5614", "4360", "5626", "5703", "4384", "1289", "4544"]
ZP_ERR = 0.005


def folder(s):
    return ROOT / "data/stars" / ("gaia-dr4-%d-dark-companion" % SOURCE_ID[s])


def module(s):
    spec = importlib.util.spec_from_file_location("fit_" + s, folder(s) / "fit_orbit.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def all_blocks(s, M=None):
    M = M or module(s)
    if s == "1289":
        return [M.gaia()] + M.ground()
    return M.blocks()


def cut(block, keep):
    """The Gaia block with only the transits where keep is true."""
    b = dict(block)
    n = len(b["t"])
    for k, v in block.items():
        if isinstance(v, np.ndarray):
            b[k] = v[np.ix_(keep, keep)] if k == "C" else v[keep] if len(v) == n else v
    return b


def sigma(b):
    return np.sqrt(np.diag(b["C"])) if "C" in b else b["sig"]


def cov(b):
    return b["C"] if "C" in b else np.diag(b["sig"] ** 2) + b["U"] @ b["U"].T


def visits(t):
    j = np.argsort(t)
    v = np.empty(len(t), int)
    v[j] = np.cumsum(np.r_[0, np.diff(t[j]) > 4 / 365.25])
    return v


def with_visit_error(b, share=0.15, gap=2):
    """The Gaia block when the transits of one visit (no gap above `gap` days) also share an error of `share` times the median transit error."""
    b, t = dict(b), b["t"]
    j = np.argsort(t)
    v = np.empty(len(t), int)
    v[j] = np.cumsum(np.r_[0, np.diff(t[j]) > gap / 365.25])
    Z = (v[:, None] == np.unique(v)) * share * np.median(sigma(b))
    if "C" in b:
        b["C"] = b["C"] + Z @ Z.T
    else:
        b["U"] = np.column_stack([b["U"], Z])
    return b


def design5(b):
    return np.column_stack([b["F"], b["plx"]])


def single(b):
    """Five-parameter fit of the Gaia block: chi-squared and normalised residuals."""
    L = np.linalg.cholesky(cov(b))
    A, y = np.linalg.solve(L, design5(b)), np.linalg.solve(L, b["y"])
    x = np.linalg.lstsq(A, y, rcond=None)[0]
    r = y - A @ x
    return float(r @ r), r, x


def worst_visits(b, k=2):
    """Their visit test: take out the visit that adds most to the single-star chi-squared, refit, repeat."""
    out, share = [], None
    keep = np.ones(len(b["t"]), bool)
    v = visits(b["t"])
    red = [single(b)[0] / (len(b["t"]) - 5)]
    for i in range(k):
        q = cut(b, keep)
        c, r, _ = single(q)
        s = pd.Series(r**2).groupby(v[keep]).sum()
        share = share or float(s.max() / s.sum())
        w = s.idxmax()
        keep = keep & (v != w)
        out.append((float(b["t"][v == w].mean() + T0), int((v == w).sum()), keep.copy()))
        q = cut(b, keep)
        red.append(single(q)[0] / (keep.sum() - 5))
    return out, share, red


def star_prior(s, M):
    """ln weight per unit parallax from the star's brightness, and its mass, as functions of the parallax."""
    if s == "1289":
        T = pd.read_csv(folder(s) / "absolute_magnitude.csv")
        ld = np.log(np.maximum(T.density, 1e-30))

        def f(p):
            mg = M.G0 + 5 * np.log10(p) - 10
            return np.interp(mg, T.MG, ld, left=-99, right=-99) - np.log(p), np.interp(mg, *M.M1_OF_MG)
    elif hasattr(M, "star"):
        f = M.star
    else:

        def f(p):
            a, m = M.ln_mg(p)
            return a - np.log(p), m

    return f


def elements(b):
    A, B, F, G = np.asarray(b).T[1:]
    u, v = np.hypot(A + G, B - F) / 2, np.hypot(A - G, B + F) / 2
    a = u + v
    x, y = np.arctan2(B - F, A + G), np.arctan2(B + F, A - G)
    return a, np.arccos(np.clip((u * u - v * v) / a**2, -1, 1)), (x - y) / 2, (x + y) / 2


def kepler(M, e):
    M = (M + np.pi) % (2 * np.pi) - np.pi
    E = M + np.sign(M) * 0.85 * e
    for _ in range(60):
        f, g = E - e * np.sin(E) - M, 1 - e * np.cos(E)
        h = e * np.sin(E)
        d = f / g
        d = f / (g - 0.5 * d * h)
        E = E - d
        if np.abs(d).max() < 1e-11:
            break
    return E


def dark_mass(f, m1):
    m = (f + m1) ** 2 / f
    for _ in range(80):
        d = (m**3 - f * (m1 + m) ** 2) / (3 * m * m - 2 * f * (m1 + m))
        m = m - d
        if np.abs(d / m).max() < 1e-12:
            break
    return m


def rv(d, year):
    """Radial velocity of the star about the centre of mass (km/s), up to the sign that astrometry cannot give."""
    E = kepler(2 * np.pi * (year - T0 - d["tp"]) / d["P"], d["e"])
    e, om = d["e"], d["om"]
    return (
        2
        * np.pi
        * 4.740470463
        * d["a"]
        / d["plx"]
        * np.sin(d["i"])
        / d["P"]
        * (-np.sin(E) * np.sin(om) + np.sqrt(1 - e * e) * np.cos(E) * np.cos(om))
        / (1 - e * np.cos(E))
    )


def grid(m, x, e, ph):
    P = 1 / x
    tp, n = P * ph, 128  # so few at a time that the arrays fit into the processor's cache: more than twice as fast
    out = [m.solve(P[i : i + n], e[i : i + n], tp[i : i + n]) for i in range(0, len(P), n)]
    return (np.concatenate(v) for v in zip(*out))


def near_good(x, e, d, bx, be, bp, p0, cells=32):
    """Which orbits lie in the same or the next cell (32 per axis of the box) as one of the given orbits."""
    at = lambda *q: [
        np.clip(((v - b[0]) / np.ptp(b) * cells).astype(int), 0, cells - 1) + 1 for v, b in zip(q, (bx, be, bp))
    ]
    f = np.zeros((cells + 2,) * 3, bool)
    f[tuple(at(x, e, d))] = True
    for ax in range(3):
        f = f | np.roll(f, 1, ax) | np.roll(f, -1, ax)
    return lambda x, e, ph: f[tuple(at(x, e, (ph - p0 + 0.5) % 1 - 0.5))]


def sample(m, prior, M1=None, need=1000, k2=16, kmax=20, each=8, seed=5, cutoff=36.0, first=17, least=0.02):
    """Draws from the posterior: (with the star's distance, positions only).  A first net, even in ln P, finds where chi-squared comes within reach of the best; finer nets, even in 1/P, then cover the box
    around that region, larger ones until at least `need` independent orbits remain in both cases.  Draws with a parallax below `least` mas are left out."""
    a, b = 365.25 / 30000, 365.25 / 100
    u = qmc.Sobol(3, seed=seed).random_base2(first)
    x, e, ph = a * (b / a) ** u[:, 0], 0.99 * u[:, 1], u[:, 2]
    C, _, _ = grid(m, x, e, ph)
    top = 100.0
    size = np.inf
    boxes = []
    for rep in range(8):
        g = C < C.min() + top
        p0 = ph[C.argmin()]
        d = (ph - p0 + 0.5) % 1 - 0.5
        wx, we, wp = (max(0.2 * np.ptp(v[g]), f) for v, f in ((x, 0.008), (e, 0.03), (d, 0.02)))
        clip = lambda v, lo, hi, w: (max(lo, v.min() - w), min(hi, v.max() + w))
        bx, be, bp = clip(x[g], a, b, wx), clip(e[g], 0, 0.99, we), clip(d[g], -0.5, 0.5, wp)
        V = np.ptp(bx) * np.ptp(be) * np.ptp(bp)
        stop = top <= cutoff and V > 0.7 * size
        size = V
        boxes.append(V)
        top = cutoff
        net = lambda k, sd: (
            lambda u: (
                bx[0] + np.ptp(bx) * u[:, 0],
                be[0] + np.ptp(be) * u[:, 1],
                (p0 + bp[0] + np.ptp(bp) * u[:, 2]) % 1,
            )
        )(qmc.Sobol(3, seed=sd).random_base2(k))
        if stop:
            break
        x, e, ph = net(15, seed + 1 + rep)
        C, _, _ = grid(m, x, e, ph)
    kept, near = None, None
    for k in range(k2, kmax + 1):
        # each net contains the smaller one before it: only its second half is new, and from 2^18 on only orbits near earlier good ones are computed
        new = [v[0 if k == k2 else 2 ** (k - 1) :] for v in net(k, seed + 20)]
        if k > k2 + 1:
            new = [v[near(*new)] for v in new]
        v = (*new, *grid(m, *new))
        x, e, ph, C, B, H = v if kept is None else (np.concatenate(w) for w in zip(kept, v))
        i = C < C.min() + 4 * cutoff
        kept = x, e, ph, C, B, H = [v[i] for v in (x, e, ph, C, B, H)]
        near = near_good(x, e, (ph - p0 + 0.5) % 1 - 0.5, bx, be, bp, p0)
        ok = np.flatnonzero(C < C.min() + cutoff)
        rng = np.random.default_rng(seed)
        r = int(
            np.ceil(max(150000, min(each * len(ok), 800000)) / len(ok))
        )  # draws per orbit: `each`, fewer where there are very many orbits
        L = np.linalg.cholesky(np.linalg.inv(H[ok]))
        volume = (
            -0.5 * np.linalg.slogdet(H[ok])[1]
        )  # ln of the volume of the linear parameters, for a prior that integrates over them
        z = (B[ok][:, None] + np.einsum("nij,nkj->nki", L, rng.standard_normal((len(ok), r, 5)))).reshape(-1, 5)
        idx = np.repeat(np.arange(len(ok)), r)
        lw = -0.5 * C[ok][idx]
        P, ee = 1 / x[ok][idx], e[ok][idx]
        tp = P * ph[ok][idx]
        plx = z[:, 0] + rng.normal(0, ZP_ERR, len(z))
        q = plx > least
        lost = 1 - np.exp(lw[q] - lw.max()).sum() / np.exp(lw - lw.max()).sum()
        z, lw, P, ee, tp, plx, idx = (v[q] for v in (z, lw, P, ee, tp, plx, idx))
        lv = volume[idx]
        ln, ms = prior(plx)
        A, i, om, Om = elements(z)
        f = (A / plx) ** 3 / P**2
        out = []
        for dist in (True, False):
            w = lw + (ln if dist else 0)
            w = np.exp(w - w.max())
            w /= w.sum()
            if M1 is None:
                M1 = quant(ms, w)[3]
            m1 = ms if dist else np.full(len(plx), M1)
            no = float(1 / np.square(np.bincount(idx, w)).sum())
            out.append(
                dict(
                    w=w,
                    P=P,
                    e=ee,
                    tp=tp,
                    plx=plx,
                    a=A,
                    i=i,
                    om=om,
                    Om=Om,
                    f=f,
                    m1=m1,
                    m2=dark_mass(f, m1),
                    b=z,
                    lv=lv,
                    best=float(C.min()),
                    orbits=len(ok),
                    neff=float(1 / (w @ w)),
                    neff_orbits=no,
                    lost=float(lost),
                    net=k,
                    box=[list(map(float, v)) for v in (bx, be, bp)],
                )
            )
        if min(o["neff_orbits"] for o in out) >= need:
            break
    return out


def _group(k):
    j = np.argsort(k, kind="stable")
    return j, np.r_[0, np.flatnonzero(np.diff(k[j])) + 1]


def quant(v, w, p=(0.00135, 0.02275, 0.16, 0.5, 0.84)):
    j = np.argsort(v)
    return [float(x) for x in np.interp(p, np.cumsum(w[j]), v[j])]


def best_orbit(m, d=None, extra=()):
    """Lowest chi-squared from many starts (the best few draws in each range of period): chi2, P, e, tp."""
    P, e, tp, w = d["P"], d["e"], d["tp"], d["w"]
    pick = []
    for a, b in ((0, 5), (5, 8), (8, 12), (12, 20), (20, 100)):
        k = np.flatnonzero((P >= a) & (P < b))
        if len(k):
            j = k[np.argsort(-w[k])[:1]]
            pick += [(P[i], e[i], tp[i]) for i in j]
    out = []
    for p in pick + list(extra):
        r = np.r_[np.log(p[0]), p[1], p[2] / p[0]]
        f = lambda q: (
            float(m.solve(np.exp(q[0]), q[1], q[2] * np.exp(q[0]))[0][0])
            if 0.27 < np.exp(q[0]) < 82.2 and 0 <= q[1] < 0.99
            else 1e9
        )
        for _ in range(3):
            o = minimize(f, r, method="Nelder-Mead", options=dict(xatol=1e-6, fatol=1e-6, maxiter=1500))
            r = o.x
        out.append((float(o.fun), float(np.exp(r[0])), float(r[1]), float(r[2] * np.exp(r[0]))))
    return min(out)


def thiele(a, ci, w, O):
    cw, sw, cO, sO = np.cos(w), np.sin(w), np.cos(O), np.sin(O)
    return a * np.array(
        [cw * cO - sw * sO * ci, cw * sO + sw * cO * ci, -sw * cO - cw * sO * ci, -sw * sO + cw * cO * ci]
    )


def hold(m, d, f0, starts=8):
    """Best chi-squared of the positions with the mass function held at f0 (parallax and orbit free), starting from draws with nearly that mass function."""

    def cost(q):
        P, e, plx = np.exp(q[0]), 0.99 / (1 + np.exp(-q[1])), np.exp(q[6])
        if not 0.27 < P < 1000:
            return 1e9
        H, r = m.normal(P, e, q[2] * P) if hasattr(m, "normal") else normal1289(m, P, e, q[2] * P)
        b = np.r_[plx, thiele(plx * (f0 * P * P) ** (1 / 3), np.tanh(q[3]), q[4], q[5])]
        return float(m.yy - 2 * r[0] @ b + b @ H[0] @ b)

    near = -2 * np.log(np.maximum(d["w"], 1e-300)) + (np.log(d["f"] / f0) / 0.15) ** 2
    res = []
    for a, b in ((0, 4), (4, 6), (6, 8), (8, 11), (11, 16), (16, 25), (25, 45), (45, 100)):
        k = np.flatnonzero((d["P"] >= a) & (d["P"] < b))
        if len(k):
            j = k[near[k].argmin()]
            res.append((near[j], j))
    res.sort()
    lo = 1e9
    for _, k in res[:starts]:
        q = np.r_[
            np.log(d["P"][k]),
            -np.log(0.99 / np.clip(d["e"][k], 0.01, 0.98) - 1),
            d["tp"][k] / d["P"][k],
            np.arctanh(np.clip(np.cos(d["i"][k]), -0.98, 0.98)),
            d["om"][k],
            d["Om"][k],
            np.log(d["plx"][k]),
        ]
        c = 1e9
        for j in range(5):
            o = minimize(
                cost,
                q,
                method="BFGS" if j % 2 else "Powell",
                options=dict(maxiter=200) if j % 2 else dict(xtol=1e-5, ftol=1e-8, maxiter=4000),
            )
            q = o.x if o.fun < c else q
            old, c = c, min(c, o.fun)
            if old - c < 0.01:
                break
        lo = min(lo, c)
    return float(lo)


def normal1289(m, P, e, tp):
    """Normal equations from the solver of 1289, which returns only the solution: H is its third output and r = H b."""
    _, b, H = m.solve(P, e, tp)
    return H, np.einsum("nij,nj->ni", H, b)
