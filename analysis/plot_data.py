"""What the figures need from one star: offsets from the path of a single star fitted to Gaia, for the data (averaged) and for orbits drawn from the fits.  Written to results/plot_<id>.npz"""

from common import *
import json

NAMES = {
    "ps1": "Pan-STARRS1",
    "ztf": "ZTF",
    "sdss": "SDSS",
    "decam": "DECam",
    "cfht": "CFHT",
    "lco": "LCO",
    "atlas": "ATLAS",
    "ptf, sdss, urat1": "PTF/SDSS/URAT1",
}


def inv(b, V, k=None):
    """C^-1 V for the errors of a block, or of the part of it with indices k."""
    k = np.arange(len(b["y"])) if k is None else k
    if "C" in b:
        return np.linalg.solve(b["C"][np.ix_(k, k)], V)
    w = 1 / b["sig"][k] ** 2
    U = b["U"][k]
    U = U[:, np.abs(U).max(0) > 0]
    W = (V.T * w).T
    return W if not U.shape[1] else W - (U.T * w).T @ np.linalg.solve(np.eye(U.shape[1]) + U.T @ (U.T * w).T, U.T @ W)


def orbit(t, P, e, tp, b):
    """East and north offsets of the star's light on its orbit; one row per orbit."""
    P, e, tp = (np.atleast_1d(np.asarray(v, float))[:, None] for v in (P, e, tp))
    b = np.atleast_2d(b)
    E = kepler(2 * np.pi * (np.atleast_1d(t)[None] - tp) / P, e)
    X, Y = np.cos(E) - e, np.sqrt(1 - e * e) * np.sin(E)
    return b[:, 2:3] * X + b[:, 4:5] * Y, b[:, 1:2] * X + b[:, 3:4] * Y


def on(b, P, e, tp, x):
    T, i = np.unique(b["t"], return_inverse=True)
    E, N = orbit(T, P, e, tp, x)
    return E[:, i] * b["east"] + N[:, i] * b["north"]


class Star:
    def __init__(o, s):
        o.s, o.M = s, module(s)
        o.B = all_blocks(s, o.M)
        o.g = o.B[0]
        o.R = json.loads((OUT / (s + ".json")).read_text())
        _, _, o.x5 = single(o.g)

    def four(o, blocks, P, e, tp, x, rng=None):
        """Position and proper motion that go with each orbit, from the same data; with their scatter if rng is given."""
        N, r = np.zeros((4, 4)), np.zeros((4, len(np.atleast_1d(P))))
        for b in blocks:
            IF = inv(b, b["F"])
            N += b["F"].T @ IF
            r += IF.T @ (b["y"][:, None] - np.outer(b["plx"], np.atleast_2d(x)[:, 0]) - on(b, P, e, tp, x).T)
        C = np.linalg.inv(N)
        z = (C @ r).T
        return z if rng is None else z + rng.standard_normal(z.shape) @ np.linalg.cholesky(C).T

    def best(o, joint=True):
        from fast import Fast

        q = o.R["joint" if joint else "gaia"]["best"]
        P, e, tp = q["P"], q["e"], q["tp"] - T0
        bl = o.B if joint else o.B[:1]
        m = Fast(bl)
        if (
            o.s == "5626" and joint
        ):  # chi-squared hardly changes from 17 yr to the longest period allowed: show the best orbit at the median period
            P = o.R["joint"]["dist"]["P"][3]
            f = lambda v: float(m.solve(P, v[0], v[1] * P)[0][0]) if 0 <= v[0] < 0.99 else 1e9
            b = min(
                (
                    minimize(f, [a, c], method="Nelder-Mead", options=dict(xatol=1e-6, fatol=1e-6))
                    for a in (0.3, 0.5, 0.7)
                    for c in (-0.1, 0.05, 0.15, 0.25)
                ),
                key=lambda r: r.fun,
            )
            e, tp = b.x[0], b.x[1] * P
            o.R["joint"]["shown"] = dict(P=P, e=e, tp=tp + T0, chi2=b.fun)
        x = m.solve(P, e, tp)[1][0]
        return P, e, tp, x, o.four(bl, P, e, tp, x)[0]

    def offset(o, t, P, e, tp, x, z):
        E, N = orbit(t, P, e, tp, x)
        z = np.atleast_2d(z) - o.x5[:4]
        return E + z[:, 0:1] + z[:, 2:3] * t, N + z[:, 1:2] + z[:, 3:4] * t

    def points(o):
        """Average positions, as offsets from the single-star path: Gaia in runs of up to 0.35 yr, each survey by year.  The best orbit is taken off before averaging and put back at the mean date."""
        P, e, tp, x, z = o.best()
        out = []
        for b in o.B:
            r = b["y"] - b["F"] @ z - b["plx"] * x[0] - on(b, P, e, tp, x)[0]
            t = b["t"]
            if b["name"] == "gaia":
                j = np.argsort(t)
                lab = np.empty(len(t), int)
                k = 0
                t0 = t[j[0]]
                for i in j:
                    if t[i] - t0 > 0.4:
                        k += 1
                        t0 = t[i]
                    lab[i] = k
            else:
                lab = np.floor(t + T0 + (0 if b["name"] != "atlas" else 0.5)).astype(int)
            for k in np.unique(lab):
                i = np.flatnonzero(lab == k)
                D = np.column_stack([b["east"][i], b["north"][i]])
                if len(i) < 2 or np.linalg.matrix_rank(D, 0.05) < 2:
                    continue
                ID = inv(b, D, i)
                C = np.linalg.inv(D.T @ ID)
                d = C @ ID.T @ r[i]
                tm = t[i].mean()
                a, c = o.offset(np.array([tm]), P, e, tp, x, z)
                Eo, No = orbit(tm, P, e, tp, x)
                out.append(
                    (
                        b["name"],
                        tm + T0,
                        a[0, 0] + d[0],
                        c[0, 0] + d[1],
                        np.sqrt(C[0, 0]),
                        np.sqrt(C[1, 1]),
                        Eo[0, 0] + d[0],
                        No[0, 0] + d[1],
                        len(i),
                    )
                )
        return pd.DataFrame(out, columns="survey year e n se sn oe on values".split())

    def bands(o, t, joint=True, n=1500):
        d = np.load(OUT / (("draws_%s.npz" if joint else "draws_gaia_%s.npz") % o.s))
        k = np.random.default_rng(4).choice(len(d["P"]), n, replace=False)
        q = [d[c][k] for c in ("P", "e", "tp", "b")]
        bl = o.B if joint else o.B[:1]
        z = o.four(bl, *q, rng=np.random.default_rng(5))
        return o.offset(t, *q, z) + (q,)

    def residuals(o):
        """Along-scan residuals of the Gaia transits (mas) from the best single star and from the best joint orbit."""
        P, e, tp, x, z = o.best()
        g = o.g
        return (
            g["t"] + T0,
            g["y"] - design5(g) @ o.x5,
            g["y"] - g["F"] @ z - g["plx"] * x[0] - on(g, P, e, tp, x)[0],
            sigma(g),
        )


def make(s):
    o = Star(s)
    t = np.linspace(2000, 2032, 641) - T0
    f = {}
    for nm, j in (("joint", True), ("gaia", False)):
        E, N, q = o.bands(t, j)
        f[nm + "_oe"], f[nm + "_on"] = (np.percentile(v, [16, 50, 84], axis=0) for v in (E, N))
        f.update({nm + "_" + k: v[:40] for k, v in zip(("P", "e", "tp", "b"), q)})
        f[nm + "_some_e"], f[nm + "_some_n"] = E[:40], N[:40]
    P, e, tp, x, z = o.best()
    f["best_e"], f["best_n"] = (v[0] for v in o.offset(t, P, e, tp, x, z))
    a = o.points()
    tr, r1, r2, sg = o.residuals()
    np.savez_compressed(
        OUT / ("plot_%s.npz" % s),
        t=t + T0,
        best=np.r_[P, e, tp, x],
        res_t=tr,
        res_single=r1,
        res_orbit=r2,
        res_sig=sg,
        pts=a.to_records(index=False).astype([(c, "U20" if c == "survey" else "f8") for c in a.columns]),
        **f,
    )
    o.R["chi2_gaia_joint"] = float(r2 @ inv(o.g, r2))
    (OUT / (s + ".json")).write_text(json.dumps(o.R, indent=1))
    print(
        s, len(a), "points; chi2 single %.1f orbit %.1f (Gaia)" % ((r1 @ inv(o.g, r1)), (r2 @ inv(o.g, r2))), flush=True
    )


if __name__ == "__main__":
    for s in sys.argv[1:]:
        make(s)
