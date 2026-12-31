"""Two more tests for one star.  extra_tests.py short_id part   -> data/extra_<id>_<part>.json   (part: gaia or joint = test 1 on those positions, surveys = test 2)
1. Can an unrelated star, fixed or drifting past, explain the motion instead of an orbit (positions only, compared by BIC)?  Along the Gaia scan a companion of flux ratio r at projected separation s
   pulls by r s exp(-s^2/W^2), W free (60 to 450 mas); on ground images the pair is unresolved, and the pull is r/(1+r) times the full separation, fading beyond 1.5 arcsec.
2. The mass with each ground survey left out in turn."""

from common import *
from fast import Fast, nodes
import json, time

s, part = sys.argv[1:3]
t0 = time.time()
M = module(s)
B = all_blocks(s, M)
g = B[0]
prior = star_prior(s, M)
R = dict(star=s, passing={}, without={})
save = lambda: (OUT / ("extra_%s_%s.json" % (s, part))).write_text(json.dumps(R, indent=1))


class Passing:
    def __init__(o, blocks):
        g = blocks[0]
        L = np.linalg.cholesky(cov(g))
        Li = np.linalg.inv(L)
        o.g, o.Li = g, Li
        F, y = Li @ design5(g), Li @ g["y"]
        o.F, o.y = F, y
        o.Nff, o.Nfy, o.yy, o.n = F.T @ F, F.T @ y, float(y @ y), len(y)
        o.parts = []
        for b in blocks[1:]:
            t, S = nodes(b["t"])
            D = np.column_stack([design5(b), b["y"], S * b["east"][:, None], S * b["north"][:, None]])
            if len(b["y"]) < 1500:
                Q = np.linalg.solve(np.linalg.cholesky(cov(b)), D)
                K = Q.T @ Q
            else:
                w = 1 / b["sig"] ** 2
                U = b["U"]
                W = D * w[:, None]
                V = W.T @ U
                K = D.T @ W - V @ np.linalg.solve(np.eye(U.shape[1]) + U.T @ (U * w[:, None]), V.T)
            o.Nff = o.Nff + K[:5, :5]
            o.Nfy = o.Nfy + K[:5, 5]
            o.yy += float(K[5, 5])
            o.n += len(b["y"])
            o.parts.append((t, K[6:, 6:], K[6:, :5], K[6:, 5]))
        o.Ci = np.linalg.inv(o.Nff)
        o.line = o.yy - o.Nfy @ o.Ci @ o.Nfy

    def cost(o, q):
        """q = x0, y0 (mas, east and north at 2017.5), vx, vy (mas/yr), ln W; the flux ratio takes its best value between 0 and 1."""
        q = np.atleast_2d(q)
        g = o.g
        al = (q[:, 0:1] + q[:, 2:3] * g["t"]) * g["east"] + (q[:, 1:2] + q[:, 3:4] * g["t"]) * g["north"]
        a = (al * np.exp(-np.clip((al / np.exp(q[:, 4:5])) ** 2, 0, 60))) @ o.Li.T
        aa, ya, Fa = np.einsum("ij,ij->i", a, a), a @ o.y, a @ o.F

        def ends(k):
            A, Y, G = aa.copy(), ya.copy(), Fa.copy()
            for t, Kuu, KuF, Kuy in o.parts:
                x, y = q[:, 0:1] + q[:, 2:3] * t, q[:, 1:2] + q[:, 3:4] * t
                fade = np.exp(-(x * x + y * y) / 1500.0**2) * k[:, None]
                u = np.concatenate([x * fade, y * fade], 1)
                G += u @ KuF
                Y += u @ Kuy
                A += np.einsum("ij,ij->i", u @ Kuu, u)
            den = A - np.einsum("ij,jk,ik->i", G, o.Ci, G)
            num = Y - G @ o.Ci @ o.Nfy
            r = np.clip(num / np.maximum(den, 1e-12), 0, 1.0)
            return o.line - 2 * r * num + r * r * den, r

        c, r = ends(np.ones(len(q)))
        if o.parts:
            for _ in range(4):
                c, r = ends(1 / (1 + r))  # flux weighting on the ground: r/(1+r)
        return c, r


def passing(blocks, seed=8, rounds=60):
    p = Passing(blocks)
    rng = np.random.default_rng(seed)
    out = {}
    for kind, k in (("fixed", 9), ("drifting", 11)):
        top = []
        free = [0, 1, 4] if kind == "fixed" else [0, 1, 2, 3, 4]
        lo, hi = np.log(50), np.log(450)
        for _ in range(rounds):
            m = 20000
            z = np.column_stack(
                [
                    rng.uniform(-500, 500, (m, 2)),
                    np.zeros((m, 2))
                    if kind == "fixed"
                    else rng.normal(0, 1, (m, 2)) * 10 ** rng.uniform(0.3, 2.3, (m, 1)),
                    np.log(rng.uniform(60, 400, m)),
                ]
            )
            d = p.cost(z)[0]
            top += [(d[i], z[i]) for i in np.argsort(d)[:3]]
        top.sort(key=lambda a: a[0])
        best = (1e18, None)
        for d0, z0 in top[:40]:

            def f(v):
                q = z0.copy()
                q[free] = v
                pen = max(0, q[4] - hi) + max(0, lo - q[4])
                q[4] = np.clip(q[4], lo, hi)
                return float(p.cost(q)[0][0]) + 100 * pen

            v = z0[free]
            for _ in range(2):
                o = minimize(
                    f, v, method="Nelder-Mead", options=dict(maxiter=1500, xatol=1e-3, fatol=1e-3, adaptive=True)
                )
                v = o.x
            if o.fun < best[0]:
                q = z0.copy()
                q[free] = v
                best = (float(o.fun), q)
        out[kind] = dict(
            chi2=best[0],
            k=k,
            flux=float(p.cost(best[1])[1][0]),
            path=best[1][:4].tolist(),
            width=float(np.exp(best[1][4])),
        )
    return p, out


J = json.loads((OUT / (s + ".json")).read_text())
if part != "surveys":
    nm, bl, orbit = part, B[:1] if part == "gaia" else B, J[part]["chi2"]
    p, o = passing(bl)
    bic = lambda c, k: c + k * np.log(p.n)
    R["passing"][nm] = dict(
        n=p.n,
        line=float(p.line),
        orbit=orbit,
        **o,
        dbic=float(min(bic(v["chi2"], v["k"]) for v in o.values()) - bic(orbit, 12)),
        dbic_line=float(bic(p.line, 5) - bic(orbit, 12)),
    )
    save()
if part == "surveys":
    names = [b["name"] for b in B[1:]]
    if len(names) > 1:
        for x in names:
            D, E = sample(Fast([b for b in B if b["name"] != x]), prior, M1=J["M1"], need=4000)
            R["without"][x] = {
                k: dict(
                    m2=quant(d["m2"], d["w"]),
                    f=quant(d["f"], d["w"]),
                    P=quant(d["P"], d["w"]),
                    neff_orbits=d["neff_orbits"],
                )
                for k, d in (("dist", D), ("pos", E))
            }
            save()
R["seconds"] = time.time() - t0
save()
print(
    s,
    part,
    "BIC",
    {k: round(v["dbic"], 1) for k, v in R["passing"].items()},
    "without",
    {k: (round(v["dist"]["m2"][3], 1), round(v["dist"]["m2"][0], 2)) for k, v in R["without"].items()},
    "%.0f s" % R["seconds"],
    flush=True,
)
