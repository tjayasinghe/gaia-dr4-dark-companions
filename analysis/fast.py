"""The same least-squares problem as the Model of each fit_orbit.py, with two changes that only affect speed: ground exposures are reduced to values at a few
nodes per season (the path of the star is smooth, cubic interpolation), and only the normal equations are kept.  check() compares it with the original."""

from common import *


def nodes(t, most=60, step=0.09):
    """Distinct times, or nodes within each run of exposures when there are many; and the matrix that takes values at the nodes to the exposures."""
    u, i = np.unique(t, return_inverse=True)
    if len(u) <= most:
        S = np.zeros((len(t), len(u)))
        S[np.arange(len(t)), i] = 1
        return u, S
    out, S = [], []
    run = np.cumsum(np.r_[0, np.diff(u) > 0.25])
    for r in range(run[-1] + 1):
        v = u[run == r]
        n = len(v)
        if n > 4:
            n = max(4, int(np.ceil(np.ptp(v) / step)) + 1)
        x = v if n == len(v) or len(v) <= 4 else np.linspace(v[0], v[-1], n)
        out.append(x)
    x = np.concatenate(out)
    S = np.zeros((len(t), len(x)))
    at = np.cumsum([0] + [len(o) for o in out])
    for r, o in enumerate(out):
        m = np.flatnonzero(run[i] == r)
        k = min(4, len(o))
        a = np.clip(np.searchsorted(o, t[m]) - k // 2, 0, len(o) - k)
        for p in range(k):
            w = np.ones(len(m))
            for q in range(k):
                if q != p:
                    w *= (t[m] - o[a + q]) / (o[a + p] - o[a + q])
            S[m, at[r] + a + p] = w
    return x, S


class Fast:
    def __init__(o, blocks):
        parts = []
        for b in blocks:
            t, S = nodes(b["t"], most=np.inf if b["name"] == "gaia" else 60)  # Gaia dates stay exact
            D = np.column_stack([b["F"], b["plx"], b["y"], S * b["east"][:, None], S * b["north"][:, None]])
            if len(b["y"]) < 1500:
                R = np.linalg.solve(np.linalg.cholesky(cov(b)), D)
                K = R.T @ R
            else:
                w = 1 / b["sig"] ** 2
                U = b["U"]
                W = D * w[:, None]
                V = W.T @ U
                K = D.T @ W - V @ np.linalg.solve(np.eye(U.shape[1]) + U.T @ (U * w[:, None]), V.T)
            parts.append((t, K))
        o.t = np.concatenate([t for t, _ in parts])
        T = len(o.t)
        N = 6 + 2 * T
        A = np.zeros((N, N))
        j = 0
        for t, K in parts:
            n = len(t)
            ix = np.r_[np.arange(6), 6 + j + np.arange(n), 6 + T + j + np.arange(n)]
            A[np.ix_(ix, ix)] += K
            j += n
        s = 1 / np.sqrt(np.diag(A)[:4])
        f = np.linalg.inv(A[:4, :4] * s[:, None] * s) * s[:, None] * s
        A = A[4:, 4:] - A[4:, :4] @ f @ A[:4, 4:]
        e, n = slice(2, 2 + T), slice(2 + T, 2 + 2 * T)
        o.pp, o.yp, o.yy = A[0, 0], A[0, 1], A[1, 1]
        o.EE, o.EN, o.NN = A[e, e], A[e, n], A[n, n]
        o.pE, o.pN, o.yE, o.yN = A[e, 0], A[n, 0], A[e, 1], A[n, 1]
        o.chi2_single = o.yy - o.yp**2 / o.pp

    def xy(o, P, e, tp):
        P, e, tp = (np.atleast_1d(np.asarray(v, float))[:, None] for v in (P, e, tp))
        E = kepler(2 * np.pi * (o.t - tp) / P, e)
        return np.cos(E) - e, np.sqrt(1 - e * e) * np.sin(E)

    def normal(o, P, e, tp):
        X, Y = o.xy(P, e, tp)
        H, r = np.empty((len(X), 5, 5)), np.empty((len(X), 5))
        H[:, 0, 0], r[:, 0] = o.pp, o.yp
        d = lambda a, b: np.einsum("ij,ij->i", a, b)
        xe, xn, ye, yn, xc, yc = (
            X @ o.EE,
            X @ o.NN,
            Y @ o.EE,
            Y @ o.NN,
            X @ o.EN,
            Y @ o.EN,
        )  # columns: A (X north), B (X east), F (Y north), G (Y east)
        for i, (u, k) in enumerate(((X, "N"), (X, "E"), (Y, "N"), (Y, "E")), 1):
            H[:, 0, i] = H[:, i, 0] = u @ (o.pN if k == "N" else o.pE)
            r[:, i] = u @ (o.yN if k == "N" else o.yE)
        for i, j, v in (
            (1, 1, d(xn, X)),
            (1, 2, d(xc, X)),
            (1, 3, d(xn, Y)),
            (1, 4, d(yc, X)),
            (2, 2, d(xe, X)),
            (2, 3, d(xc, Y)),
            (2, 4, d(xe, Y)),
            (3, 3, d(yn, Y)),
            (3, 4, d(yc, Y)),
            (4, 4, d(ye, Y)),
        ):
            H[:, i, j] = H[:, j, i] = v
        return H, r

    def solve(o, P, e, tp):
        H, r = o.normal(P, e, tp)
        b = np.linalg.solve(H, r[..., None])[..., 0]
        return o.yy - np.einsum("ij,ij->i", r, b), b, H


def exact(blocks, P, e, tp):
    """Chi-squared of one orbit with the star's place calculated for the date of every measurement."""
    K = 0
    for b in blocks:
        E = kepler(2 * np.pi * (b["t"] - tp) / P, e)
        X, Y = np.cos(E) - e, np.sqrt(1 - e * e) * np.sin(E)
        D = np.column_stack([design5(b), X * b["north"], X * b["east"], Y * b["north"], Y * b["east"], b["y"]])
        if len(D) < 1500:
            Q = np.linalg.solve(np.linalg.cholesky(cov(b)), D)
            K = K + Q.T @ Q
        else:
            w, U = 1 / b["sig"][:, None] ** 2, b["U"]
            K = K + D.T @ (D * w) - (D * w).T @ U @ np.linalg.solve(np.eye(U.shape[1]) + U.T @ (U * w), U.T @ (D * w))
    s = 1 / np.sqrt(np.diag(K)[:9])
    return float(K[9, 9] - (K[9, :9] * s) @ np.linalg.solve(K[:9, :9] * s[:, None] * s, s * K[:9, 9]))


def check(s, n=300):
    """Largest difference in chi-squared between this solver and exact(), for the n most eccentric of the stored draws and for n others."""
    B = all_blocks(s)
    d = np.load(OUT / ("draws_%s.npz" % s))
    _, i = np.unique(d["P"], return_index=True)
    k = np.r_[i[np.argsort(-d["e"][i])[:n]], np.random.default_rng(0).choice(i, n, replace=False)]
    P, e, tp = (d[x][k] for x in ("P", "e", "tp"))
    c = Fast(B).solve(P, e, tp)[0] - [exact(B, *q) for q in zip(P, e, tp)]
    return s, sum(len(np.unique(b["t"])) for b in B), len(Fast(B).t), np.abs(c[:n]).max(), np.abs(c[n:]).max()


if __name__ == "__main__":
    print(
        "%s: %d dates, %d after interpolation; largest difference in chi-squared %.3f (eccentric draws), %.3f (others)"
        % check(sys.argv[1]),
        flush=True,
    )
