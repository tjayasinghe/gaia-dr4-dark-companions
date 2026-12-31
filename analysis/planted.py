"""False alarms for J0843-3625 with real and with ideal errors.

planted.py part parts        real errors    -> results/planted_<part>.csv
planted.py part parts seed   ideal errors   -> results/planted_ideal<seed>_<part>.csv
planted.py pool                             -> results/planted.csv, planted_ideal.csv and planted.json

data/planted_5626.npz holds 300 systems with companions of about 1.4, 2 and 2.8 solar masses (100 each; the true masses run from 1.3 to 3.3)
on orbits that fit the star's own Gaia transits.  Their Gaia transits carry the residuals of 19 ordinary stars nearby, and their CFHT, Las Cumbres
and ATLAS positions the measured offsets of 75 ordinary stars in the same images, plus a random error of 0.7 (CFHT) or 6 mas (Las Cumbres).
With a seed, the same systems get random errors that follow the errors and shared terms assumed in the fit (exact_* in the file are the
positions without errors).  All are fitted like J0843-3625, and those that pass the limit on the mass function also go through the visit test."""

from common import *
from fast import Fast
import json, time

s = "5626"


def counts(T):
    """Counts for one set of systems; reach_the_star: with both lower limits at least as high as those of J0843-3625."""
    n = lambda v: int(np.sum(v))
    star = json.loads((OUT / (s + ".json")).read_text())["joint"]
    good = T[["f_3s", "f_3s_minus1", "f_3s_minus2"]].min(axis=1, skipna=False) > 1
    return dict(
        systems=len(T),
        f_above_1=n(T.f_3s > 1),
        pass_visit_test=n(good),
        masses_that_pass=[float(T.M2_true[good].min()), float(T.M2_true[good].max())],
        reach_the_star=n((T.f_3s >= star["pos"]["f"][0]) & (T.M2_3s >= star["dist"]["m2"][0])),
        m2_above_2p35=n(T.M2_3s > 2.35),
        m2_above_3=n(T.M2_3s > 3),
        f_above_truth=n(T.f_3s > T.f_true),
        m2_above_truth=n(T.M2_3s > T.M2_true),
        largest_f=float(T.f_3s.max()),
        mass_of_largest_f=float(T.M2_true[T.f_3s.idxmax()]),
        largest_m2=float(T.M2_3s.max()),
        mass_of_largest_m2=float(T.M2_true[T.M2_3s.idxmax()]),
        least_neff=float(T.neff_orbits.min()),
        single_above_3=n(T.single > 3),
    )


def pool():
    D = np.load(ROOT / "data/planted_5626.npz")
    R = {}
    for name, files in (("real", "planted_[0-9]*.csv"), ("ideal", "planted_ideal[0-9]*_*.csv")):
        files = sorted(OUT.glob(files))
        T = pd.concat([pd.read_csv(p) for p in files]).sort_values(["errors", "system"]).reset_index(drop=True)
        assert len(T) == T.errors.nunique() * len(D["n"])
        R[name] = counts(T)
        if name == "real":
            T = T.assign(gaia_star=D["gaia_star"][T.system], ground_star=D["ground_star"][T.system])
        out = OUT / ("planted.csv" if name == "real" else "planted_ideal.csv")
        T.to_csv(out, index=False, float_format="%.4g", lineterminator="\n")
        for p in files:
            p.unlink()
    (OUT / "planted.json").write_text(json.dumps(R, indent=1))
    print(json.dumps(R, indent=1))


if sys.argv[1] == "pool":
    pool()
    sys.exit()

part, parts = int(sys.argv[1]), int(sys.argv[2])
seed = int(sys.argv[3]) if len(sys.argv) > 3 else None
t0 = time.time()
M = module(s)
B = M.blocks()
prior = star_prior(s, M)
D = {k: v for k, v in np.load(ROOT / "data/planted_5626.npz").items()}
end = np.cumsum(D["n"])
for b in B[1:]:
    assert np.abs(b["t"] - D["t_" + b["name"]]).max() < 1e-4  # the dates of the star itself
if seed is not None:
    rng = np.random.default_rng(seed)
    D["gaia_y"] = D["exact_gaia_y"] + rng.normal(0, D["gaia_sig"])
    for b in B[1:]:
        errors = np.linalg.cholesky(b["C"]) @ rng.standard_normal((len(b["C"]), len(end)))
        D[b["name"]] = D["exact_" + b["name"]] + errors.T


def fit(blocks, m1):
    d, p = sample(Fast(blocks), prior, M1=m1, need=1000, first=15, k2=15, kmax=18)
    return quant(p["f"], p["w"]), quant(d["m2"], d["w"]), min(d["neff_orbits"], p["neff_orbits"])


out = []
for k in range(part, len(end), parts):
    i = slice(end[k] - D["n"][k], end[k])
    t, sn, c, pf, y, sig = (D["gaia_" + v][i] for v in ("t", "s", "c", "pf", "y", "sig"))
    g = dict(
        name="gaia", t=t, y=y, F=np.column_stack([sn, c, t * sn, t * c]), plx=pf, east=sn, north=c, C=np.diag(sig**2)
    )
    ground = [dict(b, y=D[b["name"]][k]) for b in B[1:]]
    m1, m2 = float(D["M1"][k]), float(D["M2"][k])
    f, m, neff = fit([g] + ground, m1)
    row = dict(
        errors="real" if seed is None else "ideal %d" % seed,
        system=k,
        planted=D["planted"][k],
        M2_true=m2,
        P_true=D["P"][k],
        f_true=m2**3 / (m1 + m2) ** 2,
    )
    row.update(single=single(g)[0] / (len(t) - 5), f_3s=f[0], f_50=f[3], M2_3s=m[0], M2_50=m[3], neff_orbits=neff)
    row.update(f_3s_minus1=np.nan, f_3s_minus2=np.nan)
    if f[0] > 1:
        for j, v in enumerate(worst_visits(g)[0]):
            row["f_3s_minus%d" % (j + 1)] = fit([cut(g, v[2])] + ground, m1)[0][0]
    out.append(row)
name = "planted_%d.csv" % part if seed is None else "planted_ideal%d_%d.csv" % (seed, part)
pd.DataFrame(out).to_csv(OUT / name, index=False)
print("part %d: %d systems in %.0f s" % (part, len(out), time.time() - t0), flush=True)
