"""False alarms for J0843-3625 with real errors.  planted.py part parts   -> results/planted_<part>.npz;   planted.py pool   -> results/planted.csv and planted.json

data/planted_5626.npz holds 300 systems with companions of 1.4, 2 and 2.8 solar masses (100 each, within some 6%) on orbits that fit the star's own Gaia transits.
Their Gaia transits carry the residuals of 19 ordinary stars nearby, and their CFHT, Las Cumbres and ATLAS positions the measured offsets of 75 ordinary stars
in the same images.  They are fitted like J0843-3625, and those that pass the limit on the mass function also go through the visit test."""

from common import *
from fast import Fast
import json, time

s = "5626"


def pool():
    T = pd.concat([pd.read_csv(p) for p in sorted(OUT.glob("planted_[0-9]*.csv"))]).sort_values("system")
    D = np.load(ROOT / "data/planted_5626.npz")
    T = T.assign(gaia_star=D["gaia_star"][T.system], ground_star=D["ground_star"][T.system])
    T.to_csv(OUT / "planted.csv", index=False, float_format="%.4g", lineterminator="\n")
    n = lambda v: int(np.sum(v))
    R = dict(
        systems=len(T),
        f_above_1=n(T.f_3s > 1),
        pass_visit_test=n(T[["f_3s", "f_3s_minus1", "f_3s_minus2"]].min(axis=1, skipna=False) > 1),
        m2_above_2p35=n(T.M2_3s > 2.35),
        m2_above_3=n(T.M2_3s > 3),
        f_above_truth=n(T.f_3s > T.f_true),
        m2_above_truth=n(T.M2_3s > T.M2_true),
        largest_f=float(T.f_3s.max()),
        largest_m2=float(T.M2_3s.max()),
        least_neff=float(T.neff_orbits.min()),
        single_above_3=n(T.single > 3),
    )
    (OUT / "planted.json").write_text(json.dumps(R, indent=1))
    for p in OUT.glob("planted_[0-9]*.csv"):
        p.unlink()
    print(json.dumps(R, indent=1))


if sys.argv[1] == "pool":
    pool()
    sys.exit()

part, parts = int(sys.argv[1]), int(sys.argv[2])
t0 = time.time()
M = module(s)
B = M.blocks()
prior = star_prior(s, M)
D = {k: v for k, v in np.load(ROOT / "data/planted_5626.npz").items()}
end = np.cumsum(D["n"])
for b in B[1:]:
    assert np.abs(b["t"] - D["t_" + b["name"]]).max() < 1e-4  # the dates of the star itself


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
    row = dict(system=k, planted=D["planted"][k], M2_true=m2, P_true=D["P"][k], f_true=m2**3 / (m1 + m2) ** 2)
    row.update(single=single(g)[0] / (len(t) - 5), f_3s=f[0], f_50=f[3], M2_3s=m[0], M2_50=m[3], neff_orbits=neff)
    row.update(f_3s_minus1=np.nan, f_3s_minus2=np.nan)
    if f[0] > 1:
        for j, v in enumerate(worst_visits(g)[0]):
            row["f_3s_minus%d" % (j + 1)] = fit([cut(g, v[2])] + ground, m1)[0][0]
    out.append(row)
pd.DataFrame(out).to_csv(OUT / ("planted_%d.csv" % part), index=False)
print("part %d: %d systems in %.0f s" % (part, len(out), time.time() - t0), flush=True)
