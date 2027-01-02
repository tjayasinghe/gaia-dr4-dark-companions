"""How the masses of one star depend on what is assumed.  assumptions.py short_id part   -> results/assumptions_<id>_<part>.json

part priors:
flat_lnP  a prior flat in ln P instead of 1/P
physical  a prior flat in ln P, e and ln M2 (0.1 to 100 solar masses) with random orientations, integrated over the linear parameters
metal     a visible star that is metal-poor: fainter by 0.3 mag, and 12% lighter at a given absolute magnitude
part special, for single stars: larger errors of the ground positions (5626), one Gaia transit left out (4384), the distance of the wide neighbour and
two transits put back (5703), draws with parallaxes down to 0.005 mas instead of 0.02 (4360), and how fast the radial velocity would change with a light companion (5626, in priors).
part seed27, seed104, seed242: the 3-sigma limits with another random seed (also with the physical prior), which shows how well the sampling fixes them."""

from common import *
from fast import Fast
import json, time

s, part = sys.argv[1:3]
t_start = time.time()
M = module(s)
B = all_blocks(s, M)
g = B[0]
prior = star_prior(s, M)
J = json.loads((OUT / (s + ".json")).read_text())
M1 = J["M1"]
R = dict(star=s)
save = lambda: (OUT / ("assumptions_%s_%s.json" % (s, part))).write_text(json.dumps(R, indent=1))
Q = lambda v, w: quant(v, w)
fit = lambda blocks, p=prior, need=4000, **k: sample(Fast(blocks), p, M1=M1, need=need, **k)


def metal_poor(p):
    ln, m = prior(p / 10 ** (0.3 / 5))
    return ln, 0.88 * m


def summary(D, E):
    return dict(
        m2=Q(D["m2"], D["w"]),
        f=Q(E["f"], E["w"]),
        P=Q(D["P"], D["w"]),
        neff_orbits=min(D["neff_orbits"], E["neff_orbits"]),
    )


def reweighted(d, ln_extra, keep=None, m2=None):
    """Quantiles of the companion mass after multiplying the weights; and the effective number of independent orbits."""
    x = np.log(np.maximum(d["w"], 1e-300)) + ln_extra
    if keep is not None:
        x = np.where(keep, x, -np.inf)
    w = np.exp(x - x.max())
    w /= w.sum()
    _, i = np.unique(d["P"], return_inverse=True)
    return dict(
        m2=Q(d["m2"] if m2 is None else m2, w),
        P=Q(d["P"], w),
        neff_orbits=float(1 / np.square(np.bincount(i, w)).sum()),
    ), w


def physical(d):
    """From what sample() draws (flat in 1/P, e and phase, likelihood maximised over the linear parameters) to flat in ln P, e and ln M2,
    isotropic orientation, integrated over the linear parameters: dA dB dF dG = a^3 sin^3(i) da d(om) d(Om) di and d ln a / d ln M2 at fixed parallax."""
    m1, m2 = d["m1"], d["m2"]
    return np.log(d["P"]) + d["lv"] + np.log((m1 + m2) / (3 * m1 + m2)) - 4 * np.log(d["a"]) - 2 * np.log(
        np.sin(d["i"])
    ), (m2 > 0.1) & (m2 < 100)


def by_block(b):
    """Chi-squared and number of values of each data set about the best joint orbit, all linear parameters fitted together."""
    o, parts = J["joint"]["best"], []
    for q in B:
        E = kepler(2 * np.pi * (q["t"] - (o["tp"] - T0)) / o["P"], o["e"])
        X, Y = np.cos(E) - o["e"], np.sqrt(1 - o["e"] ** 2) * np.sin(E)
        D = np.column_stack([design5(q), X * q["north"], X * q["east"], Y * q["north"], Y * q["east"], q["y"]])
        if len(D) < 1500:
            W = np.linalg.solve(cov(q), D)
        else:
            w, U = 1 / q["sig"][:, None] ** 2, q["U"]
            W = D * w - (U * w) @ np.linalg.solve(np.eye(U.shape[1]) + U.T @ (U * w), U.T @ (D * w))
        parts.append((q["name"], len(D), D.T @ W))
    K = sum(k for *_, k in parts)
    x = np.r_[np.linalg.solve(K[:9, :9], K[:9, 9]), -1]
    return {n: dict(values=k, chi2=float(x @ Q_ @ x)) for n, k, Q_ in parts}


if part == "priors":
    R["chi2_by_data_set"] = by_block(B)

# the prior on the period, mass and orientation, and a metal-poor star, for all data and for Gaia alone
for tag, bl in (("joint", B), ("gaia", B[:1])) if part == "priors" else ():
    D, E = fit(bl)
    x, ok = physical(D)
    R["physical_" + tag] = reweighted(D, x, ok)[0]
    R["flat_lnP_" + tag] = reweighted(D, np.log(D["P"]))[0]
    ln, m1 = metal_poor(D["plx"])
    R["metal_" + tag] = reweighted(D, ln - prior(D["plx"])[0], m2=dark_mass(D["f"], m1))[0]
    if tag == "joint":
        dv = np.abs(rv(D, 2029.0) - rv(D, 2027.0))
        R["dv_below_2"] = float(D["w"][dv < 2].sum())
    if s == "5626" and tag == "gaia":  # Gaia alone, with a companion of 1.2 to 2.2 solar masses
        k = (D["m2"] > 1.2) & (D["m2"] < 2.2)
        w = np.where(k, D["w"], 0)
        R["light_companion"] = dict(
            dv=Q(np.abs(rv(D, 2029.0) - rv(D, 2027.0)), w / w.sum()), draws=int(k.sum()), share=float(w.sum())
        )
    if s == "5703" and tag == "joint":  # with the distance of the star 8.8 arcsec away that shares its motion
        n = M.NEIGHBOUR
        R["neighbour"] = reweighted(D, -0.5 * ((D["plx"] - n["parallax"]) / n["error"]) ** 2)[0]

# single stars
if part == "special" and s == "5626":
    for name, errors in (("nominal", M.ERRORS), ("harsh", M.HARSH)):
        b = M.blocks(errors=errors)
        v = with_visit_error(b[0])
        for k in range(3) if name == "harsh" else (0,):
            q = cut(v, worst_visits(g)[0][k - 1][2]) if k else v
            R["%s_visit_minus%d" % (name, k)] = summary(*fit([q] + b[1:]))
        if name == "harsh":
            R["harsh"] = summary(*fit([g] + b[1:]))
if part == "special" and s == "4384":
    keep = np.abs(g["t"] + T0 - 2019.69601502) > 1e-4
    assert (~keep).sum() == 1
    b = [cut(g, keep)] + B[1:]
    R["without_transit"] = summary(*fit(b))
    R["without_transit_metal"] = summary(*fit(b, metal_poor))
if part == "special" and s == "5703":
    b = M.blocks(keep=lambda d: d.used > -1)
    assert len(b[0]["t"]) == len(g["t"]) + 2
    R["with_two_transits"] = summary(*fit(b))

# the main fits, and those without two visits, with a smaller least parallax or with another random seed
if part.startswith("seed") or (part == "special" and s == "4360"):
    two = worst_visits(g)[0][1][2]
    change = dict(seed=int(part[4:])) if part.startswith("seed") else dict(least=0.005)
    for name, bl in (
        ("joint", B),
        ("gaia", B[:1]),
        ("joint_minus2", [cut(g, two)] + B[1:]),
        ("gaia_minus2", [cut(g, two)]),
    ):
        D, E = fit(bl, **change)
        if part == "special":
            R["small_parallax_" + name] = dict(summary(D, E), lost=E["lost"])
            continue
        R[name] = summary(D, E)
        if "minus" not in name:
            R["physical_" + name] = reweighted(D, *physical(D))[0]
R["seconds"] = time.time() - t_start
save()
print(
    s,
    part,
    {k: (round(v["m2"][3], 2), round(v["m2"][0], 2)) for k, v in R.items() if isinstance(v, dict) and "m2" in v},
    "%.0f s" % R["seconds"],
    flush=True,
)
