"""Numbers, references and tables of the paper, from the files in results/.  Used by make_tex.py."""

import html, json, os, re, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import chi2

W = Path(__file__).resolve().parents[1]
D = Path(os.environ.get("RESULTS", W / "results")).resolve()
sys.path.insert(0, str(W / "analysis"))
from figures import ORDER, SHORT, BH, EB

FULL = {
    "1289": 1289291943235160448,
    "5614": 5614271989676116352,
    "2283": 2283891946759932032,
    "4544": 4544223936318264448,
    "4384": 4384027428613452672,
    "4360": 4360749599221880320,
    "5703": 5703765158055858944,
    "5626": 5626179528799058176,
}
R = {s: json.loads((D / (s + ".json")).read_text()) for s in ORDER}
X = {
    (s, p): json.loads(f.read_text()) if (f := D / ("extra_%s_%s.json" % (s, p))).exists() else None
    for s in ORDER
    for p in ("gaia", "joint", "surveys")
}
V = {s: json.loads(f.read_text()) if (f := D / ("variant_%s.json" % s)).exists() else None for s in ORDER}
A = {  # other assumptions, and other random seeds
    s: {
        k: v
        for p in ("priors", "special")
        if (f := D / ("assumptions_%s_%s.json" % (s, p))).exists()
        for k, v in json.loads(f.read_text()).items()
    }
    for s in ORDER
}
SEED = {s: [json.loads(f.read_text()) for f in sorted(D.glob("assumptions_%s_seed*.json" % s))] for s in ORDER}
Gs = pd.read_csv(W / "data/gaia_stars.csv").set_index("source_id")
Gs = {s: Gs.loc[FULL[s]] for s in ORDER}
missing = [k for k, v in X.items() if v is None] + [
    s for s in ORDER if V[s] is None or "physical_joint" not in A[s] or len(SEED[s]) < 3
]
if missing:
    print("still missing:", missing)
nf = lambda v: "%.0f" % v if abs(v) >= 9.95 else "%.1f" % v


def three(q, f=None):
    f = f or (f1 if q[1] < 9.95 else lambda v: "%.0f" % v)
    return "%s (%s–%s)" % (f(q[1]), f(q[0]), f(q[2]))  # one decimal below 10


def rng(q, f=None):
    return three([q[2], q[3], q[4]], f)


f2, f1 = (lambda v: "%.2f" % v), (lambda v: "%.1f" % v)


def pm(q, n):
    q = [q[2], q[3], q[4]] if len(q) == 5 else q
    F = lambda v: ("%%.%df" % n) % v
    a, b = F(q[2] - q[1]), F(q[1] - q[0])
    return (
        "%s&thinsp;±&thinsp;%s" % (F(q[1]), a)
        if a == b
        else '%s<span class="pm"><sup>+%s</sup><sub>−%s</sub></span>' % (F(q[1]), a, b)
    )


J = lambda s: R[s]["joint"]["dist"]
M = lambda s: rng(J(s)["m2"])
L = lambda s: f1(J(s)["m2"][0])
val = lambda s, k: pm(J(s)[k], 0 if J(s)[k][3] >= 9.95 else 1)  # median and errors, for the abstract
Lp = lambda s: f1(R[s]["joint"]["pos"]["m2"][0])
Pj = lambda s: rng(J(s)["P"])
Pg = lambda s: rng(R[s]["gaia"]["dist"]["P"])
ej = lambda s: rng(J(s)["e"], f2)
fm = lambda s, k: f2(R[s][k]["pos"]["f"][0])
fmd = lambda s, k: f2(R[s][k]["dist"]["f"][0])
ntr = lambda s: R[s]["transits"]
bic = lambda s, k: "%.0f" % X[s, k]["passing"][k]["dbic"]
wo = lambda s, k: f1(X[s, "surveys"]["without"][k]["dist"]["m2"][0])
wom = lambda s, k: rng(X[s, "surveys"]["without"][k]["dist"]["m2"])
without = lambda s: {k: v["dist"]["m2"][0] for k, v in X[s, "surveys"]["without"].items()}
# largest drop of the limit for the stars not named in the text
wodrop = f1(
    max(
        round(J(s)["m2"][0], 1) - round(min(without(s).values()), 1) for s in ORDER if s not in ("5614", "4360", "5626")
    )
)
hold = lambda s, k: f1(R[s]["hold"][k])
SIM = json.loads((D / "calibration.json").read_text())  # simulated systems, per star and together
CAL = SIM["all"]
below = lambda k, x, q="f": CAL[k][q + "_below"][x]  # systems whose true mass function, or M2, lies below the limit
due = lambda p: "%.0f" % (p / 100 * CAL["systems"])  # number expected for a limit at this percentile
faint, faint_all = SIM["4360"]["dist"]["f_below"]["2s"], SIM["4360"]["systems"]
systems = "{:,}".format(CAL["systems"])
above3 = max(CAL[k]["m2_3s_above"]["3"] for k in ("pos", "dist"))
det = lambda s: "%.0f" % (R[s]["detection"]["all"]["line"] - R[s]["detection"]["all"]["best"])
dv = lambda s: three(R[s]["dv_2027_2029"])
# BH43 passed periastron in early 2020; a sixth of its orbits pass again just before 2027.0, so for this star take the passage after that of 2020
d_ = np.load(D / "draws_2283.npz")
q_ = d_["tp"] + 2017.5 + d_["P"] * (np.round((2020.06 - 2017.5 - d_["tp"]) / d_["P"]) + 1)
assert np.abs(q_ - d_["P"] - 2020.06).max() < 1.5
R["2283"]["next_periastron"] = [float(v) for v in np.percentile(q_, [16, 50, 84])]
early = "%.0f" % (100 * np.mean(q_ < 2027))
peri = lambda s: "%.1f (%.1f–%.1f)" % tuple(R[s]["next_periastron"][i] for i in (1, 0, 2))
gmin, gmax = (f(Gs[s].phot_g_mean_mag for s in ORDER) for f in (min, max))
gmin, gmax = f1(gmin), f1(gmax)
ruwemin, ruwemax = f2(min(Gs[s].ruwe for s in ORDER)), f2(max(Gs[s].ruwe for s in ORDER))
ntrmin, ntrmax, ntot = min(map(ntr, ORDER)), max(map(ntr, ORDER)), sum(map(ntr, ORDER))
neffall = min(
    R[s][k][p]["neff_orbits"]
    for s in ORDER
    for k in R[s]
    if k.startswith(("joint", "gaia")) and "pos" in R[s][k]
    for p in ("dist", "pos")
)
assert neffall > 1000
# the text says that both analyses give these limits
assert f1(R["1289"]["gaia"]["pos"]["m2"][0]) == "1.4" and f1(R["4544"]["joint"]["pos"]["m2"][0]) == "1.1"
neffall = "{:,.0f}".format(np.floor(neffall / 100) * 100)
# reduced chi2 of the Gaia transits, smallest and largest of the eight stars, as in Table 1
span = lambda k, p, form: "–".join(form(g(R[s][k] / (ntr(s) - p) for s in ORDER)) for g in (min, max))
red_star, red_orbit = span("chi2_single", 5, f1), span("chi2_gaia_joint", 12, f2)
fmin = f2(min(R[s]["joint"]["pos"]["f"][0] for s in ORDER))
hold2max = "%d" % np.ceil(max(R[s]["hold"]["2.0"] for s in ("1289", "4544")))


maxshare = "%.0f" % (100 * max(R[s]["top_visit_share"] for s in ORDER))
minred = f1(min(R[s]["reduced_single"][2] for s in ORDER))
minharm = "%.0f" % min(R[s]["scan_angle_only"]["9"] - R[s]["gaia"]["chi2"] for s in ORDER)
change = lambda a, b: 100 * abs(a / b - 1)
maxlnp = "%.0f" % np.ceil(max(change(A[s]["flat_lnP_joint"]["m2"][0], J(s)["m2"][0]) for s in ORDER if A[s]))
maxvis = "%.0f" % np.ceil(
    max([change(V[s][k]["m2"][0], R[s]["joint"][k]["m2"][0]) for s in ORDER if V[s] for k in ("dist", "pos")])
)
# other random seeds: the largest change of a 3-sigma limit, in the main joint fits and in all fits of the mass-function test
seeds = lambda tags, q: [
    change(v[t][q][0], R[s][t]["pos" if q == "f" else "dist"][q][0]) for s in ORDER for v in SEED[s] for t in tags
]
maxseed, maxseedf = (
    "%.0f" % np.ceil(max(seeds(*a), default=0))
    for a in ((("joint",), "m2"), (("joint", "gaia", "joint_minus2", "gaia_minus2"), "f"))
)
mm = lambda q: "%s (%s–%s)" % tuple(nf(q[i]) for i in (3, 2, 4))  # median and central 68% range
ml = lambda q: "%s / %s" % (nf(q[3]) if q[3] < 999.5 else "&gt;1,000", f1(q[0]))  # median and 3-sigma limit
As = lambda s, k: mm(A[s][k]["m2"])
Al = lambda s, k: f1(A[s][k]["m2"][0])
Af = lambda s, k: f2(A[s][k]["f"][0])
slow = lambda s: (
    "%.0f" % (100 * A[s]["dv_below_2"])
)  # share of the draws in which the velocity changes by less than 2 km/s
lightdv = lambda: three([A["5626"]["light_companion"]["dv"][i] for i in (2, 3, 4)], lambda v: "%.0f" % v)
gd = {
    s: [sum(v[k] for n, v in A[s]["chi2_by_data_set"].items() if n != "gaia") for k in ("chi2", "values")]
    for s in ORDER
    if A[s]
}
gpmin = "%d" % (100 * min(chi2.sf(a, b - 12) for a, b in gd.values()))  # if the orbit took all its parameters from them
gmn, gmx = ((f2(f(a / b for a, b in gd.values()))) for f in (min, max)) if gd else ("?", "?")
bicmin = "%.0f" % max(X[s, "gaia"]["passing"]["gaia"]["dbic"] for s in ("4360", "4384"))
maxphys = "%.0f" % np.ceil(
    max([change(A[s]["physical_joint"]["m2"][3], J(s)["m2"][3]) for s in ORDER if A[s]], default=0)
)
maxphysl = "%.0f" % np.ceil(max(change(A[s]["physical_joint"]["m2"][0], J(s)["m2"][0]) for s in ORDER))
# physical prior with three other random seeds: change of the 3-sigma limits, joint and Gaia only
_ph = {
    (s, t): max(change(v["physical_" + t]["m2"][0], A[s]["physical_" + t]["m2"][0]) for v in SEED[s])
    for s in ORDER
    for t in ("joint", "gaia")
}
phys_seed = lambda t: "%.0f" % np.ceil(max(v for (_, k), v in _ph.items() if k == t))
phys_star = lambda t: max(ORDER, key=lambda s: _ph[s, t])
phys_rest = "%.0f" % np.ceil(max(v for (s, t), v in _ph.items() if s != phys_star(t)))
# scatter of the visible star's mass, companions planted in real data, draws with a parallax below 0.02 mas
SC = {s: json.loads((D / ("scatter_%s.json" % s)).read_text()) for s in ORDER}
scatter = lambda q: "%.0f" % np.ceil(max(change(SC[s][str(q)][0], SC[s]["0"][0]) for s in ORDER))
pl, pli, pls = (json.loads((D / "planted.json").read_text())[k].get for k in ("real", "ideal", "strict"))
assert pl("reach_the_star") == 0 and pli("reach_the_star") == 1  # as the text says
assert pls("reach_the_star_without_visits_too") == 1
# BH49 with draws down to a parallax of 0.005 mas, and its Gaia limit without two visits for other random seeds
_small = lambda t: A["4360"]["small_parallax_" + t]
cutchange = max(
    change(_small(t)[q][0], R["4360"][t][k][q][0])
    for t in ("joint", "gaia", "joint_minus2", "gaia_minus2")
    for q, k in (("m2", "dist"), ("f", "pos"))
)
cutchange = next(x for x in ("0.1", "0.5", "1", "2", "5") if cutchange < float(x))
seeds49 = "–".join(f2(f(v["gaia_minus2"]["f"][0] for v in SEED["4360"])) for f in (min, max))
# one half of the Gaia visits predicted from the other, for the star and for simulated binaries
HV = {s: json.loads((D / ("halves_%s.json" % s)).read_text()) for s in ORDER}
HALF = ("even_from_odd", "odd_from_even")
worse = [(s, k) for s in ORDER for k in HALF if HV[s][k]["chi2"] > HV[s][k]["single_star"]]  # than a single star
assert sorted(s for s, _ in worse) == ["2283", "4360", "4360", "5614"]  # as the text says
_h = [100 * HV[s][k]["share_as_high"] for s in ORDER for k in HALF]
hsims = HV["2283"]["simulations"]
assert _h.index(min(_h)) // 2 == ORDER.index("2283")  # the lowest is BH43
hlow, hhigh = f1(min(_h)), "%.0f" % max(_h)
hchance = "%.0f" % (100 * (1 - (1 - min(_h) / 100) ** len(_h)))
_both = [HV[s]["one_orbit_for_both"] for s in ORDER]
hcost = "%.0f–%.0f" % tuple(f(v["chi2"] for v in _both) for f in (min, max))
hagree = "%.0f–%.0f" % tuple(100 * f(v["share_as_high"] for v in _both) for f in (min, max))
_lost = {s: max(100 * v["pos"]["lost"] for v in R[s].values() if isinstance(v, dict) and "pos" in v) for s in ORDER}
lost49 = f1(_lost["4360"])
lost = next(x for x in ("0.001", "0.01", "0.1") if max(v for s, v in _lost.items() if s != "4360") < float(x))
limdiff = "%.0f–%.0f" % (lambda v: (min(v), max(v)))(
    [100 * (1 - J(s)["m2"][0] / x) for s, x in (("2283", 3.2), ("5614", 4.9), ("4360", 10.6))]
)


def light(k, scale=1.0):  # largest mass function of k equal main-sequence stars, none brighter than the visible one
    mg, ms = (
        np.array([3.6, 4.2, 4.7, 5.0, 5.6, 6.1, 6.5, 7.0, 7.5, 8.2, 8.8, 9.6, 10.4, 11.6]),
        np.array([1.25, 1.1, 1.0, 0.95, 0.87, 0.78, 0.73, 0.68, 0.63, 0.57, 0.5, 0.43, 0.36, 0.23]),
    )
    g = lambda m: np.interp(m, ms[::-1], mg[::-1])
    out = {}
    for s in ORDER:
        m1 = R[s]["M1"] * scale
        m = np.linspace(0.23, m1, 500)
        F = k * 10 ** (-0.4 * (g(m) - g(m1)))
        x = k * m / (m1 + k * m) - F / (1 + F)
        out[s] = float(((m1 + k * m) * x**3).max())
    return out


assert all(
    R[s]["joint"]["pos"]["f"][0] > light(k, x)[s] for s in ORDER for k in (1, 2, 3) for x in (0.8, 1, 1.2)
)  # up to three equal stars, also if M1 is off by 20%
fl1, fl2, fl3 = (f2(max(light(k).values())) for k in (1, 2, 3))
three_stars = light(3)
_t = min(ORDER, key=lambda s: R[s]["joint"]["pos"]["f"][0] / three_stars[s])
tight, tight3, tightlim = SHORT[_t], f2(three_stars[_t]), f2(R[_t]["joint"]["pos"]["f"][0])

# ---------- references
ref = json.loads((W / "paper/references.json").read_text(encoding="utf8"))
SK = {s: "https://skydex.org/gaia-dr4-%d-dark-companion" % FULL[s] for s in ORDER}
used = set()
LAB, LIST = {}, {}
JAB = {
    "Astronomy &amp; Astrophysics": "A&amp;A",
    "Monthly Notices of the Royal Astronomical Society": "MNRAS",
    "The Astrophysical Journal": "ApJ",
    "The Astrophysical Journal Supplement Series": "ApJS",
    "The Astronomical Journal": "AJ",
    "Publications of the Astronomical Society of the Pacific": "PASP",
    "The Open Journal of Astrophysics": "Open J. Astrophys.",
    "SPIE Proceedings": "Proc. SPIE",
    "Computing in Science &amp; Engineering": "Comput. Sci. Eng.",
    "The Annals of Statistics": "Ann. Stat.",
}


def ini(g):
    return " ".join("-".join(x[0] + "." for x in w.split("-") if x) for w in g.replace(".", ". ").split())


SUF = {"EB23a": "a", "EB23b": "b", "EB26a": "a", "EB26b": "b", "EB26c": "c", "GaiaDR4": "a", "GaiaBH": "b"}
SUF.update(MathurB26="a", MathurN26="b", ShenA26="a", ShenP26="b", LiP26="a", LiX26="b", WenB26="a", WenC26="b")
YEAR = {"EB23a": 2023, "Schwarz78": 1978}
for k, r in ref.items():
    a = r["authors"]
    gaia = a[0][0] in ("Gaia Collaboration", "Collaboration")
    a = [("Gaia Collaboration", "")] + a[1:] if gaia else a
    y = "%s%s" % (YEAR.get(k, r["year"]), SUF.get(k, ""))
    n = len(a)
    fam = lambda x: x[0].replace("The Astropy", "Astropy")
    LAB[k] = (
        (
            "Gaia Collaboration"
            if gaia
            else "Astropy Collaboration"
            if "Astropy" in a[0][0]
            else fam(a[0])
            if n == 1
            else "%s & %s" % (fam(a[0]), fam(a[1]))
            if n == 2
            else fam(a[0]) + " et al."
        ),
        y,
    )
    who = (
        "Gaia Collaboration (%s %s et al.)" % (fam(a[1]), ini(a[1][1]))
        if gaia
        else "Astropy Collaboration (%s %s et al.)" % (a[1][0], ini(a[1][1]))
        if "Astropy" in a[0][0]
        else ", ".join("%s %s" % (fam(x), ini(x[1])) for x in a[: 3 if n > 4 else n]) + (", et al." if n > 4 else "")
    )
    jn = r.get("journal")
    jn = JAB.get(jn, jn) if jn else None
    link = "https://doi.org/" + r["doi"] if r.get("doi") else "https://arxiv.org/abs/" + r["arxiv"]
    if k == "Romani22":
        tail = "ApJL, 934, L17"
    elif jn:
        tail = ", ".join(
            str(v) for v in (jn, r.get("volume"), (str(r["page"]).split("-")[0] if r.get("page") else None)) if v
        ) + ("" if r.get("volume") else ", in press")
    else:
        tail = "arXiv:" + r["arxiv"]
    if k == "EB24":
        tail = "Open J. Astrophys., 7, 100"
    if k == "GaiaBH":
        link = "https://doi.org/10.1051/0004-6361/202662927"
        tail = "A&amp;A, in press (arXiv:2612.04279)"
    LIST[k] = (
        "%s %s" % (LAB[k][0], y),
        '%s, %s, <a href="%s">%s</a>' % (html.escape(who, quote=False).replace("&amp;amp;", "&amp;"), y, link, tail),
    )
let = dict(zip(["1289", "5614", "2283", "4544", "4384", "4360", "5703", "5626"], "abcdefgh"))
# Skydex: title, posting date and commit as in the citation that each page offers ("cite")
ENTRY = {
    "1289": (
        "Faint K dwarf on a ∼16-year orbit around an unseen companion of about 4 Suns: a black-hole candidate",
        "2026-12-22",
        "aa10e3d",
    ),
    "5614": (
        "Faint K dwarf orbiting a dark companion of about 9 solar masses (5–29): a black-hole candidate",
        "2026-12-22",
        "abce5e1",
    ),
    "2283": (
        "Faint dwarf star orbiting a dark companion of about 8 solar masses (6–12): a black-hole candidate",
        "2026-12-22",
        "a6f1e81",
    ),
    "4544": (
        "Faint K dwarf orbiting a dark companion of about 3 solar masses (2.4–4.3): a neutron-star or black-hole candidate",
        "2026-12-22",
        "e19a6a5",
    ),
    "4384": (
        "Faint K dwarf orbiting a dark companion of about 5.5 solar masses (3.7–8.7): a black-hole candidate",
        "2026-12-23",
        "fde4435",
    ),
    "4360": (
        "Faint star with a dark companion of about 33 solar masses (21–55): a black-hole candidate awaiting velocities",
        "2026-12-24",
        "47c6f5f",
    ),
    "5703": (
        "Faint star orbiting a dark companion of about 5.5 solar masses (3.9–7.8): a black-hole candidate",
        "2026-12-28",
        "6e5016e",
    ),
    "5626": (
        "F star orbiting a dark companion of about 19 solar masses (11–33): a black-hole candidate",
        "2026-12-28",
        "3c45552",
    ),
}


def skydex(k, who, short, y, s, title, day, commit, kind="Skydex"):
    url = SK[s]
    LAB[k] = (short, y)
    LIST[k] = (
        "%s %s" % (short, y),
        '%s, %s, %s, %s, <a href="%s">%s</a>, posted %s, <a href="https://github.com/dexes-org/skydex/commit/%s">commit %s</a>'
        % (who, y, title, kind, url, url[8:], day, commit, commit),
    )


for s, l in let.items():
    T, day, commit = ENTRY[s]
    skydex("S" + s, "Jayasinghe T.", "Jayasinghe", "2026" + l, s, "<i>Gaia</i> DR4 %d: %s" % (FULL[s], T), day, commit)
skydex(
    "U4384",
    "Jayasinghe T.",
    "Jayasinghe",
    "2026i",
    "4384",
    "Update of Jayasinghe (2026e) with 116 DECam images: orbit confirmed, companion about 5.5 solar masses",
    "2026-12-28",
    "db15d34",
)
for k, who, short, y, s, T, day, commit in (
    (
        "G43",
        "Guillochon J.",
        "Guillochon",
        "2026a",
        "2283",
        "The heavy companion survives an independent refit: about 7 solar masses, and more than 3.9",
        "2026-12-23",
        "3312a59",
    ),
    (
        "G47",
        "Guillochon J.",
        "Guillochon",
        "2026b",
        "5614",
        "New positions from 2010 to 2024 follow the predicted orbit: companion about 12 solar masses, above 4.8",
        "2026-12-24",
        "888f403",
    ),
    (
        "G1289",
        "Guillochon J.",
        "Guillochon",
        "2026c",
        "1289",
        "Separate refit agrees on 3.8 solar masses; the star’s true brightness decides whether it is a black hole",
        "2026-12-24",
        "91e87dc",
    ),
    (
        "C5703",
        "Cătălin (@carpati360)",
        "Cătălin",
        "2026a",
        "5703",
        "Black hole candidate holds up: real stars of the same colour put it far enough away for a dark companion of about 7 Suns",
        "2026-12-30",
        "63bac0c",
    ),
    (
        "C5626",
        "Cătălin (@carpati360)",
        "Cătălin",
        "2026b",
        "5626",
        "Black hole candidate holds up: our own CFHT measurement finds the star where a heavy dark companion would have moved it",
        "2026-12-31",
        "2e9bfd5",
    ),
):
    skydex(k, who, short, y, s, T, day, commit, "Skydex follow-up")


def a_(k, inner):
    used.add(k)
    return '<a class="c" href="#r-%s">%s</a>' % (k, inner)


esc = lambda x: x.replace("&", "&amp;").replace("Gaia Coll", "<i>Gaia</i> Coll")


def t(k):
    return a_(k, "%s (%s)" % (esc(LAB[k][0]), LAB[k][1]))


def p(*ks):
    if ks == ("SK",):
        return "Jayasinghe " + ", ".join(
            a_("S" + s if s in let else s, y)
            for s, y in [(s, "2026" + l) for s, l in let.items()] + [("U4384", "2026i")]
        )
    out, last = [], None
    for k in ks:
        n, y = LAB[k]
        out.append(a_(k, y) if n == last else a_(k, "%s %s" % (esc(n), y)))
        last = n
    return re.sub(r"</a>; (<a[^>]*>)(\d{4}\w?</a>)", r"</a>, \1\2", "; ".join(out))


g = s_ = lambda *k: p(*k)

# ---------- tables
nm = lambda s: SHORT[s].replace("−", "−")


def table(cap, head, rows, n, cls="", note="", foot=True):
    return (
        '<div class="float %s"><table><caption><b>Table %s.</b> %s</caption><thead>%s</thead><tbody>%s</tbody></table>%s</div>'
        % (cls, n, cap, head, "".join(rows), '<p class="note">%s</p>' % note if note else "")
    )


tr = lambda c, tag="td": "<tr>%s</tr>" % "".join("<%s>%s</%s>" % (tag, x, tag) for x in c)
SURV = {
    "2283": "PS1, ZTF",
    "5614": "PS1, ZTF",
    "4360": "PS1, ZTF",
    "5626": "CFHT, LCO, ATLAS",
    "5703": "PS1, DECam",
    "4384": "SDSS, PS1, ZTF, DECam",
    "1289": "SDSS, PTF, URAT1, PS1, ZTF",
    "4544": "SDSS, PS1, ZTF",
}
SPAN = {
    "2283": "2010–2025",
    "5614": "2010–2026",
    "4360": "2010–2026",
    "5626": "2015–2026",
    "5703": "2009–2024",
    "4384": "2001–2026",
    "1289": "2003–2026",
    "4544": "2005–2026",
}
npos = lambda s: "4,493" if s == "5626" else "{:,}".format(sum(R[s]["ground_values"].values()) // 2)


def table_stars():
    return table(
        "<i>Gaia</i> DR4 properties of the eight stars, goodness of fit of a single star and of an orbit to their <i>Gaia</i> transits, and the ground-based observations that extend the DR4 time span. El-Badry et al. (2026a) also identify the first three systems as black-hole binaries and report probable orbital motion in the two marked †, neither of which requires a black hole.",
        tr(
            [
                "Star",
                "<i>Gaia</i> DR4 source",
                "Name",
                "<i>G</i>",
                "BP−RP",
                "<i>l</i> (°)",
                "<i>b</i> (°)",
                "RUWE",
                "Transits",
                "χ²<sub>ν</sub> star",
                "χ²<sub>ν</sub> orbit",
                "Ground surveys",
                "Years",
                "Exposures",
                "Skydex",
            ],
            "th",
        ),
        [
            tr(
                [
                    nm(s) + ("<sup>†</sup>" if s in ("1289", "4544") else ""),
                    str(FULL[s]),
                    BH.get(s, "–"),
                    f2(Gs[s].phot_g_mean_mag),
                    f2(Gs[s].bp_rp),
                    f1(Gs[s].l),
                    ("%+.1f" % Gs[s].b).replace("-", "−"),
                    f2(Gs[s].ruwe),
                    ntr(s),
                    f1(R[s]["reduced_single"][0]),
                    f2(R[s]["chi2_gaia_joint"] / (ntr(s) - 12)),
                    SURV[s],
                    SPAN[s],
                    npos(s),
                    a_("S" + s, "2026" + let[s]),
                ]
            )
            for s in ORDER
        ],
        1,
        "two left",
        "<i>G</i>, BP−RP, Galactic longitude <i>l</i> and latitude <i>b</i>, and the renormalised unit weight error (RUWE) are from DR4. The two χ²<sub>ν</sub> columns are the χ² of the <i>Gaia</i> transits for the best single star and for the joint orbit of Figs. 4–6, divided by the number of transits minus 5 and 12. PS1 is Pan-STARRS1 and LCO is Las Cumbres. Years and exposures count single ground-based exposures; the 4,487 ATLAS exposures of J0843−3625 enter the fit as ten seasonal means. The last column gives the Skydex entry (Jayasinghe 2026a–h).",
    )


row = lambda lab, f: "<tr><td>%s</td>%s</tr>" % (lab, "".join("<td>%s</td>" % f(s) for s in ORDER))
BLACK = row("Black hole", lambda s: BH.get(s, "–"))


def table_orbits():
    rows = [
        BLACK,
        row("<i>P</i> (yr)", lambda s: pm(J(s)["P"], 1)),
        row("<i>e</i>", lambda s: pm(J(s)["e"], 2)),
        row("<i>i</i> (°)", lambda s: pm(J(s)["i"], 0)),
        row("<i>a</i><sub>0</sub> (mas)", lambda s: pm(J(s)["a"], 1 if J(s)["a"][3] > 5 else 2)),
        row("<i>ϖ</i> (mas)", lambda s: pm(J(s)["plx"], 3)),
        row("<i>d</i> (kpc)", lambda s: pm([1 / J(s)["plx"][4], 1 / J(s)["plx"][3], 1 / J(s)["plx"][2]], 2)),
        row("<i>f</i><sub>m</sub> (<i>M</i><sub>⊙</sub>)", lambda s: pm(J(s)["f"], 1)),
        row("<i>M</i><sub>1</sub> (<i>M</i><sub>⊙</sub>)", lambda s: pm(R[s]["M1_range"], 2)),
        row("<i>M</i><sub>2</sub> (<i>M</i><sub>⊙</sub>)", lambda s: pm(J(s)["m2"], 1)),
        row("<i>M</i><sub>2</sub> lower limit, 2σ / 3σ", lambda s: "%s / %s" % (f1(J(s)["m2"][1]), f1(J(s)["m2"][0]))),
        row("<i>M</i><sub>2</sub>, positions only", lambda s: pm(R[s]["joint"]["pos"]["m2"], 1)),
        row(
            "Lower limit, positions only",
            lambda s: "%s / %s" % (f1(R[s]["joint"]["pos"]["m2"][1]), f1(R[s]["joint"]["pos"]["m2"][0])),
        ),
        row("<i>K</i><sub>1</sub> (km s<sup>−1</sup>)", lambda s: pm(R[s]["K1"], 0)),
        row("|Δ<i>v</i>| 2027–2029 (km s<sup>−1</sup>)", lambda s: pm(R[s]["dv_2027_2029"], 1)),
        row("Next periastron", lambda s: pm(R[s]["next_periastron"], 1)),
        row(
            "Minimum χ² (<i>N</i>)",
            lambda s: "%s (%s)" % ("{:,.0f}".format(R[s]["joint"]["chi2"]), "{:,}".format(R[s]["joint"]["n"])),
        ),
    ]
    return table(
        "Orbital and stellar parameters from the joint fits to <i>Gaia</i> and ground-based positions. Values with uncertainties are medians with central 68% intervals.",
        tr(["Star"] + [nm(s) for s in ORDER], "th"),
        rows,
        2,
        "two",
        "The rows are the orbital period, eccentricity, inclination, angular semimajor axis of the visible star’s orbit, parallax, distance, mass function, and the masses of the visible star and of its companion. The fits include the star’s brightness except in the two rows marked “positions only”, where <i>M</i><sub>1</sub> is fixed at its median and the limits are again 2σ and 3σ. <i>K</i><sub>1</sub> is the predicted radial velocity semi-amplitude of the visible star, |Δ<i>v</i>| the absolute change of its radial velocity between 2027.0 and 2029.0, and the next periastron the first one after 2027.0; for BH43 it is the one after that of 2020, which falls before 2027.0 in %s%% of the orbits. The last row gives the minimum χ² of the joint fit and the number of measurements <i>N</i>. For J0843−3625, χ² falls by only %s between <i>P</i> = %s and 82 yr, so the upper bound on its period depends on the prior."
        % (
            early,
            f1(R["5626"]["joint"]["shown"]["chi2"] - R["5626"]["joint"]["chi2"]),
            f1(R["5626"]["joint"]["shown"]["P"]),
        ),
    )


def table_tests():
    w = {}
    for s in ORDER:
        S = X[s, "surveys"]
        w[s] = [v["dist"]["m2"][0] for v in S["without"].values()] if S else [0]
    d = {s: R[s]["detection"]["all"] for s in ORDER}

    def lowest(s):
        v = without(s)
        k = min(v, key=v.get)
        return k.upper() if J(s)["m2"][0] - v[k] >= 0.1 else "–"

    M2 = "<i>M</i><sub>2</sub>"
    rows = [
        BLACK,
        row("Largest visit (%)", lambda s: "%.0f" % (100 * R[s]["top_visit_share"])),
        row("χ²<sub>ν</sub>, star, −2 visits", lambda s: f1(R[s]["reduced_single"][2])),
        row("3σ limit on %s, <i>Gaia</i> only" % M2, lambda s: f1(R[s]["gaia"]["dist"]["m2"][0])),
        row("3σ limit on %s, joint" % M2, lambda s: f1(J(s)["m2"][0])),
        row("Same, one data set less", lambda s: "%s–%s" % (f1(min(w[s])), f1(max(w[s])))),
        row("Most influential data set", lowest),
        *(
            row(
                "Δχ² for %s = %s <i>M</i><sub>⊙</sub>" % (M2, k[:3] if k == "1.4" else k[0]),
                lambda s, k=k: f1(R[s]["hold"][k]),
            )
            for k in ("1.4", "2.0", "3.0")
        ),
        row("Archival Δχ², best orbit", lambda s: "%.0f" % (d[s]["line"] - d[s]["best"])),
        row("Archival Δχ², mean", lambda s: "%.0f" % (d[s]["line"] - d[s]["average"])),
        *(
            row("ΔBIC, field star, %s" % n, lambda s, k=k: "%.0f" % X[s, k]["passing"][k]["dbic"] if X[s, k] else "?")
            for k, n in (("gaia", "<i>Gaia</i> only"), ("joint", "joint"))
        ),
        row("Δχ², scan harmonics", lambda s: "%.0f" % (R[s]["scan_angle_only"]["9"] - R[s]["gaia"]["chi2"])),
    ]
    return table(
        "Sensitivity of the companion masses to the data, and comparison of the orbits with other models of the astrometry.",
        tr(["Star"] + [nm(s) for s in ORDER], "th"),
        rows,
        "A2",
        "two",
        "Largest visit: largest contribution of one <i>Gaia</i> visit to the single-star χ². Next row: reduced χ² of a single star after the two visit removals of Section 4.4. The limits on <i>M</i><sub>2</sub> are in <i>M</i><sub>⊙</sub> and include the star’s brightness; “one data set less” gives the range of the joint limits when each ground-based data set is left out in turn (SDSS, PTF and URAT1 count as one for J1454+3234), and the next row names the data set whose removal lowers the limit most, with a dash if the change is below 0.1 <i>M</i><sub>⊙</sub>. Δχ² at fixed <i>M</i><sub>2</sub> is the increase over the best joint fit, from positions only. Archival Δχ² is the χ² of the ground-based positions for the single-star path of <i>Gaia</i> minus that for the best of 10,000 <i>Gaia</i>-only orbits, or minus twice the negative logarithm of their mean likelihood. ΔBIC is the Bayesian information criterion of the best model with an unrelated field star, fixed or moving, minus that of the orbit. The last row is the χ² of a single star with odd scan-angle harmonics up to 9<i>ψ</i> (13 parameters) minus that of the orbit (12 parameters), for <i>Gaia</i> alone. Positive differences favour the orbit.",
    )


def table_assumptions():
    rows = [
        BLACK,
        row("Joint fit, adopted", lambda s: ml(J(s)["m2"])),
        row("Joint, correlated visits", lambda s: ml(V[s]["dist"]["m2"])),
        row("Joint, flat in ln <i>P</i>", lambda s: ml(A[s]["flat_lnP_joint"]["m2"])),
        row("Joint, physical prior", lambda s: ml(A[s]["physical_joint"]["m2"])),
        row("Joint, metal-poor star", lambda s: "–" if s == "4360" else ml(A[s]["metal_joint"]["m2"])),
        row("<i>Gaia</i> only, adopted", lambda s: ml(R[s]["gaia"]["dist"]["m2"])),
        row("<i>Gaia</i> only, physical prior", lambda s: ml(A[s]["physical_gaia"]["m2"])),
    ]
    return table(
        "Companion mass <i>M</i><sub>2</sub> (median / 3σ lower limit, in <i>M</i><sub>⊙</sub>) under other assumptions.",
        tr(["Star"] + [nm(s) for s in ORDER], "th"),
        rows,
        "A3",
        "two left",
        "All fits include the star’s brightness; joint fits use the <i>Gaia</i> and the ground-based positions. Correlated visits: the transits of one <i>Gaia</i> visit share an error of 0.15 times the median transit error. Physical prior: flat in ln <i>P</i>, <i>e</i> and ln <i>M</i><sub>2</sub> (0.1–100 <i>M</i><sub>⊙</sub>) with random orientations, integrated over the linear parameters; these fits have fewer effective orbits (at least 300), so their limits are rougher. With three other random seeds these 3σ limits change by up to %s%% for %s (joint), %s%% for %s (<i>Gaia</i> only) and %s%% for the other stars. Metal-poor star: 0.3 mag fainter and 12%% lighter at a given absolute magnitude; the adopted fit of BH49 already assumes a metal-poor star. The bound at 100 <i>M</i><sub>⊙</sub> cuts the long upper tails that some of the <i>Gaia</i>-only fits have."
        % (
            phys_seed("joint"),
            nm(phys_star("joint")),
            phys_seed("gaia"),
            BH[phys_star("gaia")],
            phys_rest,
        ),
    )


def table_compare():
    """One row per analysis: Skydex entry (as first posted), refit on Skydex, El-Badry et al., this paper."""
    lim = lambda x, level: "–" if x == "–" else "%s at %s" % (x, level)
    entry = {
        "2283": ("7.5 (7.0–8.1)", "0.56 (0.47–0.65)", "7.9 (5.6–11.7)", "4.3"),
        "5614": ("13 (11–20)", "0.56 (0.50–0.63)", "20 (11–39)", "6.0"),
        "4360": ("13 (9–24)", "0.55 (0.38–0.71)", "33 (21–55)", "13"),
    }
    guillochon = {
        "2283": ("–", "–", "7.2 (5.2–10.5)", "3.9"),
        "5614": ("13 (11–20)", "–", "12 (7–22)", "4.8"),
    }
    ecc = {"2283": (0.56, 0.06, 0.07), "5614": (0.48, 0.04, 0.04), "4360": (0.61, 0.08, 0.10)}
    rows = []
    for s in ("2283", "5614", "4360"):
        r = lambda v, f: three([v[0] - v[1], v[0], v[0] + v[2]], f)
        theirs = r(EB[s]["P"], f1), r(ecc[s], f2), r(EB[s]["M"], f1), f1(EB[s]["lim"])
        mine = rng(J(s)["P"], f1), rng(J(s)["e"], f2), rng(J(s)["m2"], f1), L(s)
        lines = [("Skydex entry: " + t("S" + s), entry[s], "97.5%")]
        if s in guillochon:
            lines += [("Skydex refit: " + t({"2283": "G43", "5614": "G47"}[s]), guillochon[s], "97.5%")]
        lines += [(t("EB26a"), theirs, "3σ"), ("This paper", mine, "3σ")]
        rows += [tr(["<i>Gaia</i> " + BH[s], nm(s), who, *v[:3], lim(v[3], k)]) for who, v, k in lines]
    return table(
        "Orbital period, eccentricity, companion mass and lower mass limit from each analysis of the three black holes in common with El-Badry et al. (2026a). Parentheses give central 68% intervals.",
        tr(
            [
                "Black hole",
                "Star",
                "Analysis",
                "<i>P</i> (yr)",
                "<i>e</i>",
                "<i>M</i><sub>2</sub> (<i>M</i><sub>⊙</sub>)",
                "Lower limit on <i>M</i><sub>2</sub> (<i>M</i><sub>⊙</sub>)",
            ],
            "th",
        ),
        rows,
        3,
        "two",
        "The Skydex analyses quote their lower limits at 97.5%, the other two at 3σ, so only limits of the same level can be compared directly. The entries are given in their first versions, fitted with ground-based positions; their titles quote 8, 9 and 33 <i>M</i><sub>⊙</sub>, of which the 9 for BH47 is from <i>Gaia</i> alone. Dashes mark values that the refits do not give.",
    )


def table_errors():
    E = [  # offset, night, season of Pan-STARRS1 and ZTF; the rest; scale factors of the single-exposure errors
        ("J2202+7701", "3.5", "5.0", "3.0", "3.5", "11.5", "3.2", "–", "PS1 1.2"),
        ("J0741−2502", "3.5", "5.0", "3.0", "5.0", "–", "4.2", "–", "–"),
        ("J1709−0715", "2.7", "2.9", "2.2", "6.9", "5.8", "4.8", "–", "–"),
        ("J0843−3625", "", "", "", "", "", "", "Offsets: CFHT 2.0, LCO 5.0, ATLAS 6.7", "–"),
        ("J0836−2003", "2.7", "–", "2.7", "", "", "", "DECam: offset 1.0, night 3.0, season 1.7", "–"),
        (
            "J1639+0109",
            "3.0",
            "4.5",
            "1.5",
            "5.6",
            "8.0",
            "2.0",
            "SDSS: offset 3.5. DECam: offset 1.0, night 0.7, place 1.2–3.7",
            "DECam 0.82",
        ),
        (
            "J1454+3234",
            "3.5",
            "14.8, 3.0",
            "2.2",
            "3.5",
            "–",
            "3.0",
            "Offsets: PTF 9.1, SDSS 10, URAT1 12. PTF: season 11.5. ZTF fields: 4.0, drift 0.5 yr<sup>−1</sup>",
            "PS1 1.15, ZTF 1.22",
        ),
        ("J1702+1239", "3.5", "3.0", "4.3", "5.7", "8.0", "2.5", "SDSS: offset 3.5", "–"),
    ]
    names = ["%s %s" % (a, b) for a in ("PS1", "ZTF") for b in ("offset", "night", "season")]
    return table(
        "Correlated uncertainties adopted for the ground-based positions (mas in each coordinate).",
        tr(["Star", *names, "Other terms", "Scale factors"], "th"),
        [tr(e) for e in E],
        "A1",
        "two left",
        "PS1 is Pan-STARRS1. An offset is common to all positions of a survey, a night or season term to the positions of one night or observing season; the season term combines the parts common to all bands and to one band in quadrature. The terms are from field stars as bright as the target. The place term is shared by exposures with the star at the same place on the chip. A dash means that no such term was needed, an empty cell that the survey was not used. For J1454+3234 the two night terms apply to nights up to and after 2010, and the ZTF terms hold for each field and band. The seasonal means of ATLAS also have the covariance of their own errors, measured on ordinary stars. The last column gives the factors applied to the errors of single exposures where they differ from 1.",
    )
