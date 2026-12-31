"""The joint fit when the transits of one Gaia visit also share an error of 0.15 of the median transit error.  visit_error.py short_id   -> data/variant_<id>.json"""

from common import *
from fast import Fast
import json

s = sys.argv[1]
M = module(s)
B = all_blocks(s, M)
g = with_visit_error(B[0])
J = json.loads((OUT / (s + ".json")).read_text())
D, E = sample(Fast([g] + B[1:]), star_prior(s, M), M1=J["M1"], need=4000)
R = {
    k: dict(m2=quant(d["m2"], d["w"]), f=quant(d["f"], d["w"]), P=quant(d["P"], d["w"]), neff_orbits=d["neff_orbits"])
    for k, d in (("dist", D), ("pos", E))
}
R["chi2_single"] = single(g)[0]
(OUT / ("variant_%s.json" % s)).write_text(json.dumps(R, indent=1))
a, b = J["joint"], R
print(
    s,
    "M2 median %.1f -> %.1f, 3-sigma %.2f -> %.2f; f_m 3-sigma, positions %.2f -> %.2f; single-star chi2 %.0f -> %.0f"
    % (
        a["dist"]["m2"][3],
        b["dist"]["m2"][3],
        a["dist"]["m2"][0],
        b["dist"]["m2"][0],
        a["pos"]["f"][0],
        b["pos"]["f"][0],
        J["chi2_single"],
        b["chi2_single"],
    ),
    flush=True,
)
