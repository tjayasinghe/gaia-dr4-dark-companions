"""What a scatter of the visible star's mass does to the limits on M2.  scatter.py short_id   -> results/scatter_<id>.json

Repeats the joint fit with the star's brightness and multiplies the star's mass in every draw by a random factor with a scatter of 0, 10 or 20%."""

from common import *
from fast import Fast
import json

s = sys.argv[1]
M = module(s)
J = json.loads((OUT / (s + ".json")).read_text())
D = sample(Fast(all_blocks(s, M)), star_prior(s, M), M1=J["M1"], need=4000)[0]
z = np.random.default_rng(7).standard_normal(len(D["w"]))
R = {str(q): quant(dark_mass(D["f"], D["m1"] * np.exp(q / 100 * z)), D["w"]) for q in (0, 10, 20)}
assert abs(R["0"][0] / J["joint"]["dist"]["m2"][0] - 1) < 1e-6
(OUT / ("scatter_%s.json" % s)).write_text(json.dumps(R, indent=1))
print(s, "3-sigma limit on M2:", {q: round(v[0], 3) for q, v in R.items()}, flush=True)
