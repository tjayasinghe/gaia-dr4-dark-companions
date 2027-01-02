# Long-period astrometric binaries with dark companions in Gaia DR4

Data, code and results for the paper by Tharindu Jayasinghe on eight main-sequence stars with unseen companions on
orbits of about 7–17 yr. Three of the companions are the black holes *Gaia* BH43, BH47 and BH49 of
[El-Badry et al. (arXiv:2612.41239)](https://arxiv.org/abs/2612.41239).

The paper is [paper/main.pdf](paper/main.pdf). Nothing has to be downloaded to repeat the fits: every position they use
is in this repository.

## The eight stars

| Star | *Gaia* DR4 source | Short name in the code | Companion mass (M☉, median and 68% range) | Skydex entry |
|---|---|---|---|---|
| J2202+7701 (*Gaia* BH43) | [2283891946759932032](data/stars/gaia-dr4-2283891946759932032-dark-companion) | `2283` | 7.6 (5.3–13) | [entry](https://skydex.org/gaia-dr4-2283891946759932032-dark-companion) |
| J0741−2502 (*Gaia* BH47) | [5614271989676116352](data/stars/gaia-dr4-5614271989676116352-dark-companion) | `5614` | 22 (12–43) | [entry](https://skydex.org/gaia-dr4-5614271989676116352-dark-companion) |
| J1709−0715 (*Gaia* BH49) | [4360749599221880320](data/stars/gaia-dr4-4360749599221880320-dark-companion) | `4360` | 32 (20–50) | [entry](https://skydex.org/gaia-dr4-4360749599221880320-dark-companion) |
| J0843−3625 | [5626179528799058176](data/stars/gaia-dr4-5626179528799058176-dark-companion) | `5626` | 18 (10–32) | [entry](https://skydex.org/gaia-dr4-5626179528799058176-dark-companion) |
| J0836−2003 | [5703765158055858944](data/stars/gaia-dr4-5703765158055858944-dark-companion) | `5703` | 5.7 (4.1–8.0) | [entry](https://skydex.org/gaia-dr4-5703765158055858944-dark-companion) |
| J1639+0109 | [4384027428613452672](data/stars/gaia-dr4-4384027428613452672-dark-companion) | `4384` | 6.2 (4.0–12) | [entry](https://skydex.org/gaia-dr4-4384027428613452672-dark-companion) |
| J1454+3234 | [1289291943235160448](data/stars/gaia-dr4-1289291943235160448-dark-companion) | `1289` | 3.6 (2.8–4.7) | [entry](https://skydex.org/gaia-dr4-1289291943235160448-dark-companion) |
| J1702+1239 | [4544223936318264448](data/stars/gaia-dr4-4544223936318264448-dark-companion) | `4544` | 3.2 (2.4–4.4) | [entry](https://skydex.org/gaia-dr4-4544223936318264448-dark-companion) |

The short name is the first four digits of the *Gaia* number.

## Folders

| Folder | Content |
|---|---|
| `data/stars/` | For each star, the files published with its Skydex entry, unchanged: *Gaia* transits, ground-based positions tied to *Gaia*, the star's brightness, and the script of the original fit |
| `data/gaia_stars.csv` | *Gaia* DR4 catalogue values of the eight stars |
| `data/atlas_control_stars.csv` | Drift of J0843−3625 (first row) and of 116 ordinary stars in the ATLAS images, in units of the drift predicted for a massive companion, without and with a term fixed to the camera |
| `data/atlas_tests.csv` | The same drift for J0843−3625 and for the equally bright star 7.8″ away with other selections of images, such as each camera orientation |
| `data/planted_5626.npz` | The 300 planted systems of Section 5.2: companions of about 1.4, 2.0 and 2.8 M☉ on orbits that fit the *Gaia* transits of J0843−3625, with the residuals of 19 ordinary stars (*Gaia*) and 75 ordinary stars (CFHT, Las Cumbres, ATLAS) as errors; `exact_*` are the positions without errors |
| `data/published_black_holes.csv` | Periods and masses of published *Gaia* black holes, for Fig. 1 |
| `analysis/` | The fits, the tests and the figures of the paper |
| `results/` | The results behind every number, table and figure: `<star>.json` (orbit fits and main tests), `extra_*` (more tests), `variant_*` (errors shared by one visit), `assumptions_*` (other priors, errors, stars and random seeds), `calibration.*` (lower limits of 2,000 simulated systems), `planted.*` (300 companions planted in real data; `planted_ideal.csv`: the same systems with ideal errors, drawn twice; `planted_strict.csv`: with real errors, fitted with the larger errors of the stricter test), `halves_*` (one half of the *Gaia* visits predicted from the other, also for simulated data), `scatter_*` (scatter of the visible star's mass), `draws_*` (orbits drawn from each fit), `plot_*` (curves for the figures) |
| `paper/` | The LaTeX source, figures and PDF, and the scripts that fill the text with the results |

## Repeat the analysis

Python 3.11 or newer.

```
pip install -r requirements.txt
python analysis/run_all.py --jobs 5 --out results_rerun
python analysis/check.py results results_rerun
```

This takes about two and a half hours of processor time, so 30 to 40 minutes with five jobs. One star is quicker:
`python analysis/run_all.py --out results_rerun 5626`. The random seeds are fixed. With the package versions in
`requirements.txt` the results agree to the last digit; other versions can change the last digits. The simulated and planted
systems (`--calibration`) take about three and a half more hours of processor time.

To run one step at a time, in this order:

| Script | What it does |
|---|---|
| `analysis/fit_star.py 2283` | Fits *Gaia* alone and *Gaia* with the ground-based positions, and leaves out the visits that contribute most and the epochs near periastron |
| `analysis/plot_data.py 2283` | Curves for the orbit figures, and the predicted velocities |
| `analysis/extra_tests.py 2283 surveys` | Leaves out one ground-based data set at a time (`gaia` or `joint` instead of `surveys`: compares the orbit with an unrelated star in the image) |
| `analysis/visit_error.py 2283` | Adds an error shared by the *Gaia* transits of one visit |
| `analysis/assumptions.py 2283 priors` | Other priors and a metal-poor star. `seed27`, `seed104` and `seed242` instead of `priors` repeat the main fits with another random seed; `special` runs the extra tests of `5626`, `5703`, `4384` and `4360` |
| `analysis/halves.py 2283` | Predicts one half of the *Gaia* visits from the orbit that fits the other half best, for the star and for 200 simulated orbits with its dates and errors |
| `analysis/scatter.py 2283` | Limits on the companion mass if the mass of the visible star has a scatter of 10 or 20% |
| `analysis/planted.py 0 10` | Fits the first tenth of the 300 companions planted in real data like J0843−3625; with a third number, a random seed (1 and 2 in the paper), it gives them ideal errors instead, and with the word `strict` it fits them with the larger errors of the stricter test. `planted.py pool` collects the results. Also part of `run_all.py --calibration` |
| `analysis/calibration.py 2283 25 1` | Simulates and fits 25 systems with the dates and errors of one star (the last number is the random seed); `calibration.py pool` collects the results. All 2,000 systems: `run_all.py --calibration` |

`analysis/fast.py 2283` compares the fast orbit solver with an exact calculation.

The method is described in Sections 3 and 4 of the paper.

## Rebuild the paper

```
sh paper/build.sh
```

This draws the figures, fills `paper/text.html` with the numbers in `results/`, writes `paper/main.tex` and compiles it.
It needs `pdflatex` with the packages newtx, natbib, booktabs, microtype and enumitem. To compile the LaTeX file alone, run
`pdflatex main.tex` three times in `paper/`.

## What is not here

This repository covers the eight stars only. The search that found them used the epoch astrometry of about 15,000 other
stars, which can be downloaded from the *Gaia* archive and fitted with
[longarc](https://github.com/tjayasinghe/longarc). The stellar masses of two stars come from isochrones fitted with
[VariXP](https://github.com/tjayasinghe/VariXP); the results of those fits are included. The images behind the
positions are in the public archives named in the paper.

## Licence and credit

The code is under the MIT licence ([LICENSE](LICENSE)). The data, results, figures and text are under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Please cite the paper ([CITATION.cff](CITATION.cff)), and
the surveys listed in its acknowledgements if you use their positions.

The analysis code and text were written with Claude (Anthropic) under the author's direction. Drafts were reviewed with
GPT-6.3-Astra (OpenAI) through Codex and with a separate Claude agent, and the paper was revised after checking the
comments.
