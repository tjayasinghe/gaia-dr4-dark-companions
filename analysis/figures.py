"""Figures of the paper, from the fits.  figures.py [names]   -> paper/figures/<name>.pdf"""

import csv, json, os, sys
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np
from matplotlib import patheffects
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator, FixedLocator, NullFormatter, FuncFormatter

W = Path(__file__).resolve().parents[1]
D = Path(os.environ.get("RESULTS", W / "results")).resolve()
F = Path(os.environ.get("FIGURES", W / "paper/figures")).resolve()
F.mkdir(parents=True, exist_ok=True)
ORDER = ["2283", "5614", "4360", "5626", "5703", "4384", "1289", "4544"]
BH = {"2283": "BH43", "5614": "BH47", "4360": "BH49"}
SHORT = {
    "2283": "J2202+7701",
    "5614": "J0741−2502",
    "4360": "J1709−0715",
    "5703": "J0836−2003",
    "5626": "J0843−3625",
    "4384": "J1639+0109",
    "1289": "J1454+3234",
    "4544": "J1702+1239",
}
INK, GREY, LIGHT, GAIA, JOINT, THIRD = "#191919", "#666666", "#b9b9b9", "#257de0", "#e8641f", "#00a383"
MARK = {
    "ps1": ("s", "Pan-STARRS1"),
    "ztf": ("D", "ZTF"),
    "sdss": ("^", "SDSS"),
    "decam": ("v", "DECam"),
    "cfht": ("P", "CFHT"),
    "lco": ("X", "Las Cumbres"),
    "atlas": ("p", "ATLAS"),
    "ptf, sdss, urat1": ("^", "SDSS/PTF/URAT1"),
}
plt.rcParams.update(
    {
        "font.family": "STIXGeneral",
        "mathtext.fontset": "stix",
        "font.size": 8,
        "axes.labelsize": 8.5,
        "axes.titlesize": 8.5,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.2,
        "axes.linewidth": 0.6,
        "axes.edgecolor": INK,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "xtick.minor.size": 1.6,
        "ytick.minor.size": 1.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.minor.width": 0.45,
        "ytick.minor.width": 0.45,
        "legend.frameon": False,
        "svg.fonttype": "path",
        "pdf.fonttype": 42,
        "lines.linewidth": 1.1,
    }
)
ONE, TWO = 3.42, 7.1


def res(s):
    return json.loads((D / (s + ".json")).read_text())


def extra(s, p):
    f = D / ("extra_%s_%s.json" % (s, p))
    return json.loads(f.read_text()) if f.exists() else None


def save(fig, n):
    fig.savefig(F / (n + ".pdf"), metadata={"CreationDate": None})
    plt.close(fig)
    print(n, flush=True)


def name(s):
    return "%s (Gaia %s)" % (SHORT[s], BH[s]) if s in BH else SHORT[s]


def logm(ax, which, ticks):
    a = getattr(ax, which + "axis")
    a.set_major_locator(FixedLocator(ticks))
    a.set_major_formatter(FuncFormatter(lambda v, _: "%g" % v))
    a.set_minor_formatter(NullFormatter())


def known():
    """Period (yr), mass and errors of the 26 black holes of Gaia Collaboration (2026), from the table of that paper."""
    rows = csv.DictReader(open(W / "data/published_black_holes.csv", encoding="utf8"))
    return [
        (r["name"], float(r["period_yr"]), float(r["companion_mass_msun"]))
        for r in rows
        if r["source"] == "arXiv:2612.04279"
    ]


# El-Badry et al. (arXiv:2612.41239), tables of joint fits: period (yr), M2, 3-sigma limit
EB12 = [
    (19.9, 31.8),
    (4.62, 17.2),
    (7.48, 6.9),
    (9.42, 9.3),
    (14.6, 6.9),
    (6.95, 18.1),
    (10.87, 16.5),
    (26.4, 12.2),
    (13.22, 38.1),
    (6.16, 36.4),
    (12.04, 21.0),
    (4.50, 41.4),
]
EB = {
    "2283": dict(P=(7.48, 0.24, 0.26), M=(6.9, 1.7, 2.8), lim=3.2),
    "5614": dict(P=(10.87, 0.44, 0.55), M=(16.5, 6.2, 12.8), lim=4.9),
    "4360": dict(P=(13.22, 1.70, 5.19), M=(38.1, 13.9, 25.5), lim=10.6),
    "1289": dict(M=(3.1, 0.8, 1.5), lim=1.4),
    "4544": dict(M=(2.3, 0, 0), lim=1.1),
}


def overview():
    fig, ax = plt.subplots(figsize=(ONE, 3.2))
    k = known()
    ax.scatter([a[1] for a in k], [a[2] for a in k], s=13, fc="#c9c9c9", ec="#6e6e6e", lw=0.5, zorder=1)
    for n, P, m in k:  # the two with periods shorter than the axis
        if P < 0.25:
            ax.plot(0.274, m, marker="<", ms=3.8, mfc="#c9c9c9", mec="#6e6e6e", mew=0.5, zorder=1)
    ax.scatter(
        [a[0] for i, a in enumerate(EB12) if i not in (2, 6, 8)],
        [a[1] for i, a in enumerate(EB12) if i not in (2, 6, 8)],
        s=15,
        marker="D",
        fc="white",
        ec="#6e6e6e",
        lw=0.7,
        zorder=1,
    )
    ax.axvline(5.5, color=LIGHT, lw=0.7, ls=(0, (4, 3)), zorder=0)
    ax.text(5.3, 0.92, "Gaia DR4 time span", rotation=90, fontsize=6.6, color=GREY, ha="right", va="bottom")
    at = {
        "2283": (0, 22, "center"),
        "5614": (-9, -2.5, "right"),
        "4360": (0, 22.5, "center"),
        "5703": (-8, -7, "right"),
        "5626": (7, -9, "left"),
        "4384": (5, -9, "left"),
        "1289": (0, -35, "center"),
        "4544": (0, -40, "center"),
    }
    for s in ORDER:
        if not (D / (s + ".json")).exists():
            continue
        j = res(s)["joint"]["dist"]
        P, m = j["P"], j["m2"]
        c = JOINT if s in BH else GAIA if s in ("5703", "5626", "4384") else GREY
        mk = "o" if s in BH else "s" if s in ("5703", "5626", "4384") else "^"
        ax.errorbar(
            P[3],
            m[3],
            xerr=[[P[3] - P[2]], [P[4] - P[3]]],
            yerr=[[m[3] - m[2]], [m[4] - m[3]]],
            fmt=mk,
            ms=5,
            mfc=c,
            mec="white",
            mew=0.6,
            ecolor=c,
            elinewidth=0.9,
            zorder=4,
        )
        ax.plot([P[3]] * 2, [m[0], m[2]], color=c, lw=0.7, ls=(0, (1, 1.4)), zorder=3)
        ax.plot([P[3] * 0.965, P[3] * 1.036], [m[0]] * 2, color=c, lw=0.9, zorder=3)
        dx, dy, ha = at[s]
        ax.annotate(
            BH.get(s, SHORT[s].split("+")[0].split("−")[0]),
            (P[3], m[3]),
            (dx, dy),
            textcoords="offset points",
            fontsize=7,
            ha=ha,
            weight="bold" if s in BH else "normal",
            bbox=dict(fc="white", ec="none", pad=0.4),
            zorder=5,
        )
    ax.set(
        xscale="log",
        yscale="log",
        xlim=(0.25, 45),
        ylim=(0.85, 95),
        xlabel="Orbital period (yr)",
        ylabel=r"Companion mass $M_2$ ($M_\odot$)",
    )
    logm(ax, "x", [0.3, 1, 3, 10, 30])
    logm(ax, "y", [1, 2, 3, 5, 10, 20, 50])
    h = [
        Line2D([], [], marker="o", ls="", ms=5, mfc=JOINT, mec="white", label="this work, BHs in El-Badry et al."),
        Line2D([], [], marker="s", ls="", ms=5, mfc=GAIA, mec="white", label="this work, black-hole candidates"),
        Line2D([], [], marker="^", ls="", ms=5, mfc=GREY, mec="white", label="this work, possible neutron stars"),
        Line2D(
            [], [], marker="o", ls="", ms=3.7, mfc="#c9c9c9", mec="#6e6e6e", mew=0.5, label="Gaia Collaboration (2026b)"
        ),
        Line2D(
            [],
            [],
            marker="D",
            ls="",
            ms=3.7,
            mfc="white",
            mec="#8a8a8a",
            mew=0.7,
            label="El-Badry et al. (2026a), others",
        ),
    ]
    ax.legend(
        handles=h,
        loc="lower left",
        handletextpad=0.3,
        borderpad=0.1,
        labelspacing=0.3,
        fontsize=6.6,
        bbox_to_anchor=(0, 0.0),
    )
    fig.subplots_adjust(0.125, 0.125, 0.985, 0.985)
    save(fig, "overview")


SHOW = 0.75  # averages with errors above this share of LIM are not drawn
LIM = {"2283": 17, "5614": 34, "4360": 62, "5703": 13, "5626": 36, "4384": 45, "1289": 45, "4544": 22}


def orbits(stars, out, xl=(2002.5, 2030), row=1.95):
    n = len(stars)
    H = row * n + 0.42
    fig = plt.figure(figsize=(TWO, H))
    gs = fig.add_gridspec(
        n,
        3,
        width_ratios=[1, 1.55, 1.55],
        left=0.062,
        right=0.985,
        bottom=0.36 / H,
        top=1 - 0.27 / H,
        hspace=0.2,
        wspace=0.27,
    )
    for r, s in enumerate(stars):
        d = np.load(D / ("plot_%s.npz" % s))
        R = res(s)
        t = d["t"]
        p = d["pts"]
        g0, g1 = R["first"], R["last"]
        b = d["best"]
        from plot_data import orbit

        T0 = 2017.5
        ax = fig.add_subplot(gs[r, 0])
        ph = np.linspace(0, 1, 721)
        q = {k: d["joint_" + k] for k in ("P", "e", "tp", "b")}
        for i in range(25):
            u = 2 * np.pi * ph
            x = np.cos(u) - q["e"][i]
            y = np.sqrt(1 - q["e"][i] ** 2) * np.sin(u)
            B = q["b"][i]
            ax.plot(B[2] * x + B[4] * y, B[1] * x + B[3] * y, color=JOINT, lw=0.4, alpha=0.28, zorder=1)
        P, e, tp, B = b[0], b[1], b[2], b[3:]
        u = 2 * np.pi * ph
        x = np.cos(u) - e
        y = np.sqrt(1 - e * e) * np.sin(u)
        X, Y = B[2] * x + B[4] * y, B[1] * x + B[3] * y
        ax.plot(X, Y, color=INK, lw=0.9, zorder=3)
        tg = np.linspace(g0, g1, 300) - T0
        E, N = orbit(tg, P, e, tp, B)
        ax.plot(E[0], N[0], color=INK, lw=2.6, zorder=3, solid_capstyle="round")
        ax.plot(
            0,
            0,
            marker="+",
            ms=7,
            mew=1,
            color=INK,
            zorder=6,
            path_effects=[patheffects.withStroke(linewidth=2.6, foreground="white")],
        )
        w = p["survey"] == "gaia"
        good = w & (np.maximum(p["se"], p["sn"]) < 0.16 * max(np.ptp(X), np.ptp(Y)))
        ax.errorbar(
            p["oe"][good],
            p["on"][good],
            xerr=p["se"][good],
            yerr=p["sn"][good],
            fmt="o",
            ms=2.8,
            mfc=GAIA,
            mec="white",
            mew=0.3,
            ecolor=GAIA,
            elinewidth=0.6,
            zorder=5,
        )
        c = ((X.max() + X.min()) / 2, (Y.max() + Y.min()) / 2)
        h = 0.68 * max(np.ptp(X), np.ptp(Y))
        ax.set(xlim=(c[0] + h, c[0] - h), ylim=(c[1] - h, c[1] + h))
        ax.set_box_aspect(1)
        ax.set_ylabel("north (mas)", labelpad=1)
        box = dict(fc="white", ec="none", alpha=0.8, pad=0.8)
        ax.text(0.065, 0.96, name(s), transform=ax.transAxes, va="top", fontsize=7.6, weight="bold", bbox=box, zorder=7)
        ax.text(0.065, 0.05, r"$P=%.1f$ yr, $e=%.2f$" % (P, e), transform=ax.transAxes, fontsize=7, bbox=box, zorder=7)
        if r == n - 1:
            ax.set_xlabel("east (mas)", labelpad=1.5)
        for c_, k, lab in ((1, "e", "east offset (mas)"), (2, "n", "north offset (mas)")):
            ax = fig.add_subplot(gs[r, c_])
            ax.axvspan(g0, g1, color="#f1f1f1", lw=0, zorder=0)
            ax.axhline(0, color=GREY, lw=0.6, ls=(0, (4, 3)), zorder=1)
            G, J = d["gaia_o" + k], d["joint_o" + k]
            ax.fill_between(t, G[0], G[2], color=GAIA, alpha=0.17, lw=0, zorder=1)
            ax.fill_between(t, J[0], J[2], color=JOINT, alpha=0.38, lw=0, zorder=2)
            for q_, c2, ls in (
                (G, GAIA, (0, (3, 1.5))),
                (J, JOINT, "-"),
            ):  # edges, so that the bands also differ in grey
                ax.plot(t, q_[0], color=c2, lw=0.45, ls=ls, zorder=2)
                ax.plot(t, q_[2], color=c2, lw=0.45, ls=ls, zorder=2)
            ax.plot(t, d["best_" + k], color=INK, lw=0.8, zorder=3)
            hh = []
            for sv in dict.fromkeys(p["survey"]):
                m = p["survey"] == sv
                er = p["s" + k][m]
                if sv == "gaia":
                    m2 = er < 0.12 * LIM[s]
                    ax.errorbar(
                        p["year"][m][m2],
                        p[k][m][m2],
                        yerr=er[m2],
                        fmt="o",
                        ms=2.6,
                        mfc=GAIA,
                        mec="white",
                        mew=0.3,
                        ecolor=GAIA,
                        elinewidth=0.6,
                        zorder=5,
                    )
                    continue
                m2 = er < SHOW * LIM[s]
                mk, lb = MARK[sv]
                if not np.any(np.minimum(p["se"][m], p["sn"][m]) < SHOW * LIM[s]):
                    continue  # nothing of this survey is drawn
                ax.errorbar(
                    p["year"][m][m2],
                    p[k][m][m2],
                    yerr=er[m2],
                    fmt=mk,
                    ms=3.5,
                    mfc="white",
                    mec=INK,
                    mew=0.7,
                    ecolor=INK,
                    elinewidth=0.6,
                    zorder=4,
                )
                hh.append(Line2D([], [], marker=mk, ls="", ms=3.5, mfc="white", mec=INK, mew=0.7, label=lb))
            L = LIM[s]
            lo, hi = np.array(
                [d["best_" + k][(t > xl[0]) & (t < 2027)].min(), d["best_" + k][(t > xl[0]) & (t < 2027)].max()]
            )
            mm = np.isin(p["survey"], ["gaia"]) == False
            u = mm & (p["s" + k] < SHOW * L)
            lo, hi = min(lo, *(p[k] - p["s" + k])[u]), max(hi, *(p[k] + p["s" + k])[u])  # whole error bars
            pad = 0.05 * (hi - lo)
            ax.set(xlim=xl, ylim=(lo - pad, hi + pad * (5 if len(hh) > 2 and c_ == 1 else 2)))
            ax.xaxis.set_major_locator(MultipleLocator(5))
            ax.xaxis.set_minor_locator(MultipleLocator(1))
            ax.set_ylabel(lab, labelpad=1)
            if c_ == 1:
                ax.legend(
                    handles=hh,
                    loc="best" if len(hh) < 3 or s == "5626" else "upper right",
                    fontsize=6.6,
                    handletextpad=0.1,
                    labelspacing=0.25,
                    borderpad=0.2,
                    ncol=1 if len(hh) < 3 else 2,
                    columnspacing=0.6,
                    frameon=True,
                    facecolor="white",
                    edgecolor="none",
                    framealpha=0.85,
                ).set_zorder(6)
            if r == n - 1:
                ax.set_xlabel("year", labelpad=1.5)
    h = [
        Line2D([], [], color=INK, lw=0.9, label="joint orbit"),
        Patch(fc=JOINT, alpha=0.45, label="joint fit, central 68%"),
        Patch(fc=GAIA, alpha=0.22, label="Gaia-only fit, central 68%"),
        Line2D([], [], marker="o", ls="", ms=3.2, mfc=GAIA, mec="white", label="Gaia, averaged"),
        Line2D([], [], color=GREY, lw=0.7, ls=(0, (4, 3)), label="single star fitted to Gaia"),
        Patch(fc="#ececec", label="Gaia DR4 observations"),
    ]
    fig.legend(
        handles=h,
        loc="upper center",
        ncol=6,
        bbox_to_anchor=(0.51, 1.0),
        columnspacing=1.0,
        handletextpad=0.4,
        handlelength=1.5,
        fontsize=6.9,
    )
    save(fig, out)


def residuals():
    fig, axs = plt.subplots(4, 2, figsize=(TWO, 4.45), sharex=True)
    for ax, s in zip(axs.T.flat, ORDER):
        d = np.load(D / ("plot_%s.npz" % s))
        t, a, b, e = d["res_t"], d["res_single"], d["res_orbit"], d["res_sig"]
        ax.axhline(0, color=GREY, lw=0.5)
        ax.errorbar(
            t,
            a,
            yerr=e,
            fmt="o",
            ms=2.6,
            mfc="white",
            mec="#8a8a8a",
            mew=0.6,
            ecolor="#b5b5b5",
            elinewidth=0.5,
            zorder=2,
        )
        ax.errorbar(t, b, yerr=e, fmt="o", ms=2.3, mfc=JOINT, mec="none", ecolor=JOINT, elinewidth=0.5, zorder=3)
        R = res(s)
        m = 1.04 * max((np.abs(a) + e).max(), (np.abs(b) + e).max())
        ax.set(xlim=(2014.55, 2020.25), ylim=(-m, m * 1.42))
        ax.xaxis.set_minor_locator(MultipleLocator(0.5))
        ax.text(0.03, 0.955, name(s), transform=ax.transAxes, va="top", fontsize=7.6, weight="bold")
        ax.text(
            0.97,
            0.955,
            r"$\chi^2$: %s $\rightarrow$ %.0f  (%d transits)"
            % ("{:,.0f}".format(R["chi2_single"]), R["chi2_gaia_joint"], R["transits"]),
            transform=ax.transAxes,
            va="top",
            ha="right",
            fontsize=7.2,
        )
    for ax in axs[-1]:
        ax.set_xlabel("year", labelpad=2)
    fig.supylabel("residual along the scan (mas)", x=0.006, fontsize=8.5)
    h = [
        Line2D([], [], marker="o", ls="", ms=3.2, mfc="white", mec="#8a8a8a", label="single star"),
        Line2D([], [], marker="o", ls="", ms=3.2, mfc=JOINT, mec="none", label="joint orbit"),
    ]
    fig.legend(handles=h, loc="upper center", ncol=2, bbox_to_anchor=(0.52, 1.0), handletextpad=0.1)
    fig.subplots_adjust(0.062, 0.078, 0.992, 0.945, hspace=0.07, wspace=0.1)
    save(fig, "residuals")


# medians and central 68% ranges published elsewhere; Skydex entries as first merged, refits by J. Guillochon
SKY = {
    "2283": (7.9, 5.6, 11.7),
    "5614": (19.7, 10.7, 38.7),
    "4360": (33, 21, 55),
    "5703": (5.5, 3.9, 7.8),
    "5626": (19, 11, 33),
    "4384": (6.5, 4.2, 10.4),
    "1289": (3.8, 2.9, 5.2),
    "4544": (3.2, 2.4, 4.3),
}
GUI = {"2283": (7.2, 5.2, 10.5), "5614": (12, 7, 22), "1289": (3.8, 3.0, 5.1)}


MMAX = 180  # right edge of the plots of the companion mass


def masses():
    fig, axs = plt.subplots(2, 4, figsize=(TWO, 3.7), sharex=True)
    for ax, s in zip(axs.flat, ORDER):
        top, beyond = 0, None
        for f, c, z, ls in (("draws_gaia_%s.npz", GAIA, 2, (0, (4, 1.2))), ("draws_%s.npz", JOINT, 3, "-")):
            m = np.log10(np.load(D / (f % s))["m2"])
            h, e = np.histogram(m, bins=np.linspace(-0.5, 7, 751))
            h = h / len(m) / 0.01  # all draws count, also those outside the plot
            k = np.exp(-0.5 * (np.arange(-20, 21) * 0.01 / 0.03) ** 2)
            h = np.convolve(h, k / k.sum(), "same")
            x = (e[1:] + e[:-1]) / 2
            ax.fill_between(10**x, 0, h, color=c, alpha=0.2, lw=0, zorder=z)
            ax.plot(10**x, h, color=c, lw=1.1, ls=ls, zorder=z)
            top = max(top, h.max())
            out = (m > np.log10(MMAX)).mean()
            if c == GAIA and out > 0.02:
                beyond = "%.0f%% " % (100 * out) + r"$\rightarrow$"
        ax.axvspan(0.5, 2.35, color="#efefef", lw=0, zorder=0)
        L = res(s)["joint"]["dist"]["m2"][0]
        ax.plot([L, L], [0, 0.3 * top], color=JOINT, lw=1, ls=(0, (2, 1.5)), zorder=4)
        ax.annotate(
            r"3$\sigma$",
            (L, 0.3 * top),
            (0, 1.5),
            textcoords="offset points",
            ha="center",
            fontsize=6.5,
            bbox=dict(fc="white", ec="none", pad=0.3, alpha=0.75),
            zorder=6,
        )
        rows = (
            [("Skydex entry", (SKY[s][0], SKY[s][0] - SKY[s][1], SKY[s][2] - SKY[s][0]), "s", "white")]
            + (
                [("Guillochon (2026)", (GUI[s][0], GUI[s][0] - GUI[s][1], GUI[s][2] - GUI[s][0]), "D", "white")]
                if s in GUI
                else []
            )
            + ([("El-Badry et al.", EB[s]["M"], "o", INK)] if s in EB else [])
        )
        for i, (lab, (m, lo, hi), mk, fc) in enumerate(rows[::-1]):
            y = top * (1.1 + 0.13 * i)
            ax.errorbar(
                m,
                y,
                xerr=[[lo], [hi]] if hi else None,
                fmt=mk,
                ms=3.6,
                mfc=fc,
                mec=INK,
                mew=0.7,
                ecolor=INK,
                elinewidth=0.8,
                zorder=5,
            )
        ax.set(xscale="log", xlim=(1, MMAX), ylim=(0, top * 1.78))
        if beyond:
            ax.text(0.985, 0.31, beyond, transform=ax.transAxes, ha="right", fontsize=7, color=GAIA, zorder=6)
        logm(ax, "x", [1, 3, 10, 30, 100])
        ax.set_yticks([])
        ax.text(0.035, 0.965, name(s), transform=ax.transAxes, va="top", fontsize=7.6, weight="bold")
    for ax in axs[1]:
        ax.set_xlabel(r"companion mass $M_2$ ($M_\odot$)", labelpad=1.5)
    for ax in axs[:, 0]:
        ax.set_ylabel(r"density in $\log M_2$", labelpad=3)
    h = [
        Line2D([], [], color=GAIA, lw=1.1, ls=(0, (4, 1.2)), label="Gaia only"),
        Line2D([], [], color=JOINT, lw=1.1, label="Gaia and ground positions"),
        Line2D([], [], marker="s", ls="", ms=3.6, mfc="white", mec=INK, mew=0.7, label="Skydex entry, first version"),
        Line2D([], [], marker="D", ls="", ms=3.6, mfc="white", mec=INK, mew=0.7, label="refit by J. Guillochon"),
        Line2D([], [], marker="o", ls="", ms=3.6, mfc=INK, mec=INK, label="El-Badry et al. (2026a)"),
        Patch(fc="#e6e6e6", label=r"below 2.35 $M_\odot$"),
    ]
    fig.legend(
        handles=h,
        loc="upper center",
        ncol=6,
        bbox_to_anchor=(0.51, 1.0),
        columnspacing=1.0,
        handletextpad=0.4,
        handlelength=1.4,
        fontsize=6.9,
    )
    fig.subplots_adjust(0.03, 0.095, 0.992, 0.925, hspace=0.06, wspace=0.05)
    save(fig, "masses")


def tests():
    fig, axs = plt.subplots(1, 2, figsize=(TWO, 3.45), sharey=True)
    y = np.arange(len(ORDER))[::-1]
    kinds = (
        ("", "all data", "o"),
        ("_minus1", "without the strongest visit", "s"),
        ("_minus2", "without the two strongest visits", "^"),
        ("_minusperi", "without epochs within 0.15 yr of periastron", "D"),
    )
    for ax, base, c, ttl in zip(axs, ("gaia", "joint"), (GAIA, JOINT), ("Gaia only", "Gaia and ground positions")):
        ax.axvspan(1e-3, 1, color="#efefef", lw=0, zorder=0)
        ax.axvline(1, color=GREY, lw=0.7, zorder=1)
        for s, v in zip(ORDER, y):
            R = res(s)
            for i, (k, _, mk) in enumerate(kinds):
                if base + k in R:
                    ax.plot(
                        R[base + k]["pos"]["f"][0],
                        v + 0.33 - 0.22 * i,
                        mk,
                        ms=3.6 if i else 4.6,
                        mfc=c if not i else "white",
                        mec=c,
                        mew=0.9,
                        zorder=3,
                    )
            if v:
                ax.axhline(v - 0.5, color="#dddddd", lw=0.5, zorder=0)
        ax.set(xscale="log", xlim=(0.15, 7), ylim=(-0.5, len(ORDER) - 0.5))
        logm(ax, "x", [0.2, 0.3, 0.5, 1, 2, 3, 5])
        ax.set_xlabel(r"3$\sigma$ lower limit on $f_m$ ($M_\odot$)", labelpad=1.5)
        ax.set_title(ttl, pad=3.5)
        ax.tick_params(axis="y", length=0)
    axs[0].set_yticks(y, [name(s) for s in ORDER])
    h = [
        Line2D([], [], marker=m, ls="", ms=4.2, mfc=GREY if not i else "white", mec=GREY, mew=0.9, label=l)
        for i, (_, l, m) in enumerate(kinds)
    ]
    fig.legend(
        handles=h, loc="lower center", ncol=4, bbox_to_anchor=(0.55, -0.012), columnspacing=1.4, handletextpad=0.2
    )
    fig.subplots_adjust(0.172, 0.165, 0.992, 0.945, wspace=0.04)
    save(fig, "tests")


if __name__ == "__main__":
    a = sys.argv[1:] or ["overview", "confirmed", "new", "weak", "residuals", "masses", "tests"]
    for x in a:
        {
            "overview": overview,
            "confirmed": lambda: orbits(["2283", "5614", "4360"], "confirmed"),
            "new": lambda: orbits(["5626", "5703", "4384"], "new"),
            "weak": lambda: orbits(["1289", "4544"], "weak", (2000, 2030), 1.72),
        }.get(x, lambda: globals()[x]())()
