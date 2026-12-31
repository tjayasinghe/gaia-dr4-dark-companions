r"""Fill the text (text.html) with the results and write main.tex.  Compile it with pdflatex, three runs."""

import html, re, sys, unicodedata
from pathlib import Path

C = O = Path(__file__).resolve().parent
sys.path.insert(0, str(C))
sys.stdout.reconfigure(encoding="utf8")
import tables as tables_module

ns = vars(tables_module)  # the converter below replaces its citation, table and figure functions
assert not ns["missing"]

# ---------- LaTeX pieces travel through the conversion as tokens, so that only plain text is escaped
RAW = []


def raw(x):
    RAW.append(x)
    return "\ue000%d\ue001" % (len(RAW) - 1)


def fill(s):
    while "\ue000" in s:
        s = re.sub("\ue000(\\d+)\ue001", lambda m: RAW[int(m[1])], s)
    return s


GREEK = {
    "†": r"\dagger",
    "ϖ": r"\varpi",
    "ψ": r"\psi",
    "μ": r"\mu",
    "χ": r"\chi",
    "σ": r"\sigma",
    "ν": r"\nu",
    "Δ": r"\Delta",
    "α": r"\alpha",
    "δ": r"\delta",
    "η": r"\eta",
    "λ": r"\lambda",
    "⊙": r"\odot",
}
CH = {
    "Ł": r"\L{}",
    "ł": r"\l{}",
    "ʻ": "`",
    "–": "--",
    "∼": r"$\sim$",
    "—": "---",
    "’": "'",
    "‘": "`",
    "“": "``",
    "”": "''",
    "−": "$-$",
    "×": r"$\times$",
    "±": r"$\pm$",
    "≈": r"$\approx$",
    "≤": r"$\leq$",
    "≥": r"$\geq$",
    "°": r"$^\circ$",
    "″": "$''$",
    "²": "$^2$",
    "\u2009": r"\,",
    "\u00a0": "~",
    "→": r"$\to$",
    **{k: "$%s$" % v for k, v in GREEK.items()},
}
ACC = {
    "\u0304": r"\=",
    "\u0306": r"\u",
    "\u0301": r"\'",
    "\u0300": r"\`",
    "\u0308": r"\"",
    "\u0302": r"\^",
    "\u0303": r"\~",
    "\u030c": r"\v",
    "\u0327": r"\c",
}
LAB = {
    "Table 1": "tab:stars",
    "Table 2": "tab:orbits",
    "Table 3": "tab:compare",
    "Table A1": "tab:errors",
    "Table A2": "tab:tests",
    "Table A3": "tab:assumptions",
    "Fig. 1": "fig:overview",
    "Fig. 2": "fig:tests",
    "Fig. 3": "fig:masses",
    "Fig. 4": "fig:confirmed",
    "Fig. 5": "fig:new",
    "Fig. 6": "fig:weak",
    "Fig. A1": "fig:residuals",
}
SEC = {"3.1": "sec:gaia", "4.3": "sec:mass", "4.4": "sec:tests", "5.1": "sec:confirmed", "5.2": "sec:new"}


def mth(x):
    return "".join(GREEK.get(c, c).replace("−", "-") + (" " if c in GREEK else "") for c in x).strip()


def sub(x):
    return r"\mathrm{%s}" % x if x.isalpha() and x.isascii() else mth(x)


def inline(s):
    s = re.sub(r"\s+", " ", html.unescape(s.replace("&amp;", "\ue002").replace("&lt;", "\ue003"))).strip()
    s = re.sub(
        r'<a [^>]*?href="([^"]+)"[^>]*>(.*?)</a>',
        lambda m: raw(r"\href{%s}{" % m[1].replace("%", r"\%").replace("#", r"\#")) + m[2] + raw("}"),
        s,
    )
    s = re.sub(r"El-Badry et al\. \(2026a\)", lambda m: raw(r"\citet{EB26a}"), s)
    s = re.sub(r"<i>Gaia</i> Collaboration \(2026b\)", lambda m: raw(r"\citet{GaiaBH}"), s)
    s = re.sub(r"Guillochon \(2026a,b\)", lambda m: raw(r"\citet{G43,G47}"), s)
    s = s.replace("(Romani et al. 2026)", "(" + raw(r"\citealt{Romani26}") + ")")
    s = re.sub(
        r"\b(Table|Fig\.) (A?\d)\b",
        lambda m: m[1] + "~".replace("~", "\u00a0") + raw(r"\ref{%s}" % LAB[m[1] + " " + m[2]]),
        s,
    )
    s = re.sub(r"\bSection (\d\.\d)", lambda m: "Section\u00a0" + raw(r"\ref{%s}" % SEC[m[1]]), s)
    num = r"([\d.]+)"
    s = re.sub(
        num + r'<span class="pm"><sup>\+' + num + r"</sup><sub>−" + num + r"</sub></span>",
        lambda m: raw("$%s^{+%s}_{-%s}$" % (m[1], m[2], m[3])),
        s,
    )
    s = re.sub(num + "\u2009±\u2009" + num, lambda m: raw(r"$%s\pm%s$" % (m[1], m[2])), s)
    s = (
        s.replace("|Δ<i>v</i>|", raw(r"$|\Delta v|$"))
        .replace("ln <i>P</i>", raw(r"$\ln P$"))
        .replace("1/<i>P</i>", raw("$1/P$"))
        .replace("<i>M</i><sub>⊙</sub>", raw(r"\Msun{}"))
        .replace("χ²<sub>ν</sub>", raw(r"$\chi^2_\nu$"))
        .replace("Δχ²", raw(r"$\Delta\chi^2$"))
        .replace("χ²", raw(r"$\chi^2$"))
    )
    s = re.sub(
        r"<i>([A-Za-zϖψμλαδ])</i>(?:<sub>([^<]+)</sub>)?(?:<sup>([^<]+)</sup>)?(?: = ([\d.]+))?",
        lambda m: raw(
            "$%s%s%s%s$"
            % (
                mth(m[1]),
                "_{%s}" % sub(m[2]) if m[2] else "",
                "^{%s}" % mth(m[3]) if m[3] else "",
                "=" + m[4] if m[4] else "",
            )
        ),
        s,
    )
    s = re.sub(r"([\d.]+) ± ([\d.]+)", lambda m: raw(r"$%s\pm%s$" % (m[1], m[2])), s)
    s = re.sub(r"TYC (\d+-\d+-\d)", lambda m: raw(r"\mbox{TYC %s}" % m[1]), s)
    s = re.sub(r"(km|mas) (s|yr)<sup>−1</sup>", lambda m: m[1] + raw(r"\,") + m[2] + raw("$^{-1}$"), s)
    s = re.sub(r"<sup>([^<]+)</sup>", lambda m: raw("$^{%s}$" % mth(m[1])), s)
    for tag, cmd in (("i", r"\textit{"), ("b", r"\textbf{"), ("code", r"\texttt{")):
        s = re.sub(r"<%s>" % tag, lambda m: raw(cmd), s).replace("</%s>" % tag, raw("}"))
    assert "<" not in s, s[max(0, s.index("<") - 60) : s.index("<") + 60]
    s = re.sub(r"([%#_$&{}])", r"\\\1", s).replace("\ue002", r"\&").replace("\ue003", "$<$")
    s = "".join(CH.get(c, c) for c in s)
    s = s.replace("et al. ", r"et~al.\ ")
    s = "".join(
        ACC[d[1]] + "{%s}" % d[0] if not c.isascii() and len(d := unicodedata.normalize("NFD", c)) == 2 else c
        for c in s
    )
    return fill(s)


# ---------- citations, tables and figures in place of the HTML ones
used = ns["used"]


def cite(cmd, *k):
    used.update(k)
    return raw(r"\%s{%s}" % (cmd, ",".join(k)))


ns["a_"] = lambda k, inner: cite("citeyear", k)
ns["t"] = lambda k: cite("citet", k)
ALL = ["S" + s for s in ns["let"]] + ["U4384"]
ns["p"] = lambda *k: cite("citealt", *(ALL if k == ("SK",) else k))
ns["g"] = ns["s"] = ns["p"]
cells = lambda r: [
    (dict(re.findall(r"(colspan|rowspan)=['\"](\d)['\"]", a)), x)
    for _, a, x in re.findall(r"<(t[dh])([^>]*)>(.*?)</\1>", r, re.S)
]


def table(cap, head, rows, n, cls="", note="", foot=True):
    H = [cells(r) for r in re.findall(r"<tr[^>]*>(.*?)</tr>", head, re.S)]
    B = [cells(re.search(r"<tr[^>]*>(.*?)</tr>", r, re.S)[1]) for r in rows]
    nc = len(B[0])
    assert all(len(b) == nc for b in B)
    al = (
        "c" * (nc - 1)
        if n != "A1"
        else "cccccc>{\\raggedright\\arraybackslash}p{62mm}>{\\raggedright\\arraybackslash}p{21mm}"
    )
    spl = lambda x: re.split(r"<br>", x)
    L, rule = [], ""
    if len(H) == 1:
        k = max(len(spl(x)) for _, x in H[0])
        G = [[""] * (k - len(spl(x))) + spl(x) for _, x in H[0]]
        L = [" & ".join(inline(g[i]) for g in G) for i in range(k)]
    else:
        up = max(len(spl(x)) for a, x in H[0] if "colspan" in a)
        low = iter(H[1])
        top = [[] for _ in range(up)]
        bot = []
        c = 1
        for a, x in H[0]:
            if "colspan" in a:
                m = int(a["colspan"])
                [top[i].append(r"\multicolumn{%d}{c}{%s}" % (m, inline(y))) for i, y in enumerate(spl(x))]
                bot += [inline(next(low)[1]) for _ in range(m)]
                rule += r"\cmidrule(lr){%d-%d}" % (c, c + m - 1)
                c += m
            else:
                y = [""] * (up + 1 - len(spl(x))) + spl(x)
                [top[i].append(inline(y[i])) for i in range(up)]
                bot.append(inline(y[-1]))
                c += 1
        L = [" & ".join(t) for t in top] + [" & ".join(bot)]
    hd = " \\\\\n".join(L[:-1]) + (" \\\\" + rule + "\n" if len(L) > 1 else "") + L[-1] + " \\\\"
    bold = lambda x: re.sub(r"<b>(.*?)</b>", lambda m: raw(r"{\boldmath") + m[1] + raw("}"), x)
    bd = "\n".join(" & ".join(inline(bold(x)) for _, x in b) + r" \\" for b in B)
    size = (
        r"\scriptsize\setlength{\tabcolsep}{2pt}"
        if n in (1, "A1")
        else r"\footnotesize\setlength{\tabcolsep}{%spt}" % (2 if n == 3 else 3)
    )
    stretch = "1.35" if n == 2 else "1.1"
    return raw(
        (
            "\\begin{table*}[%s]\n\\caption{%s}\\label{%s}\n%s\\renewcommand{\\arraystretch}{%s}\n\\begin{tabular*}{\\linewidth}{@{\\extracolsep{\\fill}}l%s@{}}\n\\toprule\n%s\n\\midrule\n%s\n\\bottomrule\n\\end{tabular*}\n%s\\end{table*}"
            % (
                "!ht" if str(n)[0] == "A" else "t",
                inline(cap),
                LAB["Table %s" % n],
                size,
                stretch,
                al,
                hd,
                bd,
                "\\tablenote{%s}\n" % inline(note) if note else "",
            )
        )
    )


def figure(f, cls, cap):
    star = "" if cls == "one" else "*"
    assert (O / "figures" / (f + ".pdf")).exists() and "fig:" + f in LAB.values(), f
    return raw(
        "\\begin{figure%s}[%s]\n\\centering\n\\includegraphics[width=%s\\%swidth]{figures/%s.pdf}\n\\caption{%s}\\label{fig:%s}\n\\end{figure%s}"
        % (star, "!ht" if f == "residuals" else "t", "", "text" if star else "column", f, inline(cap), f, star)
    )


ns["table"], ns["figure"] = table, figure
env = dict(ns)
T = (C / "text.html").read_text(encoding="utf8")

# ---------- passages set by hand
EQ = [
    r"""\begin{align}
\eta ={}& \left(\Delta\alpha^{*} + \mu_{\alpha}t + BX + GY\right)\sin\psi \nonumber\\
&+ \left(\Delta\delta + \mu_{\delta}t + AX + FY\right)\cos\psi + \varpi f_{\varpi},
\end{align}""",
    r"""\begin{equation}
f_{\mathrm{m}} = \left(\frac{a_0}{\varpi}\right)^{3}\frac{1}{P^{2}} = \frac{M_2^{3}}{\left(M_1+M_2\right)^{2}},
\end{equation}""",
]
h = "<i>X</i> = cos <i>E</i> − <i>e</i>, <i>Y</i> = (1 − <i>e</i><sup>2</sup>)<sup>1/2</sup> sin <i>E</i>"
assert T.count(h) == 1
T = T.replace(h, raw(r"$X=\cos E-e$, $Y=(1-e^2)^{1/2}\sin E$"))


def ev(m):
    v = "@@REFS@@" if m[1] == "references" else eval(m[1], env)
    return str(v() if callable(v) else v)


T = re.sub(r"\[\[(.+?)\]\]", ev, T, flags=re.S)
line = {}
for y in re.findall("^\ue000\\d+\ue001$", T, re.M):
    lb = re.search(r"\\label\{((?:tab|fig):\w+)\}", RAW[int(y[1:-1])])[1]
    line[lb] = y
    T = T.replace(y + "\n", "")


def after(text, *labs):
    """Floats go in where they are first mentioned; LaTeX moves them from there to the next page with room."""
    global T
    assert T.count(text) == 1, (T.count(text), text)
    k = T.index("</p>", T.index(text)) + 4
    T = T[:k] + "\n" + "\n".join(line.pop(x) for x in labs) + T[k:]


after("None of the eight stands out in the standard", "tab:stars")
after(
    "In every star an orbit removes the structure",
    "tab:orbits",
    "tab:compare",
    "fig:overview",
    "fig:tests",
    "fig:masses",
    "fig:confirmed",
    "fig:new",
    "fig:weak",
)
h = re.search(r"<h2>Appendix.*?</h2>", T)[0]
T = T.replace(
    h, h + "\n" + "\n".join(line.pop(x) for x in ("tab:errors", "tab:tests", "tab:assumptions", "fig:residuals"))
)
assert not line, line

# ---------- blocks
out, last, eq = [], 0, iter(EQ)
title = abstract = None
app = False
pat = re.compile(
    r'<h1>(?P<h1>.*?)</h1>|<h2(?P<nn> class="nn")?>(?P<h2>.*?)</h2>|<h3>(?P<h3>.*?)</h3>|<p class="author">(?P<au>.*?)</p>|<p class="orcid">(?P<oi>.*?)</p>|<p>(?P<p>.*?)</p>|<ol>(?P<ol>.*?)</ol>|<ul>(?P<ul>.*?)</ul>|<div class="eq">(?P<eq>.*?)</div>|<div class="abstract">(?P<ab>.*?)</div>|<div class="refs">(?P<rf>.*?)</div>|^(?P<fl>\ue000\d+\ue001)$',
    re.S | re.M,
)
for m in pat.finditer(T):
    gap = re.sub(r"</?(main|header)[^>]*>|\s", "", T[last : m.start()])
    assert not gap, gap[:80]
    last = m.end()
    g = m.groupdict()
    if g["h1"]:
        title = inline(g["h1"])
    elif g["ab"]:
        abstract = inline(g["ab"].replace("<b>Abstract.</b>", ""))
    elif g["oi"]:
        orcid = inline(g["oi"])
    elif g["h2"]:
        if g["h2"].startswith("Appendix"):
            out.append(
                "\\clearpage\n\\onecolumn\n\\appendix\n\\setcounter{table}{0}\\renewcommand{\\thetable}{A\\arabic{table}}\n\\setcounter{figure}{0}\\renewcommand{\\thefigure}{A\\arabic{figure}}\n\\section*{%s}"
                % inline(g["h2"])
            )
        elif g["nn"]:
            out.append(None if g["h2"] == "References" else "\\section*{%s}" % inline(g["h2"]))
        else:
            out.append("\\section{%s}" % inline(re.sub(r"^\d\. ", "", g["h2"])))
    elif g["h3"]:
        k, x = re.match(r"(\d\.\d)\. (.*)", g["h3"], re.S).groups()
        out.append("\\subsection{%s}%s" % (inline(x), "\\label{%s}" % SEC[k] if k in SEC else ""))
    elif g["eq"]:
        out[-1] = out[-1] + "\n" + next(eq)
        out.append("\ue005")
    elif g["p"]:
        x = inline(g["p"])
        if out[-1] == "\ue005":
            out.pop()
            out[-1] += "\n" + x
        else:
            out.append(x)
    elif g["ol"] or g["ul"]:
        e = "enumerate" if g["ol"] else "itemize"
        out.append(
            "\\begin{%s}\n%s\n\\end{%s}"
            % (e, "\n".join("\\item " + inline(x) for x in re.findall(r"<li>(.*?)</li>", g["ol"] or g["ul"], re.S)), e)
        )
    elif g["rf"]:
        LIST, LB = ns["LIST"], ns["LAB"]
        order = sorted(
            used, key=lambda k: re.sub(r"<[^>]+>", "", LIST[k][0]).lower().replace("ă", "a").replace("â", "a")
        )
        assert set(LIST) == used, set(LIST) ^ used
        it = lambda x: x.replace("Gaia Collaboration", "<i>Gaia</i> Collaboration")
        out.append(
            "\\begin{thebibliography}{%d}\n%s\n\\end{thebibliography}"
            % (
                len(order),
                "\n".join(
                    "\\bibitem[{%s}(%s)]{%s}\n%s"
                    % (
                        inline(it(LB[k][0].replace("&", "&amp;")).replace(" et al.", " et\u00a0al.")),
                        LB[k][1],
                        k,
                        inline(it(LIST[k][1])),
                    )
                    for k in order
                ),
            )
        )
    elif g["fl"]:
        out.append(fill(g["fl"]))
assert not re.sub(r"</?(main|header)[^>]*>|\s", "", T[last:])
body = "\n\n".join(x for x in out if x)


body = body.replace(
    "\\section*{Acknowledgements}\n", "\\section*{Acknowledgements}\n\\begingroup\\fontsize{7.6}{8.9}\\selectfont\n"
)
body = (
    body.replace("\\section*{References}", "\\par\\endgroup\n\\section*{References}")
    if "\\section*{References}" in body
    else body.replace("\\begin{thebibliography}", "\\par\\endgroup\n\\begin{thebibliography}")
)
short = "Long-period binaries with dark companions in \\textit{Gaia} DR4"
pre = r"""% Long-period astrometric binaries with dark companions in Gaia DR4
% Compile with pdfLaTeX (three runs); the references are inside this file, so BibTeX is not needed.
\documentclass[10pt,twocolumn]{article}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage[a4paper,left=15.5mm,right=15.5mm,top=20mm,bottom=20mm,columnsep=6.5mm,headsep=5mm]{geometry}
\usepackage{amsmath}
\usepackage{newtxtext,newtxmath}
\usepackage{microtype}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{array}
\usepackage{enumitem}
\usepackage{placeins}
\usepackage[font=small,labelfont=bf,labelsep=period,justification=justified,singlelinecheck=false]{caption}
\captionsetup[table]{skip=5pt}
\usepackage{titlesec}
\usepackage{fancyhdr}
\usepackage[authoryear,round]{natbib}
\usepackage{xcolor}
\definecolor{link}{RGB}{27,79,156}
\usepackage[colorlinks,allcolors=link]{hyperref}
\hypersetup{pdftitle={Long-period astrometric binaries with dark companions in Gaia DR4},pdfauthor={Tharindu Jayasinghe}}

\bibpunct{(}{)}{;}{a}{}{,}
\setlength{\bibsep}{0pt plus 0.3pt}\setlength{\bibhang}{3.5mm}
\renewcommand{\bibfont}{\footnotesize\raggedright}
\renewcommand{\figurename}{Fig.}
\newcommand{\Msun}{\ensuremath{M_{\odot}}}
\newcommand{\tablenote}[1]{\par\vspace{2pt}\begin{minipage}{\linewidth}\footnotesize #1\end{minipage}}
\titleformat{\section}{\normalfont\large\bfseries\raggedright}{\thesection.}{0.5em}{}
\titleformat{\subsection}{\normalfont\normalsize\itshape\raggedright}{\thesubsection.}{0.5em}{}
\titlespacing*{\section}{0pt}{10pt plus 2pt minus 2pt}{4pt}
\titlespacing*{\subsection}{0pt}{8pt plus 2pt minus 2pt}{3pt}
\setlist{leftmargin=*,itemsep=1pt,topsep=3pt,parsep=0pt}
\setlength{\parindent}{4mm}
\pagestyle{fancy}\fancyhf{}\renewcommand{\headrulewidth}{0pt}
\fancyhead[L]{\footnotesize\itshape T.~Jayasinghe: @@SHORT@@}\fancyfoot[C]{\small\thepage}
\renewcommand{\topfraction}{0.95}\renewcommand{\dbltopfraction}{0.95}\renewcommand{\textfraction}{0.05}
\renewcommand{\floatpagefraction}{0.75}\renewcommand{\dblfloatpagefraction}{0.75}
\setcounter{topnumber}{3}\setcounter{dbltopnumber}{3}\setcounter{totalnumber}{4}
\emergencystretch=1.5em
\makeatletter\setlength{\@fptop}{0pt}\setlength{\@dblfptop}{0pt}\makeatother
\raggedbottom

\begin{document}
\twocolumn[{%
\begin{center}
{\LARGE\bfseries @@TITLE@@\par}
\vspace{4mm}
{\large Tharindu Jayasinghe\par}
\vspace{1mm}
{\small @@ORCID@@\par}
\end{center}
\vspace{1mm}
\begin{center}
\begin{minipage}{0.88\textwidth}
\small\hrule\vspace{2mm}
\noindent\textbf{Abstract.} @@ABSTRACT@@\par
\vspace{2mm}\hrule
\end{minipage}
\end{center}
\vspace{4mm}
}]
\thispagestyle{plain}

"""
for k, v in (
    ("SHORT", short.replace(r"\textit{Gaia}", r"{\upshape Gaia}")),
    ("TITLE", title),
    ("ORCID", orcid),
    ("ABSTRACT", abstract),
):
    pre = pre.replace("@@%s@@" % k, v)
tex = pre + body + "\n\n\\end{document}\n"
bad = sorted({c for c in tex if ord(c) > 126})
assert not bad, bad
tex = re.sub(  # Skydex citation keys
    r"(\\cite\w*|\\bibitem\[\{.*?\}\(\w+\)\])\{([\w,]+)\}",
    lambda x: x[1] + "{" + ",".join(ns["KEY"].get(k, k) for k in x[2].split(",")) + "}",
    tex,
)
assert "@@" not in tex and "[[" not in tex and not re.search(r"\bnan\b", tex)
(O / "main.tex").write_text(tex, encoding="ascii", newline="\n")
print(
    "main.tex: %d kB, %d references, %d figures"
    % (len(tex) // 1024, len(used), len(list((O / "figures").glob("*.pdf"))))
)
