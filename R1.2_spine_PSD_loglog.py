"""
Figures 2F, 2G, 4F and 4G on log-log axes.

PSD area is modelled as a power function of spine head area, so the fitted
line is straight on these axes and its slope is the scaling exponent, where
1 means PSD area grows in proportion to spine head area. Exponents and
confidence intervals come from a linear mixed-effects model on log-transformed
values, with a random intercept per neuron and culture as a fixed block.

Density contours enclose 50 % and 90 % of the probability mass, computed in
log space. Axes are common to all four panels.


The dashed black curve on each marginal is the comparison condition named in REF,
overlaid for direct comparison as in the previous version of these panels.
"""
import os
import sys
import warnings; warnings.filterwarnings("ignore")
import openpyxl, numpy as np, pandas as pd
from scipy import stats
import statsmodels.formula.api as smf
import matplotlib; matplotlib.use("Agg")
matplotlib.rcParams["svg.fonttype"] = "none"
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["font.family"] = "sans-serif"
matplotlib.rcParams["font.sans-serif"] = ["Arial", "Helvetica", "DejaVu Sans"]
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.ticker import FixedLocator, FuncFormatter

# Source Data workbook: first command-line argument, else RIN1_SOURCE_DATA,
# else a file of this name next to the script.
SRC = (sys.argv[1] if len(sys.argv) > 1
       else os.environ.get("RIN1_SOURCE_DATA")
       or os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "RIN1_Source_Data_cleaned.xlsx"))
if not os.path.exists(SRC):
    raise SystemExit("Source Data workbook not found: %s\n"
                     "Pass its path as the first argument." % SRC)
COL = {"BL/6": "#0072B2", "RIN1-KO": "#D55E00",
       "KO+WT": "#009E73", "KO+E574A": "#CC79A7"}
LAB = {"BL/6": "C57BL/6", "RIN1-KO": "RIN1-KO",
       "KO+WT": "RIN1-KO + RIN1-WT", "KO+E574A": "RIN1-KO + RIN1-E574A"}

rec = []
wb = openpyxl.load_workbook(SRC, read_only=True, data_only=True)
for sh, m in (("Fig 2F-G", {"BL/6": "BL/6", "RIN1-KO": "RIN1-KO"}),
              ("Fig 4F-G", {"WT": "KO+WT", "E574A": "KO+E574A"})):
    rows = [list(r) for r in wb[sh].iter_rows(values_only=True)]
    hdr = [str(c).strip() if c is not None else "" for c in rows[4]]
    ci, cu, ni, xi, yi = [hdr.index(k) for k in
                          ("Condition", "Culture (n)", "Neuron ID", "X (spine)", "Y (PSD)")]
    for r in rows[5:]:
        if r[ci] is None:
            continue
        g = str(r[ci]).strip()
        if g in m and isinstance(r[xi], (int, float)) and isinstance(r[yi], (int, float)):
            rec.append((m[g], str(r[cu]), "%s_c%s_%s" % (m[g], r[cu], r[ni]),
                        float(r[xi]), float(r[yi])))
d = pd.DataFrame(rec, columns=["g", "cult", "neuron", "x", "y"])
d["lx"] = np.log(d.x); d["ly"] = np.log(d.y)

fit = {}
for g in COL:
    s = d[d.g == g]
    m = smf.mixedlm("ly ~ lx + C(cult)", s, groups=s.neuron).fit()
    lo, hi = m.conf_int().loc["lx"]
    b = m.params["lx"]
    c = s.ly.mean() - b * s.lx.mean()          # line through the data centroid
    fit[g] = dict(b=b, lo=lo, hi=hi, c=c,
                  sp=stats.spearmanr(s.x, s.y).statistic,
                  n=len(s), nn=s.neuron.nunique(), nc=s.cult.nunique())

XLIM = (d.x.min() * 0.82, d.x.max() * 1.18)
YLIM = (d.y.min() * 0.82, d.y.max() * 1.18)

TICKS = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0]
MINOR = [v * d for d in (0.01, 0.1, 1.0) for v in (1, 2, 3, 4, 5, 6, 7, 8, 9)]

# dashed comparison curve: C57BL/6 is the common reference on every panel;
# the BL/6 panel itself carries none, because it is the reference.
REF = {"BL/6": None, "RIN1-KO": "BL/6", "KO+WT": "BL/6", "KO+E574A": "BL/6"}

def panel(figure, cell, g, show_ylab):
    s = d[d.g == g]; c = COL[g]; f = fit[g]
    inner = cell.subgridspec(2, 2, width_ratios=[4, 1], height_ratios=[1, 4],
                             wspace=0.06, hspace=0.06)
    ax = figure.add_subplot(inner[1, 0])
    axt = figure.add_subplot(inner[0, 0], sharex=ax)
    axr = figure.add_subplot(inner[1, 1], sharey=ax)

    sc = ax.scatter(s.x, s.y, s=5, lw=0, color=c, alpha=0.38, zorder=2)
    sc.set_gid("%s_points" % g)

    gx, gy = np.mgrid[np.log(XLIM[0]):np.log(XLIM[1]):170j,
                      np.log(YLIM[0]):np.log(YLIM[1]):170j]
    k = stats.gaussian_kde(np.vstack([s.lx, s.ly]))
    z = k(np.vstack([gx.ravel(), gy.ravel()])).reshape(gx.shape)
    zs = np.sort(z.ravel())[::-1]; cum = np.cumsum(zs) / zs.sum()
    lv = sorted({zs[np.searchsorted(cum, p)] for p in (0.90, 0.50)})
    cs = ax.contour(np.exp(gx), np.exp(gy), z, levels=lv, colors=[c],
                    linewidths=[0.9, 1.5], zorder=3)
    cs.set_gid("%s_density_contours" % g)

    xx = np.array(XLIM)
    ln, = ax.plot(xx, np.exp(f["c"]) * xx ** f["b"], color="#111111", lw=1.4, zorder=4)
    ln.set_gid("%s_fit_line" % g)

    lines = [LAB[g],
             "exponent %.2f (%.2f to %.2f)" % (f["b"], f["lo"], f["hi"]),
             "Spearman r = %.3f" % f["sp"]]
    for i, t in enumerate(lines):
        o = ax.text(0.035, 0.965 - i * 0.065, t, transform=ax.transAxes,
                    va="top", ha="left", fontsize=7.4)
        o.set_gid("%s_label_%d" % (g, i))

    r = d[d.g == REF[g]] if REF[g] else None
    for a, vals, rvals, horiz in ((axt, s.lx, None if r is None else r.lx, True),
                                  (axr, s.ly, None if r is None else r.ly, False)):
        lim = np.log(XLIM) if horiz else np.log(YLIM)
        grid = np.linspace(*lim, 200); e = np.exp(grid)
        dens = stats.gaussian_kde(vals)(grid)
        rden = None if rvals is None else stats.gaussian_kde(rvals)(grid)
        top = dens.max() * 1.25 if rden is None else max(dens.max(), rden.max()) * 1.25
        if horiz:
            a.fill_between(e, 0, dens, color=c, alpha=0.3, lw=0)
            o1, = a.plot(e, dens, color=c, lw=1.0)
            o2 = None if rden is None else a.plot(e, rden, color="#111111", lw=1.2, ls=(0, (4, 2)))[0]
            a.set_ylim(0, top)
        else:
            a.fill_betweenx(e, 0, dens, color=c, alpha=0.3, lw=0)
            o1, = a.plot(dens, e, color=c, lw=1.0)
            o2 = None if rden is None else a.plot(rden, e, color="#111111", lw=1.2, ls=(0, (4, 2)))[0]
            a.set_xlim(0, top)
        o1.set_gid("%s_marginal_%s" % (g, "x" if horiz else "y"))
        if o2 is not None:
            o2.set_gid("%s_marginal_%s_reference" % (g, "x" if horiz else "y"))
        a.axis("off")

    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(*XLIM); ax.set_ylim(*YLIM)
    # Explicit ticks: matplotlib's LogLocator silently drops labels above the
    # first decade on a range this narrow, which left 0.2 and 0.5 unlabelled.
    fmt = FuncFormatter(lambda v, p: ("%g" % v))
    for axis, lim in ((ax.xaxis, XLIM), (ax.yaxis, YLIM)):
        major = [t for t in TICKS if lim[0] <= t <= lim[1]]
        axis.set_major_locator(FixedLocator(major))
        axis.set_major_formatter(fmt)
        axis.set_minor_locator(FixedLocator(
            [t for t in MINOR if lim[0] <= t <= lim[1] and t not in major]))
        axis.set_minor_formatter(FuncFormatter(lambda v, p: ""))
    ax.set_xlabel("Spine head area (µm²)", fontsize=8)
    if show_ylab:
        ax.set_ylabel("PSD area (µm²)", fontsize=8)
    else:
        ax.tick_params(labelleft=False)
    ax.tick_params(labelsize=7, length=2.5, width=0.7)
    for sp_ in ("top", "right"):
        ax.spines[sp_].set_visible(False)
    for sp_ in ("left", "bottom"):
        ax.spines[sp_].set_linewidth(0.7); ax.spines[sp_].set_color("#555555")

for name, groups in (("Fig2FG", ["BL/6", "RIN1-KO"]), ("Fig4FG", ["KO+WT", "KO+E574A"])):
    figure = plt.figure(figsize=(6.9, 3.5), dpi=300)
    gs = GridSpec(1, 2, figure=figure, wspace=0.17)
    for i, g in enumerate(groups):
        panel(figure, gs[0, i], g, i == 0)
    figure.savefig("RIN1_%s_loglog.svg" % name, bbox_inches="tight")
    figure.savefig("RIN1_%s_loglog.pdf" % name, bbox_inches="tight")
    figure.savefig("RIN1_%s_loglog.png" % name, bbox_inches="tight")
    plt.close(figure)

for g in ("BL/6", "RIN1-KO", "KO+WT", "KO+E574A"):
    f = fit[g]
    print("%-10s exponent %.3f (%.3f to %.3f)  a %.4f  Spearman %.3f  n %d/%d/%d"
          % (g, f["b"], f["lo"], f["hi"], np.exp(f["c"]), f["sp"], f["n"], f["nn"], f["nc"]))
