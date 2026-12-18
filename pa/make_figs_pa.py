"""PA figures and tables from an analysis file (analyze_pa.py output).
Usage: python3 make_figs_pa.py results/<phase>_all_analysis.json <out_dir>
Fig. 1  hit rate vs A/A_min (median over units, L = 512): tuned SA, neal default, SB (descriptive); exchange SA as a
        reference line; audited rules marked at their median location. Panels: synthetic | Taiwan.
Fig. 2  feasibility and rank of feasible outputs (neal default) vs A/A_min; small multiples, one measure per row.
Table I audit table (markdown + LaTeX); Table II temperature ablation (markdown).
Colours are distinguished also by marker shape, line style and direct labels.
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42   # TrueType fonts in the PDF (IEEE PDF requirements)
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

A = json.load(open(sys.argv[1]))
OUT = sys.argv[2]
os.makedirs(OUT, exist_ok=True)
D = A["descriptive"]
GRID = [0.5, 0.9, 1.02, 1.1, 1.2, 1.35, 1.5, 1.75, 2, 3, 4, 8, 16, 64, 256]
BLUE, ORANGE, AQUA, INK, MUTED, GRIDC = "#257de0", "#f47230", "#00b894", "#1f2328", "#6e7781", "#e6e8eb"
SRC = (("synth", "Synthetic"), ("real", "Taiwan stocks"))
RULES = ("H1", "H3", "H3b", "H4", "H5", "H6", "H7", "H8", "H9", "H10")
SOURCE = {"H1": "Mancilla et al. (neal baseline)", "H3": "row-sum bound L (sufficient)", "H3b": "0.1 L (NCCU project)",
          "H4": "c x max coeff (calibrated)", "H5": "Monte Carlo bound (Lu et al.)", "H6": "double until 90% feasible",
          "H7": "Gomez Cadavid et al. Eq. A3", "H8": "Verma & Lewis", "H9": "MOC (Ayodele)", "H10": "Qiskit default"}
plt.rcParams.update({"font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False, "font.family": "DejaVu Sans"})


def series(d, reg, key="p"):
    return [d[reg].get(f"r{g:g}", {}).get(key) for g in GRID]


def clean(y):
    return [np.nan if v is None else v for v in y]


# ---------------------------------------------------------------- Fig. 1
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), sharey=True)
for ax, (src, title) in zip(axes, SRC):
    d = D[src]
    for reg, lab, col, mk, ls in (("S1", "SA, tuned per A", BLUE, "o", "-"), ("S3", "neal default", ORANGE, "s", "-"),
                                  ("S4", "SB (descriptive)", AQUA, "^", "--")):
        y = clean(series(d, reg))
        ax.plot(GRID, y, ls, color=col, marker=mk, ms=3.5, lw=1.4, label=lab)
    s2 = d["S2"]["512"]
    ax.axhline(s2, color=MUTED, lw=1, ls=":")
    ax.text(GRID[-1], s2 - 0.04, "exchange SA (no penalty)", ha="right", va="top", fontsize=6.5, color=MUTED)
    for h in RULES:
        loc = d["location"][h]["median"]
        if loc is None or not np.isfinite(loc):
            continue
        ax.axvline(loc, color=GRIDC, lw=0.8, zorder=0)
        if h in ("H1", "H3b", "H8", "H10"):
            ax.text(loc, 1.02, h, rotation=90, ha="center", va="bottom", fontsize=6, color=MUTED)
    ax.axvspan(1, 2, color="#f2f4f6", zorder=-1, lw=0)
    ax.set_xscale("log")
    ax.set_title(title, fontsize=8.5, color=INK, pad=14)
    ax.set_xlabel(r"grid multiplier $A/A_{\min}$ (log scale)")
    ax.set_ylim(0, 1.0)
    ax.grid(axis="y", color=GRIDC, lw=0.6)
axes[0].set_ylabel("hit rate (median over units)")
axes[0].legend(frameon=False, fontsize=6.5, loc="center right")
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(OUT, f"fig1_hit_rate.{ext}"), dpi=200)
plt.close(fig)

# ---------------------------------------------------------------- Fig. 2
fig, axes = plt.subplots(2, 1, figsize=(3.4, 3.4), sharex=True)
for (src, title), col, mk in zip(SRC, (BLUE, ORANGE), ("o", "s")):
    d = D[src]
    axes[0].plot(GRID, clean(series(d, "S3", "feas")), color=col, marker=mk, ms=3, lw=1.4, label=title)
    axes[1].plot(GRID, clean(series(d, "S3", "rank")), color=col, marker=mk, ms=3, lw=1.4, label=title)
axes[1].axhline(0.5, color=MUTED, lw=1, ls=":")
axes[1].text(GRID[0], 0.52, "random feasible portfolio", fontsize=6.5, color=MUTED, va="bottom")
axes[0].set_ylabel("feasible outputs")
axes[1].set_ylabel("rank of feasible\noutputs (0 = best)")
axes[0].set_ylim(0, 1.05)
axes[1].set_ylim(0, 0.6)
for ax in axes:
    ax.set_xscale("log")
    ax.grid(axis="y", color=GRIDC, lw=0.6)
    ax.axvspan(1, 2, color="#f2f4f6", zorder=-1, lw=0)
axes[1].set_xlabel(r"grid multiplier $A/A_{\min}$ (neal default, log scale)")
axes[0].legend(frameon=False, fontsize=6.5, loc="lower right")
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(OUT, f"fig2_feasible_but_random.{ext}"), dpi=200)
plt.close(fig)

# ---------------------------------------------------------------- Table I
def f(x, nd=1):
    return "n/a" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{nd}f}"


md = ["| Rule | Source | Synthetic A/A_min median [min, max] | Synthetic A/σ_F | neal cost ratio | feasible | rank | Taiwan A/A_min median | Taiwan cost ratio |",
      "|---|---|---|---|---|---|---|---|---|"]
tex = [r"\begin{tabular}{lrrrrr}", r"\toprule", r"Rule & $A/A_{\min}$ & $A/\sigma_F$ & cost & feas. & rank \\", r"\midrule"]
for h in RULES:
    s, r = D["synth"], D["real"]
    loc, sig = s["location"][h], s["second_ruler"]["rules_over_sig"].get(h)
    c, fe, rk = s["S3"][h]["cost"], s["S3"][h]["feas"], s["S3"][h]["rank"]
    md.append(f"| {h} | {SOURCE[h]} | {f(loc['median'], 2)} [{f(loc['lo'], 2)}, {f(loc['hi'], 2)}] | {f(sig)} | {f(c)} | {f(fe, 2)} | {f(rk, 3)} | "
              f"{f(r['location'][h]['median'], 2)} | {f(r['S3'][h]['cost'])} |")
    tex.append(f"{h} & {f(loc['median'], 1)} & {f(sig)} & {f(c)} & {f(fe, 2)} & {f(rk, 2)} \\\\")
tex += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(OUT, "table1_audit.md"), "w").write("\n".join(md) + "\n")
open(os.path.join(OUT, "table1_audit.tex"), "w").write("\n".join(tex) + "\n")

# ---------------------------------------------------------------- Table II temperature ablation
md = ["| Data | Schedule | best A: hit | best A: rank | H1: hit | H1: feasible | H1: rank | H1 cost ratio [95% CI] |", "|---|---|---|---|---|---|---|---|"]
for src, title in SRC:
    for arm, row in D[src]["temperature_2x2"].items():
        b, h = row["best"], row["H1"]
        ci = row["H1_cost"]
        cis = "n/a" if ci is None else f"{ci[0]:.1f} [{ci[1]:.1f}, {ci[2]:.1f}]"
        md.append(f"| {title} | {arm} | {f(b['p'], 2)} | {f(b['rank'], 3)} | {f(h['p'], 2)} | {f(h['feas'], 2)} | {f(h['rank'], 3)} | {cis} |")
open(os.path.join(OUT, "table2_temperature.md"), "w").write("\n".join(md) + "\n")
print("wrote", sorted(os.listdir(OUT)))
