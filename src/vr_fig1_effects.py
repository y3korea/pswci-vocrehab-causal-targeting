"""
vr_fig1_effects.py — main-text Fig. 1 (grayscale) from the aggregated key numbers (OUT_DIR/tables/key_numbers.csv).

What the figure shows. "Fig. 1. Effects of vocational-rehabilitation use on employment at wave 2": a forest plot, one
JKSCI column wide, of the average-effect estimates in percentage points (pp). Ten rows: the unadjusted difference; ATE
(primary), ATT and ATO from AIPW with stacked learners; the survey-weighted ATE; the ATE with entropy-balancing weights;
ATE + L (L, separation from the injury employer before the service-flag extraction); the ATE in grades 1-12; and, below
the dashed line, the unweighted and the survey-weighted ATE among all workers. Markers: cohort 2 (filled circle),
cohort 3 (open square) and, in six rows, the inverse-variance pooled estimate (grey diamond). Thin bar: 95% CI (the
printed interval); thick bar: 90% CI (the TOST interval); shaded band: the +/-5 pp equivalence margin.

Values drawn. The 26 estimates of Supplement Table S6, rows 1-10 (ten for cohort 2, ten for cohort 3, six pooled), with
their 95% CIs, read from key_numbers.csv, which src/vr_report.py writes; nothing is estimated here. Two consistency
checks stop the script with a ValueError: (1) every plotted 95% CI must be symmetric, so that the 90% CI is the estimate
+/- z(0.95)/z(0.975) (0.839) x the 95% half-width; (2) for the six estimates with a TOST (the ATE in cohort 2, in
cohort 3 and pooled; the pooled entropy-balancing, ATE + L and grades 1-12 estimates) the 90% limits of the TOST are
drawn, and they must agree with that formula within 0.001 pp.

In the manuscript since 2026-10-19, when the figure replaced the effects table of the condensed main text (then Table 1);
the values of that table, its TOST p-values, definitions and list of post hoc analyses moved to Supplement Table S6. The
figure is unchanged in the first revision (2026-11-13 to 2026-11-15). The docstring of vr_figures.py ("the main text has
no figure") describes the condensed manuscript of 2026-10-16/17 to 2026-10-19; vr_figures.py still writes the nine
supplementary figures.

Ported on 2026-11-15 from the paper folder's 05_results/manuscript_build/make_main_fig1.py (outside this repository;
written on 2026-10-19 by generative AI, Anthropic Claude Opus 5.5; ported by generative AI, Anthropic Claude Fable 5.2,
and checked with Anthropic Claude Opus 5.5) with the drawing unchanged: same keys, sizes, grey levels and layout.
Differences from that script: the input and output folders follow OUT_DIR like the other modules; the table is read
when the function is called; the drawing is a function that starts from matplotlib's rc-file defaults and restores the
caller's settings; the two checks raise ValueError where the script used assert; a missing table or key ends the
script with a one-line message; the final printed line differs. Test of 2026-11-15 on the saved table of the reported results (macOS arm64, Python 3.13.6,
matplotlib 3.10.8 as in requirements.txt, Pillow 12.2.0): the PNG is byte-identical (md5) to the paper folder's
05_results/figures/fig1_effects.png and to the image stored in the manuscript files of the first revision; the PDF
differs from the paper folder's only in its CreationDate; and the same drawing saved at 600 dpi (module constant DPI set
to 600) has, after dropping its opaque alpha channel, exactly the pixels of the separate figure file submitted with the
manuscript (1877 x 1653 px, RGB). No number changed. On another platform or with another Pillow build the PNG bytes can
differ.

Size: 79.5 mm x 70 mm (22,530 HWPUNIT, the JKSCI column width of the manuscript builder), so the 7-pt labels print at
their size. The figure is saved at exactly this size (no bbox_inches="tight", unlike vr_figures.save): 938 x 826 px.

Run from the repository root, after src/vr_report.py:
    OUT_DIR=./outputs python src/vr_fig1_effects.py
Writes OUT_DIR/figures/fig1_effects.png (300 dpi) and fig1_effects.pdf and prints the 26 plotted values.
"""
from __future__ import annotations

import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

OUT = os.environ.get("OUT_DIR", "outputs")
TAB = os.path.join(OUT, "tables"); FIG = os.path.join(OUT, "figures")
DPI = 300
# rcParams of the paper folder's script, applied on top of matplotlib's defaults inside fig1_effects() only
RC = {"font.family": "DejaVu Sans", "font.size": 7, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
      "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 0,
      "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42}
CM = 1 / 2.54
WIDTH_CM = 22530 / 283.465 / 10      # 22,530 HWPUNIT = 79.5 mm, the JKSCI column width
HEIGHT_CM = 7.0
MARGIN = 5.0                         # equivalence margin (pp)
Z = 1.6448536269514722 / 1.959963984540054   # z(0.95) / z(0.975): 90% half-width / 95% half-width


def eff(c, method, est, pop="graded"):
    """Key prefix of a row of t2_effects.csv (employment at wave 2) in key_numbers.csv."""
    return f"eff/{c}/{pop}/employed_w2/{method}/{est}"


def sens(c, label):
    """Key prefix of a row of t_sensitivity.csv in key_numbers.csv."""
    return f"sens/{c}/{label}"


L_LAB = {2: "+ left injury employer before April 2018", 3: "+ left injury employer before April 2023"}
G_LAB = "Grades 1-12 only (statutory training eligibility)"
# (label, cohort-2 key, cohort-3 key, pooled key or None, TOST 90% prefixes {column: prefix}); the rows and their order
# are those of Supplement Table S6, rows 1-10
ROWS = [
    ("Unadjusted", eff(2, "Unadjusted", "ATE"), eff(3, "Unadjusted", "ATE"), None, {}),
    ("ATE (primary)", eff(2, "AIPW (stacked)", "ATE"), eff(3, "AIPW (stacked)", "ATE"), "R/pooled/ATE",
     {0: "R/c2/graded/tost_ate", 1: "R/c3/graded/tost_ate", 2: "R/pooled/ATE_tost"}),
    ("ATT", eff(2, "AIPW (stacked)", "ATT"), eff(3, "AIPW (stacked)", "ATT"), "R/pooled/ATT", {}),
    ("ATO", eff(2, "AIPW (stacked)", "ATO"), eff(3, "AIPW (stacked)", "ATO"), "R/pooled/ATO", {}),
    ("ATE, survey-weighted", eff(2, "AIPW (stacked), survey-weighted", "ATE"),
     eff(3, "AIPW (stacked), survey-weighted", "ATE"), None, {}),
    ("ATE, entropy balancing", "R/c2/graded/entropy_balance", "R/c3/graded/entropy_balance", "R/pooled/ATE_eb",
     {2: "R/pooled/ATE_eb_tost"}),
    ("ATE + L", sens(2, L_LAB[2]), sens(3, L_LAB[3]), "R/pooled/ATE_L", {2: "R/pooled/ATE_L_tost"}),
    ("ATE, grades 1-12", sens(2, G_LAB), sens(3, G_LAB), "R/pooled/grade1_12", {2: "R/pooled/grade1_12_tost"}),
    ("All workers: ATE", eff(2, "AIPW (stacked)", "ATE", pop="all"), eff(3, "AIPW (stacked)", "ATE", pop="all"), None, {}),
    ("All workers: ATE,\nsurvey-weighted", eff(2, "AIPW (stacked), survey-weighted", "ATE", pop="all"),
     eff(3, "AIPW (stacked), survey-weighted", "ATE", pop="all"), None, {}),
]
N_GRADED = 8   # rows above the separator: workers with a disability grade
# marker, face colour, edge colour and legend label of the three columns
STY = [("o", "black", "black", "Cohort 2"), ("s", "white", "black", "Cohort 3"), ("D", "0.62", "0.2", "Pooled")]
XTICKS = [-20, -15, -10, -5, 0, 5, 10]


def key_numbers():
    """key -> value (text) of key_numbers.csv, read with the csv module as in the paper folder's script."""
    with open(os.path.join(TAB, "key_numbers.csv"), encoding="utf-8", newline="") as fh:
        return {r["key"]: r["value"] for r in csv.DictReader(fh)}


def estimate(K, prefix, tost=None):
    """Estimate, 95% CI and 90% CI in pp (key_numbers.csv stores fractions), after the two consistency checks."""
    est, lo, hi = (100 * float(K[f"{prefix}/{s}"]) for s in ("est", "lo", "hi"))
    if not abs((hi - est) - (est - lo)) < 1e-6 * max(1.0, hi - lo):
        raise ValueError(f"asymmetric 95% CI: {prefix}: {est} ({lo}, {hi})")
    lo90, hi90 = est - Z * (est - lo), est + Z * (hi - est)
    if tost:
        t_lo, t_hi = 100 * float(K[f"{tost}/lo90"]), 100 * float(K[f"{tost}/hi90"])
        if not (abs(t_lo - lo90) < 1e-3 and abs(t_hi - hi90) < 1e-3):
            raise ValueError(f"TOST 90% CI differs: {tost}: ({t_lo}, {t_hi}); 90% CI from the 95% CI of {prefix}: "
                             f"({lo90}, {hi90})")
        lo90, hi90 = t_lo, t_hi
    return est, lo, hi, lo90, hi90


def fig1_effects():
    """Draw and save Fig. 1; returns the plotted values as (row, column, key prefix, est, lo, hi, lo90, hi90) in pp."""
    K = key_numbers()
    trace = []
    # the figure must neither depend on rcParams set earlier in the same interpreter (vr_figures.py sets other font
    # sizes) nor change them: start from the defaults that matplotlib loaded, add RC, restore everything on exit
    with plt.rc_context():
        matplotlib.rc_file_defaults()
        plt.rcParams.update(RC)
        fig, ax = plt.subplots(figsize=(WIDTH_CM * CM, HEIGHT_CM * CM))
        ax.axvspan(-MARGIN, MARGIN, color="0.9", lw=0, zorder=0)
        ax.axvline(0, color="0.35", lw=0.6, zorder=1)
        ys = []
        for i, (lab, k2, k3, kp, tost) in enumerate(ROWS):
            y = len(ROWS) - 1 - i + (0.0 if i < N_GRADED else -0.5)
            ys.append(y)
            for col, key in enumerate((k2, k3, kp)):
                if key is None:
                    continue
                est, lo, hi, lo90, hi90 = estimate(K, key, tost.get(col))
                yy = y + (0.24 - 0.24 * col if kp else 0.12 - 0.24 * col)   # rows without a pooled estimate: centred pair
                mk, fc, ec, _ = STY[col]
                ax.plot([lo, hi], [yy, yy], color="black", lw=0.6, solid_capstyle="butt", zorder=2)
                ax.plot([lo90, hi90], [yy, yy], color="0.3", lw=1.9, solid_capstyle="butt", zorder=3)
                ax.plot(est, yy, mk, ms=3.6 if mk != "D" else 3.3, mfc=fc, mec=ec, mew=0.7, zorder=4)
                trace.append((lab.replace("\n", " "), STY[col][3], key, est, lo, hi, lo90, hi90))
        sep = (ys[N_GRADED - 1] + ys[N_GRADED]) / 2
        ax.axhline(sep, color="0.45", lw=0.5, ls=(0, (2, 1.5)))
        ax.set_yticks(ys)
        ax.set_yticklabels([r[0] for r in ROWS])
        ax.set_ylim(min(ys) - 0.6, max(ys) + 0.6)
        ax.set_xlim(-20, 12)
        ax.set_xticks(XTICKS)
        ax.set_xticklabels([str(v).replace("-", "\u2212") for v in XTICKS])   # typographic minus sign
        ax.set_xlabel("Effect on employment at wave 2 (pp)")
        ax.tick_params(axis="y", length=0, pad=2)
        hand = [Line2D([], [], marker=m, ls="", mfc=fc, mec=ec, mew=0.7, ms=3.6, label=lb) for m, fc, ec, lb in STY]
        fig.legend(handles=hand, loc="upper center", bbox_to_anchor=(0.62, 1.0), ncol=3, frameon=False, fontsize=6.6,
                   handletextpad=0.2, columnspacing=1.0, borderaxespad=0.2)
        bars = [Line2D([], [], color="0.3", lw=1.9, label="90% CI"), Line2D([], [], color="black", lw=0.6, label="95% CI")]
        ax.legend(handles=bars, loc="lower right", frameon=False, fontsize=6.3, handlelength=1.4, handletextpad=0.4,
                  borderaxespad=0.2, labelspacing=0.3)
        fig.tight_layout(pad=0.25, rect=(0, 0, 1, 0.945))   # top strip kept for the cohort legend
        os.makedirs(FIG, exist_ok=True)
        for ext in ("png", "pdf"):
            fig.savefig(os.path.join(FIG, f"fig1_effects.{ext}"), dpi=DPI)   # exact size: no bbox_inches="tight"
        plt.close(fig)
    return trace


if __name__ == "__main__":
    try:
        TRACE = fig1_effects()
    except FileNotFoundError as ex:
        raise SystemExit(f"fig1_effects not written: {ex} (run src/vr_report.py first)")
    except KeyError as ex:
        raise SystemExit(f"fig1_effects not written: key {ex} is not in key_numbers.csv")
    for t in TRACE:
        print("%-34s %-8s %6.1f (%5.1f, %5.1f)  90%%: (%5.1f, %5.1f)  %s" % (t[0], t[1], *t[3:], t[2]))
    print("fig1_effects written to", FIG, "-", len(TRACE), "estimates")
