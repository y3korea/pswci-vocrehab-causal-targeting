"""
vr_figures.py (version 3) — grayscale-safe figures from aggregated outputs (OUT_DIR/tables).
Since the condensation of the manuscript to the JKSCI page limit (2026-10-16/17) the main text has no figure; every
figure is supplementary, numbered by first citation in the condensed main text:
S1 participant flow, S2 propensity distributions, S3 assumed causal structure (former Fig. 1b), S4 evaluation pipeline
(former Fig. 1a, redrawn at column width), S5 estimands and dynamic profile with the equivalence band, S6 GATES,
transported GATES and simulated power (former Fig. 2), S7 modifiers, S8 sensitivity analyses, S9 omitted-variable-bias
contours.
2026-10-17 (consistency audit, fix:KSCI_P2): figS3_dag() and figS4_pipeline() ported from the paper folder's
05_results/manuscript_build/condense_figures_2026-10-16.py (drawings unchanged), fig1_framework() removed, functions and
file names renamed (fig2_heterogeneity_power -> figS6_gates_power, figS3_estimands_dynamic -> figS5_estimands_dynamic,
figS4_modifiers -> figS7_modifiers, figS5_sensitivity -> figS8_sensitivity, figS6_ovb -> figS9_ovb). Run on the saved
tables, the nine PNG files are byte-identical to the figures used by the manuscript; no number changed.
"""
from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OUT = os.environ.get("OUT_DIR", "outputs")
TAB = os.path.join(OUT, "tables"); FIG = os.path.join(OUT, "figures")
os.makedirs(FIG, exist_ok=True)
# 2026-10-15: minimum font sizes raised so that every label prints at >= 5.5 pt after the figures are scaled to the
# 14.8 cm text width of the .docx (former Fig. 2, now S6, about 0.8x; other supplementary figures about 0.9x; S3 and S4
# are drawn at the 3.25 in column width and print unscaled)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
                     "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.0, "axes.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300, "pdf.fonttype": 42})
INK, MID, LIGHT, HAIR = "#111111", "#555555", "#999999", "#d9d9d9"
MARGIN = 5.0


def T(name):
    return pd.read_csv(os.path.join(TAB, name))


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG, f"{name}.{ext}"), bbox_inches="tight", dpi=300)
    plt.close(fig)


def box(ax, x, y, w, h, text, fill="white", dashed=False, fs=6.4):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02", fc=fill, ec=INK, lw=0.7,
                                ls="--" if dashed else "-"))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs)


def arrow(ax, p, q, dashed=False, rad=0.0, color=INK):
    ax.annotate("", xy=q, xytext=p, arrowprops=dict(arrowstyle="-|>", mutation_scale=7, lw=0.7, color=color,
                                                    ls="--" if dashed else "-", shrinkA=1, shrinkB=1,
                                                    connectionstyle=f"arc3,rad={rad}"))


def figS4_pipeline():
    """Panel (a) of the former fig1_framework at column width (82.5 mm): box text 6.8 pt (the figure prints at scale 1.0 in
    the JKSCI column, so nothing prints below 6 pt); the three parallel boxes use 6.2 pt. Wording unchanged, lines rewrapped."""
    fig, ax = plt.subplots(figsize=(3.25, 4.15))
    ax.set_xlim(0, 10); ax.set_ylim(0.55, 11.05); ax.axis("off")
    fs = 6.8
    box(ax, 5, 10.2, 9.9, 1.6, "1 Harmonisation: PSWCI cohorts 2 (care ended 2017)\n"
        "and 3 (2022), survey + administrative data → workers\n"
        "with a disability grade (1-14) → covariates X\n"
        "(mostly pre-treatment; some recalled)", fill="#eeeeee", fs=fs)
    box(ax, 5, 8.25, 9.9, 1.6, "2 Nuisance learning: cross-fitted e(x), mu0(x),\n"
        "mu1(x) by LightGBM, random forest, ridge-logistic\n"
        "and intercept-only learners, short-stacked\n"
        "by log-loss → AIPW (DR) scores", fs=fs)
    arrow(ax, (5, 9.4), (5, 9.05))
    fs3 = 6.2
    for x, w, t in ((1.62, 3.14, "3 AIPW (doubly\nrobust): ATE, ATT,\nATO; TOST (±5 pp);\npooled C2 + C3"),
                    (5.0, 3.14, "4 CATE + calibration:\ncausal forest; BLP,\nGATES, AUTOC (100\nmain/aux. splits)"),
                    (8.38, 3.14, "5 Transport test\n(Algorithm 1):\nC2 forest →\nC3 DR scores")):
        box(ax, x, 5.95, w, 2.0, t, fs=fs3)
        arrow(ax, (x, 7.45), (x, 6.95))
    box(ax, 5, 3.65, 9.9, 1.6, "6 Budget-constrained prioritisation: serve the top\n"
        "q = 5, 10, 20% by predicted effect vs random\n"
        "allocation; top-ranked vs current users\n"
        "at the same budget (internal, transported)", fs=fs)
    arrow(ax, (5.0, 4.95), (5.0, 4.45)); arrow(ax, (8.38, 4.95), (7.6, 4.45))
    box(ax, 5, 1.45, 9.9, 1.45, "7 Semi-synthetic simulation at the observed sample\n"
        "sizes: keep X and A, simulate Y with known tau(x)\n"
        "(SD 0-15 pp) → size, power and optimism of steps 4-6",
        fill="#eeeeee", dashed=True, fs=fs)
    arrow(ax, (5, 2.18), (5, 2.85), dashed=True, color=MID)
    fig.tight_layout(pad=0.2); save(fig, "figS4_pipeline")


def figS3_dag():
    """Panel (b) of the former fig1_framework (assumed causal structure), unchanged drawing."""
    fig, ax = plt.subplots(figsize=(3.25, 3.3))
    ax.set_xlim(-0.25, 10.25); ax.set_ylim(-0.6, 10.2); ax.axis("off")
    fs = 6.8
    N = {"X": (1.4, 6.3, "X\ncovariates"), "A": (5.0, 6.3, "A\nservice use"), "Y": (8.6, 6.3, "Y\nemployed (W2)"),
         "S": (5.0, 9.0, "S\nother services"), "L": (1.4, 3.4, "L\nleft injury\nemployer"),
         "M": (5.0, 3.4, "M\nwave-1 status"), "U": (5.0, 0.8, "U  motivation,\nemployer willingness")}
    WD = {"X": 3.1, "Y": 3.1, "L": 3.1, "U": 4.6}; W, H = 2.9, 1.45
    for k, (x, y, t) in N.items():
        box(ax, x, y, WD.get(k, W), H, t, fill="#e6e6e6" if k in ("A", "Y") else "white", dashed=k == "U", fs=fs)

    def ep(a, b):
        xa, ya, _ = N[a]; xb, yb, _ = N[b]; dx, dy = xb - xa, yb - ya
        t = min((WD.get(a, W) / 2) / abs(dx) if dx else 1e9, (H / 2) / abs(dy) if dy else 1e9)
        return xa + dx * t, ya + dy * t
    for a, b, rad in [("X", "A", 0), ("A", "Y", 0), ("X", "L", 0), ("L", "A", 0), ("A", "M", 0), ("M", "Y", 0),
                      ("S", "Y", 0), ("X", "S", 0), ("L", "Y", 0.0), ("U", "L", 0), ("U", "Y", 0.25)]:
        arrow(ax, ep(a, b), ep(b, a), dashed=a == "U", rad=rad, color=MID if a == "U" else INK)
    arrow(ax, (1.4, 7.03), (8.6, 7.03), rad=-0.2)
    arrow(ax, (6.6, 1.53), (6.2, 5.57), dashed=True, rad=0.35, color=MID)
    ax.annotate("", xy=ep("A", "S"), xytext=ep("S", "A"),
                arrowprops=dict(arrowstyle="<|-|>", mutation_scale=6, lw=0.6, ls=":", color=MID))
    arrow(ax, (4.2, 5.55), (2.4, 4.1), dashed=False, rad=-0.35, color=LIGHT)
    ax.text(4.55, 5.22, "?", fontsize=7, color=MID, ha="center", va="center")
    fig.tight_layout(pad=0.2); save(fig, "figS3_dag")


def figS6_gates_power():
    g = T("t_gates.csv"); s = T("sim_operating_characteristics.csv")
    # constrained layout keeps the left-aligned titles clear of the neighbouring panel's y-label
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.0), layout="constrained")
    fig.get_layout_engine().set(w_pad=2 / 72, h_pad=2 / 72, wspace=0.05)
    for ax, an, title in ((axes[0], "cohort 2 internal (CDDF)", "(a) Cohort 2, within-cohort test"),
                          (axes[1], "cohort 2 forest applied to cohort 3", "(b) Cohort-2 forest in cohort 3")):
        d = g[g["analysis"] == an].sort_values("group")
        ax.errorbar(d["group"], 100 * d["est"], yerr=[100 * (d["est"] - d["lo"]), 100 * (d["hi"] - d["est"])], fmt="o",
                    color=INK, ms=3.5, lw=0.8, capsize=0, label="doubly robust estimate (95% CI)")
        ax.plot(d["group"], 100 * d["tau_mean"], ls="none", marker="_", ms=9, mew=1.2, color=MID, label="mean prediction")
        ax.axhline(0, color=INK, lw=0.5)
        ax.set_xticks([1, 2, 3, 4, 5]); ax.set_xticklabels([f"Q{int(q)}\n({int(u)})" for q, u in zip(d["group"], d["n_treated"])])
        # (a): median users per quintile in the main halves of the 100 splits; (b): users in cohort 3 (2026-10-15)
        ax.set_xlabel("Predicted-effect quintile (median users)" if an.startswith("cohort 2 internal")
                      else "Predicted-effect quintile (users)")
        ax.set_ylabel("Effect on employment (pp)")
        ax.set_title(title, loc="left")
    ax = axes[2]
    for test, ls, mk, lab in (("internal", "-", "o", "within cohort, simplified"), ("transport", "--", "s", "transport")):
        for metric, col, mfc in (("blp", "reject_blp", INK), ("autoc", "reject_autoc", "white")):
            d = s[(s["test"] == test) & ((s["shape"] == "linear") | (s["shape"] == "zero"))].sort_values("sd_pp")
            ax.plot(d["sd_pp"], d[col], ls=ls, marker=mk, ms=3.5, color=INK, mfc=mfc, lw=0.8,
                    label=f"{lab}, {'BLP' if metric == 'blp' else 'AUTOC'}")
    chk = os.path.join(TAB, "simcheck_summary.csv")
    if os.path.exists(chk):          # faithful check of the within-cohort test (100 splits, 1,000 trees)
        c_ = pd.read_csv(chk)
        # dodged +0.7 pp (was +0.4) so the triangle and its CI bar clear the AUTOC circle at SD 10
        ax.errorbar(c_["sd_pp"] + 0.7, c_["reject_blp"], yerr=1.96 * c_["reject_blp_mcse"], fmt="^", ms=4, color=INK,
                    mfc=INK, lw=0.7, capsize=0, label="faithful check, BLP (100 splits)")
    ax.axhline(0.05, color=MID, lw=0.5, ls=":"); ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("True CATE SD (pp), linear"); ax.set_ylabel("Rejection rate (one-sided 5%)")
    ax.set_title("(c) Simulated power", loc="left")
    # legends hang below the panels (figure coordinates, outside every axes): (a)-(b) at the left, (c) at the right;
    # bbox_inches="tight" in save() includes them
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=7.0, loc="upper left", bbox_to_anchor=(0.0, -0.03), ncol=1,
               columnspacing=1.2, handlelength=1.8)
    h, l = axes[2].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=7.0, loc="upper right", bbox_to_anchor=(1.0, -0.03), ncol=2,
               columnspacing=1.0, handlelength=1.8)
    save(fig, "figS6_gates_power")


def figS2_propensity():
    # bins with < 5 persons were blanked by vr_report.py; they stay NaN, so the step lines break there (gaps) instead of
    # dropping to 0 (2026-10-15). Panels with a disability grade show the primary (graded-population) propensity model,
    # panels without a grade the all-worker model.
    h = T("t_propensity_hist.csv")
    fl = T("t0_flow.csv").set_index("cohort")
    fig, axes = plt.subplots(2, 2, figsize=(6.6, 4.2), sharex=True)
    for i, c in enumerate((2, 3)):
        r = fl.loc[c]
        totals = {("graded", "users"): r.users_graded, ("graded", "nonusers"): r.n_graded - r.users_graded,
                  ("no_grade", "users"): r.users_no_grade, ("no_grade", "nonusers"): r.n_no_grade - r.users_no_grade}
        for j, gr in enumerate(("graded", "no_grade")):
            ax = axes[i, j]
            d = h[(h["cohort"] == c) & (h["population"] == ("graded" if gr == "graded" else "all")) & (h["grade"] == gr)]
            for grp, ls, col in (("users", "-", INK), ("nonusers", "--", MID)):
                x = d[d["group"] == grp]
                tot = float(totals[(gr, grp)])     # true group size, so suppressed bins are not re-distributed
                if tot > 0:
                    ax.step(x["bin_lo"], x["count"] / tot, where="post", ls=ls, color=col, lw=1.0,
                            label=f"{'non-users' if grp == 'nonusers' else grp} (n = {int(tot):,})")
            ax.axvline(0.02, color=LIGHT, lw=0.6, ls=":")
            ax.set_title(f"Cohort {c}, {'disability grade 1-14' if gr == 'graded' else 'no disability grade'}", loc="left")
            ax.legend(frameon=False, fontsize=6.4, loc="upper right")
            ax.set_xlim(0, 0.8); ax.set_ylim(bottom=0)
            if i == 1:
                ax.set_xlabel("Cross-fitted propensity score (stacked)")
            if j == 0:
                ax.set_ylabel("Share of group")
    fig.tight_layout(); save(fig, "figS2_propensity")


def figS9_ovb():
    b = T("t_ovb_benchmarks.csv")
    # benchmark-label offsets in points, chosen so that labels clear the crosses, the axes and one another;
    # cohort 2 "Disability grade" goes below its cross because "Care duration" sits at the same cf_y to its right
    OFF = {(2, "Disability grade"): (3, -10.5)}
    # cohort 2 contour-label positions (data units): the auto positions crowded "0" and "5" into the top-left corner;
    # the 0 contour of cohort 2 runs along the axes and is left unlabelled (its label sat on the y-axis spine):
    # each manual position labels only the nearest contour, so the four positions label the 5, 10, 15 and 20 contours
    LABEL_POS = {2: [(0.119, 0.014), (0.052, 0.115), (0.083, 0.15), (0.135, 0.15)]}
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.8))
    for ax, c in zip(axes, (2, 3)):
        g = pd.read_csv(os.path.join(TAB, f"ovb_grid_c{c}.csv"), index_col=0)
        Z = 100 * g.values; cy = g.index.values.astype(float); cd = g.columns.values.astype(float)
        cs = ax.contour(cd, cy, Z, levels=[-5, 0, 5, 10, 15, 20], colors=INK, linewidths=0.6)
        ax.clabel(cs, fmt="%.0f", fontsize=6.4, manual=LABEL_POS.get(c, False))
        for _, r in b[b["cohort"] == c].iterrows():
            name = {"Job attachment L (wave 1)": "L (wave 1)"}.get(r["benchmark"], r["benchmark"])
            x, y = min(r["cf_d"], cd.max()), min(r["cf_y"], cy.max())
            ax.plot(x, y, marker="x", color=INK, ms=4, clip_on=False)
            # opaque guard box, pad 0.25 em: with 0.12 em a contour re-emerged within a hairline of the label's last
            # glyph, and at alpha 0.9 the hidden contour segment still showed through the text as a grey trace
            ax.annotate(name, (x, y), fontsize=6.4, xytext=OFF.get((c, name), (5, -2.5)), textcoords="offset points",
                        bbox=dict(boxstyle="square,pad=0.25", fc="white", ec="none", alpha=1.0), zorder=5)
        ax.set_xlabel("cf_d"); ax.set_ylabel("cf_y"); ax.set_title(f"Cohort {c}: upper point bound of ATE (pp)", loc="left")
    fig.tight_layout(); save(fig, "figS9_ovb")


def figS5_estimands_dynamic():
    e = T("t2_effects.csv"); dy = T("t_dynamic.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8), gridspec_kw=dict(width_ratios=[1.2, 1]))
    ax = axes[0]
    rows = [("AIPW (stacked)", "ATE"), ("AIPW (stacked)", "ATT"), ("AIPW (stacked)", "ATO"),
            ("AIPW (stacked)", "ATE trimmed [0.1,0.9]"), ("DoubleML IRM (random forest)", "ATE"),
            ("AIPW (stacked), survey-weighted", "ATE")]
    labs = ["ATE", "ATT", "ATO", "ATE, trimmed [0.1,0.9]", "ATE, DoubleML-RF", "ATE, survey-weighted"]
    for c, off, mk, mfc in ((2, -0.15, "o", INK), (3, 0.15, "s", "white")):
        for i, (m, est) in enumerate(rows):
            r = e[(e["cohort"] == c) & (e["population"] == "graded") & (e["method"] == m) & (e["estimand"] == est) &
                  (e["outcome"] == "employed_w2")]
            if len(r):
                r = r.iloc[0]
                ax.errorbar(100 * r["est"], i + off, xerr=[[100 * (r["est"] - r["lo"])], [100 * (r["hi"] - r["est"])]],
                            fmt=mk, mfc=mfc, mec=INK, color=INK, ms=3.5, lw=0.8, capsize=0,
                            label=f"Cohort {c}" if i == 0 else None)
    ax.axvspan(-MARGIN, MARGIN, color="#eeeeee", zorder=0); ax.axvline(0, color=INK, lw=0.5)
    ax.set_yticks(range(len(labs))); ax.set_yticklabels(labs); ax.invert_yaxis()
    ax.set_xlabel("Effect on employment at wave 2 (pp)"); ax.set_title("(a) Estimands, workers with a disability grade", loc="left")
    ax = axes[1]
    for c, mk, mfc, off in ((2, "o", INK, -0.08), (3, "s", "white", 0.08)):
        d = dy[dy["cohort"] == c]
        ax.errorbar(d["wave"] + off, 100 * d["est"], yerr=[100 * (d["est"] - d["lo"]), 100 * (d["hi"] - d["est"])],
                    fmt=mk + "-", mfc=mfc, mec=INK, color=INK, ms=3.5, lw=0.8, capsize=0, label=f"Cohort {c}")
    ax.axhspan(-MARGIN, MARGIN, color="#eeeeee", zorder=0); ax.axhline(0, color=INK, lw=0.5)
    ax.set_xticks(range(1, 6)); ax.set_xlabel("Wave"); ax.set_ylabel("ATE on employment (pp)")
    ax.set_title("(b) Dynamic profile (IPCW from wave 2)", loc="left")
    fig.tight_layout()
    # one shared legend below both panels (the in-panel legend of (a) was crossed by the survey-weighted CI bar)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=2, columnspacing=2.0)
    save(fig, "figS5_estimands_dynamic")


def figS7_modifiers():
    m = T("t_modifiers.csv")
    order = {"Age group": ["<=39", "40-49", "50-59", ">=60"], "Disability grade": ["1-7", "8-9", "10-12", "13-14"],
             "Firm size": ["<10", "10-99", ">=100"], "Employment status": ["Regular", "Non-regular"],
             "Occupational disease": ["No", "Yes"], "Injury region": ["Upper limb", "Lower limb", "Spine", "Other"]}
    labels = [(k, v) for k, vs in order.items() for v in vs]
    fig, ax = plt.subplots(figsize=(5.4, 4.8))
    for c, off, mk, mfc in ((2, -0.15, "o", INK), (3, 0.15, "s", "white")):
        for i, (mod, lev) in enumerate(labels):
            r = m[(m["cohort"] == c) & (m["modifier"] == mod) & (m["level"].astype(str) == lev)]
            if len(r) and pd.notna(r["est"].iloc[0]):
                r = r.iloc[0]
                ax.errorbar(100 * r["est"], i + off, xerr=[[100 * (r["est"] - r["lo"])], [100 * (r["hi"] - r["est"])]],
                            fmt=mk, mfc=mfc, mec=INK, color=INK, ms=3.3, lw=0.7, capsize=0,
                            label=f"Cohort {c}" if i == 0 else None)
    ax.axvline(0, color=INK, lw=0.5)
    # display only (level keys unchanged; 2026-10-15); fix round 2: the age and firm-size levels use the same labels
    # as Table S10 (less-than-or-equal / greater-than-or-equal signs with a space, "< 10")
    disp = {"Non-regular": "Non-regular or self-employed", "<=39": "\u2264 39", ">=60": "\u2265 60", "<10": "< 10",
            ">=100": "\u2265 100"}
    ax.set_yticks(range(len(labels))); ax.set_yticklabels([f"{a}: {disp.get(b, b)}" for a, b in labels], fontsize=6.6)
    ax.invert_yaxis()
    ax.set_xlabel("Effect on employment at wave 2 (pp, 95% CI)\nsubgroups with fewer than 20 users not shown")
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    fig.tight_layout(); save(fig, "figS7_modifiers")


def figS8_sensitivity():
    s = T("t_sensitivity.csv"); s = s[~s["analysis"].str.startswith(("[Placebo]", "[Other"))].copy()
    # display labels (2026-10-15): the dated-separation rows of both cohorts share one line; the wave-1 version of L
    # is named by what it measures
    DISP = {"+ left injury employer before April 2018": "+ L: separation dated before the extraction (2018/2023)",
            "+ left injury employer before April 2023": "+ L: separation dated before the extraction (2018/2023)",
            "+ job attachment L (not with injury employer at wave 1)": "+ not with injury employer at wave 1 (wave-1 L)"}
    s["analysis"] = s["analysis"].map(lambda v: DISP.get(v, v))
    labs = list(dict.fromkeys(list(s[s["cohort"] == 2]["analysis"]) + list(s[s["cohort"] == 3]["analysis"])))
    fig, ax = plt.subplots(figsize=(6.2, 4.6))
    for c, off, mk, mfc in ((2, -0.15, "o", INK), (3, 0.15, "s", "white")):
        d = s[s["cohort"] == c]
        for i, l in enumerate(labs):
            r = d[d["analysis"] == l]
            if len(r):
                r = r.iloc[0]
                ax.errorbar(100 * r["est"], i + off, xerr=[[100 * (r["est"] - r["lo"])], [100 * (r["hi"] - r["est"])]],
                            fmt=mk, mfc=mfc, mec=INK, color=INK, ms=3.3, lw=0.7, capsize=0,
                            label=f"Cohort {c}" if i == 0 else None)
    ax.axvspan(-MARGIN, MARGIN, color="#eeeeee", zorder=0); ax.axvline(0, color=INK, lw=0.5)
    ax.set_yticks(range(len(labs))); ax.set_yticklabels(labs, fontsize=6.6); ax.invert_yaxis()
    # two-line label (as in S7, modifiers): the one-line version ran past the right edge of the tight bounding box
    ax.set_xlabel("ATE on employment at wave 2 (pp, 95% CI)\nshaded: \u00b15 pp")
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    fig.tight_layout(); save(fig, "figS8_sensitivity")


def figS1_flow():
    f = T("t0_flow.csv").set_index("cohort")
    fig, ax = plt.subplots(figsize=(6.6, 3.0)); ax.set_xlim(0.2, 12); ax.set_ylim(0, 6); ax.axis("off")
    for j, c in enumerate((2, 3)):
        x = 3 + 6 * j; r = f.loc[c]
        box(ax, x, 5.3, 4.6, 0.8, f"Cohort {c}: wave-1 participants\nn = {int(r.n_wave1):,} (users {int(r.users_wave1)})")
        box(ax, x, 3.7, 4.6, 0.8, f"Employment observed at wave 2\nn = {int(r.n_outcome):,} (users {int(r.users_outcome)})")
        box(ax, x, 2.1, 4.6, 0.8, f"With a disability grade (1-14)\nn = {int(r.n_graded):,} (users {int(r.users_graded)})",
            fill="#e6e6e6")
        box(ax, x, 0.6, 4.6, 0.8, f"Not in primary population: no grade\nn = {int(r.n_no_grade):,} (users {int(r.users_no_grade)})")
        arrow(ax, (x, 4.9), (x, 4.1)); arrow(ax, (x, 3.3), (x, 2.5))
        ax.plot([x - 2.3, x - 2.65, x - 2.65], [3.7, 3.7, 0.6], color=INK, lw=0.7)
        arrow(ax, (x - 2.65, 0.6), (x - 2.3, 0.6))
        ax.text(x + 2.4, 4.5, f"lost: {int(r.n_wave1 - r.n_outcome)}", fontsize=6.4, color=MID)
    fig.tight_layout(); save(fig, "figS1_flow")


if __name__ == "__main__":
    for f in (figS1_flow, figS2_propensity, figS3_dag, figS4_pipeline, figS5_estimands_dynamic, figS6_gates_power,
              figS7_modifiers, figS8_sensitivity, figS9_ovb):
        try:
            f()
        except FileNotFoundError as ex:
            print("skip", f.__name__, ex)
    print("figures written to", FIG)
