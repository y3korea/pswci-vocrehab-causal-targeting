"""
vr_figures.py — publication figures (grayscale-safe) from the aggregated outputs of run_analysis.py.
Usage: OUT_DIR=<results folder> python vr_figures.py
Reads only aggregated CSV/JSON/TXT files; writes PNG (300 dpi) + PDF to OUT_DIR/figures.
"""
from __future__ import annotations

import json
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OUT = os.environ.get("OUT_DIR", "outputs")
TAB = os.path.join(OUT, "tables"); FIG = os.path.join(OUT, "figures")
os.makedirs(FIG, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "axes.linewidth": 0.6,
    "axes.edgecolor": "#444444", "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300,
    "axes.grid": False, "pdf.fonttype": 42})
INK, MID, LIGHT, HAIR = "#111111", "#555555", "#9a9a9a", "#d9d9d9"
COH_STYLE = {2: dict(marker="o", mfc=INK, mec=INK, color=INK, label="Cohort 2 (discovery)"),
             3: dict(marker="s", mfc="white", mec=INK, color=MID, label="Cohort 3 (replication)"),
             1: dict(marker="^", mfc=LIGHT, mec=MID, color=LIGHT, label="Cohort 1 (secondary)")}


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG, f"{name}.{ext}"), bbox_inches="tight", dpi=300)
    plt.close(fig)


def pp(x):
    return 100 * np.asarray(x, float)


# ---------------------------------------------------------------------------------------------
# Fig 1 — timeline and causal diagram
# ---------------------------------------------------------------------------------------------
def fig1_timeline_dag():
    fig, axes = plt.subplots(2, 1, figsize=(7.0, 5.4), gridspec_kw=dict(height_ratios=[0.85, 1.25]))
    ax = axes[0]; ax.set_xlim(0, 10); ax.set_ylim(0, 3.0); ax.axis("off")
    ax.set_title("(a) Measurement timeline, cohort 2 [cohort 3]", loc="left")
    ax.annotate("", xy=(9.9, 1.55), xytext=(0.1, 1.55), arrowprops=dict(arrowstyle="->", lw=0.9, color=INK))
    ev = [(0.9, "Injury\n2016-17\n[2021-22]", "X: injury,\njob at injury"),
          (2.85, "Care closed\n2017\n[2022]", "services during\nor after care"),
          (4.85, "Service flag\nextracted\nApr 2018* [Apr 2023]", "A: vocational\nrehabilitation"),
          (6.85, "Wave-1 interview\nAug-Oct 2018\n[Aug-Nov 2023]", "M: mediators\n(not adjusted)"),
          (8.85, "Wave-2 interview\nAug-Oct 2019\n[2024]", "Y: employment")]
    for x, top, bot in ev:
        ax.plot([x], [1.55], marker="o", ms=4.5, color=INK)
        ax.text(x, 1.9, top, ha="center", va="bottom", fontsize=6.4)
        ax.text(x, 1.2, bot, ha="center", va="top", fontsize=6.2, color=MID)
    ax.text(0.1, 0.02, "*Inferred: the other wave-1 administrative variables of cohort 2 were extracted in April 2018 "
            "(sampling frame); waves 3-5 (2020-22) give sustained employment.", fontsize=5.7, color=MID, va="bottom")
    ax = axes[1]; ax.set_xlim(0, 10); ax.set_ylim(-0.35, 4.55); ax.axis("off")
    ax.set_title("(b) Assumed causal structure (directed acyclic graph)", loc="left")
    W, H = 1.1, 0.38
    nodes = {"X": (1.25, 2.3, "X  pre-treatment\ncovariates (adjusted)"),
             "A": (4.3, 2.3, "A  vocational\nrehabilitation use"),
             "Y": (8.75, 2.3, "Y  employed\nat wave 2"),
             "U": (6.5, 4.05, "U  unmeasured: motivation,\nemployer willingness"),
             "M": (6.5, 1.15, "M  wave-1 health, pain,\nwork ability, employment"),
             "S": (8.75, 0.05, "S  co-delivered social\nrehabilitation")}
    for k, (x, y, t) in nodes.items():
        ax.add_patch(FancyBboxPatch((x - W, y - H), 2 * W, 2 * H, boxstyle="round,pad=0.02",
                                    fc="#e6e6e6" if k in ("A", "Y") else "white", ec=INK, lw=0.7,
                                    ls="--" if k == "U" else "-"))
        ax.text(x, y, t, ha="center", va="center", fontsize=6.4)

    def border(a, b):
        xa, ya, _ = nodes[a]; xb, yb, _ = nodes[b]
        dx, dy = xb - xa, yb - ya
        t = min(W / abs(dx) if dx else 9e9, H / abs(dy) if dy else 9e9)
        return xa + dx * t, ya + dy * t

    def edge(a, b, rad=0.0, dashed=False, start=None, end=None):
        s_ = start or border(a, b); e_ = end or border(b, a)
        ax.annotate("", xy=e_, xytext=s_, arrowprops=dict(
            arrowstyle="-|>", mutation_scale=7, lw=0.7, color=MID if dashed else INK, ls="--" if dashed else "-",
            shrinkA=1, shrinkB=1, connectionstyle=f"arc3,rad={rad}"))
    edge("X", "A"); edge("A", "Y"); edge("A", "M"); edge("M", "Y"); edge("X", "M")
    edge("U", "A", dashed=True); edge("U", "Y", dashed=True)
    edge("X", "Y", rad=-0.18, start=(1.25, 2.3 + H), end=(8.75 - 0.4, 2.3 + H))
    edge("X", "S", rad=0.12, start=(1.25, 2.3 - H), end=(8.75 - W, 0.05))
    edge("S", "Y", start=(8.75, 0.05 + H), end=(8.75, 2.3 - H))
    ax.text(0.05, -0.28, "Adjusted: X only. M = possible mediators (not adjusted);\nS = co-intervention (sensitivity "
            "analysis S10); U: OVB bounds and E-values.", fontsize=5.8, color=MID, va="bottom")
    fig.tight_layout()
    save(fig, "fig1_timeline_dag")


# ---------------------------------------------------------------------------------------------
# Fig 2 — overlap and balance
# ---------------------------------------------------------------------------------------------
def fig2_overlap_balance():
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6), gridspec_kw=dict(width_ratios=[1, 1, 1.25]))
    for ax, c, lab in ((axes[0], 2, "(a) Cohort 2"), (axes[1], 3, "(b) Cohort 3")):
        h = pd.read_csv(os.path.join(TAB, f"propensity_hist_c{c}.csv"))
        mids = (h["bin_lo"] + h["bin_hi"]) / 2; wdt = (h["bin_hi"] - h["bin_lo"]).iloc[0] * 0.92
        h = h.fillna(0)  # bins with < 5 persons are suppressed in the output table and not drawn
        t = h["n_treated"] / h["n_treated"].sum(); u = h["n_control"] / h["n_control"].sum()
        ax.bar(mids, t, width=wdt, color=INK, label="Users")
        ax.bar(mids, -u, width=wdt, color=LIGHT, label="Non-users")
        ax.axhline(0, color=INK, lw=0.5)
        for v in (0.02, 0.05):
            ax.axvline(v, color=MID, lw=0.5, ls=":")
        ax.set_xlim(0, 0.8); ax.set_xlabel("Cross-fitted propensity score")
        ax.set_ylabel("Share of group (users up, non-users down)")
        ax.set_yticks(ax.get_yticks()); ax.set_yticklabels([f"{abs(v):.2f}" for v in ax.get_yticks()])
        ax.set_title(lab, loc="left")
        if c == 2:
            ax.legend(frameon=False, loc="upper right")
    ax = axes[2]
    b = pd.read_csv(os.path.join(TAB, "tableS_balance_smd.csv"))
    b = b[b["cohort"] == 2].copy()
    b = b[~b["variable"].str.endswith("_miss")]
    b["abs_unw"] = b["smd_unweighted"].abs(); b = b.sort_values("abs_unw").tail(16)
    y = np.arange(len(b))
    ax.scatter(b["smd_unweighted"].abs(), y, marker="o", facecolor="white", edgecolor=INK, s=14, label="Unweighted", zorder=3)
    ax.scatter(b["smd_ipw"].abs(), y, marker="o", color=INK, s=14, label="IPW-weighted", zorder=3)
    for yy, a_, b_ in zip(y, b["smd_unweighted"].abs(), b["smd_ipw"].abs()):
        ax.plot([a_, b_], [yy, yy], color=HAIR, lw=0.8, zorder=1)
    ax.axvline(0.1, color=MID, lw=0.6, ls=":")
    ax.set_yticks(y); ax.set_yticklabels([pretty(v) for v in b["variable"]], fontsize=6)
    ax.set_xlabel("|Standardized mean difference|"); ax.set_title("(c) Balance, cohort 2 (16 largest)", loc="left")
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout(); save(fig, "fig2_overlap_balance")


PRETTY = {"female": "Female", "age_grp": "Age group", "edu": "Education", "married_inj": "Married at injury",
          "disease": "Occupational disease", "commuting": "Commuting injury", "care_dur": "Care duration",
          "tenure": "Job tenure", "disab_cat": "Disability-grade category", "firm_size": "Firm size",
          "union": "Union present", "preinj_poor_health": "Poor pre-injury health",
          "job_status=1": "Regular employee", "job_status=2": "Temporary employee", "job_status=3": "Daily worker",
          "job_status=4": "Self-employed"}


def pretty(v):
    if v in PRETTY:
        return PRETTY[v]
    v = v.replace("injury_region=", "Region: ").replace("inj_type_grp=", "Injury type: ")
    v = v.replace("industry=", "Industry: ").replace("_", " ")
    return v


# ---------------------------------------------------------------------------------------------
# Fig 3 — average effects
# ---------------------------------------------------------------------------------------------
def fig3_ate():
    t = pd.read_csv(os.path.join(TAB, "table2_ate.csv"))
    rows = []
    spec = [("employed_w2", "Unadjusted difference", "ATE", "Unadjusted"),
            ("employed_w2", "AIPW (LightGBM)", "ATE", "AIPW, ATE"),
            ("employed_w2", "DoubleML IRM (LightGBM)", "ATE", "DML-LightGBM, ATE"),
            ("employed_w2", "DoubleML IRM (random forest)", "ATE", "DML-RF, ATE"),
            ("employed_w2", "DoubleML IRM (LightGBM)", "ATT", "DML-LightGBM, ATT"),
            ("rtw_original_w2", "Unadjusted difference", "ATE", "Original employer: unadjusted"),
            ("rtw_original_w2", "DoubleML IRM (LightGBM)", "ATE", "Original employer: DML, ATE")]
    for c in (2, 3, 1):
        for o, m, e, lab in spec:
            r = t[(t.cohort == c) & (t.outcome == o) & (t.method == m) & (t.estimand == e)]
            if len(r):
                rows.append(dict(cohort=c, label=lab, est=r.est.iloc[0], lo=r.lo.iloc[0], hi=r.hi.iloc[0]))
    R = pd.DataFrame(rows)
    labels = [s[3] for s in spec]
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    off = {2: -0.22, 3: 0.0, 1: 0.22}
    for c in (2, 3, 1):
        d = R[R.cohort == c]
        y = np.array([labels.index(l) for l in d.label]) + off[c]
        st = COH_STYLE[c]
        ax.errorbar(pp(d.est), y, xerr=[pp(d.est - d.lo), pp(d.hi - d.est)], fmt=st["marker"], mfc=st["mfc"],
                    mec=st["mec"], ecolor=st["color"], ms=4.5, lw=0.8, capsize=0, label=st["label"])
    ax.axvline(0, color=INK, lw=0.6)
    ax.axhline(4.5, color=HAIR, lw=0.6)
    ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels); ax.invert_yaxis()
    ax.set_xlabel("Difference in probability, percentage points (95% CI)")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.45, -0.13), ncol=3, fontsize=6.5)
    fig.tight_layout(); save(fig, "fig3_average_effects")


# ---------------------------------------------------------------------------------------------
# Fig 4 — heterogeneity: GATES and TOC
# ---------------------------------------------------------------------------------------------
def fig4_heterogeneity():
    g = pd.read_csv(os.path.join(TAB, "table3_gates.csv"))
    toc = pd.read_csv(os.path.join(TAB, "toc_curves.csv"))
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5))
    for ax, an, lab in ((axes[0], "cohort 2 out-of-fold", "(a) Cohort 2, out-of-fold"),
                        (axes[1], "cohort 2 forest applied to cohort 3", "(b) Cohort-2 forest in cohort 3")):
        d = g[g.analysis == an].sort_values("group")
        ax.errorbar(d.group, pp(d.est), yerr=[pp(d.est - d.lo), pp(d.hi - d.est)], fmt="o", color=INK, ms=4,
                    lw=0.8, capsize=0, label="DR estimate (95% CI)")
        ax.plot(d.group, pp(d.tau_mean), marker="_", ls="none", color=MID, ms=10, mew=1.2,
                label="Mean forest prediction")
        ax.axhline(0, color=INK, lw=0.5)
        ax.set_xticks([1, 2, 3, 4, 5]); ax.set_xticklabels(["Q1\n(lowest)", "Q2", "Q3", "Q4", "Q5\n(highest)"])
        ax.set_xlabel("Quintile of predicted effect"); ax.set_ylabel("Effect on employment (pp)")
        ax.set_title(lab, loc="left")
    axes[0].legend(frameon=False, fontsize=6, loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=1)
    ax = axes[2]
    for an, ls, col, lab in (("cohort 2 out-of-fold", "-", INK, "Cohort 2 (out-of-fold)"),
                             ("cohort 2 forest applied to cohort 3", "--", MID, "Cohort-2 forest in cohort 3")):
        d = toc[toc.analysis == an]
        ax.plot(d.q, pp(d.toc), ls=ls, color=col, lw=1.2, label=lab)
        ax.fill_between(d.q, pp(d.lo), pp(d.hi), color=col, alpha=0.12, lw=0)
    ax.axhline(0, color=INK, lw=0.5)
    ax.set_xlabel("Fraction treated, ranked by predicted effect"); ax.set_ylabel("TOC (pp)")
    ax.set_title("(c) Targeting operator characteristic", loc="left")
    ax.legend(frameon=False, fontsize=6, loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=1)
    fig.tight_layout(); save(fig, "fig4_heterogeneity")


# ---------------------------------------------------------------------------------------------
# Fig 5 — policy tree and policy values
# ---------------------------------------------------------------------------------------------
TENURE = {1: "<1 m", 2: "1-2 m", 3: "2-3 m", 4: "3-4 m", 5: "4-5 m", 6: "5-6 m", 7: "6-12 m", 8: "1-2 y",
          9: "2-3 y", 10: "3-4 y", 11: "4-5 y", 12: "5-10 y", 13: "10-20 y", 14: ">=20 y"}


def readable_split(feat, thr):
    """Text for the condition that sends units to the LEFT ('yes') branch: feat <= thr."""
    t = float(thr)
    k = int(np.floor(t))
    if feat == "tenure":
        ub = {1: "1 month", 2: "2 months", 3: "3 months", 4: "4 months", 5: "5 months", 6: "6 months",
              7: "1 year", 8: "2 years", 9: "3 years", 10: "4 years", 11: "5 years", 12: "10 years", 13: "20 years"}
        return f"Job tenure at injury < {ub.get(k, k)}?"
    if feat == "disab_cat":
        g = {1: "1-3", 2: "1-7", 3: "1-9", 4: "1-12", 5: "1-14"}
        return f"Disability grade {g.get(k, k)}?"
    if feat == "age_grp":
        return f"Age <= {['', '39', '49', '59', '60+'][k]}?"
    if feat == "edu":
        return f"Education <= {['', 'none', 'elementary', 'middle school', 'high school', 'college'][k]}?"
    if feat == "care_dur":
        return f"Care duration <= {['', '3 months', '6 months', '9 months', '12 months', '2 years', '>2 years'][k]}?"
    if feat == "firm_size":
        return f"Firm size < {['', '5', '10', '30', '100', '300', '300+'][k]} workers?"
    if "=" in feat:
        a, b = feat.split("=", 1)
        nm = {"injury_region": "Injury region", "job_status": "Employment status", "industry": "Industry"}.get(a, a)
        return f"{nm} not {b.replace('_', ' ')}?"
    return f"{pretty(feat)} <= {t:g}?"


def parse_econml_tree(txt):
    lines = [l for l in txt.splitlines() if l.strip()]
    nodes = []
    for l in lines:
        depth = (len(l) - len(l.lstrip(" "))) // 2
        s = l.strip()
        m = re.match(r"if (.+) <= ([-\d.]+):\s+\(n=(\d+)\)", s)
        if m:
            nodes.append(("split", depth, m.group(1), m.group(2), int(m.group(3))))
            continue
        m = re.match(r"leaf: n=(\d+) -> (TREAT|do not treat) \(rewards \[([-\d.e]+), ([-\d.e]+)\]\)", s)
        if m:
            nodes.append(("leaf", depth, int(m.group(1)), m.group(2), float(m.group(3)), float(m.group(4))))
    return nodes


def fig5_policy():
    res = json.load(open(os.path.join(OUT, "results.json")))
    nodes = parse_econml_tree(res["policy"]["tree_text_econml"])
    pol = pd.read_csv(os.path.join(TAB, "table4_policy.csv"))
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw=dict(width_ratios=[1.45, 1]))
    ax = axes[0]; ax.set_xlim(0, 10); ax.set_ylim(0, 6); ax.axis("off")
    ax.set_title("(a) Depth-2 policy tree learned in cohort 2", loc="left")
    splits = [n for n in nodes if n[0] == "split"]; leaves = [n for n in nodes if n[0] == "leaf"]
    if splits:
        root = splits[0]
        pos = {"root": (5, 5.1)}
        ax.text(5, 5.1, readable_split(root[2], root[3]) + f"\n(n = {root[4]:,})", ha="center", va="center",
                fontsize=6.6, bbox=dict(boxstyle="round", fc="white", ec=INK, lw=0.7))
        kids = splits[1:]
        xs = [2.5, 7.5]
        leaf_x = [1.15, 3.65, 6.35, 8.85]
        li = 0
        for i, x in enumerate(xs):
            ax.annotate("", xy=(x, 3.75), xytext=(5, 4.7), arrowprops=dict(arrowstyle="->", lw=0.6))
            ax.text((x + 5) / 2 + (-0.35 if i == 0 else 0.35), 4.3, "yes" if i == 0 else "no", fontsize=6.3,
                    ha="center", color=MID)
            if i < len(kids):
                k = kids[i]
                ax.text(x, 3.4, readable_split(k[2], k[3]) + f"\n(n = {k[4]:,})", ha="center", va="center",
                        fontsize=6.3, bbox=dict(boxstyle="round", fc="white", ec=INK, lw=0.7))
                for j in range(2):
                    lx = leaf_x[li]
                    ax.annotate("", xy=(lx, 1.85), xytext=(x, 3.0), arrowprops=dict(arrowstyle="->", lw=0.6))
                    ax.text((lx + x) / 2 + (-0.3 if j == 0 else 0.3), 2.5, "yes" if j == 0 else "no", fontsize=6.0,
                            ha="center", color=MID)
                    lf = leaves[li]
                    treat = lf[3] == "TREAT"
                    eff = 100 * (lf[5] - lf[4])
                    ax.text(lx, 1.35, f"{'TARGET' if treat else 'Not targeted'}\nn = {lf[2]:,}\n"
                            f"effect {eff:+.1f} pp", ha="center", va="center", fontsize=6.0,
                            bbox=dict(boxstyle="round", fc="#dddddd" if treat else "white", ec=INK, lw=0.7))
                    li += 1
        ax.text(0.1, 0.2, "Leaf effects: in-sample DR means in cohort 2 (optimistic); honest values in panel (b).",
                fontsize=5.6, color=MID)
    ax = axes[1]
    rows = [("Cohort 2\n(cross-fitted)", pol[(pol.cohort == 2) & pol.evaluation.str.startswith("5-fold") &
                                            pol.method.str.startswith("econml")]),
            ("Cohort 3\n(transported)", pol[(pol.cohort == 3) & pol.method.str.startswith("econml")])]
    y = 0
    yt, yl = [], []
    for lab, r in rows:
        if not len(r):
            continue
        r = r.iloc[0]
        for k, mk, txt in (("gain_vs_none", "o", "vs. treat none"), ("gain_vs_all", "s", "vs. treat all"),
                           ("gain_vs_random", "D", "vs. random, same share")):
            ax.errorbar(pp(r[f"{k}_est"]), y, xerr=[[pp(r[f"{k}_est"] - r[f"{k}_lo"])], [pp(r[f"{k}_hi"] - r[f"{k}_est"])]],
                        fmt=mk, color=INK, mfc="white" if k == "gain_vs_all" else INK, ms=4, lw=0.8, capsize=0)
            yt.append(y); yl.append(f"{lab.split(chr(10))[0]}: {txt}")
            y += 1
        y += 0.6
    ax.axvline(0, color=INK, lw=0.5)
    ax.set_yticks(yt); ax.set_yticklabels(yl, fontsize=6.2); ax.invert_yaxis()
    ax.set_xlabel("Gain in employment rate (pp, 95% CI)")
    ax.set_title("(b) Value of the rule", loc="left")
    fig.tight_layout(); save(fig, "fig5_policy")


# ---------------------------------------------------------------------------------------------
# Supplementary figures
# ---------------------------------------------------------------------------------------------
def figS_ovb():
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.8))
    for ax, c in zip(axes, (2, 3)):
        p = os.path.join(TAB, f"ovb_grid_c{c}.csv")
        if not os.path.exists(p):
            continue
        g = pd.read_csv(p, index_col=0)
        Z = pp(g.values); cy = g.index.values.astype(float); cd = g.columns.values.astype(float)
        cs = ax.contour(cd, cy, Z, levels=8, colors=INK, linewidths=0.6)
        ax.clabel(cs, fmt="%.1f", fontsize=5.5)
        z0 = ax.contour(cd, cy, Z, levels=[0], colors=INK, linewidths=1.6)
        bp = os.path.join(TAB, f"ovb_benchmarks_c{c}.csv")
        if os.path.exists(bp):
            b = pd.read_csv(bp)
            for _, r in b.iterrows():
                if "cf_d" in r and pd.notna(r.get("cf_d")):
                    ax.plot(min(r.cf_d, cd.max()), min(r.cf_y, cy.max()), marker="x", color=INK, ms=5)
                    ax.annotate(r.benchmark, (min(r.cf_d, cd.max()), min(r.cf_y, cy.max())), fontsize=5.5,
                                xytext=(3, 3), textcoords="offset points")
        ax.set_xlabel("cf_d (confounding strength: treatment)"); ax.set_ylabel("cf_y (confounding strength: outcome)")
        ax.set_title(f"Cohort {c}: upper bound of the ATE (pp)", loc="left")
    fig.tight_layout(); save(fig, "figS1_ovb_contours")


def figS_modifiers():
    m = pd.read_csv(os.path.join(TAB, "table6_modifier_gates.csv"))
    mods = ["Age group", "Disability grade", "Firm size", "Employment status", "Occupational disease", "Injury region"]
    order = {"Age group": ["<=39", "40-49", "50-59", ">=60"], "Disability grade": ["1-7", "8-9", "10-12", "13-14/none"],
             "Firm size": ["<10", "10-99", ">=100"], "Employment status": ["Regular", "Non-regular"],
             "Occupational disease": ["No", "Yes"], "Injury region": ["Upper limb", "Lower limb", "Spine", "Other"]}
    labels = []
    for mod in mods:
        for lev in order[mod]:
            labels.append((mod, lev))
    fig, ax = plt.subplots(figsize=(5.6, 5.2))
    for c, off in ((2, -0.15), (3, 0.15)):
        st = COH_STYLE[c]
        for i, (mod, lev) in enumerate(labels):
            r = m[(m.cohort == c) & (m.modifier == mod) & (m.level.astype(str) == lev)]
            if not len(r) or pd.isna(r.est.iloc[0]):
                continue
            r = r.iloc[0]
            ax.errorbar(pp(r.est), i + off, xerr=[[pp(r.est - r.lo)], [pp(r.hi - r.est)]], fmt=st["marker"],
                        mfc=st["mfc"], mec=st["mec"], ecolor=st["color"], ms=3.8, lw=0.7, capsize=0,
                        label=st["label"] if i == 0 else None)
    ax.axvline(0, color=INK, lw=0.5)
    ax.set_yticks(range(len(labels))); ax.set_yticklabels([f"{a}: {b}" for a, b in labels], fontsize=6.3)
    ax.invert_yaxis(); ax.set_xlabel("Effect on employment at wave 2 (pp, 95% CI)")
    ax.legend(frameon=False, fontsize=6.5, loc="lower center", bbox_to_anchor=(0.4, 1.0), ncol=2)
    fig.tight_layout(); save(fig, "figS2_modifier_gates")


def figS_sensitivity():
    s = pd.read_csv(os.path.join(TAB, "table5_sensitivity.csv"))
    s = s[~s.analysis.str.startswith("S5")]
    labs = list(dict.fromkeys(s[s.cohort == 2].analysis))
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    for c, off in ((2, -0.15), (3, 0.15)):
        st = COH_STYLE[c]
        d = s[s.cohort == c]
        for i, l in enumerate(labs):
            r = d[d.analysis == l]
            if not len(r):
                continue
            r = r.iloc[0]
            ax.errorbar(pp(r.est), i + off, xerr=[[pp(r.est - r.lo)], [pp(r.hi - r.est)]], fmt=st["marker"],
                        mfc=st["mfc"], mec=st["mec"], ecolor=st["color"], ms=3.8, lw=0.7, capsize=0,
                        label=st["label"] if i == 0 else None)
    ax.axvline(0, color=INK, lw=0.5)
    ax.set_yticks(range(len(labs))); ax.set_yticklabels(labs, fontsize=6.2); ax.invert_yaxis()
    ax.set_xlabel("ATE on employment at wave 2 (pp, 95% CI)")
    ax.legend(frameon=False, fontsize=6.5, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    fig.tight_layout(); save(fig, "figS3_sensitivity")


if __name__ == "__main__":
    fig1_timeline_dag()
    for f in (fig2_overlap_balance, fig3_ate, fig4_heterogeneity, fig5_policy, figS_ovb, figS_modifiers,
              figS_sensitivity):
        try:
            f()
        except FileNotFoundError as ex:
            print("skip", f.__name__, ex)
    print("figures written to", FIG)
