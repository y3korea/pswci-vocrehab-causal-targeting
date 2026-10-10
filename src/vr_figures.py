"""
vr_figures.py (version 2) — grayscale-safe figures from aggregated outputs (OUT_DIR/tables).
Main: Fig. 1 framework + causal diagram; Fig. 2 heterogeneity (GATES, transport) and simulated power.
Supplement: S1 propensity distributions, S2 omitted-variable-bias contours, S3 estimands and dynamic profile
with the equivalence band, S4 modifiers, S5 sensitivity analyses, S6 participant flow.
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
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.8, "axes.linewidth": 0.6,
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


def fig1_framework():
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.4), gridspec_kw=dict(width_ratios=[1.45, 1]))
    ax = axes[0]; ax.set_xlim(0, 10); ax.set_ylim(0, 10.2); ax.axis("off")
    ax.set_title("(a) Evaluation pipeline", loc="left")
    fs = 5.4
    box(ax, 5, 9.35, 9.8, 1.15, "1 Harmonisation: PSWCI cohorts 2 (care ended 2017) and 3 (2022), survey +\n"
        "administrative data -> eligible population (grade 1-14) -> pre-treatment covariates X", fill="#eeeeee", fs=fs)
    box(ax, 5, 7.6, 9.8, 1.15, "2 Nuisance learning: cross-fitted e(x), mu0(x), mu1(x) by LightGBM, random forest,\n"
        "ridge-logistic, intercept-only; short-stacked by log-loss -> AIPW (DR) scores", fs=fs)
    for x, t in ((1.6, "3 DML / AIPW\nATE, ATT, ATO\nTOST (+/-5 pp)\npooled C2 + C3"),
                 (5.0, "4 CATE + calibration\ncausal forest;\nBLP, GATES, RATE\n(100 CDDF splits)"),
                 (8.4, "5 Transport test\n(Algorithm 1)\nC2 forest ->\nC3 DR scores")):
        box(ax, x, 5.55, 3.1, 1.85, t, fs=fs)
        arrow(ax, (x, 7.0), (x, 6.5))
    arrow(ax, (5, 8.75), (5, 8.2))
    box(ax, 5, 3.35, 9.8, 1.15, "6 Policy evaluation: serve top q = 5, 10, 20% by predicted effect vs random\n"
        "allocation; top-ranked vs current users at the same budget (internal, transported)", fs=fs)
    arrow(ax, (5.0, 4.6), (5.0, 3.95)); arrow(ax, (8.4, 4.6), (7.6, 3.95))
    box(ax, 5, 1.3, 9.8, 1.25, "7 Semi-synthetic simulation at the observed sample sizes: keep X and A,\n"
        "simulate Y with known tau(x) (SD 0-15 pp) -> size, power and optimism of steps 4-6",
        fill="#eeeeee", dashed=True, fs=fs)
    arrow(ax, (5, 1.95), (5, 2.75), dashed=True, color=MID)
    ax = axes[1]; ax.set_xlim(0, 10); ax.set_ylim(-0.6, 10.2); ax.axis("off")
    ax.set_title("(b) Assumed causal structure", loc="left")
    N = {"X": (1.6, 6.3, "X\ncovariates"), "A": (5.0, 6.3, "A\nVR use"), "Y": (8.4, 6.3, "Y\nemployed (W2)"),
         "S": (5.0, 9.0, "S\nother services"), "L": (1.6, 3.4, "L\nleft injury\nemployer"),
         "M": (5.0, 3.4, "M\nwave-1 status"), "U": (5.0, 0.8, "U  motivation,\nemployer willingness")}
    W, H = 2.7, 1.45
    for k, (x, y, t) in N.items():
        box(ax, x, y, 3.5 if k == "U" else W, H, t, fill="#e6e6e6" if k in ("A", "Y") else "white", dashed=k == "U", fs=5.4)

    def ep(a, b):
        xa, ya, _ = N[a]; xb, yb, _ = N[b]; dx, dy = xb - xa, yb - ya
        t = min((W / 2) / abs(dx) if dx else 1e9, (H / 2) / abs(dy) if dy else 1e9)
        return xa + dx * t, ya + dy * t
    for a, b, rad in [("X", "A", 0), ("A", "Y", 0), ("X", "L", 0), ("L", "A", 0), ("A", "M", 0), ("M", "Y", 0),
                      ("S", "Y", 0), ("X", "S", 0), ("L", "Y", 0.3), ("U", "L", 0), ("U", "Y", 0.25)]:
        arrow(ax, ep(a, b), ep(b, a), dashed=a == "U", rad=rad, color=MID if a == "U" else INK)
    ax.annotate("", xy=ep("A", "S"), xytext=ep("S", "A"),
                arrowprops=dict(arrowstyle="<|-|>", mutation_scale=6, lw=0.6, ls=":", color=MID))
    # possible mediator path: services delivered during care may precede separation (A -> L), drawn dotted
    arrow(ax, (4.2, 5.55), (2.4, 4.1), dashed=False, rad=-0.35, color=LIGHT)
    ax.text(3.7, 4.55, "?", fontsize=7, color=MID)
    fig.tight_layout(); save(fig, "fig1_framework")


def fig2_heterogeneity():
    g = T("t_gates.csv"); s = T("sim_operating_characteristics.csv")
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5))
    for ax, an, title in ((axes[0], "cohort 2 internal (CDDF)", "(a) Cohort 2, within-cohort test"),
                          (axes[1], "cohort 2 forest applied to cohort 3", "(b) Cohort-2 forest in cohort 3")):
        d = g[g["analysis"] == an].sort_values("group")
        ax.errorbar(d["group"], 100 * d["est"], yerr=[100 * (d["est"] - d["lo"]), 100 * (d["hi"] - d["est"])], fmt="o",
                    color=INK, ms=3.5, lw=0.8, capsize=0, label="DR estimate (95% CI)")
        ax.plot(d["group"], 100 * d["tau_mean"], ls="none", marker="_", ms=9, mew=1.2, color=MID, label="mean prediction")
        ax.axhline(0, color=INK, lw=0.5)
        ax.set_xticks([1, 2, 3, 4, 5]); ax.set_xticklabels([f"Q{int(q)}\n({int(u)})" for q, u in zip(d["group"], d["n_treated"])])
        ax.set_xlabel("Quintile of predicted effect (users)"); ax.set_ylabel("Effect on employment (pp)")
        ax.set_title(title, loc="left")
    axes[0].legend(frameon=False, loc="upper left", fontsize=6)
    ax = axes[2]
    for test, ls, mk, lab in (("internal", "-", "o", "within-cohort"), ("transport", "--", "s", "transport")):
        for metric, col, mfc in (("blp", "reject_blp", INK), ("autoc", "reject_autoc", "white")):
            d = s[(s["test"] == test) & ((s["shape"] == "linear") | (s["shape"] == "zero"))].sort_values("sd_pp")
            ax.plot(d["sd_pp"], d[col], ls=ls, marker=mk, ms=3.5, color=INK, mfc=mfc, lw=0.8,
                    label=f"{lab}, {'BLP' if metric == 'blp' else 'AUTOC'}")
    ax.axhline(0.05, color=MID, lw=0.5, ls=":"); ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("SD of true CATE (pp), linear pattern"); ax.set_ylabel("Rejection rate (one-sided 5%)")
    ax.set_title("(c) Simulated power", loc="left"); ax.legend(frameon=False, fontsize=5.6, loc="upper left")
    fig.tight_layout(); save(fig, "fig2_heterogeneity_power")


def figS1_propensity():
    h = T("t_propensity_hist.csv").fillna(0)          # bins with < 5 persons were blanked (drawn as 0)
    fl = T("t0_flow.csv").set_index("cohort")
    fig, axes = plt.subplots(2, 2, figsize=(6.6, 4.2), sharex=True)
    for i, c in enumerate((2, 3)):
        r = fl.loc[c]
        totals = {("graded", "users"): r.users_graded, ("graded", "nonusers"): r.n_graded - r.users_graded,
                  ("no_grade", "users"): r.users_no_grade, ("no_grade", "nonusers"): r.n_no_grade - r.users_no_grade}
        for j, gr in enumerate(("graded", "no_grade")):
            ax = axes[i, j]
            d = h[(h["cohort"] == c) & (h["population"] == "all") & (h["grade"] == gr)]
            for grp, ls, col in (("users", "-", INK), ("nonusers", "--", MID)):
                x = d[d["group"] == grp]
                tot = float(totals[(gr, grp)])     # true group size, so suppressed bins are not re-distributed
                if tot > 0:
                    ax.step(x["bin_lo"], x["count"] / tot, where="post", ls=ls, color=col, lw=1.0,
                            label=f"{grp} (n = {int(tot):,})")
            ax.axvline(0.02, color=LIGHT, lw=0.6, ls=":")
            ax.set_title(f"Cohort {c}, {'disability grade 1-14' if gr == 'graded' else 'no disability grade'}", loc="left")
            ax.legend(frameon=False, fontsize=5.8, loc="upper right")
            ax.set_xlim(0, 0.8)
            if i == 1:
                ax.set_xlabel("Cross-fitted propensity score (stacked)")
            if j == 0:
                ax.set_ylabel("Share of group")
    fig.tight_layout(); save(fig, "figS1_propensity")


def figS2_ovb():
    b = T("t_ovb_benchmarks.csv")
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.8))
    for ax, c in zip(axes, (2, 3)):
        g = pd.read_csv(os.path.join(TAB, f"ovb_grid_c{c}.csv"), index_col=0)
        Z = 100 * g.values; cy = g.index.values.astype(float); cd = g.columns.values.astype(float)
        cs = ax.contour(cd, cy, Z, levels=[-5, 0, 5, 10, 15, 20], colors=INK, linewidths=0.6)
        ax.clabel(cs, fmt="%.0f", fontsize=5.5)
        for k, (_, r) in enumerate(b[b["cohort"] == c].iterrows()):
            ax.plot(min(r["cf_d"], cd.max()), min(r["cf_y"], cy.max()), marker="x", color=INK, ms=4, clip_on=False)
            ax.annotate(r["benchmark"].replace(" (wave 1)", ""), (min(r["cf_d"], cd.max()), min(r["cf_y"], cy.max())),
                        fontsize=5.3, xytext=(4, (-9 if k % 2 else 3)), textcoords="offset points")
        ax.set_xlabel("cf_d"); ax.set_ylabel("cf_y"); ax.set_title(f"Cohort {c}: upper bound of ATE (pp)", loc="left")
    fig.tight_layout(); save(fig, "figS2_ovb")


def figS3_estimands_dynamic():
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
    ax.set_xlabel("Effect on employment at wave 2 (pp)"); ax.set_title("(a) Estimands, graded workers", loc="left")
    ax.legend(frameon=False, loc="lower left")
    ax = axes[1]
    for c, mk, mfc, off in ((2, "o", INK, -0.08), (3, "s", "white", 0.08)):
        d = dy[dy["cohort"] == c]
        ax.errorbar(d["wave"] + off, 100 * d["est"], yerr=[100 * (d["est"] - d["lo"]), 100 * (d["hi"] - d["est"])],
                    fmt=mk + "-", mfc=mfc, mec=INK, color=INK, ms=3.5, lw=0.8, capsize=0, label=f"Cohort {c}")
    ax.axhspan(-MARGIN, MARGIN, color="#eeeeee", zorder=0); ax.axhline(0, color=INK, lw=0.5)
    ax.set_xticks(range(1, 6)); ax.set_xlabel("Wave"); ax.set_ylabel("ATE on employment (pp)")
    ax.set_title("(b) Dynamic profile (IPCW)", loc="left"); ax.legend(frameon=False, loc="lower right")
    fig.tight_layout(); save(fig, "figS3_estimands_dynamic")


def figS4_modifiers():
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
    ax.set_yticks(range(len(labels))); ax.set_yticklabels([f"{a}: {b}" for a, b in labels], fontsize=6.2); ax.invert_yaxis()
    ax.set_xlabel("Effect on employment at wave 2 (pp, 95% CI)\nsubgroups with fewer than 20 users not shown")
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    fig.tight_layout(); save(fig, "figS4_modifiers")


def figS5_sensitivity():
    s = T("t_sensitivity.csv"); s = s[~s["analysis"].str.startswith(("[Placebo]", "[Other"))]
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
    ax.set_yticks(range(len(labs))); ax.set_yticklabels(labs, fontsize=6); ax.invert_yaxis()
    ax.set_xlabel("ATE on employment at wave 2 (pp, 95% CI); shaded: +/-5 pp")
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    fig.tight_layout(); save(fig, "figS5_sensitivity")


def figS6_flow():
    f = T("t0_flow.csv").set_index("cohort")
    fig, ax = plt.subplots(figsize=(6.6, 3.0)); ax.set_xlim(0.2, 12); ax.set_ylim(0, 6); ax.axis("off")
    for j, c in enumerate((2, 3)):
        x = 3 + 6 * j; r = f.loc[c]
        box(ax, x, 5.3, 4.6, 0.8, f"Cohort {c}: wave-1 participants\nn = {int(r.n_wave1):,} (users {int(r.users_wave1)})")
        box(ax, x, 3.7, 4.6, 0.8, f"Employment observed at wave 2\nn = {int(r.n_outcome):,} (users {int(r.users_outcome)})")
        box(ax, x, 2.1, 4.6, 0.8, f"Eligible (disability grade 1-14)\nn = {int(r.n_graded):,} (users {int(r.users_graded)})",
            fill="#e6e6e6")
        box(ax, x, 0.6, 4.6, 0.8, f"Excluded: no disability grade\nn = {int(r.n_no_grade):,} (users {int(r.users_no_grade)})")
        arrow(ax, (x, 4.9), (x, 4.1)); arrow(ax, (x, 3.3), (x, 2.5))
        ax.plot([x - 2.3, x - 2.65, x - 2.65], [3.7, 3.7, 0.6], color=INK, lw=0.7)
        arrow(ax, (x - 2.65, 0.6), (x - 2.3, 0.6))
        ax.text(x + 2.4, 4.5, f"lost: {int(r.n_wave1 - r.n_outcome)}", fontsize=6, color=MID)
    fig.tight_layout(); save(fig, "figS6_flow")


if __name__ == "__main__":
    for f in (fig1_framework, fig2_heterogeneity, figS1_propensity, figS2_ovb, figS3_estimands_dynamic, figS4_modifiers,
              figS5_sensitivity, figS6_flow):
        try:
            f()
        except FileNotFoundError as ex:
            print("skip", f.__name__, ex)
    print("figures written to", FIG)
