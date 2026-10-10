"""
vr_report.py — derive the manuscript-ready numbers from the aggregated outputs of run_analysis.py.
Writes tables/key_numbers.csv (key, value, source) and compact manuscript tables. No new estimation
except arithmetic (unit conversion, CDDF doubling of median p-values, E-value already computed).
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

OUT = os.environ.get("OUT_DIR", "outputs")
TAB = os.path.join(OUT, "tables")


def suppress_small_cells(k=5):
    """Disclosure control: blank every count < k (and the matching percentage) in aggregated count tables."""
    p = os.path.join(TAB, "table1_baseline.csv")
    t = pd.read_csv(p)
    for grp in ("treated", "control"):
        small = t[f"n_{grp}"] < k
        t.loc[small, [f"n_{grp}", f"pct_{grp}"]] = np.nan
    t = t.drop(columns=[c for c in t.columns if c.endswith("_suppressed")])
    t.to_csv(p, index=False)
    for f, cols in (("propensity_hist_c1.csv", ["n_treated", "n_control"]), ("propensity_hist_c2.csv", ["n_treated", "n_control"]),
                    ("propensity_hist_c3.csv", ["n_treated", "n_control"]), ("cate_hist_c2_oof.csv", ["count"])):
        q = os.path.join(TAB, f)
        if os.path.exists(q):
            h = pd.read_csv(q)
            for c in cols:
                h[c] = h[c].astype(float).where(h[c] >= k)
            h.to_csv(q, index=False)
    npy = os.path.join(TAB, "_tau_c2_oof_hist.npy")
    if os.path.exists(npy):
        os.remove(npy)


suppress_small_cells()
R = json.load(open(os.path.join(OUT, "results.json")))
rows = []


def add(key, value, source):
    rows.append(dict(key=key, value=value, source=source))


def pp(x):
    return 100 * x


def fmt_ci(e, lo, hi, d=1):
    return f"{e:.{d}f} ({lo:.{d}f}, {hi:.{d}f})"


# ---- flow
fl = pd.read_csv(os.path.join(TAB, "table0_flow.csv"))
for _, r in fl.iterrows():
    for k in fl.columns[1:]:
        add(f"flow/c{int(r.cohort)}/{k}", r[k], "tables/table0_flow.csv")
for _, r in fl.iterrows():
    add(f"flow/c{int(r.cohort)}/pct_outcome_observed", 100 * r.n_outcome_w2 / r.n_wave1, "table0_flow.csv: n_outcome_w2/n_wave1")
    add(f"flow/c{int(r.cohort)}/pct_treated_among_observed", 100 * r.n_treated_outcome_w2 / r.n_outcome_w2,
        "table0_flow.csv: n_treated_outcome_w2/n_outcome_w2")
    add(f"flow/c{int(r.cohort)}/n_control_outcome_w2", r.n_outcome_w2 - r.n_treated_outcome_w2,
        "table0_flow.csv: n_outcome_w2 - n_treated_outcome_w2")
t1 = pd.read_csv(os.path.join(TAB, "table1_baseline.csv"))
for _, r in t1.iterrows():
    for k in ("n_treated", "pct_treated", "n_control", "pct_control", "smd"):
        add(f"t1/c{r.cohort}/{r.variable}/{k}", r[k], "tables/table1_baseline.csv")
# ---- naive proportions
for c in ("c1", "c2", "c3"):
    nd = R[c]["naive"]
    add(f"{c}/naive/p_users_pct", pp(nd["p1"]), "results.json:%s/naive/p1" % c)
    add(f"{c}/naive/p_nonusers_pct", pp(nd["p0"]), "results.json:%s/naive/p0" % c)
# ---- average effects
ate = pd.read_csv(os.path.join(TAB, "table2_ate.csv"))
for _, r in ate.iterrows():
    k = f"ate/c{r.cohort}/{r.outcome}/{r.method}/{r.estimand}"
    scale = 1 if r.outcome == "n_employed_waves_w2to5" else 100
    add(k + "/est", scale * r.est, "tables/table2_ate.csv"); add(k + "/lo", scale * r.lo, "tables/table2_ate.csv")
    add(k + "/hi", scale * r.hi, "tables/table2_ate.csv"); add(k + "/p", r.p, "tables/table2_ate.csv")
# ---- diagnostics
perf = pd.read_csv(os.path.join(TAB, "tableS_learner_performance.csv"))
for _, r in perf[perf.learner.str.startswith("LightGBM (AIPW")].iterrows():
    for k in ("prop_auroc", "prop_logloss", "out_logloss", "out_brier", "out_auroc", "share_e_lt_002",
              "share_outside_005_095"):
        add(f"perf/c{r.cohort}/{k}", r[k], "tables/tableS_learner_performance.csv")
for c in ("c1", "c2", "c3"):
    for k, v in R[c]["balance"].items():
        add(f"balance/{c}/{k}", v, "results.json:%s/balance" % c)
    for k, v in R[c]["evalue"].items():
        add(f"evalue/{c}/{k}", v, "results.json:%s/evalue" % c)
    for k, v in R[c]["ovb_003"].items():
        add(f"ovb/{c}/{k}", pp(v) if k.startswith(("theta", "ci")) else v, "results.json:%s/ovb_003 (pp for bounds)" % c)
    for k, v in R[c]["attrition"].items():
        add(f"attrition/{c}/{k}", v, "results.json:%s/attrition" % c)
    add(f"{c}/p0_dr_pct", pp(R[c]["p0_dr"]), "results.json:%s/p0_dr" % c)
    for k, v in R[c].get("weights", {}).items():
        add(f"weights/{c}/{k}", v, "results.json:%s/weights" % c)
for c in (2, 3):
    b = pd.read_csv(os.path.join(TAB, f"ovb_benchmarks_c{c}.csv"))
    for _, r in b.iterrows():
        for k in ("cf_y", "cf_d", "rho", "delta_theta", "theta_lo_rho1", "theta_hi_rho1", "ci_lo_rho1", "ci_hi_rho1"):
            if k not in r or pd.isna(r[k]):
                continue
            add(f"ovb_bench/c{c}/{r.benchmark}/{k}", pp(r[k]) if k.endswith("rho1") else r[k], f"tables/ovb_benchmarks_c{c}.csv")
# ---- sensitivity
sens = pd.read_csv(os.path.join(TAB, "table5_sensitivity.csv"))
for _, r in sens.iterrows():
    scale = 1 if "log pre-injury wage" in r.analysis else 100
    k = f"sens/c{r.cohort}/{r.analysis}"
    add(k + "/est", scale * r.est, "tables/table5_sensitivity.csv"); add(k + "/lo", scale * r.lo, "tables/table5_sensitivity.csv")
    add(k + "/hi", scale * r.hi, "tables/table5_sensitivity.csv"); add(k + "/p", r.p, "tables/table5_sensitivity.csv")
    add(k + "/n", r.n, "tables/table5_sensitivity.csv"); add(k + "/n_treated", r.n_treated, "tables/table5_sensitivity.csv")
# ---- heterogeneity
het = pd.read_csv(os.path.join(TAB, "table3b_heterogeneity_tests.csv"))
lab = {0: "c2_oof", 1: "c3_oof", 2: "transport"}
for i, r in het.iterrows():
    L = lab[i]
    for k in ("blp_b2", "blp_b2_lo", "blp_b2_hi", "blp_p", "blp_b1"):
        add(f"het/{L}/{k}", r[k], "tables/table3b_heterogeneity_tests.csv")
    for k in ("gates_q5_q1", "gates_lo", "gates_hi", "autoc", "autoc_lo", "autoc_hi", "qini", "qini_lo", "qini_hi"):
        add(f"het/{L}/{k}_pp", pp(r[k]), "tables/table3b_heterogeneity_tests.csv (x100)")
    # CDDF: p-values aggregated by the median across splits are doubled (cohort-2/3 OOF only)
    mult = 2 if L in ("c2_oof", "c3_oof") else 1
    add(f"het/{L}/gates_p", r["gates_p"], "tables/table3b_heterogeneity_tests.csv")
    add(f"het/{L}/autoc_p_reported", min(1.0, mult * r["autoc_p"]), "table3b autoc_p x2 if median-aggregated (CDDF)")
    if "blp_p_onesided" in r and pd.notna(r.get("blp_p_onesided")):
        add(f"het/{L}/blp_p_onesided", r["blp_p_onesided"], "tables/table3b_heterogeneity_tests.csv")
add("het/transport/autoc_p_onesided", R["transport"]["rate"]["autoc_p_onesided"], "results.json:transport/rate")
for k, v in R["c2"]["cate_oof_summary"].items():
    add(f"cate/c2_oof/{k}", pp(v) if k != "share_pos" else v, "results.json:c2/cate_oof_summary")
for k, v in R["transport"]["tau_summary"].items():
    add(f"cate/transport/{k}", v if k.startswith("corr") else pp(v), "results.json:transport/tau_summary")
add("cate/c2_full_forest_ate_pp", pp(R["c2"]["cf_full_ate"]["est"]), "results.json:c2/cf_full_ate")
g = pd.read_csv(os.path.join(TAB, "table3_gates.csv"))
for _, r in g.iterrows():
    k = f"gates/{r.analysis}/Q{int(r.group)}"
    add(k + "/est", pp(r.est), "tables/table3_gates.csv"); add(k + "/lo", pp(r.lo), "tables/table3_gates.csv")
    add(k + "/hi", pp(r.hi), "tables/table3_gates.csv"); add(k + "/tau_mean", pp(r.tau_mean), "tables/table3_gates.csv")
# ---- modifiers
mt = pd.read_csv(os.path.join(TAB, "table6b_modifier_tests.csv"))
for _, r in mt.iterrows():
    add(f"modtest/c{r.cohort}/{r.modifier}/p", r.p, "tables/table6b_modifier_tests.csv")
    add(f"modtest/c{r.cohort}/{r.modifier}/p_holm", r.p_holm, "tables/table6b_modifier_tests.csv")
mg = pd.read_csv(os.path.join(TAB, "table6_modifier_gates.csv"))
for _, r in mg.iterrows():
    k = f"modgate/c{r.cohort}/{r.modifier}/{r.level}"
    add(k + "/est", pp(r.est), "tables/table6_modifier_gates.csv"); add(k + "/lo", pp(r.lo), "tables/table6_modifier_gates.csv")
    add(k + "/hi", pp(r.hi), "tables/table6_modifier_gates.csv"); add(k + "/n_treated", r.n_treated, "tables/table6_modifier_gates.csv")
# ---- policy
pol = pd.read_csv(os.path.join(TAB, "table4_policy.csv"))
for _, r in pol.iterrows():
    k = f"policy/c{r.cohort}/{r.method}/{r.evaluation}"
    for q in ("gain_vs_none", "gain_vs_all", "gain_vs_random", "value"):
        for s in ("est", "lo", "hi"):
            add(f"{k}/{q}_{s}", pp(r[f"{q}_{s}"]), "tables/table4_policy.csv (x100)")
        add(f"{k}/{q}_p", r[f"{q}_p"], "tables/table4_policy.csv")
    add(f"{k}/frac_treated_pct", pp(r.frac_treated), "tables/table4_policy.csv")
    for q in ("ate_recommended", "ate_recommended_lo", "ate_recommended_hi", "ate_not_recommended",
              "ate_not_recommended_lo", "ate_not_recommended_hi"):
        if pd.notna(r.get(q)):
            add(f"{k}/{q}", pp(r[q]), "tables/table4_policy.csv (x100)")
    for q in ("n_recommended", "n_treated_in_recommended"):
        if pd.notna(r.get(q)):
            add(f"{k}/{q}", r[q], "tables/table4_policy.csv")
K = pd.DataFrame(rows)
K.to_csv(os.path.join(TAB, "key_numbers.csv"), index=False)
print("key numbers:", len(K))
