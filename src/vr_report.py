"""
vr_report.py (version 2) — disclosure control and derivation of every manuscript number.

1. Small-cell suppression: counts < 5 are blanked in the propensity-histogram table (Table 1 cells were
   blanked by run_analysis.py; disability grades 1-3 and 4-7 are merged there to prevent subtraction).
2. Flattens all aggregated outputs into tables/key_numbers.csv (key, value, source). Values are stored on
   their native scale (fractions for effects); the manuscript renderer applies any scaling explicitly.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

OUT = os.environ.get("OUT_DIR", "outputs")
TAB = os.path.join(OUT, "tables")
rows = []


def add(key, value, source):
    if isinstance(value, (bool, np.bool_)):
        value = float(value)
    rows.append(dict(key=key, value=value, source=source))


def suppress():
    p = os.path.join(TAB, "t_propensity_hist.csv")
    if os.path.exists(p):
        h = pd.read_csv(p)
        # persons in suppressed bins per panel line (added 2026-10-15 for the Fig. S1 caption); only sums of >= 5 are kept
        if h["count"].notna().all():
            hid = h[h["count"] < 5].groupby(["cohort", "population", "grade", "group"])["count"].sum()
            for (c, pop, gr, grp), v in hid.items():
                if v >= 5:
                    add(f"hist/{int(c)}/{pop}/{gr}/{grp}/n_in_suppressed_bins", float(v), "tables/t_propensity_hist.csv (before suppression)")
        h["count"] = h["count"].astype(float).where(h["count"] >= 5)
        h.to_csv(p, index=False)


suppress()


def kstr(v):
    if isinstance(v, (float, np.floating)) and float(v).is_integer():
        return str(int(v))
    return str(v)


def flat_csv(name, keycols, prefix, valcols=None):
    p = os.path.join(TAB, name)
    if not os.path.exists(p):
        return
    d = pd.read_csv(p)
    vc = valcols or [c for c in d.columns if c not in keycols]
    for _, r in d.iterrows():
        base = prefix + "/" + "/".join(kstr(r[k]) for k in keycols)
        for c in vc:
            v = r[c]
            if isinstance(v, (int, float, np.integer, np.floating)) and pd.notna(v):
                add(f"{base}/{c}", float(v), f"tables/{name}")


flat_csv("t0_flow.csv", ["cohort"], "flow")
d = pd.read_csv(os.path.join(TAB, "t0_flow.csv"))
for _, r in d.iterrows():
    add(f"flow/{int(r.cohort)}/n_nonusers_graded", r.n_graded - r.users_graded, "t0_flow.csv: n_graded - users_graded")
    add(f"flow/{int(r.cohort)}/pct_outcome_observed", 100 * r.n_outcome / r.n_wave1, "t0_flow.csv: n_outcome/n_wave1")
flat_csv("t1_baseline_graded.csv", ["cohort", "variable"], "t1")
flat_csv("t2_effects.csv", ["cohort", "population", "outcome", "method", "estimand"], "eff")
flat_csv("t_sensitivity.csv", ["cohort", "analysis"], "sens")
flat_csv("t_learner_performance.csv", ["cohort", "population", "learner"], "perf")
flat_csv("t_weights.csv", ["cohort", "population"], "wts")
flat_csv("t_dynamic.csv", ["cohort", "wave"], "dyn")
flat_csv("t_modifiers.csv", ["cohort", "modifier", "level"], "mod")
flat_csv("t_modifier_tests.csv", ["cohort", "modifier"], "modtest")
# Holm adjustment across both cohorts (12 modifier tests), reported as multiplicity context
_mt = pd.read_csv(os.path.join(TAB, "t_modifier_tests.csv"))
_p = _mt["p"].values; _o = np.argsort(_p); _adj = np.empty(len(_p)); _run = 0.0
for _i, _j in enumerate(_o):
    _run = max(_run, (len(_p) - _i) * _p[_j]); _adj[_j] = min(1.0, _run)
for (_, r), a in zip(_mt.iterrows(), _adj):
    add(f"modtest/{int(r.cohort)}/{r.modifier}/p_holm_both_cohorts", float(a), "t_modifier_tests.csv: Holm over all 12 tests (vr_report.py)")
flat_csv("t_ovb_benchmarks.csv", ["cohort", "benchmark"], "ovbb")
flat_csv("t_gates.csv", ["analysis", "group"], "gates")
flat_csv("t_transport.csv", ["source", "target"], "tr")
flat_csv("sim_operating_characteristics.csv", ["test", "sd_pp", "shape"], "sim")
flat_csv("sim_null_method_comparison.csv", ["method"], "simcmp")
flat_csv("simcheck_summary.csv", ["sd_pp"], "simcheck")
flat_csv("t_transport_seeds.csv", ["source", "target", "seed_index"], "trseed")
_sp = os.path.join(TAB, "sim_operating_characteristics.csv")
if os.path.exists(_sp):          # Monte Carlo standard errors of the simulated rejection rates
    for _, r in pd.read_csv(_sp).iterrows():
        base = f"sim/{r.test}/{kstr(r.sd_pp)}/{r['shape']}"
        for col in ("reject_blp", "reject_autoc"):
            add(f"{base}/{col}_mcse", float(np.sqrt(r[col] * (1 - r[col]) / r.reps)), "sim_operating_characteristics.csv: sqrt(p(1-p)/reps)")
b = pd.read_csv(os.path.join(TAB, "t_balance_indicators.csv"))
for (c, pop), g in b.groupby(["cohort", "population"]):
    c = kstr(c)
    add(f"bal/{c}/{pop}/n_indicators", float(len(g)), "tables/t_balance_indicators.csv")   # added 2026-10-15
    for wcol in ("smd_unweighted", "smd_ipw", "smd_overlap"):
        add(f"bal/{c}/{pop}/{wcol}/max_abs", float(g[wcol].abs().max()), "tables/t_balance_indicators.csv")
        add(f"bal/{c}/{pop}/{wcol}/n_gt010", float((g[wcol].abs() > 0.10).sum()), "tables/t_balance_indicators.csv")
    for _, r in g.iterrows():
        for wcol in ("smd_unweighted", "smd_ipw", "smd_overlap"):
            add(f"bal/{c}/{pop}/{wcol}/{r.variable}", float(r[wcol]), "tables/t_balance_indicators.csv")
sp = pd.read_csv(os.path.join(TAB, "t_cddf_splits.csv"))
for c, g in sp.groupby("cohort"):
    for col in ("b2", "autoc", "toc10"):
        for q in (0.05, 0.25, 0.5, 0.75, 0.95):
            add(f"splits/{c}/{col}/q{int(q*100)}", float(g[col].quantile(q)), "tables/t_cddf_splits.csv")
    add(f"splits/{c}/share_p05", float((g["b2_p"] < 0.05).mean()), "tables/t_cddf_splits.csv")
fr = pd.read_csv(os.path.join(TAB, "t_policytree_root_frequency.csv"))
for _, r in fr.iterrows():
    add(f"ptroot/{r.root_split_feature}", float(r["count"]), "tables/t_policytree_root_frequency.csv")
add("ptroot/n_distinct", float(len(fr)), "tables/t_policytree_root_frequency.csv")
for c in (2, 3):
    p = os.path.join(TAB, f"t_cf_c{c}_feature_importance.csv")
    if os.path.exists(p):
        imp = pd.read_csv(p).reset_index(drop=True)
        for i, r in imp.head(6).iterrows():
            add(f"imp/{c}/rank{i+1}/importance", float(r.importance), f"tables/t_cf_c{c}_feature_importance.csv")
flat_csv("t_transport_profile_top20.csv", ["source", "target", "variable"], "prof")

R = json.load(open(os.path.join(OUT, "results.json")))


def walk(o, path):
    if isinstance(o, dict):
        for k, v in o.items():
            walk(v, f"{path}/{k}")
    elif isinstance(o, (int, float)) and not isinstance(o, bool) and o is not None:
        add(f"R{path}", float(o), "results.json:" + path)
    elif isinstance(o, bool):
        add(f"R{path}", float(o), "results.json:" + path)


walk(R, "")
K = pd.DataFrame(rows)
K.to_csv(os.path.join(TAB, "key_numbers.csv"), index=False)
print("key numbers:", len(K))
