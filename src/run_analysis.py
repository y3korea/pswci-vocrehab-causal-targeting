"""
run_analysis.py (version 3) — PSWCI vocational-rehabilitation study: average effects among workers with a
disability grade, heterogeneity tests with CDDF-valid inference, cross-cohort transport test,
budget-constrained prioritisation, sensitivity analyses. Simulation: vr_sim.py, vr_sim_check.py.

Environment: DATA_ROOT (required), PARQUET (optional), OUT_DIR (default ./outputs), QUICK=1 smoke test.
Only aggregated results are written.
"""
from __future__ import annotations

import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import vr_methods as M  # noqa: E402
from vr_data import (build_cohort_frames, make_X, harmonize_columns, ord_multi_index, modifier_groups,  # noqa: E402
                     CATE_EXCLUDE, ADMIN_ONLY, ADMIN_CATEG, CATEG, ORDINAL)

SEED = 20261010
DATA_ROOT = os.environ.get("DATA_ROOT", ".")
PARQUET = os.environ.get("PARQUET")
OUT = os.environ.get("OUT_DIR", "outputs")
QUICK = os.environ.get("QUICK", "0") == "1"
NREP = 2 if QUICK else 10          # primary cross-fitting repetitions
NREP_S = 1 if QUICK else 3         # sensitivity refits
N_SPLITS = 4 if QUICK else 100     # CDDF main/auxiliary splits
TREES_CDDF = 300 if QUICK else 1000
TREES_FULL = 500 if QUICK else 2000
BOOT = 50 if QUICK else 200
MARGIN = 0.05                      # smallest effect size of interest (equivalence margin)
QS = (0.05, 0.10, 0.20)

os.makedirs(os.path.join(OUT, "tables"), exist_ok=True)
LOG = open(os.path.join(OUT, "run_log.txt"), "a", encoding="utf-8")
RES: dict = {}
T0 = time.time()


def log(msg):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')} +{time.time() - T0:6.0f}s] {msg}"
    print(line, flush=True); LOG.write(line + "\n"); LOG.flush()


def put(path, value):
    d = RES
    keys = path.split("/")
    for k in keys[:-1]:
        d = d.setdefault(k, {})
    d[keys[-1]] = value


def tocsv(df, name):
    df.to_csv(os.path.join(OUT, "tables", name), index=False)


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return jsonable(o.tolist())
    return o


log(f"START version-2 pipeline QUICK={QUICK} seed={SEED}")
import sklearn, lightgbm, econml, doubleml, statsmodels, scipy  # noqa: E401,E402
put("meta/versions", {m.__name__: m.__version__ for m in [sklearn, lightgbm, econml, doubleml, statsmodels, pd, np, scipy]})
put("meta/settings", dict(NREP=NREP, NREP_S=NREP_S, N_SPLITS=N_SPLITS, TREES_CDDF=TREES_CDDF, TREES_FULL=TREES_FULL,
                          MARGIN=MARGIN, QUICK=QUICK))
F = build_cohort_frames(DATA_ROOT, PARQUET)

# ---------------------------------------------------------------------------------------------
# 1. Analysis populations, flow, Table 1 and treatment composition
# ---------------------------------------------------------------------------------------------
POP = {}
for c in (1, 2, 3):
    o = F[c][F[c]["y_emp2"].notna()].reset_index(drop=True)
    POP[(c, "all")] = o
    POP[(c, "graded")] = o[o["graded"] == 1].reset_index(drop=True)
    POP[(c, "grade1_12")] = o[o["grade1_12"] == 1].reset_index(drop=True)

flow = []
for c in (1, 2, 3):
    df = F[c]; o = POP[(c, "all")]; g = POP[(c, "graded")]; g12 = POP[(c, "grade1_12")]
    row = dict(cohort=c, n_wave1=len(df), users_wave1=int(df["A"].sum()), n_outcome=len(o), users_outcome=int(o["A"].sum()),
               pct_users_unweighted=100 * o["A"].mean(),
               # weighted prevalence among ALL wave-1 participants with the wave-1 cross-sectional weights (plan section 5;
               # corrected 2026-10-15: until then computed among wave-2 respondents, kept as pct_users_weighted_outcome_pop)
               pct_users_weighted=100 * np.average(df["A"], weights=df["wt_cross_w1"]),
               pct_users_weighted_outcome_pop=100 * np.average(o["A"], weights=o["wt_cross_w1"]),
               n_no_grade=int((o["graded"] == 0).sum()), users_no_grade=int(o.loc[o["graded"] == 0, "A"].sum()),
               n_graded=len(g), users_graded=int(g["A"].sum()), n_grade1_12=len(g12), users_grade1_12=int(g12["A"].sum()),
               late_users=int(o["late_user"].sum()), late_users_graded=int(g["late_user"].sum()),
               n_graded_wave1=int((df["graded"] == 1).sum()), users_graded_wave1=int(df.loc[df["graded"] == 1, "A"].sum()))
    for v in ("union", "firm_size"):
        row[f"pct_missing_{v}"] = 100 * o[v].isna().mean()
        row[f"pct_missing_{v}_graded"] = 100 * g[v].isna().mean()      # primary population (added 2026-10-15)
    row["pct_preinj_poor_health_graded"] = 100 * g["preinj_poor_health"].mean()   # recalled; added 2026-10-15
    flow.append(row); put(f"flow/c{c}", row)
tocsv(pd.DataFrame(flow), "t0_flow.csv")


def t1_rows(o, c):
    A = o["A"].values
    out = []

    def add(label, x, block):
        x = np.asarray(x, float); ok = ~np.isnan(x)
        x1, x0 = x[(A == 1) & ok], x[(A == 0) & ok]
        s = np.sqrt((x1.var(ddof=1) + x0.var(ddof=1)) / 2)
        n1, n0 = int(np.nansum(x1)), int(np.nansum(x0))
        w = o["wt_cross_w1"].values
        out.append(dict(cohort=c, block=block, variable=label, n_users=n1, pct_users=100 * x1.mean(), n_nonusers=n0,
                        pct_nonusers=100 * x0.mean(), smd=(x1.mean() - x0.mean()) / s if s > 0 else 0.0,
                        wpct_users=100 * np.average(x1, weights=w[(A == 1) & ok]),
                        wpct_nonusers=100 * np.average(x0, weights=w[(A == 0) & ok])))
    add("Female", o["female"], "covariate")
    add("Age >= 60 years", (o["age_grp"] == 4), "covariate")
    add("College education or higher", (o["edu"] == 5), "covariate")
    add("Occupational disease", o["disease"], "covariate")
    add("Care <= 3 months", (o["care_dur"] == 1), "covariate")
    add("Care > 1 year", (o["care_dur"] >= 5), "covariate")
    add("Job tenure < 1 year", (o["tenure"] <= 7), "covariate")
    add("Disability grade 1-7", o["disab_cat"].isin([1, 2]), "covariate")
    add("Disability grade 8-9", (o["disab_cat"] == 3), "covariate")
    add("Disability grade 10-12", (o["disab_cat"] == 4), "covariate")
    add("Disability grade 13-14", (o["disab_cat"] == 5), "covariate")
    add("Firm size < 10", o["firm_size"].isin([1, 2]).astype(float).where(o["firm_size"].notna()), "covariate")
    add("Regular employee at injury", (o["job_status"] == 1), "covariate")
    add("Construction industry", (o["industry"] == "construction"), "covariate")
    add("KCOMWEL-funded training (self-report)", o["ktrain"], "composition")
    add("Work-ability evaluation / RTW opinion (self-report)", o["wa_eval"], "composition")
    add("Social rehabilitation (administrative)", o["svc_soc"], "composition")
    if c == 3:
        add("Employer-side RTW support (administrative)", o["svc_owner"], "composition")
    add("Not with injury employer at wave 1 (L)", o["L_notinj"], "composition")
    add("Employed at wave 1", o["emp_w1"], "composition")
    add("Employed at wave 2", o["y_emp2"], "outcome")
    add("With pre-injury employer at wave 2", o["y_rtw2"], "outcome")
    return out


T1 = []
for c in (2, 3):
    T1 += t1_rows(POP[(c, "graded")], c)
T1 = pd.DataFrame(T1)
for g in ("users", "nonusers"):
    small = T1[f"n_{g}"] < 5
    T1.loc[small, [f"n_{g}", f"pct_{g}", f"wpct_{g}"]] = np.nan
tocsv(T1, "t1_baseline_graded.csv")
log("flow and Table 1 written")

# ---------------------------------------------------------------------------------------------
# 2. Average effects
# ---------------------------------------------------------------------------------------------
ATE_ROWS, PERF_ROWS, WEIGHT_ROWS, BAL_ROWS, SENS_ROWS, DYN_ROWS, MOD_ROWS, MOD_TESTS, OVB_ROWS, HIST_ROWS = ([] for _ in range(10))
CACHE = {}


def fit_scores(o, c, extra_cols=None, nrep=NREP, outcome="y_emp2", treat="A", ordinal=None, categ=None, seed=SEED,
               binary_y=True, complete_case=False):
    X, keep = make_X(o, c, extra_cols=extra_cols, ordinal=ordinal, categ=categ, complete_case=complete_case)
    ok = keep.values & o[outcome].notna().values & o[treat].notna().values
    X = X[ok].reset_index(drop=True); oo = o[ok].reset_index(drop=True)
    A = oo[treat].values.astype(int); Y = oo[outcome].values.astype(float)
    M.ORD_IDX = ord_multi_index(X)
    nus = M.crossfit_multi(X.values, A, Y, n_rep=nrep, seed=seed, binary_y=binary_y)
    st, w = M.stack(nus, A, Y, binary_y=binary_y)
    s = M.dr_scores(A, Y, st, 0.02)
    return dict(X=X, o=oo, A=A, Y=Y, nus=nus, nu=st, w=w, s=s)


def add_ate(c, pop, outcome, method, estimand, r, n, nt, note=""):
    ATE_ROWS.append(dict(cohort=c, population=pop, outcome=outcome, method=method, estimand=estimand, est=r["est"],
                         se=r.get("se"), lo=r["lo"], hi=r["hi"], p=r.get("p"), n=n, n_treated=nt, note=note))


def add_sens(c, label, r, n, nt, note=""):
    SENS_ROWS.append(dict(cohort=c, analysis=label, est=r["est"], se=r.get("se"), lo=r["lo"], hi=r["hi"], p=r.get("p"),
                          n=n, n_treated=nt, note=note))


SC = {}
for c in (2, 3):
    for pop in ("graded", "all"):
        o = POP[(c, pop)]
        fs = fit_scores(o, c)
        CACHE[(c, pop)] = fs
        A, Y, s, nu = fs["A"], fs["Y"], fs["s"], fs["nu"]
        n, nt = len(A), int(A.sum())
        G = s["G"]
        crude = dict(est=Y[A == 1].mean() - Y[A == 0].mean(),
                     se=np.sqrt(Y[A == 1].var(ddof=1) / nt + Y[A == 0].var(ddof=1) / (n - nt)))
        crude.update(lo=crude["est"] - 1.96 * crude["se"], hi=crude["est"] + 1.96 * crude["se"], p1=Y[A == 1].mean(),
                     p0=Y[A == 0].mean())
        add_ate(c, pop, "employed_w2", "Unadjusted", "ATE", crude, n, nt)
        r_ate = M.mean_ci(G); add_ate(c, pop, "employed_w2", "AIPW (stacked)", "ATE", r_ate, n, nt)
        r_att = M.att(A, Y, nu); add_ate(c, pop, "employed_w2", "AIPW (stacked)", "ATT", r_att, n, nt)
        r_ato = M.ato(G, s["e_raw"]); add_ate(c, pop, "employed_w2", "AIPW (stacked)", "ATO", r_ato, n, nt)
        for lo_, hi_ in ((0.05, 0.95), (0.10, 0.90)):
            k = (s["e_raw"] >= lo_) & (s["e_raw"] <= hi_)
            add_ate(c, pop, "employed_w2", "AIPW (stacked)", f"ATE trimmed [{lo_},{hi_}]", M.mean_ci(G[k]), int(k.sum()),
                    int(A[k].sum()))
        for L in ("lgbm", "rf", "ridge"):
            sl = M.dr_scores(A, Y, fs["nus"][L], 0.02)
            add_ate(c, pop, "employed_w2", f"AIPW ({L} only)", "ATE", M.mean_ci(sl["G"]), n, nt)
        put(f"c{c}/{pop}/stack_weights", fs["w"])
        for L in list(fs["nus"]) + ["stacked"]:
            nuL = fs["nus"][L] if L != "stacked" else nu
            m = M.nuisance_metrics(nuL, A, Y); m.update(cohort=c, population=pop, learner=L)
            PERF_ROWS.append(m)
        e = s["e"]; w_ate = A / e + (1 - A) / (1 - e)
        wt1 = w_ate[A == 1]
        WEIGHT_ROWS.append(dict(cohort=c, population=pop, n=n, n_treated=nt,
                                n_e_lt002=int((s["e_raw"] < 0.02).sum()),
                                n_treated_clipped=int(((s["e_raw"] < 0.02) & (A == 1)).sum()),
                                n_control_clipped=int(((s["e_raw"] > 0.98) & (A == 0)).sum()),
                                ess_treated_ipw=float(wt1.sum() ** 2 / (wt1 ** 2).sum()), max_w_treated=float(wt1.max()),
                                share_outside_005_095=float(np.mean((s["e_raw"] < 0.05) | (s["e_raw"] > 0.95)))))
        # propensity-score distributions (aggregated bin counts; small cells blanked later by vr_report.py)
        bins = np.linspace(0, 1, 51)
        gr = fs["o"]["graded"].values
        for lab, msk in (("users", A == 1), ("nonusers", A == 0)):
            for glab, gm in (("graded", gr == 1), ("no_grade", gr == 0)):
                h, _ = np.histogram(s["e_raw"][msk & gm], bins)
                HIST_ROWS.extend(dict(cohort=c, population=pop, group=lab, grade=glab, bin_lo=bins[i], bin_hi=bins[i + 1],
                                      count=int(h[i])) for i in range(len(h)))
        if pop == "all":
            ng = gr == 0
            put(f"c{c}/all/no_grade_share_e_lt002", float(np.mean(s["e_raw"][ng] < 0.02)))
            put(f"c{c}/all/dr_mean_no_grade", M.mean_ci(G[ng])); put(f"c{c}/all/dr_mean_graded", M.mean_ci(G[~ng]))
        I = M.indicator_frame(fs["o"])
        h = s["e_raw"] * (1 - s["e_raw"]); w_ato = np.where(A == 1, 1 - s["e_raw"], s["e_raw"])
        b0 = M.smd_table(I, A); b1 = M.smd_table(I, A, w_ate); b2 = M.smd_table(I, A, w_ato)
        b = pd.DataFrame(dict(variable=b0["variable"], smd_unweighted=b0["smd"], smd_ipw=b1["smd"].values,
                              smd_overlap=b2["smd"].values, cohort=c, population=pop))
        BAL_ROWS.append(b)
        if pop == "graded":
            SC[c] = dict(G=G, G0=s["G0"], G1=s["G1"], A=A, Y=Y, e=s["e_raw"], X=fs["X"], o=fs["o"], nu=nu)
            # survey-weighted (wave-2 longitudinal weights; design-based SE with cohort-3 strata)
            wt = fs["o"]["wtlong_w2"].values.astype(float)
            strata = fs["o"]["strata"].values if c == 3 and fs["o"]["strata"].notna().all() else None
            r_w = M.mean_ci(G, w=wt, strata=strata)
            add_ate(c, pop, "employed_w2", "AIPW (stacked), survey-weighted", "ATE", r_w, n, nt)
            put(f"c{c}/graded/weights", dict(kish_ess=float(wt.sum() ** 2 / (wt ** 2).sum()),
                                             max_over_median=float(wt.max() / np.median(wt))))
            put(f"c{c}/graded/tost_ate", M.tost(r_ate["est"], r_ate["se"], MARGIN))
            put(f"c{c}/graded/tost_att", M.tost(r_att["est"], r_att["se"], MARGIN))
            put(f"c{c}/graded/tost_ato", M.tost(r_ato["est"], r_ato["se"], MARGIN))
            # planned effect modifiers (Holm within cohort)
            Gm = modifier_groups(fs["o"])
            pt = []
            for mod in Gm.columns:
                tab, test = M.subgroup_effects(G, Gm[mod], A); tab["modifier"] = mod; tab["cohort"] = c
                MOD_ROWS.append(tab); pt.append(dict(cohort=c, modifier=mod, **test))
            pt = pd.DataFrame(pt); pt["p_holm_within_cohort"] = M.holm(pt["p"].values); MOD_TESTS.append(pt)
        else:
            wt = fs["o"]["wtlong_w2"].values.astype(float)
            strata = fs["o"]["strata"].values if c == 3 and fs["o"]["strata"].notna().all() else None
            add_ate(c, pop, "employed_w2", "AIPW (stacked), survey-weighted", "ATE", M.mean_ci(G, w=wt, strata=strata), n, nt)
            put(f"c{c}/all/weights", dict(kish_ess=float(wt.sum() ** 2 / (wt ** 2).sum()),
                                          max_over_median=float(wt.max() / np.median(wt)),
                                          no_grade_weight_share=float(wt[fs["o"]["graded"].values == 0].sum() / wt.sum())))
        log(f"cohort {c} {pop}: ATE {100*r_ate['est']:.2f} ATT {100*r_att['est']:.2f} ATO {100*r_ato['est']:.2f} "
            f"weights {fs['w']['e']}")

# pooled estimate and equivalence
for est in ("ATE", "ATT", "ATO"):
    rows = [r for r in ATE_ROWS if r["population"] == "graded" and r["method"] == "AIPW (stacked)" and r["estimand"] == est
            and r["outcome"] == "employed_w2"]
    pl = M.pooled(rows); put(f"pooled/{est}", pl); put(f"pooled/{est}_tost", M.tost(pl["est"], pl["se"], MARGIN))
log("average effects and pooled estimate done")

# ---------------------------------------------------------------------------------------------
# 3. DoubleML checks, omitted-variable-bias bounds and benchmarks (graded population)
# ---------------------------------------------------------------------------------------------
for c in (2, 3):
    fs = CACHE[(c, "graded")]
    X, A, Y = fs["X"], fs["A"], fs["Y"]
    M.ORD_IDX = ord_multi_index(X)
    r, irm, names = M.doubleml_irm(X, A, Y, "rf", "ATE", n_rep=NREP_S + 2, seed=SEED, return_model=True)
    add_ate(c, "graded", "employed_w2", "DoubleML IRM (random forest)", "ATE", r, len(A), int(A.sum()))
    rt = M.doubleml_irm(X, A, Y, "rf", "ATTE", n_rep=NREP_S + 2, seed=SEED)
    add_ate(c, "graded", "employed_w2", "DoubleML IRM (random forest)", "ATT", rt, len(A), int(A.sum()))
    b03 = M.doubleml_bounds(irm, 0.03, 0.03); put(f"c{c}/ovb_003", b03)
    # confounding strength (cf_y = cf_d = k) at which the upper bound reaches +MARGIN
    ks = np.linspace(0.001, 0.30, 300)
    ups = np.array([M.doubleml_bounds(irm, k, k)["theta_hi"] for k in ks])
    k_star = float(ks[np.argmax(ups >= MARGIN)]) if (ups >= MARGIN).any() else np.nan
    put(f"c{c}/ovb_k_to_mask_margin", k_star)
    grid = np.round(np.arange(0.0, 0.205, 0.01), 3)
    Gup = np.array([[M.doubleml_bounds(irm, cy, cd)["theta_hi"] for cd in grid] for cy in grid])
    pd.DataFrame(Gup, index=grid, columns=grid).to_csv(os.path.join(OUT, "tables", f"ovb_grid_c{c}.csv"))
    inv = {v: k for k, v in names.items()}
    bench = {"Disability grade": ["disab_cat"], "Care duration": ["care_dur"], "Age group": ["age_grp"]}
    for lab, cols in bench.items():
        bm = irm.sensitivity_benchmark(benchmarking_set=[inv[x] for x in cols])
        row = dict(cohort=c, benchmark=lab, cf_y=float(bm["cf_y"].iloc[0]), cf_d=float(bm["cf_d"].iloc[0]),
                   rho=float(bm["rho"].iloc[0]), delta_theta=float(bm["delta_theta"].iloc[0]))
        row.update({f"{k}_rho1": v for k, v in M.doubleml_bounds(irm, row["cf_y"], row["cf_d"]).items() if k.startswith(("theta", "ci"))})
        OVB_ROWS.append(row)
    # benchmark: job attachment L (not with injury employer at wave 1) — a long model including L
    oL = fs["o"]
    XL = X.copy(); XL["L_notinj"] = oL["L_notinj"].fillna(oL["L_notinj"].mean()).values
    rL, irmL, namesL = M.doubleml_irm(XL, A, Y, "rf", "ATE", n_rep=NREP_S + 2, seed=SEED, return_model=True)
    invL = {v: k for k, v in namesL.items()}
    bm = irmL.sensitivity_benchmark(benchmarking_set=[invL["L_notinj"]])
    row = dict(cohort=c, benchmark="Job attachment L (wave 1)", cf_y=float(bm["cf_y"].iloc[0]), cf_d=float(bm["cf_d"].iloc[0]),
               rho=float(bm["rho"].iloc[0]), delta_theta=float(bm["delta_theta"].iloc[0]))
    row.update({f"{k}_rho1": v for k, v in M.doubleml_bounds(irm, row["cf_y"], row["cf_d"]).items() if k.startswith(("theta", "ci"))})
    OVB_ROWS.append(row)
    log(f"cohort {c}: DoubleML/OVB done (k* = {k_star})")
tocsv(pd.DataFrame(OVB_ROWS), "t_ovb_benchmarks.csv")

# ---------------------------------------------------------------------------------------------
# 4. Sensitivity analyses (graded population unless stated; stacked learner, NREP_S repetitions)
# ---------------------------------------------------------------------------------------------
def sens(c, label, o, **kw):
    fs = fit_scores(o, c, nrep=NREP_S, **kw)
    r = M.mean_ci(fs["s"]["G"]); add_sens(c, label, r, len(fs["A"]), int(fs["A"].sum()))
    return fs, r


for c in (2, 3):
    g = POP[(c, "graded")]
    fs0 = CACHE[(c, "graded")]
    add_sens(c, "Primary (stacked, 10 repetitions)", M.mean_ci(fs0["s"]["G"]), len(fs0["A"]), int(fs0["A"].sum()))
    sens(c, "Primary specification refit (3 repetitions)", g)
    fsL, _ = sens(c, "+ job attachment L (not with injury employer at wave 1)", g, extra_cols=["L_notinj"])
    if c == 2:
        sens(c, "+ left injury employer by wave 1 (F001001)", g, extra_cols=["L_left"])
        sens(c, "+ left injury employer before April 2018", g, extra_cols=["L_left_pre"])
    else:   # cohort 3: separation dated before the April-2023 extraction (added 2026-10-15; amendment 12)
        sens(c, "+ left injury employer before April 2023", g, extra_cols=["L_left_pre"])
    sens(c, "Grades 1-12 only (statutory training eligibility)", POP[(c, "grade1_12")])
    sens(c, "Without care duration", g, ordinal=[v for v in ORDINAL if v != "care_dur"])
    sens(c, "Administrative covariates only", g, ordinal=ADMIN_ONLY, categ={k: CATEG[k] for k in ADMIN_CATEG})
    sens(c, "Excluding late users", g[g["late_user"] == 0].reset_index(drop=True))
    sens(c, "+ social rehabilitation use", g, extra_cols=["svc_soc"])
    sens(c, "No social rehabilitation use", g[g["svc_soc"] == 0].reset_index(drop=True))
    if c == 3:
        sens(c, "Controls without employer-side support", g[~((g["A"] == 0) & (g["svc_owner"] == 1))].reset_index(drop=True))
        go = g[g["A"] == 0].copy(); go["A_owner"] = go["svc_owner"]
        fso = fit_scores(go.reset_index(drop=True), c, nrep=NREP_S, treat="A_owner")
        add_sens(c, "[Other contrast] employer-side support only vs none", M.mean_ci(fso["s"]["G"]), len(fso["A"]),
                 int(fso["A"].sum()))
    sens(c, "+ employer-side proxies and pre-injury wage", g, extra_cols=["emp_contact", "job_cover", "log_wage"])
    sens(c, "+ recalled work ability after care", g, extra_cols=["work_ability_postcare"])
    sens(c, "Complete-case covariates", g, complete_case=True)
    # IPCW for wave-2 non-response: response model on X, A, wave-1 employment and wave-1 poor health
    full = F[c][F[c]["graded"] == 1].reset_index(drop=True)
    Xf, _ = make_X(full, c, extra_cols=["emp_w1", "poor_health"])
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    R = full["y_emp2"].notna().values.astype(int)
    Z = np.column_stack([StandardScaler().fit_transform(Xf.values), full["A"].values])
    pr = LogisticRegression(C=1.0, max_iter=5000).fit(Z, R).predict_proba(Z)[:, 1]
    ipcw = (1 / pr)[R == 1]
    add_sens(c, "IPCW for wave-2 non-response", M.mean_ci(fs0["s"]["G"], w=ipcw), len(fs0["A"]), int(fs0["A"].sum()))
    put(f"c{c}/ipcw", dict(min=float(ipcw.min()), max=float(ipcw.max()), resp_users=float(R[full["A"].values == 1].mean()),
                           resp_nonusers=float(R[full["A"].values == 0].mean())))
    if c == 2:
        alt = F[2][(F[2]["graded"] == 1) & F[2]["emp_w3"].notna() & F[2]["svc_job_w2ext"].notna()].reset_index(drop=True)
        fsa = fit_scores(alt, 2, nrep=NREP_S, outcome="emp_w3", treat="svc_job_w2ext")
        add_sens(2, "Alternative design: use by Nov-2019 extraction, wave-3 outcome", M.mean_ci(fsa["s"]["G"]),
                 len(fsa["A"]), int(fsa["A"].sum()))
    # placebo pre-treatment outcome (balance check): log pre-injury wage
    fsp = fit_scores(g[g["log_wage"].notna()].reset_index(drop=True), c, nrep=NREP_S, outcome="log_wage", binary_y=False)
    add_sens(c, "[Placebo] log pre-injury wage (log points)", M.mean_ci(fsp["s"]["G"]), len(fsp["A"]), int(fsp["A"].sum()))
    # exploratory: original employer outcome, with and without L
    fr = fit_scores(g, c, nrep=NREP_S, outcome="y_rtw2")
    add_ate(c, "graded", "rtw_original_w2", "AIPW (stacked)", "ATE", M.mean_ci(fr["s"]["G"]), len(fr["A"]), int(fr["A"].sum()))
    frL = fit_scores(g, c, nrep=NREP_S, outcome="y_rtw2", extra_cols=["L_notinj"])
    add_ate(c, "graded", "rtw_original_w2", "AIPW (stacked) + L", "ATE", M.mean_ci(frL["s"]["G"]), len(frL["A"]), int(frL["A"].sum()))
    if c == 2:
        frL2 = fit_scores(g, c, nrep=NREP_S, outcome="y_rtw2", extra_cols=["L_left"])
        add_ate(c, "graded", "rtw_original_w2", "AIPW (stacked) + L_left", "ATE", M.mean_ci(frL2["s"]["G"]), len(frL2["A"]),
                int(frL2["A"].sum()))
    # dated separation (before the April-2018 / April-2023 extraction), both cohorts (cohort 3 added 2026-10-15)
    frL3 = fit_scores(g, c, nrep=NREP_S, outcome="y_rtw2", extra_cols=["L_left_pre"])
    add_ate(c, "graded", "rtw_original_w2", "AIPW (stacked) + L dated", "ATE", M.mean_ci(frL3["s"]["G"]), len(frL3["A"]),
            int(frL3["A"].sum()))
    # exploratory: employment among workers no longer with the injury employer at wave 1 (re-employment)
    sep = g[g["L_notinj"] == 1].reset_index(drop=True)
    fsep = fit_scores(sep, c, nrep=NREP_S)
    add_ate(c, "graded, L=1", "employed_w2", "AIPW (stacked)", "ATE", M.mean_ci(fsep["s"]["G"]), len(fsep["A"]), int(fsep["A"].sum()))
    att_ = g[g["L_notinj"] == 0].reset_index(drop=True)
    if att_["A"].sum() >= 20:
        fatt = fit_scores(att_, c, nrep=NREP_S)
        add_ate(c, "graded, L=0", "employed_w2", "AIPW (stacked)", "ATE", M.mean_ci(fatt["s"]["G"]), len(fatt["A"]),
                int(fatt["A"].sum()))
    # dynamic profile with IPCW (graded)
    waves = range(1, 6) if c == 2 else range(1, 3)
    for w in waves:
        col = f"emp_w{w}"
        gw = full[full[col].notna()].reset_index(drop=True)
        fsw = fit_scores(gw, c, nrep=NREP_S, outcome=col)
        if w == 1:
            rw = M.mean_ci(fsw["s"]["G"])
        else:
            Rw = full[col].notna().values.astype(int)
            prw = LogisticRegression(C=1.0, max_iter=5000).fit(Z, Rw).predict_proba(Z)[:, 1]
            rw = M.mean_ci(fsw["s"]["G"], w=(1 / prw)[Rw == 1])
        DYN_ROWS.append(dict(cohort=c, wave=w, n=len(fsw["A"]), n_treated=int(fsw["A"].sum()), **rw))
    log(f"cohort {c}: sensitivity analyses and dynamic profile done")
# all workers (including those without a disability grade): original-employer outcome with and without L, and IPCW
for c in (2, 3):
    oa = POP[(c, "all")]
    fr = fit_scores(oa, c, nrep=NREP_S, outcome="y_rtw2")
    add_ate(c, "all", "rtw_original_w2", "AIPW (stacked)", "ATE", M.mean_ci(fr["s"]["G"]), len(fr["A"]), int(fr["A"].sum()))
    frL = fit_scores(oa, c, nrep=NREP_S, outcome="y_rtw2", extra_cols=["L_notinj"])
    add_ate(c, "all", "rtw_original_w2", "AIPW (stacked) + L", "ATE", M.mean_ci(frL["s"]["G"]), len(frL["A"]), int(frL["A"].sum()))
    if c == 2:
        frL2 = fit_scores(oa, c, nrep=NREP_S, outcome="y_rtw2", extra_cols=["L_left"])
        add_ate(c, "all", "rtw_original_w2", "AIPW (stacked) + L_left", "ATE", M.mean_ci(frL2["s"]["G"]), len(frL2["A"]),
                int(frL2["A"].sum()))
    fea = fit_scores(oa, c, nrep=NREP_S, extra_cols=["L_notinj"])
    add_ate(c, "all", "employed_w2", "AIPW (stacked) + L", "ATE", M.mean_ci(fea["s"]["G"]), len(fea["A"]), int(fea["A"].sum()))
    fullA = F[c].reset_index(drop=True)
    XfA, _ = make_X(fullA, c, extra_cols=["emp_w1", "poor_health"])
    RA = fullA["y_emp2"].notna().values.astype(int)
    ZA = np.column_stack([StandardScaler().fit_transform(XfA.values), fullA["A"].values])
    prA = LogisticRegression(C=1.0, max_iter=5000).fit(ZA, RA).predict_proba(ZA)[:, 1]
    ipA = (1 / prA)[RA == 1]
    fsA = CACHE[(c, "all")]
    assert len(ipA) == len(fsA["A"])
    add_ate(c, "all", "employed_w2", "AIPW (stacked), IPCW", "ATE", M.mean_ci(fsA["s"]["G"], w=ipA), len(fsA["A"]), int(fsA["A"].sum()))
    put(f"c{c}/all/attrition", dict(n_wave1=int(len(RA)), n_wave2_outcome=int(RA.sum()), resp_users=float(RA[fullA["A"].values == 1].mean()),
                                    resp_nonusers=float(RA[fullA["A"].values == 0].mean()), ipcw_min=float(ipA.min()), ipcw_max=float(ipA.max())))
log("all-worker original-employer and IPCW analyses done")

# ---- post hoc additions (analysis plan, amendment 11) ----------------------------------------------------------
def _sens_row(c, lab):
    return [x for x in SENS_ROWS if x["cohort"] == c and x["analysis"] == lab][0]


for key, (lab2, lab3) in (("grade1_12", ("Grades 1-12 only (statutory training eligibility)",) * 2),
                          ("ATE_L", ("+ left injury employer before April 2018",
                                     "+ left injury employer before April 2023"))):
    rows_ = [_sens_row(2, lab2), _sens_row(3, lab3)]
    pl = M.pooled(rows_); put(f"pooled/{key}", pl); put(f"pooled/{key}_tost", M.tost(pl["est"], pl["se"], MARGIN))
    for c, r in zip((2, 3), rows_):
        put(f"c{c}/graded/tost_{key}", M.tost(r["est"], r["se"], MARGIN))
EB = {}
for c in (2, 3):
    fs = CACHE[(c, "graded")]
    Ib = M.indicator_frame(fs["o"])
    rb = M.balanced_aipw(Ib.values, fs["A"], fs["Y"], fs["nu"])
    EB[c] = rb; put(f"c{c}/graded/entropy_balance", rb)
    add_sens(c, "Entropy-balancing weights + stacked outcome models", rb, len(fs["A"]), int(fs["A"].sum()),
             note=f"constraints={rb['n_constraints']}; max standardised imbalance={rb['max_std_imbalance']:.1e}")
pl = M.pooled([EB[2], EB[3]]); put("pooled/ATE_eb", pl); put("pooled/ATE_eb_tost", M.tost(pl["est"], pl["se"], MARGIN))
pl = M.pooled([EB[2], [r for r in ATE_ROWS if r["cohort"] == 3 and r["population"] == "graded" and r["method"] == "AIPW (stacked)"
                       and r["estimand"] == "ATE" and r["outcome"] == "employed_w2"][0]])
put("pooled/ATE_eb2_primary3", pl); put("pooled/ATE_eb2_primary3_tost", M.tost(pl["est"], pl["se"], MARGIN))
for c in (2, 3):     # separation dating among all wave-1 participants (cohort 3 added 2026-10-15)
    d2 = F[c]; left = (d2["L_left"] == 1).values; usr = (d2["A"] == 1).values; grd = (d2["graded"] == 1).values
    pre = (d2["L_left_pre"] == 1).values; dated = (d2["left_year"].notna() & d2["left_month"].between(1, 12)).values
    put(f"c{c}/L_dating", dict(n_left=int(left.sum()), share_pre=float(pre[left].mean()), share_dated=float(dated[left].mean()),
                               n_left_users=int((left & usr).sum()), share_pre_users=float(pre[left & usr].mean()),
                               n_left_graded=int((left & grd).sum()), share_pre_graded=float(pre[left & grd].mean())))
log("post hoc pooled, entropy-balancing and L-dating analyses done")
for c in (1,):
    g = POP[(1, "graded")]
    f1 = fit_scores(g, 1, nrep=NREP_S)
    add_ate(1, "graded", "employed_w2", "AIPW (stacked)", "ATE", M.mean_ci(f1["s"]["G"]), len(f1["A"]), int(f1["A"].sum()))
    add_ate(1, "graded", "employed_w2", "AIPW (stacked)", "ATT", M.att(f1["A"], f1["Y"], f1["nu"]), len(f1["A"]), int(f1["A"].sum()))
tocsv(pd.DataFrame(ATE_ROWS), "t2_effects.csv"); tocsv(pd.DataFrame(SENS_ROWS), "t_sensitivity.csv")
tocsv(pd.DataFrame(PERF_ROWS), "t_learner_performance.csv"); tocsv(pd.DataFrame(WEIGHT_ROWS), "t_weights.csv")
tocsv(pd.concat(BAL_ROWS), "t_balance_indicators.csv"); tocsv(pd.DataFrame(DYN_ROWS), "t_dynamic.csv")
tocsv(pd.DataFrame(HIST_ROWS), "t_propensity_hist.csv")
MOD = pd.concat(MOD_ROWS)
MOD.loc[MOD["n_treated"] < 20, ["est", "lo", "hi", "se", "p"]] = np.nan   # unstable subgroups suppressed
tocsv(MOD, "t_modifiers.csv"); tocsv(pd.concat(MOD_TESTS), "t_modifier_tests.csv")
log("sensitivity tables written")

# ---------------------------------------------------------------------------------------------
# 5. Heterogeneity: CDDF main/auxiliary splits (graded population)
# ---------------------------------------------------------------------------------------------
from joblib import Parallel, delayed  # noqa: E402

HET, SPLIT_ROWS, GATES_ROWS = {}, [], []
for c in (2, 3):
    fs = CACHE[(c, "graded")]
    X = fs["X"]; Xcf = X.drop(columns=[v for v in CATE_EXCLUDE if v in X.columns])
    seeds = [SEED + 101 * s for s in range(N_SPLITS)]
    res = Parallel(n_jobs=M.N_JOBS, max_nbytes=None)(delayed(M.cddf_split)(X.values, fs["A"], fs["Y"], Xcf.values, sd, TREES_CDDF, BOOT)
                                     for sd in seeds)
    agg, gat = M.aggregate_splits(res)
    HET[c] = agg; put(f"het/c{c}_internal", agg)
    gat["cohort"] = c; gat["analysis"] = f"cohort {c} internal (CDDF)"; GATES_ROWS.append(gat)
    for i, r in enumerate(res):
        SPLIT_ROWS.append(dict(cohort=c, split=i, b2=r["blp"]["b2"], b2_se=r["blp"]["b2_se"], b2_p=r["blp"]["b2_p"],
                               autoc=r["toc"]["autoc"], toc10=r["toc"]["toc10"], gates_q5q1=r["gdiff"]["est"]))
    log(f"cohort {c}: CDDF heterogeneity ({N_SPLITS} splits) b2={agg['blp_b2']:.3f} [{agg['blp_b2_lo']:.3f},{agg['blp_b2_hi']:.3f}]")
tocsv(pd.DataFrame(SPLIT_ROWS), "t_cddf_splits.csv")

# ---------------------------------------------------------------------------------------------
# 6. Cross-cohort transport test (cohort 2 -> 3 and 3 -> 2) with covariate-shift diagnostics
# ---------------------------------------------------------------------------------------------
X2, X3 = harmonize_columns(CACHE[(2, "graded")]["X"], CACHE[(3, "graded")]["X"])
X2cf = X2.drop(columns=[v for v in CATE_EXCLUDE if v in X2.columns]); X3cf = X3.drop(columns=[v for v in CATE_EXCLUDE if v in X3.columns])
from sklearn.model_selection import cross_val_predict  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
Xp = np.vstack([X2cf.values, X3cf.values]); Cp = np.r_[np.ones(len(X2cf)), np.zeros(len(X3cf))]
from sklearn.model_selection import StratifiedKFold as _SKF  # noqa: E402
pc = cross_val_predict(M.lgbm_clf(SEED), Xp, Cp, cv=_SKF(5, shuffle=True, random_state=SEED), method="predict_proba")[:, 1]
put("transport/cohort_classifier_auroc", float(roc_auc_score(Cp, pc)))
p3 = np.clip(pc[Cp == 0], 0.01, 0.99); p2 = np.clip(pc[Cp == 1], 0.01, 0.99)
w_3to2 = (p3 / (1 - p3)); w_3to2 /= w_3to2.mean()      # reweights cohort 3 towards cohort 2 covariates
w_2to3 = ((1 - p2) / p2); w_2to3 /= w_2to3.mean()
put("transport/importance_weight_ess_c3", float(w_3to2.sum() ** 2 / (w_3to2 ** 2).sum()))
TR, PROF = [], []
for src, tgt, Xs, Xt, wimp in ((2, 3, X2cf, X3cf, w_3to2), (3, 2, X3cf, X2cf, w_2to3)):
    fs_s = CACHE[(src, "graded")]
    cf = M.make_cf(SEED, TREES_FULL, n_jobs=M.N_JOBS, cv=5)
    cf.fit(fs_s["Y"].astype(int), fs_s["A"], X=Xs.values)
    out, gat, tau = M.transport(cf, Xt.values, SC[tgt]["G"], SC[tgt]["A"], w=wimp, boot=500, seed=SEED,
                                Y_target=SC[tgt]["Y"], nu_target=SC[tgt]["nu"])
    _age = pd.get_dummies(SC[tgt]["o"]["age_grp"].astype(int), prefix="age", drop_first=True).astype(float).values
    ba = M.blp_adjusted(SC[tgt]["G"], tau, _age)
    out.update(blp_b2_ageadj=ba["b2"], blp_b2_ageadj_lo=ba["b2_lo"], blp_b2_ageadj_hi=ba["b2_hi"], blp_b2_ageadj_p1=ba["b2_p1"])
    out.update(source=src, target=tgt); TR.append(out); put(f"transport/c{src}_to_c{tgt}", out)
    gat["cohort"] = tgt; gat["analysis"] = f"cohort {src} forest applied to cohort {tgt}"; GATES_ROWS.append(gat)
    imp = pd.DataFrame(dict(feature=Xs.columns, importance=cf.feature_importances_)).sort_values("importance", ascending=False)
    tocsv(imp, f"t_cf_c{src}_feature_importance.csv")
    tau_in = cf.effect(Xs.values).ravel()
    put(f"transport/c{src}_in_sample_tau_sd", float(np.std(tau_in)))
    # profile of the target workers the transported forest would prioritise (top 20%) vs the rest (aggregated)
    top = tau >= np.quantile(tau, 0.80)
    It = M.indicator_frame(CACHE[(tgt, "graded")]["o"])
    prof = pd.DataFrame(dict(variable=It.columns, top20=It[top].mean().values, rest=It[~top].mean().values))
    prof["source"] = src; prof["target"] = tgt; PROF.append(prof)
    log(f"transport {src}->{tgt}: b2={out['blp_b2']:.3f} [{out['blp_b2_lo']:.3f},{out['blp_b2_hi']:.3f}] AUTOC={out['autoc']:.4f}")
SEEDROWS = []
for src, tgt, Xs, Xt in ((2, 3, X2cf, X3cf), (3, 2, X3cf, X2cf)):
    fs_s = CACHE[(src, "graded")]
    _age = pd.get_dummies(SC[tgt]["o"]["age_grp"].astype(int), prefix="age", drop_first=True).astype(float).values
    for k in range(2 if QUICK else 8):
        cfk = M.make_cf(SEED + 1000 + k, TREES_FULL, n_jobs=M.N_JOBS, cv=5)
        cfk.fit(fs_s["Y"].astype(int), fs_s["A"], X=Xs.values)
        tk = cfk.effect(Xt.values).ravel()
        b = M.blp(SC[tgt]["G"], tk); ba = M.blp_adjusted(SC[tgt]["G"], tk, _age)
        SEEDROWS.append(dict(source=src, target=tgt, seed_index=k, b2=b["b2"], b2_p1=b["b2_p1"], b2_p=b["b2_p"],
                             b2_ageadj=ba["b2"], b2_ageadj_p1=ba["b2_p1"]))
SD_ = pd.DataFrame(SEEDROWS); tocsv(SD_, "t_transport_seeds.csv")
for (src, tgt), g_ in SD_.groupby(["source", "target"]):
    put(f"transport/seeds_c{src}_to_c{tgt}", dict(b2_min=g_["b2"].min(), b2_max=g_["b2"].max(), p1_max=g_["b2_p1"].max(),
                                                   p1_min=g_["b2_p1"].min(), ageadj_min=g_["b2_ageadj"].min(),
                                                   ageadj_max=g_["b2_ageadj"].max(), ageadj_p1_min=g_["b2_ageadj_p1"].min(),
                                                   ageadj_p1_max=g_["b2_ageadj_p1"].max(), n_seeds=len(g_)))
log("transport seed sensitivity done")
tocsv(pd.DataFrame(TR), "t_transport.csv"); tocsv(pd.concat(GATES_ROWS), "t_gates.csv")
tocsv(pd.concat(PROF), "t_transport_profile_top20.csv")

# ---------------------------------------------------------------------------------------------
# 7. Policy-tree instability and optimism (supplement): greedy depth-2 trees on cohort-2 DR scores
# ---------------------------------------------------------------------------------------------
from econml.policy import PolicyTree  # noqa: E402
from sklearn.model_selection import KFold  # noqa: E402

g2 = SC[2]; Xt = X2cf.reset_index(drop=True)
roots, rows = [], []
rng = np.random.default_rng(SEED)
for b in range(20 if QUICK else 100):
    i = rng.integers(0, len(g2["G"]), len(g2["G"]))
    pt = PolicyTree(max_depth=2, min_samples_leaf=150, honest=False, random_state=b)
    pt.fit(Xt.values[i], np.column_stack([g2["G0"][i], g2["G1"][i]]))
    f = pt.tree_.feature[0]
    roots.append(Xt.columns[f] if f >= 0 else "(no split)")
freq = pd.Series(roots).value_counts().reset_index(); freq.columns = ["root_split_feature", "count"]
tocsv(freq, "t_policytree_root_frequency.csv")
# in-sample vs nested cross-fitted value of the greedy tree (vs treat none), nuisances refit within training folds
vals_in, vals_cv, vals_rand = [], [], []
pt_full = PolicyTree(max_depth=2, min_samples_leaf=150, honest=False, random_state=SEED)
pt_full.fit(Xt.values, np.column_stack([g2["G0"], g2["G1"]]))
pi_in = pt_full.predict(Xt.values)
t_ = pt_full.tree_
def _desc(node, depth=0):
    pad = "  " * depth
    if t_.children_left[node] == -1:
        v = t_.value[node].ravel()
        return [f"{pad}leaf n={int(t_.n_node_samples[node])}: {'treat' if np.argmax(v) == 1 else 'no'} (in-sample DR means {np.round(v, 3).tolist()})"]
    return ([f"{pad}if {Xt.columns[t_.feature[node]]} <= {t_.threshold[node]:.2f}:"] + _desc(t_.children_left[node], depth + 1)
            + [f"{pad}else:"] + _desc(t_.children_right[node], depth + 1))
with open(os.path.join(OUT, "tables", "t_policytree_illustration.txt"), "w") as fh:
    fh.write("ILLUSTRATION ONLY (optimism and instability) - NOT A RECOMMENDATION. Greedy depth-2 tree on all cohort-2 DR scores of workers with a disability grade.\n")
    fh.write("\n".join(_desc(0)) + "\n")
put("policytree/in_sample_share_treated", float(np.mean(pi_in)))
put("policytree/in_sample_gain_vs_none", M.mean_ci(pi_in * g2["G"]))
Xn = CACHE[(2, "graded")]["X"].values; An, Yn = g2["A"], g2["Y"]
for sp in range(3 if QUICK else 10):
    pi = np.zeros(len(An)); Gte = np.zeros(len(An))
    for tr, te in KFold(5, shuffle=True, random_state=SEED + sp).split(Xn):
        # inner cross-fitted scores on the training folds only
        Gtr0 = np.zeros(len(tr)); Gtr1 = np.zeros(len(tr))
        for itr, ite in KFold(2, shuffle=True, random_state=sp).split(tr):
            a, t = tr[itr], tr[ite]
            nu = M.aux_nuisances(Xn[a], An[a], Yn[a], Xn[t], SEED + sp, light=True)
            ss = M.dr_scores(An[t], Yn[t], nu); Gtr0[ite] = ss["G0"]; Gtr1[ite] = ss["G1"]
        ptr = PolicyTree(max_depth=2, min_samples_leaf=120, honest=False, random_state=sp)
        ptr.fit(Xt.values[tr], np.column_stack([Gtr0, Gtr1]))
        nu = M.aux_nuisances(Xn[tr], An[tr], Yn[tr], Xn[te], SEED + sp, light=True)
        Gte[te] = M.dr_scores(An[te], Yn[te], nu)["G"]
        pi[te] = ptr.predict(Xt.values[te])
    vals_cv.append(M.mean_ci(pi * Gte, level=0.975))
    vals_cv[-1]["share_treated"] = float(pi.mean())
    vals_rand.append(M.mean_ci((pi - pi.mean()) * Gte, level=0.975))
put("policytree/nested_cv_gain_vs_none_median", float(np.median([v["est"] for v in vals_cv])))
put("policytree/nested_cv_gain_vs_none_median_ci", dict(lo=float(np.median([v["lo"] for v in vals_cv])),
                                                        hi=float(np.median([v["hi"] for v in vals_cv])),
                                                        share_treated=float(np.median([v["share_treated"] for v in vals_cv]))))
put("policytree/nested_cv_gain_vs_none_splits", [float(v["est"]) for v in vals_cv])
put("policytree/nested_cv_gain_vs_random", dict(est=float(np.median([v["est"] for v in vals_rand])),
                                                lo=float(np.median([v["lo"] for v in vals_rand])),
                                                hi=float(np.median([v["hi"] for v in vals_rand]))))
put("policytree/root_frequency", dict(zip(freq["root_split_feature"], freq["count"].astype(int))))
pi3 = pt_full.predict(X3cf.reset_index(drop=True).values)
put("policytree/c2tree_in_c3_share_treated", float(np.mean(pi3)))
put("policytree/c2tree_in_c3_gain_vs_none", M.mean_ci(pi3 * SC[3]["G"]))
put("policytree/c2tree_in_c3_gain_vs_random", M.mean_ci((pi3 - pi3.mean()) * SC[3]["G"]))
put("policytree/c2tree_in_c3_effect_selected", M.mean_ci(SC[3]["G"][pi3 == 1]) if pi3.sum() > 1 else None)
put("policytree/c2tree_in_c3_effect_not_selected", M.mean_ci(SC[3]["G"][pi3 == 0]) if (pi3 == 0).sum() > 1 else None)
log("policy-tree instability done")

with open(os.path.join(OUT, "results.json"), "w") as fh:
    json.dump(jsonable(RES), fh, indent=1)
log(f"DONE in {time.time() - T0:.0f}s")
