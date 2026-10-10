"""
run_analysis.py — full pipeline for the PSWCI vocational-rehabilitation causal-ML study.

Environment variables
  DATA_ROOT  folder containing the PSWCI cohort folders (raw SPSS files)            [required]
  PARQUET    optional path to a pre-built harmonized parquet (else rebuilt from raw)
  OUT_DIR    output folder for aggregated tables/figures/logs (default ./outputs)
  QUICK      "1" = fast smoke test (few repetitions); never use for reported results

Only aggregated results are written (no person-level data).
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
from vr_data import (build_cohort_frames, make_X, harmonize_columns, policy_X,  # noqa: E402
                     modifier_groups)

SEED = 20261010
DATA_ROOT = os.environ.get("DATA_ROOT", ".")
PARQUET = os.environ.get("PARQUET")
OUT = os.environ.get("OUT_DIR", "outputs")
QUICK = os.environ.get("QUICK", "0") == "1"
NREP = 2 if QUICK else 10          # primary repetitions (cross-fitting splits)
NREP_S = 2 if QUICK else 5         # sensitivity analyses
N_SPLITS_CF = 2 if QUICK else 10   # out-of-fold causal-forest splits (cohort 2)
N_SPLITS_CF3 = 2 if QUICK else 5   # cohort-3 internal heterogeneity (secondary)
CF_TREES_OOF = 400 if QUICK else 1000
CF_TREES_FULL = 400 if QUICK else 2000
BOOT = 100 if QUICK else 500
MIN_LEAF = 150

os.makedirs(os.path.join(OUT, "tables"), exist_ok=True)
os.makedirs(os.path.join(OUT, "figures"), exist_ok=True)
LOG = open(os.path.join(OUT, "run_log.txt"), "a", encoding="utf-8")
RES: dict = {}
T0 = time.time()


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')} +{time.time() - T0:6.0f}s] {msg}"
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


def naive_diff(A, Y):
    A = np.asarray(A); Y = np.asarray(Y, float)
    p1, p0 = Y[A == 1].mean(), Y[A == 0].mean()
    se = np.sqrt(Y[A == 1].var(ddof=1) / (A == 1).sum() + Y[A == 0].var(ddof=1) / (A == 0).sum())
    d = p1 - p0
    return dict(est=d, se=se, lo=d - 1.96 * se, hi=d + 1.96 * se, p1=p1, p0=p0)


def median_agg(dicts, keys):
    return {k: float(np.median([d[k] for d in dicts])) for k in keys}


# =============================================================================================
log(f"START  QUICK={QUICK}  DATA_ROOT set={bool(DATA_ROOT)}  seed={SEED}")
F = build_cohort_frames(DATA_ROOT, PARQUET)
put("meta/seed", SEED); put("meta/quick", QUICK)
import sklearn, lightgbm, econml, doubleml, statsmodels, scipy  # noqa: E401,E402
put("meta/versions", {m.__name__: m.__version__ for m in [sklearn, lightgbm, econml, doubleml, statsmodels, pd, np, scipy]})
# ---------------------------------------------------------------------------------------------
# 1. Flow and descriptives
# ---------------------------------------------------------------------------------------------
flow_rows = []
for c, df in F.items():
    obs = df[df["y_emp2"].notna()]
    w = df["wt_cross_w1"]
    row = dict(cohort=c, n_wave1=len(df), n_treated_wave1=int(df["A"].sum()),
               pct_treated_unweighted=100 * df["A"].mean(),
               pct_treated_weighted=100 * np.average(df["A"], weights=w),
               n_outcome_w2=len(obs), n_treated_outcome_w2=int(obs["A"].sum()),
               n_late_users=int(obs["late_user"].sum()),
               n_rtw_w2=int(obs["y_rtw2"].notna().sum()))
    if c in (1, 2):
        row["n_sustained_sample"] = int(obs["y_sustained"].notna().sum())
        row["n_treated_sustained_sample"] = int(obs.loc[obs["y_sustained"].notna(), "A"].sum())
    flow_rows.append(row)
    put(f"flow/c{c}", row)
tocsv(pd.DataFrame(flow_rows), "table0_flow.csv")
log("flow written")


def describe(df, c):
    """Table 1 rows: n (%) by treatment group, unweighted, with SMD."""
    rows = []
    A = df["A"].values

    def add(label, x):
        x = np.asarray(x, float)
        ok = ~np.isnan(x)
        x1, x0 = x[(A == 1) & ok], x[(A == 0) & ok]
        s = np.sqrt((x1.var(ddof=1) + x0.var(ddof=1)) / 2)
        rows.append(dict(cohort=c, variable=label, n_treated=int(np.nansum(x1)), pct_treated=100 * x1.mean(),
                         n_control=int(np.nansum(x0)), pct_control=100 * x0.mean(),
                         smd=(x1.mean() - x0.mean()) / s if s > 0 else 0.0))

    add("Female", df["female"])
    for k, lab in {1: "Age <=39", 2: "Age 40-49", 3: "Age 50-59", 4: "Age >=60"}.items():
        add(lab, (df["age_grp"] == k).astype(float))
    add("Education: college or higher", (df["edu"] == 5).astype(float))
    add("Married at injury", df["married_inj"])
    add("Occupational disease", df["disease"])
    if c > 1:
        add("Commuting injury", df["commuting"])
        for r in ["upper_limb", "lower_limb", "spine", "head_face", "trunk", "multiple", "systemic_other"]:
            add(f"Injury region: {r}", (df["injury_region"] == r).astype(float))
        for t in ["fracture", "msd_back", "amputation", "rupture_lacer", "internal_organ", "other"]:
            add(f"Injury type: {t}", (df["inj_type_grp"] == t).astype(float))
    for k, lab in {1: "Care <=3 m", 2: "Care 3-6 m", 3: "Care 6-9 m", 4: "Care 9-12 m", 5: "Care 1-2 y",
                   6: "Care >2 y"}.items():
        add(lab, (df["care_dur"] == k).astype(float))
    add("Tenure < 1 year", (df["tenure"] <= 6).astype(float))
    for k, lab in {1: "Disability grade 1-3", 2: "Disability grade 4-7", 3: "Disability grade 8-9",
                   4: "Disability grade 10-12", 5: "Disability grade 13-14", 6: "No disability grade"}.items():
        add(lab, (df["disab_cat"] == k).astype(float))
    for ks, lab in {(1, 2): "Firm size <10", (3, 4): "Firm size 10-99", (5, 6): "Firm size >=100"}.items():
        add(lab, df["firm_size"].isin(ks).astype(float).where(df["firm_size"].notna()))
    add("Union present", df["union"])
    for k, lab in {1: "Regular employee", 2: "Temporary employee", 3: "Daily worker", 4: "Self-employed"}.items():
        add(lab, (df["job_status"] == k).astype(float))
    for k in ["manufacturing", "construction", "transport", "other"]:
        add(f"Industry: {k}", (df["industry"] == k).astype(float))
    add("Poor pre-injury health", df["preinj_poor_health"])
    add("[Not adjusted] Social rehabilitation service", df["svc_soc"])
    add("[Not adjusted] Employed at wave 1", df["employed"])
    add("[Outcome] Employed at wave 2", df["y_emp2"])
    add("[Outcome] Original employer at wave 2", df["y_rtw2"])
    return rows


t1 = []
for c in (2, 3, 1):
    o = F[c][F[c]["y_emp2"].notna()]
    t1 += describe(o, c)
T1 = pd.DataFrame(t1)
for col in ["n_treated", "n_control"]:
    T1[col + "_suppressed"] = T1[col].where(T1[col] >= 5)  # n<5 suppression flag
tocsv(T1, "table1_baseline.csv")
log("table 1 written")

# ---------------------------------------------------------------------------------------------
# 2. Analysis matrices (cohorts 2 and 3 share one feature space for transport)
# ---------------------------------------------------------------------------------------------
D = {}
for c in (1, 2, 3):
    o = F[c][F[c]["y_emp2"].notna()].reset_index(drop=True)
    X, _ = make_X(o, c)
    D[c] = dict(o=o, X=X, A=o["A"].values.astype(int), Y=o["y_emp2"].values.astype(float))
D[2]["X"], D[3]["X"] = harmonize_columns(D[2]["X"], D[3]["X"])
put("meta/features_c2c3", list(D[2]["X"].columns)); put("meta/features_c1", list(D[1]["X"].columns))

# ---------------------------------------------------------------------------------------------
# 3. Average effects, diagnostics, sensitivity
# ---------------------------------------------------------------------------------------------
ate_rows, perf_rows, sens_rows, bal_rows, mod_rows, mod_tests = [], [], [], [], [], []
NU, SC = {}, {}


def add_ate(c, outcome, method, estimand, r, n, n_treated, note=""):
    ate_rows.append(dict(cohort=c, outcome=outcome, method=method, estimand=estimand, est=r["est"],
                         se=r.get("se"), lo=r["lo"], hi=r["hi"], p=r.get("p"), n=n, n_treated=n_treated,
                         note=note))


def add_sens(c, label, r, n, n_treated, note=""):
    sens_rows.append(dict(cohort=c, analysis=label, est=r["est"], se=r.get("se"), lo=r["lo"], hi=r["hi"],
                          p=r.get("p"), n=n, n_treated=n_treated, note=note))


def aipw_refit(X, A, Y, nrep=NREP_S, seed=SEED, clip=0.02, binary_y=True, w=None):
    nu = M.crossfit_nuisances(X, A, Y, "lgbm", n_rep=nrep, seed=seed, binary_y=binary_y)
    r, s = M.aipw_ate(A, Y, nu, clip=clip, w=w)
    return r, s, nu


for c in (2, 3, 1):
    o, X, A, Y = D[c]["o"], D[c]["X"], D[c]["A"], D[c]["Y"]
    n, nt = len(A), int(A.sum())
    log(f"cohort {c}: n={n} treated={nt}")
    # naive
    nd = naive_diff(A, Y); add_ate(c, "employed_w2", "Unadjusted difference", "ATE", nd, n, nt)
    put(f"c{c}/naive", nd)
    # AIPW (own) with LightGBM, 10 repetitions
    nu = M.crossfit_nuisances(X, A, Y, "lgbm", n_rep=NREP, seed=SEED)
    NU[c] = nu
    r, s = M.aipw_ate(A, Y, nu, clip=0.02); SC[c] = s
    add_ate(c, "employed_w2", "AIPW (LightGBM)", "ATE", r, n, nt); put(f"c{c}/aipw_ate", r)
    ra = M.aipw_att(A, Y, nu, clip=0.02); add_ate(c, "employed_w2", "AIPW (LightGBM)", "ATT", ra, n, nt)
    put(f"c{c}/aipw_att", ra)
    put(f"c{c}/p0_dr", float(np.mean(s["G0"]))); put(f"c{c}/p1_dr", float(np.mean(s["G1"])))
    perf = M.learner_performance(A, Y, nu); perf.update(cohort=c, learner="LightGBM (AIPW nuisances)")
    perf_rows.append(perf); put(f"c{c}/learner_perf", perf)
    # balance
    e = s["e"]; w = A / e + (1 - A) / (1 - e)
    b0 = M.smd_table(X, A); b1 = M.smd_table(X, A, w)
    b = b0[["variable", "smd"]].rename(columns={"smd": "smd_unweighted"})
    b["smd_ipw"] = b1["smd"].values; b["cohort"] = c; bal_rows.append(b)
    put(f"c{c}/balance", dict(max_abs_smd_unw=float(b["smd_unweighted"].abs().max()),
                              max_abs_smd_ipw=float(b["smd_ipw"].abs().max()),
                              n_vars_gt010_unw=int((b["smd_unweighted"].abs() > 0.1).sum()),
                              n_vars_gt010_ipw=int((b["smd_ipw"].abs() > 0.1).sum())))
    pd.DataFrame(dict(e=nu["e"], A=A)).groupby("A")["e"].describe().assign(cohort=c).to_csv(
        os.path.join(OUT, "tables", f"propensity_summary_c{c}.csv"))
    # propensity histogram counts (aggregated bins only) for the overlap figure
    bins = np.linspace(0, 1, 41)
    h1, _ = np.histogram(nu["e"][A == 1], bins); h0, _ = np.histogram(nu["e"][A == 0], bins)
    pd.DataFrame(dict(bin_lo=bins[:-1], bin_hi=bins[1:], n_treated=h1, n_control=h0)).to_csv(
        os.path.join(OUT, "tables", f"propensity_hist_c{c}.csv"), index=False)
    # DoubleML IRM
    r_l, irm_l, names = M.doubleml_irm(X, A, Y, "lgbm", "ATE", n_rep=NREP, seed=SEED, return_model=True)
    add_ate(c, "employed_w2", "DoubleML IRM (LightGBM)", "ATE", r_l, n, nt); put(f"c{c}/dml_lgbm_ate", r_l)
    r_lt = M.doubleml_irm(X, A, Y, "lgbm", "ATTE", n_rep=NREP, seed=SEED)
    add_ate(c, "employed_w2", "DoubleML IRM (LightGBM)", "ATT", r_lt, n, nt); put(f"c{c}/dml_lgbm_att", r_lt)
    r_r = M.doubleml_irm(X, A, Y, "rf", "ATE", n_rep=NREP, seed=SEED)
    add_ate(c, "employed_w2", "DoubleML IRM (random forest)", "ATE", r_r, n, nt); put(f"c{c}/dml_rf_ate", r_r)
    r_rt = M.doubleml_irm(X, A, Y, "rf", "ATTE", n_rep=NREP, seed=SEED)
    add_ate(c, "employed_w2", "DoubleML IRM (random forest)", "ATT", r_rt, n, nt); put(f"c{c}/dml_rf_att", r_rt)
    log(f"cohort {c}: primary ATE done")
    # OVB sensitivity + benchmarks (on the LightGBM ATE model)
    sens = M.doubleml_sensitivity(irm_l, 0.03, 0.03, 1.0); put(f"c{c}/ovb_003", sens)
    if c in (2, 3):
        grid = np.round(np.arange(0.0, 0.205, 0.01), 3)
        G_lo = np.zeros((len(grid), len(grid)))
        for i, cy in enumerate(grid):
            for j, cd in enumerate(grid):
                irm_l.sensitivity_analysis(cf_y=max(cy, 1e-6), cf_d=max(cd, 1e-6), rho=1.0)
                G_lo[i, j] = float(np.ravel(irm_l.sensitivity_params["theta"]["upper"])[0]) \
                    if r_l["est"] < 0 else float(np.ravel(irm_l.sensitivity_params["theta"]["lower"])[0])
        pd.DataFrame(G_lo, index=grid, columns=grid).to_csv(os.path.join(OUT, "tables", f"ovb_grid_c{c}.csv"))
        bench = []
        inv = {v: k for k, v in names.items()}
        for lab, cols in {"Disability grade": ["disab_cat"], "Care duration": ["care_dur"],
                          "Age group": ["age_grp"]}.items():
            try:
                bm = irm_l.sensitivity_benchmark(benchmarking_set=[inv[x] for x in cols])
                row = dict(cohort=c, benchmark=lab, cf_y=float(bm["cf_y"].iloc[0]),
                           cf_d=float(bm["cf_d"].iloc[0]), rho=float(bm["rho"].iloc[0]),
                           delta_theta=float(bm["delta_theta"].iloc[0]))
                # bounds if an omitted confounder were as strong as this observed covariate (rho = 1, conservative)
                sb = M.doubleml_sensitivity(irm_l, max(row["cf_y"], 1e-6), max(row["cf_d"], 1e-6), 1.0)
                row.update(theta_lo_rho1=sb["theta_lo"], theta_hi_rho1=sb["theta_hi"], ci_lo_rho1=sb["ci_lo"],
                           ci_hi_rho1=sb["ci_hi"])
                bench.append(row)
            except Exception as ex:  # pragma: no cover
                bench.append(dict(cohort=c, benchmark=lab, error=str(ex)))
        tocsv(pd.DataFrame(bench), f"ovb_benchmarks_c{c}.csv"); put(f"c{c}/ovb_benchmarks", bench)
    # E-value
    ev = M.evalue_from_rd(r_l["est"], r_l["lo"], r_l["hi"], float(np.mean(s["G0"])))
    put(f"c{c}/evalue", ev)
    # learner performance of DoubleML models (out-of-fold)
    try:
        from sklearn.metrics import roc_auc_score
        mhat = irm_l.predictions["ml_m"][:, 0, 0]
        perf_rows.append(dict(cohort=c, learner="LightGBM (DoubleML, rep 1)", prop_auroc=roc_auc_score(A, mhat)))
    except Exception:
        pass
    # ---------------- secondary outcomes ----------------
    sec = {"rtw_original_w2": "y_rtw2"}
    if c in (1, 2):
        sec.update({"sustained_w2to5": "y_sustained", "n_employed_waves_w2to5": "y_nemp"})
    for lab, col in sec.items():
        m = o[col].notna().values
        Xs, As, Ys = X[m].reset_index(drop=True), A[m], o.loc[m, col].values.astype(float)
        binary = lab != "n_employed_waves_w2to5"
        rr = M.doubleml_irm(Xs, As, Ys, "lgbm", "ATE", n_rep=NREP, seed=SEED, binary_y=binary)
        add_ate(c, lab, "DoubleML IRM (LightGBM)", "ATE", rr, int(m.sum()), int(As.sum()))
        nd2 = naive_diff(As, Ys); add_ate(c, lab, "Unadjusted difference", "ATE", nd2, int(m.sum()), int(As.sum()))
        put(f"c{c}/secondary/{lab}", dict(dml_ate=rr, naive=nd2))
        if lab == "rtw_original_w2":
            rrt = M.doubleml_irm(Xs, As, Ys, "lgbm", "ATTE", n_rep=NREP, seed=SEED, binary_y=binary)
            add_ate(c, lab, "DoubleML IRM (LightGBM)", "ATT", rrt, int(m.sum()), int(As.sum()))
            put(f"c{c}/secondary/{lab}/dml_att", rrt)
    log(f"cohort {c}: secondary outcomes done")
    # ---------------- sensitivity analyses ----------------
    add_sens(c, "Primary: AIPW LightGBM, clip 0.02", r, n, nt)
    add_sens(c, "S1 DoubleML random forest", r_r, n, nt)
    if c in (2, 3):
        r_l1 = M.doubleml_irm(X, A, Y, "l1", "ATE", n_rep=NREP_S, seed=SEED)
        add_sens(c, "S1 DoubleML L1-logistic", r_l1, n, nt)
    r5, _ = M.aipw_ate(A, Y, nu, clip=0.05); add_sens(c, "S2 clip 0.05/0.95", r5, n, nt)
    keep = (nu["e"] >= 0.05) & (nu["e"] <= 0.95)
    r_t = M.mean_ci(s["G"][keep]); add_sens(c, "S2 overlap trimming [0.05,0.95]", r_t, int(keep.sum()),
                                           int(A[keep].sum()))
    ovb = sens
    add_sens(c, "S3 OVB bound cf_y=cf_d=0.03 (CI)", dict(est=r_l["est"], lo=ovb["ci_lo"], hi=ovb["ci_hi"]), n, nt,
             note=f"theta bounds [{ovb['theta_lo']:.4f}, {ovb['theta_hi']:.4f}]; RV={ovb['rv']:.4f}; RVa={ovb['rva']:.4f}")
    # S6 survey weights (wave-2 longitudinal weights)
    wt = o["wtlong_w2"].values.astype(float)
    r_w = M.mean_ci(s["G"], w=wt); add_sens(c, "S6 survey-weighted AIPW (wave-2 longitudinal weight)", r_w, n, nt)
    put(f"c{c}/weights", dict(kish_ess=float(wt.sum() ** 2 / (wt ** 2).sum()), max_over_median=float(wt.max() / np.median(wt)),
                              share_weight_treated=float(wt[A == 1].sum() / wt.sum())))
    # S8 IPCW for wave-2 attrition
    full = F[c].reset_index(drop=True)
    Xf, _ = make_X(full, c)
    Xf = Xf.reindex(columns=X.columns, fill_value=0.0)
    Robs = full["y_emp2"].notna().values.astype(int)
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    Z = np.column_stack([StandardScaler().fit_transform(Xf.values), full["A"].values])
    pr = LogisticRegression(C=1.0, max_iter=5000).fit(Z, Robs).predict_proba(Z)[:, 1]
    ipcw = (1 / pr)[Robs == 1]
    r_ip = M.mean_ci(s["G"], w=ipcw); add_sens(c, "S8 IPCW for wave-2 non-response", r_ip, n, nt)
    put(f"c{c}/attrition", dict(n_wave1=len(full), n_obs=int(Robs.sum()),
                               resp_rate_treated=float(Robs[full['A'].values == 1].mean()),
                               resp_rate_control=float(Robs[full['A'].values == 0].mean())))
    if c in (2, 3):
        # S5 negative-control outcomes
        mw = o["log_wage"].notna().values
        r_nc = M.doubleml_irm(X[mw].reset_index(drop=True), A[mw], o.loc[mw, "log_wage"].values, "lgbm", "ATE",
                              n_rep=NREP_S, seed=SEED, binary_y=False)
        add_sens(c, "S5 negative-control outcome: log pre-injury wage", r_nc, int(mw.sum()), int(A[mw].sum()),
                 note="expected 0; log points")
        put(f"c{c}/negctrl_logwage", r_nc)
        if c == 3:
            mc = o["preinj_chronic"].notna().values
            r_nc2 = M.doubleml_irm(X[mc].reset_index(drop=True), A[mc], o.loc[mc, "preinj_chronic"].values, "lgbm",
                                   "ATE", n_rep=NREP_S, seed=SEED)
            add_sens(c, "S5 negative-control outcome: pre-injury chronic disease", r_nc2, int(mc.sum()),
                     int(A[mc].sum()), note="expected 0")
            put(f"c{c}/negctrl_chronic", r_nc2)
        # S7 complete case
        Xcc, keepcc = make_X(o, c, complete_case=True)
        Xcc = Xcc.reindex(columns=[k for k in X.columns if not k.endswith("_miss")], fill_value=0.0)
        kc = keepcc.values
        rcc, _, _ = aipw_refit(Xcc[kc].values, A[kc], Y[kc]); add_sens(c, "S7 complete-case covariates", rcc,
                                                                     int(kc.sum()), int(A[kc].sum()))
        # S9 exclude late users
        kl = o["late_user"].values == 0
        rl, _, _ = aipw_refit(X[kl].values, A[kl], Y[kl]); add_sens(c, "S9 exclude late users", rl, int(kl.sum()),
                                                                  int(A[kl].sum()))
        # S10 bundled services
        Xs_, _ = make_X(o, c, extra_cols=["svc_soc"]); Xs_ = Xs_.reindex(columns=list(X.columns) + ["svc_soc"],
                                                                        fill_value=0.0)
        rs, _, _ = aipw_refit(Xs_.values, A, Y); add_sens(c, "S10a adjust for social rehabilitation use", rs, n, nt)
        ks = o["svc_soc"].values == 0
        rk, _, _ = aipw_refit(X[ks].values, A[ks], Y[ks]); add_sens(c, "S10b no social rehabilitation use", rk,
                                                                  int(ks.sum()), int(A[ks].sum()))
        # S11 extended employer-side adjustment
        Xe, _ = make_X(o, c, extra_cols=["emp_contact", "job_cover", "log_wage"])
        Xe = Xe.loc[:, ~Xe.columns.duplicated()]
        re_, _, _ = aipw_refit(Xe.values, A, Y); add_sens(c, "S11 extended adjustment (employer contact, job cover, wage)",
                                                        re_, n, nt)
        # S12 recalled work ability right after care
        Xw, _ = make_X(o, c, extra_cols=["work_ability_postcare"])
        rw_, _, _ = aipw_refit(Xw.values, A, Y); add_sens(c, "S12 + work ability right after care closure", rw_, n, nt)
    log(f"cohort {c}: sensitivity analyses done")
    # ---------------- pre-specified modifiers (DR-score GATEs) ----------------
    G = modifier_groups(o)
    ptab = []
    for mod in G.columns:
        tab, test = M.subgroup_effects(s["G"], G[mod], A)
        tab["modifier"] = mod; tab["cohort"] = c
        mod_rows.append(tab)
        ptab.append(dict(cohort=c, modifier=mod, **test))
    pt = pd.DataFrame(ptab); pt["p_holm"] = M.holm(pt["p"].values)
    mod_tests.append(pt)

ATE = pd.DataFrame(ate_rows); tocsv(ATE, "table2_ate.csv")
SENS = pd.DataFrame(sens_rows); tocsv(SENS, "table5_sensitivity.csv")
tocsv(pd.DataFrame(perf_rows), "tableS_learner_performance.csv")
tocsv(pd.concat(bal_rows), "tableS_balance_smd.csv")
MOD = pd.concat(mod_rows); MODT = pd.concat(mod_tests)
for col in ["n", "n_treated"]:
    MOD.loc[MOD[col] < 5, ["est", "lo", "hi"]] = np.nan  # suppression of tiny cells
tocsv(MOD, "table6_modifier_gates.csv"); tocsv(MODT, "table6b_modifier_tests.csv")
log("average effects, sensitivity and modifier tables written")

# ---------------------------------------------------------------------------------------------
# 4. Heterogeneity: out-of-fold causal forest in cohort 2 (primary) and cohort 3 (secondary)
# ---------------------------------------------------------------------------------------------
GRID = np.linspace(0.05, 1.0, 20)


def oof_heterogeneity(c, n_splits, label):
    X, A, Y, G = D[c]["X"].values, D[c]["A"], D[c]["Y"], SC[c]["G"]
    blps, gat, gdiffs, rates, tocs = [], [], [], [], []
    taus = []
    for sp in range(n_splits):
        tau = M.oof_cate(X, A, Y, n_folds=5, seed=SEED + 77 * sp, n_estimators=CF_TREES_OOF)
        taus.append(tau)
        b = M.blp_test(G, tau); blps.append(b)
        gt, gd = M.gates(G, tau); gt["split"] = sp; gat.append(gt); gdiffs.append(gd)
        rt = M.rate_bootstrap(G, tau, B=BOOT, seed=SEED + sp, grid=GRID); rates.append(rt)
        tocs.append(np.column_stack([rt["toc"], rt["toc_lo"], rt["toc_hi"]]))
        log(f"  {label} split {sp}: BLP b2={b['b2']:.3f} p={b['b2_p']:.3f}; AUTOC={rt['autoc']:.4f}")
    blp = median_agg(blps, ["b1", "b1_se", "b2", "b2_se", "b2_lo", "b2_hi", "b2_p", "b2_p_onesided"])
    blp["b2_p_cddf"] = min(1.0, 2 * blp["b2_p"]); blp["b2_p_onesided_cddf"] = min(1.0, 2 * blp["b2_p_onesided"])
    gd = median_agg(gdiffs, ["est", "se", "lo", "hi", "p"]); gd["p_cddf"] = min(1.0, 2 * gd["p"])
    ra = median_agg(rates, ["autoc", "autoc_se", "autoc_lo", "autoc_hi", "autoc_p", "autoc_p_onesided",
                            "qini", "qini_se", "qini_lo", "qini_hi", "qini_p", "qini_p_onesided"])
    GT = pd.concat(gat).groupby("group")[["est", "se", "lo", "hi", "n", "tau_mean"]].median().reset_index()
    TOC = np.median(np.stack(tocs), axis=0)
    tau_mean = np.mean(np.stack(taus), axis=0)
    return dict(blp=blp, gates_diff=gd, rate=ra), GT, TOC, tau_mean, blps


H2, GT2, TOC2, TAU2, BLPS2 = oof_heterogeneity(2, N_SPLITS_CF, "c2-OOF")
put("c2/het_oof", H2)
pd.DataFrame(BLPS2).to_csv(os.path.join(OUT, "tables", "het_c2_blp_by_split.csv"), index=False)
GT2["cohort"] = 2; GT2["analysis"] = "cohort 2 out-of-fold"
toc_df = [pd.DataFrame(dict(q=GRID, toc=TOC2[:, 0], lo=TOC2[:, 1], hi=TOC2[:, 2], analysis="cohort 2 out-of-fold"))]
pd.DataFrame(dict(stat=["mean", "sd", "p10", "p25", "p50", "p75", "p90", "share_pos"],
                  value=[TAU2.mean(), TAU2.std(), *np.percentile(TAU2, [10, 25, 50, 75, 90]), (TAU2 > 0).mean()])
             ).to_csv(os.path.join(OUT, "tables", "cate_distribution_c2_oof.csv"), index=False)
put("c2/cate_oof_summary", dict(mean=TAU2.mean(), sd=TAU2.std(), p10=np.percentile(TAU2, 10),
                                p90=np.percentile(TAU2, 90), share_pos=(TAU2 > 0).mean()))
log("cohort 2 OOF heterogeneity done")

H3i, GT3i, TOC3i, TAU3i, _ = oof_heterogeneity(3, N_SPLITS_CF3, "c3-OOF")
put("c3/het_oof", H3i)
GT3i["cohort"] = 3; GT3i["analysis"] = "cohort 3 out-of-fold (internal)"
toc_df.append(pd.DataFrame(dict(q=GRID, toc=TOC3i[:, 0], lo=TOC3i[:, 1], hi=TOC3i[:, 2],
                                analysis="cohort 3 out-of-fold (internal)")))
log("cohort 3 internal heterogeneity done")

# ---------------------------------------------------------------------------------------------
# 5. Transport: full cohort-2 forest -> cohort 3
# ---------------------------------------------------------------------------------------------
cf2 = M.make_cf(SEED, CF_TREES_FULL, inference=True)
cf2.fit(D[2]["Y"].astype(int), D[2]["A"], X=D[2]["X"].values)
tau_c2_in = cf2.effect(D[2]["X"].values).ravel()
tau_c2_to3 = cf2.effect(D[3]["X"].values).ravel()
imp = pd.DataFrame(dict(feature=D[2]["X"].columns, importance=cf2.feature_importances_)).sort_values(
    "importance", ascending=False)
tocsv(imp, "cf_c2_feature_importance.csv")
ate_cf = cf2.ate_inference(X=D[2]["X"].values)
put("c2/cf_full_ate", dict(est=float(np.ravel(ate_cf.mean_point)[0]),
                           lo=float(np.ravel(ate_cf.conf_int_mean()[0])[0]),
                           hi=float(np.ravel(ate_cf.conf_int_mean()[1])[0])))
G3 = SC[3]["G"]
blp3 = M.blp_test(G3, tau_c2_to3); put("transport/blp", blp3)
GT3, gd3 = M.gates(G3, tau_c2_to3); put("transport/gates_diff", gd3)
GT3["cohort"] = 3; GT3["analysis"] = "cohort 2 forest applied to cohort 3"
rt3 = M.rate_bootstrap(G3, tau_c2_to3, B=BOOT, seed=SEED, grid=GRID)
put("transport/rate", {k: v for k, v in rt3.items() if not k.startswith("toc")})
toc_df.append(pd.DataFrame(dict(q=GRID, toc=rt3["toc"], lo=rt3["toc_lo"], hi=rt3["toc_hi"],
                                analysis="cohort 2 forest applied to cohort 3")))
put("transport/tau_summary", dict(mean_c3=tau_c2_to3.mean(), sd_c3=tau_c2_to3.std(), mean_c2=tau_c2_in.mean(),
                                  corr_with_c3_internal=float(np.corrcoef(tau_c2_to3, TAU3i)[0, 1])))
tocsv(pd.concat([GT2, GT3i, GT3]), "table3_gates.csv")
tocsv(pd.concat(toc_df), "toc_curves.csv")
# summary table of heterogeneity tests
het_rows = []
for lab, H in (("Cohort 2 (out-of-fold, primary)", H2), ("Cohort 3 (internal out-of-fold)", H3i)):
    het_rows.append(dict(analysis=lab, blp_b2=H["blp"]["b2"], blp_b2_lo=H["blp"]["b2_lo"], blp_b2_hi=H["blp"]["b2_hi"],
                         blp_p=H["blp"]["b2_p_cddf"], blp_b1=H["blp"]["b1"], gates_q5_q1=H["gates_diff"]["est"],
                         gates_lo=H["gates_diff"]["lo"], gates_hi=H["gates_diff"]["hi"], gates_p=H["gates_diff"]["p_cddf"],
                         autoc=H["rate"]["autoc"], autoc_lo=H["rate"]["autoc_lo"], autoc_hi=H["rate"]["autoc_hi"],
                         autoc_p=H["rate"]["autoc_p"], qini=H["rate"]["qini"], qini_lo=H["rate"]["qini_lo"],
                         qini_hi=H["rate"]["qini_hi"]))
het_rows.append(dict(analysis="Cohort 2 forest -> cohort 3 (replication)", blp_b2=blp3["b2"], blp_b2_lo=blp3["b2_lo"],
                     blp_b2_hi=blp3["b2_hi"], blp_p=blp3["b2_p"], blp_p_onesided=blp3["b2_p_onesided"], blp_b1=blp3["b1"],
                     gates_q5_q1=gd3["est"], gates_lo=gd3["lo"], gates_hi=gd3["hi"], gates_p=gd3["p"],
                     autoc=rt3["autoc"], autoc_lo=rt3["autoc_lo"], autoc_hi=rt3["autoc_hi"], autoc_p=rt3["autoc_p"],
                     qini=rt3["qini"], qini_lo=rt3["qini_lo"], qini_hi=rt3["qini_hi"]))
tocsv(pd.DataFrame(het_rows), "table3b_heterogeneity_tests.csv")
log("transport of CATE model done")

# ---------------------------------------------------------------------------------------------
# 6. Policy learning (cohort 2) and transport of the rule to cohort 3
# ---------------------------------------------------------------------------------------------
from sklearn.model_selection import KFold  # noqa: E402

Xp2, Xp3 = policy_X(D[2]["o"]), policy_X(D[3]["o"])
S2, S3 = SC[2], SC[3]


def describe_econml_tree(pt, cols):
    t = pt.tree_
    lines = []

    def rec(node, depth):
        pad = "  " * depth
        if t.children_left[node] == -1:
            val = t.value[node].ravel()
            lines.append(f"{pad}leaf: n={int(t.n_node_samples[node])} -> "
                         f"{'TREAT' if np.argmax(val) == 1 else 'do not treat'} (rewards {np.round(val, 4).tolist()})")
            return
        lines.append(f"{pad}if {cols[t.feature[node]]} <= {t.threshold[node]:.2f}:  (n={int(t.n_node_samples[node])})")
        rec(t.children_left[node], depth + 1)
        lines.append(f"{pad}else:")
        rec(t.children_right[node], depth + 1)
    rec(0, 0)
    return "\n".join(lines)


pol_rows = []
for method in ("econml PolicyTree (greedy)", "exact depth-2 search"):
    vals = []
    for sp in range(N_SPLITS_CF):
        kf = KFold(n_splits=5, shuffle=True, random_state=SEED + 13 * sp)
        pi = np.zeros(len(Xp2), int)
        for tr, te in kf.split(Xp2):
            if method.startswith("econml"):
                pt = M.fit_policy_tree(Xp2.iloc[tr], S2["G0"][tr], S2["G1"][tr], MIN_LEAF, SEED)
                pi[te] = pt.predict(Xp2.iloc[te].values).astype(int)
            else:
                tr_ = M.exact_depth2_tree(Xp2.iloc[tr], S2["G"][tr], MIN_LEAF)
                pi[te] = M.apply_exact_tree(tr_, Xp2.iloc[te])
        pv = M.policy_value(pi, S2["G0"], S2["G1"])
        vals.append(pv)
    agg = {}
    for k in ("gain_vs_none", "gain_vs_all", "gain_vs_random", "value"):
        for s_ in ("est", "se", "lo", "hi", "p"):
            agg[f"{k}_{s_}"] = float(np.median([v[k][s_] for v in vals]))
    agg["frac_treated"] = float(np.median([v["frac_treated"] for v in vals]))
    agg.update(cohort=2, method=method, evaluation="5-fold cross-fitted, median of splits")
    pol_rows.append(agg)
put("policy/c2_cv", pol_rows)
# final trees on all of cohort 2
pt_full = M.fit_policy_tree(Xp2, S2["G0"], S2["G1"], MIN_LEAF, SEED)
txt_econml = describe_econml_tree(pt_full, list(Xp2.columns))
ex_full = M.exact_depth2_tree(Xp2, S2["G"], MIN_LEAF)
txt_exact = M.describe_exact_tree(ex_full)
with open(os.path.join(OUT, "tables", "policy_tree_c2.txt"), "w") as fh:
    fh.write("econml PolicyTree (depth 2, min leaf %d) fitted on all cohort-2 data\n" % MIN_LEAF)
    fh.write(txt_econml + "\n\nExact depth-2 search (same constraints)\n" + txt_exact + "\n")
put("policy/tree_text_econml", txt_econml); put("policy/tree_text_exact", txt_exact)
# in-sample (cohort 2, NOT for inference) and transported (cohort 3) values
for method, pi2, pi3 in (("econml PolicyTree (greedy)", pt_full.predict(Xp2.values).astype(int),
                          pt_full.predict(Xp3.values).astype(int)),
                         ("exact depth-2 search", M.apply_exact_tree(ex_full, Xp2), M.apply_exact_tree(ex_full, Xp3))):
    for c, pi, Sx in ((2, pi2, S2), (3, pi3, S3)):
        pv = M.policy_value(pi, Sx["G0"], Sx["G1"])
        row = dict(cohort=c, method=method, evaluation="in-sample (optimistic)" if c == 2 else "transported to cohort 3",
                   frac_treated=pv["frac_treated"])
        for k in ("gain_vs_none", "gain_vs_all", "gain_vs_random", "value"):
            for s_ in ("est", "se", "lo", "hi", "p"):
                row[f"{k}_{s_}"] = pv[k][s_]
        # effect among recommended vs not recommended
        rec = M.mean_ci(Sx["G"][pi == 1]) if (pi == 1).sum() > 5 else dict(est=np.nan, lo=np.nan, hi=np.nan)
        nrec = M.mean_ci(Sx["G"][pi == 0]) if (pi == 0).sum() > 5 else dict(est=np.nan, lo=np.nan, hi=np.nan)
        row.update(ate_recommended=rec["est"], ate_recommended_lo=rec["lo"], ate_recommended_hi=rec["hi"],
                   ate_not_recommended=nrec["est"], ate_not_recommended_lo=nrec["lo"],
                   ate_not_recommended_hi=nrec["hi"], n_recommended=int((pi == 1).sum()),
                   n_treated_in_recommended=int(D[c]["A"][pi == 1].sum()))
        pol_rows.append(row)
POL = pd.DataFrame(pol_rows); tocsv(POL, "table4_policy.csv")
log("policy learning done")

# ---------------------------------------------------------------------------------------------
# 7. Save everything
# ---------------------------------------------------------------------------------------------
with open(os.path.join(OUT, "results.json"), "w") as fh:
    json.dump(jsonable(RES), fh, indent=1)
# compact cohort-level arrays needed for figures (aggregated only)
pd.DataFrame(dict(bin_lo=np.histogram(TAU2, bins=40)[1][:-1], bin_hi=np.histogram(TAU2, bins=40)[1][1:],
                  count=np.histogram(TAU2, bins=40)[0])).to_csv(os.path.join(OUT, "tables", "cate_hist_c2_oof.csv"),
                                                                 index=False)
log(f"DONE in {time.time() - T0:.0f}s")
