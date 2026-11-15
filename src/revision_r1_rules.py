"""
revision_r1_rules.py — post hoc analyses added at the first revision (2026-11-13), in response to Reviewer 4
(comments 5 and 6). Written and run by generative AI (Anthropic Claude Opus 5.5).

What it does (workers with a disability grade, employment at wave 2, cohorts 2 and 3):
  1. Re-creates the primary doubly robust (AIPW) scores and the two transported causal forests exactly as in
     src/run_analysis.py (same seed, learners, 10 cross-fitting repetitions, 2,000 trees, cv = 5) and logs the
     transport slopes, which equal those of the main analysis (0.436 and 2.308).
  2. Compares the transported forest with simpler prioritisation rules in the target cohort:
       - age group, older first (ties: tie-averaged statistics, the expected value under random tie-breaking)
       - aged 60 or older first (binary)
       - source-cohort age-group effects (age-group means of the source-cohort DR scores)
       - disability grade, more severe first
       - linear DR-learner: OLS of source-cohort DR scores on the six planned modifiers
     Metrics: AUTOC, TOC(20%) and TOC(10%) (pp; tie-averaged), bootstrap SE (500 resamples, same resamples for every
     rule, so forest-minus-rule differences are paired), BLP slope where the score is an effect prediction.
  3. How much of the forest ranking is age: Spearman correlation with age group, R^2 of the forest predictions on
     age-group dummies and on the six planned modifiers; AUTOC of the forest ranking within age groups.
  4. Profile of target-cohort workers ranked in the top 20% by each transported forest vs the rest:
     age, disability grade, occupation at injury (KSCO major group), employment status, industry, firm size, care
     duration, injury type and current service use (shares, and the counts behind them in a separate file).
Only aggregated results are written (CSV files and a log); no person-level rows are printed or saved.
Docstrings and one comment corrected on 2026-11-15 (generative AI, Anthropic Claude Fable 5.2 and Claude Opus 5.5;
no code change).
Run from the repository root (about 2-3 min on 4 cores):
    DATA_ROOT=/path/to/industrial_pannel python src/revision_r1_rules.py
Aggregated outputs go to OUT_DIR/revision_r1/ (default outputs/revision_r1/, git-ignored).
"""
from __future__ import annotations

import json
import os
import sys
import time
import unicodedata
import warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # src/ (also when run with python -I)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyreadstat  # noqa: E402
import statsmodels.api as sm  # noqa: E402
from scipy import stats  # noqa: E402

import vr_methods as M  # noqa: E402
from vr_data import build_cohort_frames, make_X, harmonize_columns, ord_multi_index, modifier_groups, CATE_EXCLUDE  # noqa: E402
from pswci_harmonize import cohort_paths  # noqa: E402

SEED = 20261010
NREP = 10
TREES_FULL = 2000
BOOT = 500
DATA_ROOT = os.environ.get("DATA_ROOT", ".")
OUT = os.path.join(os.environ.get("OUT_DIR", "outputs"), "revision_r1")
os.makedirs(OUT, exist_ok=True)
T0 = time.time()
LOG = open(os.path.join(OUT, "run_log.txt"), "a", encoding="utf-8")


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')} +{time.time() - T0:6.0f}s] {msg}"
    print(line, flush=True); LOG.write(line + "\n"); LOG.flush()


log(f"START revision_r1_rules seed={SEED}")
import sklearn, lightgbm, econml  # noqa: E401,E402
log("versions " + json.dumps({m.__name__: m.__version__ for m in [sklearn, lightgbm, econml, pd, np]}))

F = build_cohort_frames(DATA_ROOT, None)

# occupation at injury (KSCO major group), wave-1 item; cohort 2: C003002, cohort 3: C003004
OCC_VAR = {2: "C003002", 3: "C003004"}
paths = cohort_paths(DATA_ROOT)
for c in (2, 3):
    df, _ = pyreadstat.read_sav(paths[c], usecols=["pid", "wave", OCC_VAR[c]])
    w1 = df[df["wave"] == 1].set_index("pid")[OCC_VAR[c]]
    F[c]["occ_major"] = pd.to_numeric(F[c]["pid"].map(w1), errors="coerce").values
    del df


def fit_scores(o, c):
    X, keep = make_X(o, c)
    ok = keep.values & o["y_emp2"].notna().values & o["A"].notna().values
    X = X[ok].reset_index(drop=True); oo = o[ok].reset_index(drop=True)
    A = oo["A"].values.astype(int); Y = oo["y_emp2"].values.astype(float)
    M.ORD_IDX = ord_multi_index(X)
    nus = M.crossfit_multi(X.values, A, Y, n_rep=NREP, seed=SEED, binary_y=True)
    st, w = M.stack(nus, A, Y, binary_y=True)
    s = M.dr_scores(A, Y, st, 0.02)
    return dict(X=X, o=oo, A=A, Y=Y, nu=st, G=s["G"])


SC = {}
for c in (2, 3):
    o = F[c][F[c]["y_emp2"].notna()].reset_index(drop=True)
    g = o[o["graded"] == 1].reset_index(drop=True)
    SC[c] = fit_scores(g, c)
    log(f"cohort {c} graded: n={len(SC[c]['A'])} users={int(SC[c]['A'].sum())} ATE={100 * SC[c]['G'].mean():.2f} pp")

X2, X3 = harmonize_columns(SC[2]["X"], SC[3]["X"])
X2cf = X2.drop(columns=[v for v in CATE_EXCLUDE if v in X2.columns])
X3cf = X3.drop(columns=[v for v in CATE_EXCLUDE if v in X3.columns])


# ------------------------------------------------------------------------------------------------------------------
# tie-averaged TOC curve: within a block of tied scores every position has the block-mean score in expectation
# ------------------------------------------------------------------------------------------------------------------
def toc_curve(G, s):
    o = np.argsort(-s, kind="stable")
    gs, ss = G[o], s[o]
    brk = np.r_[True, ss[1:] != ss[:-1]]
    blk = np.cumsum(brk) - 1
    sums = np.bincount(blk, weights=gs); cnt = np.bincount(blk)
    gavg = (sums / cnt)[blk]
    k = np.arange(1, len(G) + 1)
    return np.cumsum(gavg) / k - G.mean()


def rule_stats(G, s):
    toc = toc_curve(G, s); n = len(G)
    m20 = max(1, int(round(0.20 * n))); m10 = max(1, int(round(0.10 * n)))
    return np.array([toc.mean(), toc[m20 - 1], toc[m10 - 1]])   # AUTOC, TOC(20%), TOC(10%)


def boot_rule(G, s, boot=BOOT, seed=SEED):
    """Same resampling sequence as vr_methods.toc_stats (integers, then a uniform jitter draw), so all rules share the
    same resamples (paired differences) and the forest's AUTOC and its SE agree with the main analysis to the printed
    digits (ties are averaged here; there the point estimate keeps the sort order of ties and the bootstrap breaks
    them by the jitter)."""
    rng = np.random.default_rng(seed); n = len(G); out = []
    for _ in range(boot):
        i = rng.integers(0, n, n); _ = rng.uniform(0, 1e-12, n)
        out.append(rule_stats(G[i], s[i]))
    return np.array(out)


def ci(est, se):
    return est - 1.96 * se, est + 1.96 * se


ROWS, ROWS_DIFF, CORR, PROF = [], [], [], []
TAU = {}
for src, tgt, Xs, Xt in ((2, 3, X2cf, X3cf), (3, 2, X3cf, X2cf)):
    S, T = SC[src], SC[tgt]
    cf = M.make_cf(SEED, TREES_FULL, n_jobs=M.N_JOBS, cv=5)
    cf.fit(S["Y"].astype(int), S["A"], X=Xs.values)
    tau = cf.effect(Xt.values).ravel(); TAU[(src, tgt)] = tau
    b = M.blp(T["G"], tau)
    log(f"transport {src}->{tgt}: b2={b['b2']:.3f} [{b['b2_lo']:.3f},{b['b2_hi']:.3f}] one-sided p={b['b2_p1']:.4f}")
    Gt = np.asarray(T["G"], float); ot = T["o"]; os_ = S["o"]
    age_t = ot["age_grp"].astype(float).values
    # rules ---------------------------------------------------------------------------------------------------
    rules = {}
    rules["Causal forest (transported)"] = tau
    rules["Age group, older first"] = age_t.copy()
    rules["Aged 60 or older first"] = (age_t == 4).astype(float)
    src_age_eff = pd.Series(np.asarray(S["G"], float)).groupby(os_["age_grp"].astype(int).values).mean()
    rules["Source-cohort age-group effects"] = pd.Series(age_t.astype(int)).map(src_age_eff).values.astype(float)
    rules["Disability grade, more severe first"] = -ot["disab_cat"].astype(float).values
    # linear DR-learner on the six planned modifiers (dummies), fitted on the source cohort
    # reference coding with the source cohort's most frequent level as reference; levels absent from the source
    # (e.g. firm size not applicable in cohort 3) fall back to the reference (all dummies 0)
    mg_s = modifier_groups(os_).fillna("missing"); mg_t = modifier_groups(ot).fillna("missing")
    cols_s, cols_t = [], []
    for v in mg_s.columns:
        levs = mg_s[v].value_counts().index.tolist()      # most frequent first = reference
        for lev in levs[1:]:
            cols_s.append((mg_s[v] == lev).astype(float).rename(f"{v}={lev}"))
            cols_t.append((mg_t[v] == lev).astype(float).rename(f"{v}={lev}"))
    Ds = pd.concat(cols_s, axis=1); Dt = pd.concat(cols_t, axis=1)
    lin = sm.OLS(np.asarray(S["G"], float), sm.add_constant(Ds.values, has_constant="add")).fit()
    rules["Linear DR-learner, six planned modifiers"] = lin.predict(sm.add_constant(Dt.values, has_constant="add"))
    log(f"linear DR-learner {src}->{tgt}: {Ds.shape[1]} dummies, rank {np.linalg.matrix_rank(sm.add_constant(Ds.values))}, "
        f"prediction SD in target {100 * np.std(rules['Linear DR-learner, six planned modifiers']):.2f} pp")
    # forest ranking within age groups (age removed from the ranking): residual of tau on target age dummies
    Za = pd.get_dummies(ot["age_grp"].astype(int), prefix="age", drop_first=False).astype(float).values
    res_tau = tau - Za @ np.linalg.lstsq(Za, tau, rcond=None)[0]
    rules["Causal forest within age groups"] = res_tau
    B = {k: boot_rule(Gt, v) for k, v in rules.items()}
    for k, v in rules.items():
        est = rule_stats(Gt, v); se = B[k].std(axis=0, ddof=1)
        row = dict(source=src, target=tgt, rule=k, autoc=100 * est[0], autoc_se=100 * se[0],
                   toc20=100 * est[1], toc20_se=100 * se[1], toc10=100 * est[2], toc10_se=100 * se[2],
                   n_ties_levels=int(len(np.unique(v))))
        row["autoc_lo"], row["autoc_hi"] = ci(row["autoc"], row["autoc_se"])
        row["toc20_lo"], row["toc20_hi"] = ci(row["toc20"], row["toc20_se"])
        row["autoc_p1"] = float(stats.norm.sf(row["autoc"] / row["autoc_se"]))
        if k in ("Causal forest (transported)", "Source-cohort age-group effects",
                 "Linear DR-learner, six planned modifiers"):
            bb = M.blp(Gt, v); row.update(blp_b2=bb["b2"], blp_lo=bb["b2_lo"], blp_hi=bb["b2_hi"], blp_p1=bb["b2_p1"])
        ROWS.append(row)
        if k != "Causal forest (transported)":
            d = 100 * (rule_stats(Gt, tau) - est); dB = 100 * (B["Causal forest (transported)"] - B[k])
            dse = dB.std(axis=0, ddof=1)
            ROWS_DIFF.append(dict(source=src, target=tgt, rule=k, d_autoc=d[0], d_autoc_lo=d[0] - 1.96 * dse[0],
                                  d_autoc_hi=d[0] + 1.96 * dse[0], d_autoc_p2=float(2 * stats.norm.sf(abs(d[0] / dse[0]))),
                                  d_toc20=d[1], d_toc20_lo=d[1] - 1.96 * dse[1], d_toc20_hi=d[1] + 1.96 * dse[1]))
    # how much of the forest ranking is age ----------------------------------------------------------------------
    r_s = stats.spearmanr(tau, age_t).correlation
    r2_age = sm.OLS(tau, Za).fit().rsquared
    Dt_c = sm.add_constant(Dt.values, has_constant="add")
    r2_mod = sm.OLS(tau, Dt_c).fit().rsquared
    top = tau >= np.quantile(tau, 0.80)
    CORR.append(dict(source=src, target=tgt, spearman_tau_age=r_s, r2_tau_on_age=r2_age, r2_tau_on_six_modifiers=r2_mod,
                     top20_share_age60=float((age_t[top] == 4).mean()), rest_share_age60=float((age_t[~top] == 4).mean()),
                     tau_sd_pp=100 * float(np.std(tau)),
                     lin_rule_vs_forest_spearman=stats.spearmanr(tau, rules["Linear DR-learner, six planned modifiers"]).correlation))
    # profile of the top 20% ---------------------------------------------------------------------------------------
    def prof(mask_top, label):
        P = pd.DataFrame(index=ot.index)
        P["Age 60 or older"] = (ot["age_grp"] == 4).astype(float)
        P["Age 50-59"] = (ot["age_grp"] == 3).astype(float)
        for ks, lab in (((1, 2), "Disability grade 1-7"), ((3,), "Disability grade 8-9"), ((4,), "Disability grade 10-12"),
                        ((5,), "Disability grade 13-14")):
            P[lab] = ot["disab_cat"].isin(ks).astype(float)
        occ = ot["occ_major"]
        P["Occupation: craft and related trades (KSCO 7)"] = (occ == 7).astype(float)
        P["Occupation: machine operators and assemblers (KSCO 8)"] = (occ == 8).astype(float)
        P["Occupation: elementary occupations (KSCO 9)"] = (occ == 9).astype(float)
        P["Occupation: managers, professionals, clerks, service and sales (KSCO 1-5)"] = occ.isin([1, 2, 3, 4, 5]).astype(float)
        P["Occupation missing"] = occ.isna().astype(float)
        P["Employment status at injury: regular"] = (ot["job_status"] == 1).astype(float)
        P["Employment status at injury: temporary or self-employed"] = ot["job_status"].isin([2, 4]).astype(float)
        P["Employment status at injury: daily"] = (ot["job_status"] == 3).astype(float)
        for k_ in ["manufacturing", "construction", "transport", "other"]:
            P[f"Industry: {k_}"] = (ot["industry"] == k_).astype(float)
        P["Firm size < 10"] = ot["firm_size"].isin([1, 2]).astype(float)
        P["Care > 1 year"] = ot["care_dur"].isin([5, 6]).astype(float)
        P["Injury type: fracture"] = (ot["inj_type_grp"] == "fracture").astype(float)
        P["Service user (current allocation)"] = pd.Series(T["A"], index=ot.index).astype(float)
        return pd.DataFrame(dict(variable=P.columns, top20=P[mask_top].mean().values, rest=P[~mask_top].mean().values,
                                 n_top=int(mask_top.sum()), n_rest=int((~mask_top).sum()), ranking=label, source=src, target=tgt))
    PROF.append(prof(top, "causal forest"))
    log(f"rules and profile {src}->{tgt} done")

R = pd.DataFrame(ROWS); D = pd.DataFrame(ROWS_DIFF); C = pd.DataFrame(CORR); P = pd.concat(PROF)
R.to_csv(os.path.join(OUT, "r1_rules_target_metrics.csv"), index=False)
D.to_csv(os.path.join(OUT, "r1_rules_forest_minus_rule.csv"), index=False)
C.to_csv(os.path.join(OUT, "r1_forest_age_dependence.csv"), index=False)
P.to_csv(os.path.join(OUT, "r1_top20_profile.csv"), index=False)
# counts behind the profile shares, written so that cells below 5 can be checked before a share is reported
cnt = P.assign(k_top=lambda d: (d["top20"] * d["n_top"]).round().astype(int), k_rest=lambda d: (d["rest"] * d["n_rest"]).round().astype(int))
cnt[["source", "target", "variable", "k_top", "k_rest"]].to_csv(os.path.join(OUT, "r1_top20_profile_counts.csv"), index=False)
log("DONE")
