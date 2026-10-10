"""
vr_sim.py (version 2) — semi-synthetic simulation of the heterogeneity tests at the actual sample sizes.

Observed covariates X and treatment A of the graded populations of cohorts 2 and 3 are kept. Outcomes are
simulated as Y* ~ Bernoulli(clip(mu0(x) + A * tau(x))), where mu0 is the cohort's cross-fitted untreated
outcome model (stacked learner) and tau(x) is a designed CATE with mean 0 and standard deviation
SD in {0, 5, 10, 15} percentage points (two shapes: a smooth linear index and a threshold subgroup).
For each replicate the same procedures as in the data analysis are run (with fewer trees and splits):
  * internal test (cohort 2): CDDF main/auxiliary splits -> BLP slope and AUTOC (median aggregation, doubled p);
  * in-sample vs out-of-sample prioritisation value TOC(10%) (optimism gap);
  * transport test (cohort 2 forest -> cohort 3 DR scores) -> BLP slope and AUTOC;
  * null comparison in cohort 3: the version-1 K-fold out-of-fold BLP versus the CDDF split BLP.
Writes aggregated CSV tables only.
"""
from __future__ import annotations

import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vr_methods as M  # noqa: E402
from vr_data import build_cohort_frames, make_X, harmonize_columns, ord_multi_index, CATE_EXCLUDE  # noqa: E402

SEED = 20261010
DATA_ROOT = os.environ.get("DATA_ROOT", ".")
PARQUET = os.environ.get("PARQUET")
OUT = os.environ.get("OUT_DIR", "outputs")
QUICK = os.environ.get("QUICK", "0") == "1"
R_NULL = 6 if QUICK else 80
R_ALT = 4 if QUICK else 40
R_CMP = 4 if QUICK else 40
S_SPLITS = 3                     # CDDF splits per replicate
TREES = 300 if QUICK else 500
SDS = (0.05, 0.10, 0.15)
LOG = open(os.path.join(OUT, "run_log.txt"), "a", encoding="utf-8")
T0 = time.time()


def log(m):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')} sim +{time.time()-T0:6.0f}s] {m}"
    print(line, flush=True); LOG.write(line + "\n"); LOG.flush()


F = build_cohort_frames(DATA_ROOT, PARQUET)
D = {}
for c in (2, 3):
    o = F[c][F[c]["y_emp2"].notna() & (F[c]["graded"] == 1)].reset_index(drop=True)
    X, _ = make_X(o, c); D[c] = dict(o=o, X=X, A=o["A"].values.astype(int), Y=o["y_emp2"].values.astype(float))
D[2]["X"], D[3]["X"] = harmonize_columns(D[2]["X"], D[3]["X"])
for c in (2, 3):
    X = D[c]["X"]; M.ORD_IDX = ord_multi_index(X)
    nus = M.crossfit_multi(X.values, D[c]["A"], D[c]["Y"], n_rep=1 if QUICK else 3, seed=SEED)
    st, _ = M.stack(nus, D[c]["A"], D[c]["Y"])
    D[c]["mu0"] = np.clip(st["mu0"], 0.03, 0.97)
    D[c]["Xcf"] = X.drop(columns=[v for v in CATE_EXCLUDE if v in X.columns]).values
    D[c]["Xv"] = X.values
log("simulation set-up done")


def z_of(o, shape):
    if shape == "linear":
        sev = -o["disab_cat"].astype(float)                     # more severe grade -> larger effect
        z = 0.6 * (sev - sev.mean()) / sev.std() + 0.4 * (o["tenure"] - o["tenure"].mean()) / o["tenure"].std() \
            - 0.3 * (o["age_grp"] - o["age_grp"].mean()) / o["age_grp"].std()
    else:
        z = ((o["disab_cat"] <= 3) & (o["tenure"] >= 8)).astype(float)
    z = (z - z.mean()) / z.std()
    return z.values


def draw(c, sd, shape, rng):
    tau = sd * z_of(D[c]["o"], shape) if sd > 0 else np.zeros(len(D[c]["A"]))
    p1 = np.clip(D[c]["mu0"] + tau, 0.01, 0.99)
    p = np.where(D[c]["A"] == 1, p1, D[c]["mu0"])
    true = p1 - D[c]["mu0"]
    return rng.binomial(1, p).astype(float), true


def internal_rep(sd, shape, r):
    rng = np.random.default_rng(SEED + 7919 * r + int(sd * 1000) + (0 if shape == "linear" else 17))
    Y, true = draw(2, sd, shape, rng)
    X, Xcf, A = D[2]["Xv"], D[2]["Xcf"], D[2]["A"]
    res = [M.cddf_split(X, A, Y, Xcf, SEED + 31 * r + s, TREES, boot=100, light=True) for s in range(S_SPLITS)]
    agg, _ = M.aggregate_splits(res)
    # in-sample prioritisation value: forest trained on all data, scored with cross-fitted DR scores
    from sklearn.model_selection import StratifiedKFold
    e = np.zeros(len(A)); m0 = np.zeros(len(A)); m1 = np.zeros(len(A))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=r).split(X, A * 2 + Y.astype(int)):
        n_ = M.aux_nuisances(X[tr], A[tr], Y[tr], X[te], SEED + r, light=True)
        e[te], m0[te], m1[te] = n_["e"], n_["mu0"], n_["mu1"]
    G = M.dr_scores(A, Y, dict(e=e, mu0=m0, mu1=m1))["G"]
    cf = M.make_cf(SEED + r, TREES, n_jobs=1); cf.fit(Y.astype(int), A, X=Xcf)
    tin = cf.effect(Xcf).ravel()
    o = np.argsort(-tin); m = int(0.1 * len(A))
    toc_in = (1 - 0.1) * (G[o[:m]].mean() - G[o[m:]].mean())
    return dict(sd=sd, shape=shape, rep=r, true_sd=float(np.std(true)), b2=agg["blp_b2"], b2_p1=agg["blp_p1"],
                autoc=agg["autoc"], autoc_p1=agg["autoc_p1"], toc10_out=agg["toc10"], toc10_in=float(toc_in),
                true_toc10=float((1 - 0.1) * (np.sort(true)[::-1][:m].mean() - np.sort(true)[::-1][m:].mean())))


def transport_rep(sd, shape, r):
    rng = np.random.default_rng(SEED + 104729 * (r + 1) + int(sd * 1000) + (0 if shape == "linear" else 23))
    Y2, _ = draw(2, sd, shape, rng); Y3, true3 = draw(3, sd, shape, rng)
    cf = M.make_cf(SEED + r, TREES, n_jobs=1); cf.fit(Y2.astype(int), D[2]["A"], X=D[2]["Xcf"])
    X3, A3 = D[3]["Xv"], D[3]["A"]
    from sklearn.model_selection import StratifiedKFold
    e = np.zeros(len(A3)); m0 = np.zeros(len(A3)); m1 = np.zeros(len(A3))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=r).split(X3, A3 * 2 + Y3.astype(int)):
        n_ = M.aux_nuisances(X3[tr], A3[tr], Y3[tr], X3[te], SEED + r, light=True)
        e[te], m0[te], m1[te] = n_["e"], n_["mu0"], n_["mu1"]
    G = M.dr_scores(A3, Y3, dict(e=e, mu0=m0, mu1=m1))["G"]
    tau = cf.effect(D[3]["Xcf"]).ravel()
    b = M.blp(G, tau); ts = M.toc_stats(G, tau, boot=100, rng=np.random.default_rng(r))
    return dict(sd=sd, shape=shape, rep=r, b2=b["b2"], b2_p1=b["b2_p1"], autoc=ts["autoc"], autoc_p1=ts["autoc_p1"])


def compare_rep(r):
    """Null in cohort 3: version-1 K-fold OOF BLP vs CDDF split BLP (one split)."""
    rng = np.random.default_rng(SEED + 15485863 * (r + 1))
    Y, _ = draw(3, 0.0, "linear", rng)
    X, Xcf, A = D[3]["Xv"], D[3]["Xcf"], D[3]["A"]
    from sklearn.model_selection import StratifiedKFold
    e = np.zeros(len(A)); m0 = np.zeros(len(A)); m1 = np.zeros(len(A))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=r).split(X, A * 2 + Y.astype(int)):
        n_ = M.aux_nuisances(X[tr], A[tr], Y[tr], X[te], SEED + r, light=True)
        e[te], m0[te], m1[te] = n_["e"], n_["mu0"], n_["mu1"]
    G = M.dr_scores(A, Y, dict(e=e, mu0=m0, mu1=m1))["G"]
    tau_k = M.kfold_oof_cate(Xcf, A, Y, SEED + r, TREES)
    bk = M.blp(G, tau_k)
    sp = M.cddf_split(X, A, Y, Xcf, SEED + 77 * r, TREES, boot=50, light=True)
    return dict(rep=r, kfold_b2=bk["b2"], kfold_p=bk["b2_p"], cddf_b2=sp["blp"]["b2"], cddf_p=sp["blp"]["b2_p"])


jobs = [("internal", 0.0, "linear", r) for r in range(R_NULL)]
jobs += [("internal", sd, sh, r) for sd in SDS for sh in ("linear", "threshold") for r in range(R_ALT)]
jobs += [("transport", 0.0, "linear", r) for r in range(R_NULL)]
jobs += [("transport", sd, sh, r) for sd in SDS for sh in ("linear", "threshold") for r in range(R_ALT)]
jobs += [("compare", 0.0, "", r) for r in range(R_CMP)]


def run(job):
    kind, sd, sh, r = job
    if kind == "internal":
        return dict(kind=kind, **internal_rep(sd, sh, r))
    if kind == "transport":
        return dict(kind=kind, **transport_rep(sd, sh, r))
    return dict(kind=kind, **compare_rep(r))


out = Parallel(n_jobs=M.N_JOBS, verbose=0, max_nbytes=None)(delayed(run)(j) for j in jobs)
df = pd.DataFrame(out)
df.to_csv(os.path.join(OUT, "tables", "sim_replicates.csv"), index=False)
rows = []
for kind in ("internal", "transport"):
    d = df[df["kind"] == kind]
    for (sd, sh), g in d.groupby(["sd", "shape"]):
        r = dict(test=kind, sd_pp=100 * sd, shape=sh if sd > 0 else "zero", reps=len(g),
                 b2_mean=g["b2"].mean(), b2_sd=g["b2"].std(), reject_blp=(g["b2_p1"] < 0.05).mean(),
                 autoc_mean_pp=100 * g["autoc"].mean(), reject_autoc=(g["autoc_p1"] < 0.05).mean())
        if kind == "internal":
            r.update(toc10_in_pp=100 * g["toc10_in"].mean(), toc10_out_pp=100 * g["toc10_out"].mean(),
                     true_toc10_pp=100 * g["true_toc10"].mean(), realised_sd_pp=100 * g["true_sd"].mean())
        rows.append(r)
pd.DataFrame(rows).to_csv(os.path.join(OUT, "tables", "sim_operating_characteristics.csv"), index=False)
cmp_ = df[df["kind"] == "compare"]
pd.DataFrame([dict(method="K-fold out-of-fold (version 1)", reps=len(cmp_), b2_mean=cmp_["kfold_b2"].mean(),
                   b2_sd=cmp_["kfold_b2"].std(), share_negative=(cmp_["kfold_b2"] < 0).mean(),
                   size_two_sided=(cmp_["kfold_p"] < 0.05).mean()),
              dict(method="CDDF main/auxiliary split", reps=len(cmp_), b2_mean=cmp_["cddf_b2"].mean(),
                   b2_sd=cmp_["cddf_b2"].std(), share_negative=(cmp_["cddf_b2"] < 0).mean(),
                   size_two_sided=(cmp_["cddf_p"] < 0.05).mean())]).to_csv(
    os.path.join(OUT, "tables", "sim_null_method_comparison.csv"), index=False)
log(f"simulation DONE ({len(jobs)} replicates) in {time.time()-T0:.0f}s")
