"""
vr_sim_check.py — reduced but faithful check of the within-cohort heterogeneity test (analysis plan, amendment 11).

vr_sim.py approximates the within-cohort test with 3 main/auxiliary splits, 500 trees and light nuisance learners.
This script runs the cohort-2 within-cohort procedure as analysed (100 splits per replicate, 1,000 honest trees,
full random-forest/LightGBM nuisances, medians of per-split 97.5% intervals, doubled p-values), except that AUTOC SEs
use 50 instead of 200 bootstrap resamples per split and the design matrix is the cohort-2/3 harmonised matrix of
vr_sim.py (one extra all-zero column, firm_size_miss), on semi-synthetic outcomes generated as in vr_sim.py, for two
scenarios only: no heterogeneity and a linear CATE with SD 10 pp. (Docstring corrected 2026-10-15; code unchanged.)
R replicates per scenario (default 20). Writes aggregated CSV tables only.
"""
from __future__ import annotations

import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vr_methods as M  # noqa: E402
from vr_data import build_cohort_frames, make_X, harmonize_columns, ord_multi_index, CATE_EXCLUDE  # noqa: E402

SEED = 20261010
DATA_ROOT = os.environ.get("DATA_ROOT", ".")
PARQUET = os.environ.get("PARQUET")
OUT = os.environ.get("OUT_DIR", "outputs")
QUICK = os.environ.get("QUICK", "0") == "1"
R = 2 if QUICK else 20
N_SPLITS = 4 if QUICK else 100
TREES = 300 if QUICK else 1000
LOG = open(os.path.join(OUT, "run_log.txt"), "a", encoding="utf-8")
T0 = time.time()


def log(m):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')} simcheck +{time.time()-T0:6.0f}s] {m}"
    print(line, flush=True); LOG.write(line + "\n"); LOG.flush()


F = build_cohort_frames(DATA_ROOT, PARQUET)
D = {}
for c in (2, 3):
    o = F[c][F[c]["y_emp2"].notna() & (F[c]["graded"] == 1)].reset_index(drop=True)
    X, _ = make_X(o, c); D[c] = dict(o=o, X=X, A=o["A"].values.astype(int), Y=o["y_emp2"].values.astype(float))
D[2]["X"], D[3]["X"] = harmonize_columns(D[2]["X"], D[3]["X"])     # same design matrix as vr_sim.py
X = D[2]["X"]; M.ORD_IDX = ord_multi_index(X)
nus = M.crossfit_multi(X.values, D[2]["A"], D[2]["Y"], n_rep=1 if QUICK else 3, seed=SEED)
st, _ = M.stack(nus, D[2]["A"], D[2]["Y"])
MU0 = np.clip(st["mu0"], 0.03, 0.97)
XV = X.values; XCF = X.drop(columns=[v for v in CATE_EXCLUDE if v in X.columns]).values; A = D[2]["A"]
o = D[2]["o"]
sev = -o["disab_cat"].astype(float)
z = 0.6 * (sev - sev.mean()) / sev.std() + 0.4 * (o["tenure"] - o["tenure"].mean()) / o["tenure"].std() \
    - 0.3 * (o["age_grp"] - o["age_grp"].mean()) / o["age_grp"].std()
Z = ((z - z.mean()) / z.std()).values                              # linear pattern of vr_sim.py
log(f"faithful simulation check set-up done (R={R}, splits={N_SPLITS}, trees={TREES})")

rows = []
for sd in (0.0, 0.10):
    for r in range(R):
        rng = np.random.default_rng(SEED + 9973 * (r + 1) + int(sd * 1000))
        tau = sd * Z
        p1 = np.clip(MU0 + tau, 0.01, 0.99)
        Y = rng.binomial(1, np.where(A == 1, p1, MU0)).astype(float)
        seeds = [SEED + 50000 + 1000 * r + s for s in range(N_SPLITS)]
        res = Parallel(n_jobs=M.N_JOBS, max_nbytes=None)(delayed(M.cddf_split)(XV, A, Y, XCF, s_, TREES, 50, False)
                                                         for s_ in seeds)
        agg, _ = M.aggregate_splits(res)
        rows.append(dict(sd_pp=100 * sd, rep=r, b2=agg["blp_b2"], b2_p1=agg["blp_p1"], b2_p=agg["blp_p"],
                         autoc_p1=agg["autoc_p1"]))
    log(f"scenario SD {100*sd:.0f} pp done")
d = pd.DataFrame(rows)
d.to_csv(os.path.join(OUT, "tables", "simcheck_replicates.csv"), index=False)
out = []
for sd, g in d.groupby("sd_pp"):
    rb = float((g["b2_p1"] < 0.05).mean()); ra = float((g["autoc_p1"] < 0.05).mean())
    out.append(dict(sd_pp=sd, reps=len(g), b2_mean=g["b2"].mean(), reject_blp=rb,
                    reject_blp_mcse=float(np.sqrt(rb * (1 - rb) / len(g))), reject_autoc=ra,
                    reject_autoc_mcse=float(np.sqrt(ra * (1 - ra) / len(g)))))
pd.DataFrame(out).to_csv(os.path.join(OUT, "tables", "simcheck_summary.csv"), index=False)
log(f"faithful simulation check DONE in {time.time()-T0:.0f}s")
