"""
vr_methods.py (version 2) — estimation utilities.

* Nuisance learning: LightGBM, random forest, ridge-penalised logistic regression on one-hot features, and an
  intercept-only baseline, cross-fitted over repeated K-fold splits; short-stacking (convex weights chosen by
  out-of-fold log-loss, Ahrens et al. 2025) combines them.
* Doubly robust (AIPW) scores and estimands: ATE, ATT, overlap-weighted ATE (ATO), trimmed ATE; equivalence
  (TOST); inverse-variance pooling; design-based (stratified linearisation) standard errors.
* Heterogeneity: CDDF-style repeated main/auxiliary sample splitting (nuisances and causal forest trained on the
  auxiliary half, inference on the main half; medians of per-split 97.5% intervals give nominal 95% intervals);
  cross-cohort transport test; capacity-constrained prioritisation values TOC(q).
* Diagnostics: indicator-level standardised mean differences, learner calibration.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy import optimize, stats
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegressionCV, RidgeCV
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import statsmodels.api as sm
from lightgbm import LGBMClassifier, LGBMRegressor

warnings.filterwarnings("ignore")
N_JOBS = 4
ORD_IDX: list[int] = []        # set by caller: column indices to one-hot for the logistic learner
EPS = 1e-4

# ---------------------------------------------------------------------------------------------
# Learners (hyper-parameters fixed a priori)
# ---------------------------------------------------------------------------------------------
LGB_PAR = dict(n_estimators=400, learning_rate=0.02, num_leaves=15, min_child_samples=20,
               subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, verbose=-1)


def lgbm_clf(seed=0, n_jobs=1, light=False):
    par = dict(LGB_PAR, n_estimators=200, learning_rate=0.04) if light else LGB_PAR
    return LGBMClassifier(random_state=seed, n_jobs=n_jobs, **par)


def lgbm_reg(seed=0, n_jobs=1):
    return LGBMRegressor(random_state=seed, n_jobs=n_jobs, **LGB_PAR)


def rf_clf(seed=0, n_jobs=1, n_trees=300):
    return RandomForestClassifier(n_estimators=n_trees, min_samples_leaf=10, max_features="sqrt",
                                  random_state=seed, n_jobs=n_jobs)


def rf_reg(seed=0, n_jobs=1):
    return RandomForestRegressor(n_estimators=500, min_samples_leaf=10, max_features="sqrt",
                                 random_state=seed, n_jobs=n_jobs)


def _onehot_ct(ord_idx, n_cols):
    rest = [i for i in range(n_cols) if i not in ord_idx]
    return ColumnTransformer([("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False), list(ord_idx)),
                              ("pt", "passthrough", rest)])


class RidgeLogit:
    """Ridge-penalised logistic regression on one-hot coded ordinal covariates (unpenalised intercept, lbfgs)."""

    def __init__(self, seed=0, n_jobs=1):
        self.seed = seed

    def fit(self, X, y):
        X = np.asarray(X, float)
        self.m = make_pipeline(_onehot_ct(ORD_IDX, X.shape[1]), StandardScaler(),
                               LogisticRegressionCV(Cs=np.logspace(-3, 1, 8), cv=3, penalty="l2", solver="lbfgs",
                                                    scoring="neg_log_loss", max_iter=3000))
        self.m.fit(X, y)
        return self

    def predict_proba(self, X):
        return self.m.predict_proba(np.asarray(X, float))


class RidgeLin:
    def __init__(self, seed=0, n_jobs=1):
        pass

    def fit(self, X, y):
        X = np.asarray(X, float)
        self.m = make_pipeline(_onehot_ct(ORD_IDX, X.shape[1]), StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 12)))
        self.m.fit(X, y)
        return self

    def predict(self, X):
        return self.m.predict(np.asarray(X, float))


LEARNERS = {"lgbm": (lgbm_clf, lgbm_reg), "rf": (rf_clf, rf_reg), "ridge": (RidgeLogit, RidgeLin)}


def _pred(model, X, binary):
    return model.predict_proba(X)[:, 1] if binary else model.predict(X)


# ---------------------------------------------------------------------------------------------
# Cross-fitting with several learners + short-stacking
# ---------------------------------------------------------------------------------------------
def crossfit_multi(X, A, Y, learners=("lgbm", "rf", "ridge"), n_folds=5, n_rep=10, seed=0, binary_y=True):
    """Out-of-fold e, mu0, mu1 for every learner plus an intercept-only baseline ('int'),
    averaged over n_rep random K-fold splits (identical folds for all learners)."""
    from joblib import Parallel, delayed
    X = np.asarray(X, float); A = np.asarray(A, int); Y = np.asarray(Y, float)
    n = len(A)
    strat = A * 2 + (Y.astype(int) if binary_y else (Y > np.median(Y)).astype(int))
    tasks = []
    for r in range(n_rep):
        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed + 1000 * r)
        for k, (tr, te) in enumerate(skf.split(X, strat)):
            for L in learners:
                tasks.append((r, k, L, tr, te))

    def run(r, k, L, tr, te):
        s = seed + 1000 * r + k
        clf_f, reg_f = LEARNERS[L]
        out_f = clf_f if binary_y else reg_f
        m = clf_f(s).fit(X[tr], A[tr])
        t1 = tr[A[tr] == 1]; t0 = tr[A[tr] == 0]
        g1 = out_f(s).fit(X[t1], Y[t1]); g0 = out_f(s).fit(X[t0], Y[t0])
        return (r, L, te, m.predict_proba(X[te])[:, 1], _pred(g0, X[te], binary_y), _pred(g1, X[te], binary_y),
                A[tr].mean(), Y[t0].mean(), Y[t1].mean())

    res = Parallel(n_jobs=N_JOBS, prefer="threads")(delayed(run)(*t) for t in tasks)
    names = list(learners) + ["int"]
    acc = {L: dict(e=np.zeros((n_rep, n)), mu0=np.zeros((n_rep, n)), mu1=np.zeros((n_rep, n))) for L in names}
    for r, L, te, e, m0, m1, ea, y0, y1 in res:
        acc[L]["e"][r, te] = e; acc[L]["mu0"][r, te] = m0; acc[L]["mu1"][r, te] = m1
        if L == learners[0]:
            acc["int"]["e"][r, te] = ea; acc["int"]["mu0"][r, te] = y0; acc["int"]["mu1"][r, te] = y1
    return {L: {k: v.mean(0) for k, v in d.items()} for L, d in acc.items()}


def _loss(y, p, binary):
    if binary:
        p = np.clip(p, EPS, 1 - EPS)
        return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
    return np.mean((y - p) ** 2)


def _simplex_weights(P, y, binary):
    k = P.shape[1]

    def f(z):
        w = np.exp(z - z.max()); w /= w.sum()
        return _loss(y, P @ w, binary)
    best = optimize.minimize(f, np.zeros(k), method="Nelder-Mead", options=dict(maxiter=4000, xatol=1e-6, fatol=1e-9))
    w = np.exp(best.x - best.x.max()); w /= w.sum()
    return w


def stack(nus: dict, A, Y, binary_y=True):
    """Short-stacking: convex weights per nuisance chosen by out-of-fold loss (log-loss for binary)."""
    A = np.asarray(A, int); Y = np.asarray(Y, float)
    names = list(nus.keys())
    out, wts = {}, {}
    for key, mask, target, binary in (("e", np.ones(len(A), bool), A, True), ("mu0", A == 0, Y, binary_y),
                                      ("mu1", A == 1, Y, binary_y)):
        P = np.column_stack([nus[L][key] for L in names])
        w = _simplex_weights(P[mask], target[mask], binary)
        out[key] = P @ w; wts[key] = dict(zip(names, np.round(w, 4)))
    return out, wts


def calib(y, p):
    p = np.clip(p, EPS, 1 - EPS); lp = np.log(p / (1 - p))
    try:
        fit = sm.GLM(y, sm.add_constant(lp), family=sm.families.Binomial()).fit()
        return float(fit.params[0]), float(fit.params[1])
    except Exception:
        return np.nan, np.nan


def nuisance_metrics(nu, A, Y, binary_y=True):
    A = np.asarray(A, int); Y = np.asarray(Y, float)
    e = np.clip(nu["e"], EPS, 1 - EPS)
    ci, cs = calib(A, e)
    r = dict(e_logloss=log_loss(A, e), e_brier=brier_score_loss(A, e),
             e_auroc=roc_auc_score(A, e) if np.std(e) > 0 else 0.5, e_cal_int=ci, e_cal_slope=cs)
    for key, m in (("mu0", A == 0), ("mu1", A == 1)):
        p = nu[key][m]; y = Y[m]
        if binary_y:
            pc = np.clip(p, EPS, 1 - EPS)
            r[f"{key}_logloss"] = log_loss(y, pc); r[f"{key}_brier"] = brier_score_loss(y, pc)
            r[f"{key}_auroc"] = roc_auc_score(y, pc) if np.std(pc) > 0 else 0.5
        else:
            r[f"{key}_mse"] = float(np.mean((y - p) ** 2))
    return r


# ---------------------------------------------------------------------------------------------
# Scores and estimands
# ---------------------------------------------------------------------------------------------
def dr_scores(A, Y, nu, clip=0.02):
    A = np.asarray(A, float); Y = np.asarray(Y, float)
    e = np.clip(nu["e"], clip, 1 - clip)
    g1 = nu["mu1"] + A * (Y - nu["mu1"]) / e
    g0 = nu["mu0"] + (1 - A) * (Y - nu["mu0"]) / (1 - e)
    return dict(G1=g1, G0=g0, G=g1 - g0, e=e, e_raw=np.asarray(nu["e"]))


def mean_ci(x, w=None, level=0.95, strata=None):
    x = np.asarray(x, float)
    z = stats.norm.ppf(0.5 + level / 2)
    if w is None:
        m = x.mean(); se = x.std(ddof=1) / np.sqrt(len(x))
    else:
        w = np.asarray(w, float); m = np.sum(w * x) / w.sum()
        u = w * (x - m) / w.sum()
        if strata is None:
            se = np.sqrt(len(x) / (len(x) - 1) * np.sum((u - u.mean()) ** 2))
        else:
            s = pd.Series(u).groupby(np.asarray(strata))
            v = 0.0
            for _, g in s:
                nh = len(g)
                if nh > 1:
                    v += nh / (nh - 1) * np.sum((g - g.mean()) ** 2)
            se = np.sqrt(v)
    p = 2 * stats.norm.sf(abs(m / se)) if se > 0 else np.nan
    return dict(est=float(m), se=float(se), lo=float(m - z * se), hi=float(m + z * se), p=float(p))


def att(A, Y, nu, clip=0.02):
    A = np.asarray(A, float); Y = np.asarray(Y, float)
    e = np.clip(nu["e"], clip, 1 - clip); p = A.mean()
    r0 = Y - nu["mu0"]
    num = A * r0 - (1 - A) * e / (1 - e) * r0
    tau = num.sum() / A.sum()
    psi = (num - A * tau) / p
    se = psi.std(ddof=1) / np.sqrt(len(A))
    return dict(est=float(tau), se=float(se), lo=float(tau - 1.96 * se), hi=float(tau + 1.96 * se),
                p=float(2 * stats.norm.sf(abs(tau / se))))


def vs_current(G, tau, A, Y, nu, clip=0.02, level=0.95):
    """Budget-neutral comparison with the current allocation: serve the same share q = mean(A) of workers, chosen by
    predicted effect tau, instead of the actual users. Estimand: mean effect among the top-q ranked minus the ATT
    (mean effect among current users). The ranking is treated as fixed (it is learned on independent data);
    SE from the sum of the two influence functions."""
    G = np.asarray(G, float); tau = np.asarray(tau, float); A = np.asarray(A, float); Y = np.asarray(Y, float)
    n = len(G); m = max(1, int(round(A.mean() * n)))
    top = np.zeros(n); top[np.argsort(-tau, kind="stable")[:m]] = 1.0
    qh = m / n; m_top = G[top == 1].mean()
    e = np.clip(nu["e"], clip, 1 - clip); p = A.mean(); r0 = Y - nu["mu0"]
    num = A * r0 - (1 - A) * e / (1 - e) * r0
    t_att = num.sum() / A.sum()
    psi_att = (num - A * t_att) / p
    phi = top * (G - m_top) / qh - psi_att
    est = m_top - t_att; se = phi.std(ddof=1) / np.sqrt(n)
    z = stats.norm.ppf(0.5 + level / 2)
    return dict(est=float(est), se=float(se), lo=float(est - z * se), hi=float(est + z * se),
                p1=float(stats.norm.sf(est / se)), share=float(qh), top_mean=float(m_top), att=float(t_att))


def entropy_balance(Z, target, max_iter=5000, ridge=1e-6):
    """Entropy-balancing weights for the rows of Z whose weighted means equal `target` (Hainmueller-type dual,
    solved by L-BFGS on standardised, rank-reduced columns). A tiny ridge penalty on the dual keeps the solution
    bounded when exact balance is infeasible (approximate balance). Returns normalised weights (sum 1) and the
    maximum absolute standardised imbalance after weighting."""
    Z = np.asarray(Z, float); t = np.asarray(target, float)
    sd = Z.std(0); sd[sd == 0] = 1.0
    C = (Z - t) / sd

    def fg(lam):
        a = C @ lam; m = a.max(); e = np.exp(a - m); w = e / e.sum()
        return m + np.log(e.mean()) + 0.5 * ridge * lam @ lam, C.T @ w + ridge * lam
    r = optimize.minimize(fg, np.zeros(C.shape[1]), jac=True, method="L-BFGS-B",
                          options=dict(maxiter=max_iter, gtol=1e-12, ftol=1e-15))
    a = C @ r.x; w = np.exp(a - a.max()); w /= w.sum()
    return w, float(np.max(np.abs(C.T @ w)))


def reduce_rank(Z, tol=1e-8):
    """Indices of a linearly independent subset of the columns of Z (after centring), via pivoted QR."""
    from scipy.linalg import qr
    Zc = np.asarray(Z, float) - np.asarray(Z, float).mean(0)
    _, R, piv = qr(Zc, mode="economic", pivoting=True)
    d = np.abs(np.diag(R))
    keep = piv[: int(np.sum(d > tol * (d[0] if len(d) else 1.0)))]
    return sorted(keep.tolist())


def balanced_aipw(I, A, Y, nu, min_count=5):
    """ATE with entropy-balancing weights (each arm reweighted to the full-sample means of the indicator matrix I)
    combined with the outcome models mu0, mu1 (augmented balancing weights). Indicators with fewer than `min_count`
    ones in either arm are dropped (exact balance would be infeasible). SE from the estimated influence function,
    treating the weights as fixed."""
    I = np.asarray(I, float); A = np.asarray(A, int); Y = np.asarray(Y, float)
    ok = [j for j in range(I.shape[1]) if min(I[A == 1, j].sum(), I[A == 0, j].sum(), (1 - I[A == 1, j]).sum(),
                                               (1 - I[A == 0, j]).sum()) >= min_count]
    Z = I[:, ok]; keep = reduce_rank(Z); Z = Z[:, keep]
    t = Z.mean(0)
    w1, imb1 = entropy_balance(Z[A == 1], t); w0, imb0 = entropy_balance(Z[A == 0], t)
    m1, m0 = np.asarray(nu["mu1"]), np.asarray(nu["mu0"])
    n = len(A)
    W1 = np.zeros(n); W1[A == 1] = w1; W0 = np.zeros(n); W0[A == 0] = w0
    tau = np.mean(m1 - m0) + np.sum(W1 * (Y - m1)) - np.sum(W0 * (Y - m0))
    phi = (m1 - m0) - np.mean(m1 - m0) + n * W1 * (Y - m1) - n * W0 * (Y - m0)
    se = phi.std(ddof=1) / np.sqrt(n)
    return dict(est=float(tau), se=float(se), lo=float(tau - 1.96 * se), hi=float(tau + 1.96 * se),
                p=float(2 * stats.norm.sf(abs(tau / se))), n_constraints=int(Z.shape[1]),
                max_std_imbalance=float(max(imb1, imb0)), ess_treated=float(1 / np.sum(w1 ** 2)),
                ess_control=float(1 / np.sum(w0 ** 2)))


def blp_adjusted(G, tau, Zc, level=0.95):
    """BLP slope of Gamma on the centred prediction, adjusting for covariates Zc (e.g. age-group indicators)."""
    t = np.asarray(tau) - np.mean(tau)
    Zc = np.asarray(Zc, float); Zc = Zc - Zc.mean(0)
    D = sm.add_constant(np.column_stack([t, Zc]))
    fit = sm.OLS(np.asarray(G), D).fit(cov_type="HC3")
    z = stats.norm.ppf(0.5 + level / 2)
    b, s = fit.params[1], fit.bse[1]
    return dict(b2=float(b), b2_se=float(s), b2_lo=float(b - z * s), b2_hi=float(b + z * s),
                b2_p1=float(stats.norm.sf(b / s)), b2_p=float(2 * stats.norm.sf(abs(b / s))))


def ato(G, e_raw):
    h = np.asarray(e_raw) * (1 - np.asarray(e_raw)); G = np.asarray(G)
    est = np.sum(h * G) / h.sum()
    psi = h * (G - est) / h.mean()
    se = psi.std(ddof=1) / np.sqrt(len(G))
    return dict(est=float(est), se=float(se), lo=float(est - 1.96 * se), hi=float(est + 1.96 * se),
                p=float(2 * stats.norm.sf(abs(est / se))))


def tost(est, se, margin):
    """Two one-sided tests for |effect| < margin; returns p_TOST and the 90% CI."""
    p_lo = stats.norm.sf((est + margin) / se)      # H0: effect <= -margin
    p_hi = stats.norm.cdf((est - margin) / se)     # H0: effect >= +margin
    z = stats.norm.ppf(0.95)
    return dict(p_tost=float(max(p_lo, p_hi)), lo90=float(est - z * se), hi90=float(est + z * se),
                equivalent=bool(max(p_lo, p_hi) < 0.05))


def pooled(rows):
    w = np.array([1 / r["se"] ** 2 for r in rows]); e = np.array([r["est"] for r in rows])
    est = np.sum(w * e) / w.sum(); se = np.sqrt(1 / w.sum())
    q = np.sum(w * (e - est) ** 2)
    return dict(est=float(est), se=float(se), lo=float(est - 1.96 * se), hi=float(est + 1.96 * se),
                p=float(2 * stats.norm.sf(abs(est / se))), Q=float(q), p_het=float(stats.chi2.sf(q, len(rows) - 1)))


def evalue_rr(rr):
    rr = 1 / rr if rr < 1 else rr
    return rr + np.sqrt(rr * (rr - 1))


# ---------------------------------------------------------------------------------------------
# Balance
# ---------------------------------------------------------------------------------------------
def smd_table(Xdf: pd.DataFrame, A, w=None):
    A = np.asarray(A, int)
    rows = []
    for c in Xdf.columns:
        x = Xdf[c].values.astype(float)
        if w is None:
            m1, m0 = x[A == 1].mean(), x[A == 0].mean()
        else:
            m1 = np.average(x[A == 1], weights=w[A == 1]); m0 = np.average(x[A == 0], weights=w[A == 0])
        s = np.sqrt((x[A == 1].var(ddof=1) + x[A == 0].var(ddof=1)) / 2)
        rows.append(dict(variable=c, smd=(m1 - m0) / s if s > 0 else 0.0))
    return pd.DataFrame(rows)


def indicator_frame(o: pd.DataFrame) -> pd.DataFrame:
    """Table-1-level binary indicators used for balance diagnostics."""
    I = pd.DataFrame(index=o.index)
    I["female"] = o["female"]
    for k, lab in {1: "<=39", 2: "40s", 3: "50s", 4: ">=60"}.items():
        I[f"age {lab}"] = (o["age_grp"] == k).astype(float)
    for k in range(1, 6):
        I[f"edu={k}"] = (o["edu"] == k).astype(float)
    I["married at injury"] = o["married_inj"].fillna(0)
    I["occupational disease"] = o["disease"]
    I["commuting injury"] = o["commuting"].fillna(0)
    for k, lab in {1: "<=3 m", 2: "3-6 m", 3: "6-9 m", 4: "9-12 m", 5: "1-2 y", 6: ">2 y"}.items():
        I[f"care {lab}"] = (o["care_dur"] == k).astype(float)
    I["tenure <1 y"] = (o["tenure"] <= 7).astype(float)
    I["tenure >=5 y"] = (o["tenure"] >= 12).astype(float)
    for k, lab in {1: "1-3", 2: "4-7", 3: "8-9", 4: "10-12", 5: "13-14", 6: "none"}.items():
        I[f"grade {lab}"] = (o["disab_cat"] == k).astype(float)
    for ks, lab in {(1, 2): "<10", (3, 4): "10-99", (5, 6): ">=100"}.items():
        I[f"firm {lab}"] = o["firm_size"].isin(ks).astype(float)
    I["union"] = o["union"].fillna(0)
    for k, lab in {1: "regular", 2: "temporary", 3: "daily", 4: "self-employed"}.items():
        I[f"status {lab}"] = (o["job_status"] == k).astype(float)
    for k in ["manufacturing", "construction", "transport", "other"]:
        I[f"industry {k}"] = (o["industry"] == k).astype(float)
    if o["injury_region"].notna().any():
        for k in ["upper_limb", "lower_limb", "spine", "head_face", "trunk", "multiple", "systemic_other"]:
            I[f"region {k}"] = (o["injury_region"] == k).astype(float)
        for k in ["fracture", "msd_back", "amputation", "rupture_lacer", "internal_organ", "other"]:
            I[f"type {k}"] = (o["inj_type_grp"] == k).astype(float)
    I["poor pre-injury health"] = o["preinj_poor_health"].fillna(0)
    return I.loc[:, I.std() > 0]


# ---------------------------------------------------------------------------------------------
# Causal forest and heterogeneity inference
# ---------------------------------------------------------------------------------------------
def make_cf(seed=0, n_estimators=1000, n_jobs=1, cv=3, inference=False):
    from econml.dml import CausalForestDML
    return CausalForestDML(model_y=lgbm_clf(seed, light=True), model_t=rf_clf(seed, n_trees=200),
                           discrete_outcome=True, discrete_treatment=True, cv=cv, n_estimators=n_estimators,
                           min_samples_leaf=10, max_samples=0.45, honest=True, inference=inference,
                           n_jobs=n_jobs, random_state=seed)


def blp(G, tau, w=None, level=0.95):
    t = np.asarray(tau) - (np.average(tau, weights=w) if w is not None else np.mean(tau))
    Z = sm.add_constant(t)
    fit = (sm.WLS(np.asarray(G), Z, weights=w).fit(cov_type="HC3") if w is not None
           else sm.OLS(np.asarray(G), Z).fit(cov_type="HC3"))
    z = stats.norm.ppf(0.5 + level / 2)
    b2, s2 = fit.params[1], fit.bse[1]
    return dict(b1=float(fit.params[0]), b1_se=float(fit.bse[0]), b2=float(b2), b2_se=float(s2),
                b2_lo=float(b2 - z * s2), b2_hi=float(b2 + z * s2), b2_p=float(2 * stats.norm.sf(abs(b2 / s2))),
                b2_p1=float(stats.norm.sf(b2 / s2)))


def toc_stats(G, tau, qs=(0.05, 0.10, 0.20), boot=200, rng=None, level=0.95):
    """AUTOC/Qini (bootstrap SE) and TOC(q) with analytic SE: TOC(q) = mean Γ(top q) - mean Γ(all)."""
    G = np.asarray(G); tau = np.asarray(tau); n = len(G)
    z = stats.norm.ppf(0.5 + level / 2)

    def curve(Gs, ts):
        o = np.argsort(-ts, kind="stable"); g = Gs[o]
        toc = np.cumsum(g) / np.arange(1, len(g) + 1) - g.mean()
        u = np.arange(1, len(g) + 1) / len(g)
        return toc.mean(), np.mean(u * toc)
    a0, q0 = curve(G, tau)
    rng = rng or np.random.default_rng(0)
    B = np.array([curve(G[i], tau[i] + rng.uniform(0, 1e-12, n)) for i in (rng.integers(0, n, n) for _ in range(boot))])
    out = dict(autoc=float(a0), autoc_se=float(B[:, 0].std(ddof=1)), qini=float(q0), qini_se=float(B[:, 1].std(ddof=1)))
    for k in ("autoc", "qini"):
        out[k + "_lo"] = out[k] - z * out[k + "_se"]; out[k + "_hi"] = out[k] + z * out[k + "_se"]
        out[k + "_p1"] = float(stats.norm.sf(out[k] / out[k + "_se"]))
    o = np.argsort(-tau, kind="stable")
    for q in qs:
        m = max(1, int(round(q * n)))
        top = G[o[:m]]; rest = G[o[m:]]
        toc = (1 - q) * (top.mean() - rest.mean())
        se = (1 - q) * np.sqrt(top.var(ddof=1) / len(top) + rest.var(ddof=1) / len(rest))
        out[f"toc{int(q*100)}"] = float(toc); out[f"toc{int(q*100)}_se"] = float(se)
        out[f"toc{int(q*100)}_lo"] = float(toc - z * se); out[f"toc{int(q*100)}_hi"] = float(toc + z * se)
        out[f"top{int(q*100)}_mean"] = float(top.mean())
        out[f"top{int(q*100)}_se"] = float(top.std(ddof=1) / np.sqrt(len(top)))
    return out


def gates(G, tau, A=None, q=5, level=0.95):
    tau = np.asarray(tau); G = np.asarray(G)
    cuts = np.quantile(tau, np.linspace(0, 1, q + 1)[1:-1])
    grp = np.digitize(tau, cuts)
    z = stats.norm.ppf(0.5 + level / 2)
    rows = []
    for g in range(q):
        m = grp == g
        se = G[m].std(ddof=1) / np.sqrt(m.sum())
        rows.append(dict(group=g + 1, est=float(G[m].mean()), se=float(se), lo=float(G[m].mean() - z * se),
                         hi=float(G[m].mean() + z * se), n=int(m.sum()),
                         n_treated=int(np.asarray(A)[m].sum()) if A is not None else np.nan,
                         tau_mean=float(tau[m].mean())))
    top, bot = grp == q - 1, grp == 0
    d = G[top].mean() - G[bot].mean()
    se = np.sqrt(G[top].var(ddof=1) / top.sum() + G[bot].var(ddof=1) / bot.sum())
    return rows, dict(est=float(d), se=float(se), lo=float(d - z * se), hi=float(d + z * se),
                      p=float(2 * stats.norm.sf(abs(d / se))))


def aux_nuisances(Xa, Aa, Ya, Xm, seed, light=False):
    """Fit e (random forest) and mu0/mu1 (LightGBM) on the auxiliary half; predict on the main half."""
    e = rf_clf(seed, n_trees=200 if light else 500).fit(Xa, Aa).predict_proba(Xm)[:, 1]
    m0 = lgbm_clf(seed, light=light).fit(Xa[Aa == 0], Ya[Aa == 0]).predict_proba(Xm)[:, 1]
    m1 = lgbm_clf(seed, light=light).fit(Xa[Aa == 1], Ya[Aa == 1]).predict_proba(Xm)[:, 1]
    return dict(e=e, mu0=m0, mu1=m1)


def cddf_split(X, A, Y, Xcf, seed, n_trees=1000, boot=200, light=False):
    """One main/auxiliary split: nuisances and causal forest trained on aux; BLP/GATES/TOC on main.
    Returns per-split statistics at the 97.5% level (median aggregation then gives 95%)."""
    X = np.asarray(X, float); Xcf = np.asarray(Xcf, float); A = np.asarray(A, int); Y = np.asarray(Y, float)
    rng = np.random.default_rng(seed)
    aux = np.zeros(len(A), bool)
    for a in (0, 1):
        idx = np.where(A == a)[0]; rng.shuffle(idx); aux[idx[: len(idx) // 2]] = True
    main = ~aux
    nu = aux_nuisances(X[aux], A[aux], Y[aux], X[main], seed, light=light)
    G = dr_scores(A[main], Y[main], nu, 0.02)["G"]
    cf = make_cf(seed, n_trees, n_jobs=1)
    cf.fit(Y[aux].astype(int), A[aux], X=Xcf[aux])
    tau = cf.effect(Xcf[main]).ravel()
    b = blp(G, tau, level=0.975)
    rows, gd = gates(G, tau, A[main], level=0.975)
    ts = toc_stats(G, tau, boot=boot, rng=np.random.default_rng(seed + 1), level=0.975)
    cur = vs_current(G, tau, A[main], Y[main], nu, level=0.975)
    return dict(blp=b, gates=rows, gdiff=gd, toc=ts, cur=cur, ate_main=float(G.mean()))


def aggregate_splits(res: list[dict]):
    """CDDF aggregation: medians of estimates and of per-split 97.5% bounds; p = min(1, 2 * median p)."""
    med = lambda v: float(np.median(v))
    b = {k: med([r["blp"][k] for r in res]) for k in res[0]["blp"]}
    out = dict(n_splits=len(res), blp_b2=b["b2"], blp_b2_lo=b["b2_lo"], blp_b2_hi=b["b2_hi"],
               blp_p=min(1.0, 2 * b["b2_p"]), blp_p1=min(1.0, 2 * b["b2_p1"]), blp_b1=b["b1"],
               b2_split_min=float(np.min([r["blp"]["b2"] for r in res])),
               b2_split_max=float(np.max([r["blp"]["b2"] for r in res])),
               b2_split_share_p05=float(np.mean([r["blp"]["b2_p"] < 0.05 for r in res])))
    g = {k: med([r["gdiff"][k] for r in res]) for k in ("est", "lo", "hi", "p")}
    out.update(gates_q5q1=g["est"], gates_lo=g["lo"], gates_hi=g["hi"], gates_p=min(1.0, 2 * g["p"]))
    t0 = res[0]["toc"]
    for k in t0:
        if k.endswith("_se") or k.endswith("_p1"):
            continue
        out[k] = med([r["toc"][k] for r in res])
    for k in ("autoc", "qini"):
        out[k + "_p1"] = min(1.0, 2 * med([r["toc"][k + "_p1"] for r in res]))
    for q in (5, 10, 20):
        p1 = [stats.norm.sf(r["toc"][f"toc{q}"] / r["toc"][f"toc{q}_se"]) for r in res]
        out[f"toc{q}_p1"] = min(1.0, 2 * med(p1))
    if "cur" in res[0]:
        out.update(cur=med([r["cur"]["est"] for r in res]), cur_lo=med([r["cur"]["lo"] for r in res]),
                   cur_hi=med([r["cur"]["hi"] for r in res]), cur_p1=min(1.0, 2 * med([r["cur"]["p1"] for r in res])),
                   cur_share=med([r["cur"]["share"] for r in res]))
    gq =pd.DataFrame([dict(g, split=i) for i, r in enumerate(res) for g in r["gates"]])
    gat = gq.groupby("group")[["est", "lo", "hi", "n", "n_treated", "tau_mean"]].median().reset_index()
    return out, gat


def transport(cf_source, X_target, G_target, A_target, w=None, boot=500, seed=0, Y_target=None, nu_target=None):
    tau = cf_source.effect(np.asarray(X_target, float)).ravel()
    b = blp(G_target, tau)
    out = dict(blp_b2=b["b2"], blp_b2_lo=b["b2_lo"], blp_b2_hi=b["b2_hi"], blp_p=b["b2_p"], blp_p1=b["b2_p1"],
               blp_b1=b["b1"], tau_sd=float(np.std(tau)), tau_mean=float(np.mean(tau)))
    if w is not None:
        bw = blp(G_target, tau, w=w)
        out.update(wblp_b2=bw["b2"], wblp_b2_lo=bw["b2_lo"], wblp_b2_hi=bw["b2_hi"], wblp_p1=bw["b2_p1"])
    rows, gd = gates(G_target, tau, A_target)
    out.update(gates_q5q1=gd["est"], gates_lo=gd["lo"], gates_hi=gd["hi"], gates_p=gd["p"])
    ts = toc_stats(G_target, tau, boot=boot, rng=np.random.default_rng(seed))
    out.update({k: v for k, v in ts.items()})
    for q in (5, 10, 20):
        out[f"toc{q}_p1"] = float(stats.norm.sf(ts[f"toc{q}"] / ts[f"toc{q}_se"]))
    if Y_target is not None and nu_target is not None:
        cur = vs_current(G_target, tau, A_target, Y_target, nu_target)
        out.update(cur=cur["est"], cur_lo=cur["lo"], cur_hi=cur["hi"], cur_p1=cur["p1"], cur_share=cur["share"],
                   cur_top_mean=cur["top_mean"], cur_att=cur["att"])
    return out, pd.DataFrame(rows), tau


def kfold_oof_cate(X, A, Y, seed, n_trees=500, n_folds=5):
    """Version-1 method (K-fold out-of-fold CATE predictions), kept for the null-calibration comparison."""
    X = np.asarray(X, float); A = np.asarray(A, int); Y = np.asarray(Y, int)
    tau = np.zeros(len(A))
    for k, (tr, te) in enumerate(StratifiedKFold(n_folds, shuffle=True, random_state=seed).split(X, A * 2 + Y)):
        cf = make_cf(seed + k, n_trees, n_jobs=1); cf.fit(Y[tr], A[tr], X=X[tr]); tau[te] = cf.effect(X[te]).ravel()
    return tau


def holm(pvals):
    p = np.asarray(pvals, float); m = len(p); order = np.argsort(p)
    adj = np.empty(m); run = 0
    for i, j in enumerate(order):
        run = max(run, (m - i) * p[j]); adj[j] = min(1.0, run)
    return adj


def subgroup_effects(G, groups: pd.Series, A=None):
    G = pd.Series(np.asarray(G), index=groups.index)
    ok = groups.notna(); g = groups[ok]; Gv = G[ok]
    rows = []
    for lev in sorted(g.unique(), key=str):
        m = g == lev
        r = mean_ci(Gv[m].values); r.update(level=lev, n=int(m.sum()))
        if A is not None:
            r["n_treated"] = int(np.asarray(A)[ok.values][m.values].sum())
        rows.append(r)
    D = pd.get_dummies(g, drop_first=True).astype(float)
    fit = sm.OLS(Gv.values, sm.add_constant(D.values)).fit(cov_type="HC3")
    k = D.shape[1]
    wt = fit.wald_test(np.hstack([np.zeros((k, 1)), np.eye(k)]), scalar=True)
    return pd.DataFrame(rows), dict(wald_chi2=float(wt.statistic), df=k, p=float(wt.pvalue))


# ---------------------------------------------------------------------------------------------
# DoubleML (OVB sensitivity)
# ---------------------------------------------------------------------------------------------
def doubleml_irm(Xdf, A, Y, learner="rf", score="ATE", n_folds=5, n_rep=5, trim=0.02, seed=0, binary_y=True,
                 return_model=False):
    import doubleml as dml
    clf_f, reg_f = LEARNERS[learner]
    df = Xdf.copy().reset_index(drop=True)
    names = dict(zip([f"x{i}" for i in range(df.shape[1])], Xdf.columns))
    df.columns = list(names.keys())
    df["y"] = np.asarray(Y, float); df["d"] = np.asarray(A, float)
    data = dml.DoubleMLData(df, y_col="y", d_cols="d", x_cols=list(names.keys()))
    np.random.seed(seed)
    irm = dml.DoubleMLIRM(data, ml_g=clf_f(seed) if binary_y else reg_f(seed), ml_m=clf_f(seed), n_folds=n_folds,
                          n_rep=n_rep, score=score, trimming_threshold=trim)
    irm.fit(n_jobs_cv=N_JOBS)
    ci = irm.confint(level=0.95)
    out = dict(est=float(irm.coef[0]), se=float(irm.se[0]), lo=float(ci.iloc[0, 0]), hi=float(ci.iloc[0, 1]),
               p=float(irm.pval[0]))
    return (out, irm, names) if return_model else out


def doubleml_bounds(irm, cf_y, cf_d, rho=1.0):
    irm.sensitivity_analysis(cf_y=max(cf_y, 1e-6), cf_d=min(max(cf_d, 1e-6), 0.99), rho=rho)
    sp = irm.sensitivity_params
    g = lambda d: float(np.ravel(d)[0])
    return dict(theta_lo=g(sp["theta"]["lower"]), theta_hi=g(sp["theta"]["upper"]), ci_lo=g(sp["ci"]["lower"]),
                ci_hi=g(sp["ci"]["upper"]), rv=g(sp["rv"]), rva=g(sp["rva"]))
