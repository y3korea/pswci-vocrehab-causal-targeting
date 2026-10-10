"""
vr_methods.py — estimation utilities: cross-fitted AIPW scores, DoubleML IRM wrappers,
causal-forest calibration (BLP / GATES / RATE), subgroup tests, policy trees, sensitivity tools.

Design principle: ONE set of cross-fitted nuisance predictions per (cohort, outcome, adjustment set)
yields doubly robust (DR) scores Gamma_i that feed every downstream estimate (ATE, GATEs, BLP,
TOC/AUTOC, policy values), so that all results are mutually consistent and auditable.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegressionCV, LassoCV, LogisticRegression
from sklearn.metrics import roc_auc_score, log_loss, brier_score_loss
from sklearn.model_selection import StratifiedKFold, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import statsmodels.api as sm
from lightgbm import LGBMClassifier, LGBMRegressor

warnings.filterwarnings("ignore")
N_JOBS = 4

# ---------------------------------------------------------------------------------------------
# Learners (hyper-parameters fixed a priori; see analysis_plan.md §4.1)
# ---------------------------------------------------------------------------------------------
LGB_PAR = dict(n_estimators=400, learning_rate=0.02, num_leaves=15, min_child_samples=20,
               subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, verbose=-1)


def lgbm_clf(seed=0, n_jobs=1):
    return LGBMClassifier(random_state=seed, n_jobs=n_jobs, **LGB_PAR)


def lgbm_reg(seed=0, n_jobs=1):
    return LGBMRegressor(random_state=seed, n_jobs=n_jobs, **LGB_PAR)


def rf_clf(seed=0, n_jobs=1):
    return RandomForestClassifier(n_estimators=500, min_samples_leaf=10, max_features="sqrt",
                                  random_state=seed, n_jobs=n_jobs)


def rf_reg(seed=0, n_jobs=1):
    return RandomForestRegressor(n_estimators=500, min_samples_leaf=10, max_features="sqrt",
                                 random_state=seed, n_jobs=n_jobs)


def logit_l1(seed=0, n_jobs=1):
    return make_pipeline(StandardScaler(), LogisticRegressionCV(
        Cs=10, penalty="l1", solver="liblinear", cv=5, scoring="neg_log_loss", max_iter=5000,
        random_state=seed))


def lasso_reg(seed=0, n_jobs=1):
    return make_pipeline(StandardScaler(), LassoCV(cv=5, random_state=seed, max_iter=20000))


LEARNERS = {"lgbm": (lgbm_clf, lgbm_reg), "rf": (rf_clf, rf_reg), "l1": (logit_l1, lasso_reg)}


# ---------------------------------------------------------------------------------------------
# Cross-fitted nuisances and DR (AIPW) scores
# ---------------------------------------------------------------------------------------------
def _predict(model, X, binary):
    return model.predict_proba(X)[:, 1] if binary else model.predict(X)


def crossfit_nuisances(X, A, Y, learner="lgbm", n_folds=5, n_rep=10, seed=0, binary_y=True):
    """Out-of-fold e(x)=P(A=1|x), mu0(x), mu1(x), averaged over n_rep random K-fold splits.
    Folds are processed in parallel threads (N_JOBS); each learner uses one thread."""
    from joblib import Parallel, delayed
    X = np.asarray(X, float); A = np.asarray(A, int); Y = np.asarray(Y, float)
    clf_f, reg_f = LEARNERS[learner]
    out_f = clf_f if binary_y else reg_f
    n = len(A)
    strat = A * 2 + (Y > np.median(Y)).astype(int) if not binary_y else A * 2 + Y.astype(int)
    tasks = []
    for r in range(n_rep):
        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed + 1000 * r)
        for k, (tr, te) in enumerate(skf.split(X, strat)):
            tasks.append((r, k, tr, te))

    def run(r, k, tr, te):
        s = seed + 1000 * r + k
        m = clf_f(s).fit(X[tr], A[tr])
        t1 = tr[A[tr] == 1]; t0 = tr[A[tr] == 0]
        g1 = out_f(s).fit(X[t1], Y[t1]); g0 = out_f(s).fit(X[t0], Y[t0])
        return r, te, m.predict_proba(X[te])[:, 1], _predict(g0, X[te], binary_y), _predict(g1, X[te], binary_y)

    res = Parallel(n_jobs=N_JOBS, prefer="threads")(delayed(run)(*t) for t in tasks)
    E = np.zeros((n_rep, n)); M0 = np.zeros((n_rep, n)); M1 = np.zeros((n_rep, n))
    for r, te, e, m0, m1 in res:
        E[r, te] = e; M0[r, te] = m0; M1[r, te] = m1
    return dict(e=E.mean(0), mu0=M0.mean(0), mu1=M1.mean(0), e_reps=E, mu0_reps=M0, mu1_reps=M1)


def dr_scores(A, Y, nu, clip=0.02):
    A = np.asarray(A, float); Y = np.asarray(Y, float)
    e = np.clip(nu["e"], clip, 1 - clip)
    g1 = nu["mu1"] + A * (Y - nu["mu1"]) / e
    g0 = nu["mu0"] + (1 - A) * (Y - nu["mu0"]) / (1 - e)
    return dict(G1=g1, G0=g0, G=g1 - g0, e=e)


def mean_ci(x, w=None, level=0.95):
    x = np.asarray(x, float)
    z = stats.norm.ppf(0.5 + level / 2)
    if w is None:
        m = x.mean(); se = x.std(ddof=1) / np.sqrt(len(x))
    else:
        w = np.asarray(w, float); m = np.sum(w * x) / w.sum()
        se = np.sqrt(np.sum(w ** 2 * (x - m) ** 2)) / w.sum()
    p = 2 * stats.norm.sf(abs(m / se)) if se > 0 else np.nan
    return dict(est=m, se=se, lo=m - z * se, hi=m + z * se, p=p)


def aipw_ate(A, Y, nu, clip=0.02, w=None):
    s = dr_scores(A, Y, nu, clip)
    return mean_ci(s["G"], w), s


def aipw_att(A, Y, nu, clip=0.02):
    A = np.asarray(A, float); Y = np.asarray(Y, float)
    e = np.clip(nu["e"], clip, 1 - clip); p = A.mean()
    r0 = Y - nu["mu0"]
    num = A * r0 - (1 - A) * e / (1 - e) * r0
    tau = num.sum() / A.sum()
    psi = (num - A * tau) / p
    se = psi.std(ddof=1) / np.sqrt(len(A))
    z = stats.norm.ppf(0.975)
    return dict(est=tau, se=se, lo=tau - z * se, hi=tau + z * se, p=2 * stats.norm.sf(abs(tau / se)))


def learner_performance(A, Y, nu, binary_y=True):
    A = np.asarray(A, int); Y = np.asarray(Y, float)
    e = np.clip(nu["e"], 1e-6, 1 - 1e-6)
    res = dict(prop_auroc=roc_auc_score(A, e), prop_logloss=log_loss(A, e),
               prop_auroc_rep_mean=np.mean([roc_auc_score(A, er) for er in nu["e_reps"]]))
    mu_obs = np.where(A == 1, nu["mu1"], nu["mu0"])
    if binary_y:
        mo = np.clip(mu_obs, 1e-6, 1 - 1e-6)
        res.update(out_logloss=log_loss(Y, mo), out_brier=brier_score_loss(Y, mo),
                   out_rmse=np.sqrt(np.mean((Y - mo) ** 2)), out_auroc=roc_auc_score(Y, mo))
    else:
        res.update(out_rmse=np.sqrt(np.mean((Y - mu_obs) ** 2)))
    res["share_e_lt_002"] = float(np.mean(nu["e"] < 0.02)); res["share_e_gt_098"] = float(np.mean(nu["e"] > 0.98))
    res["share_outside_005_095"] = float(np.mean((nu["e"] < 0.05) | (nu["e"] > 0.95)))
    return res


# ---------------------------------------------------------------------------------------------
# DoubleML IRM
# ---------------------------------------------------------------------------------------------
def doubleml_irm(Xdf, A, Y, learner="lgbm", score="ATE", n_folds=5, n_rep=10, trim=0.02, seed=0,
                 binary_y=True, return_model=False):
    import doubleml as dml
    clf_f, reg_f = LEARNERS[learner]
    df = Xdf.copy().reset_index(drop=True)
    df.columns = [f"x{i}" for i in range(df.shape[1])]
    names = dict(zip(df.columns, Xdf.columns))
    df["y"] = np.asarray(Y, float); df["d"] = np.asarray(A, float)
    data = dml.DoubleMLData(df, y_col="y", d_cols="d", x_cols=[c for c in df.columns if c.startswith("x")])
    np.random.seed(seed)
    ml_g = clf_f(seed) if binary_y else reg_f(seed)
    irm = dml.DoubleMLIRM(data, ml_g=ml_g, ml_m=clf_f(seed), n_folds=n_folds, n_rep=n_rep,
                          score=score, trimming_threshold=trim)
    irm.fit(n_jobs_cv=N_JOBS)
    ci = irm.confint(level=0.95)
    out = dict(est=float(irm.coef[0]), se=float(irm.se[0]), lo=float(ci.iloc[0, 0]),
               hi=float(ci.iloc[0, 1]), p=float(irm.pval[0]))
    if return_model:
        return out, irm, names
    return out


def doubleml_sensitivity(irm, cf_y=0.03, cf_d=0.03, rho=1.0):
    irm.sensitivity_analysis(cf_y=cf_y, cf_d=cf_d, rho=rho)
    sp = irm.sensitivity_params
    g = lambda d: float(np.ravel(d)[0])
    return dict(theta_lo=g(sp["theta"]["lower"]), theta_hi=g(sp["theta"]["upper"]),
                ci_lo=g(sp["ci"]["lower"]), ci_hi=g(sp["ci"]["upper"]),
                rv=g(sp["rv"]), rva=g(sp["rva"]))


# ---------------------------------------------------------------------------------------------
# E-value
# ---------------------------------------------------------------------------------------------
def evalue_rr(rr):
    if rr is None or not np.isfinite(rr) or rr <= 0:
        return np.nan
    rr = 1 / rr if rr < 1 else rr
    return rr + np.sqrt(rr * (rr - 1))


def evalue_from_rd(ate, lo, hi, p0):
    rr = (p0 + ate) / p0
    rr_lo, rr_hi = (p0 + lo) / p0, (p0 + hi) / p0
    e_pt = evalue_rr(rr)
    if rr_lo <= 1 <= rr_hi:
        e_ci = 1.0
    else:
        e_ci = evalue_rr(rr_hi if rr < 1 else rr_lo)
    return dict(p0=p0, rr=rr, rr_lo=rr_lo, rr_hi=rr_hi, evalue=e_pt, evalue_ci=e_ci)


# ---------------------------------------------------------------------------------------------
# Causal forest
# ---------------------------------------------------------------------------------------------
def make_cf(seed=0, n_estimators=2000, inference=True):
    from econml.dml import CausalForestDML
    return CausalForestDML(model_y=lgbm_clf(seed), model_t=lgbm_clf(seed), discrete_outcome=True,
                           discrete_treatment=True, cv=5, n_estimators=n_estimators,
                           min_samples_leaf=10, max_samples=0.45, honest=True, inference=inference,
                           n_jobs=N_JOBS, random_state=seed)


def oof_cate(X, A, Y, n_folds=5, seed=0, n_estimators=2000):
    X = np.asarray(X, float); A = np.asarray(A, int); Y = np.asarray(Y, int)
    tau = np.zeros(len(A))
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for k, (tr, te) in enumerate(skf.split(X, A * 2 + Y)):
        cf = make_cf(seed + k, n_estimators, inference=False)
        cf.fit(Y[tr], A[tr], X=X[tr])
        tau[te] = cf.effect(X[te]).ravel()
    return tau


def blp_test(G, tau):
    t = np.asarray(tau) - np.mean(tau)
    Z = sm.add_constant(t)
    fit = sm.OLS(np.asarray(G), Z).fit(cov_type="HC3")
    ci = fit.conf_int()
    return dict(b1=fit.params[0], b1_se=fit.bse[0], b2=fit.params[1], b2_se=fit.bse[1],
                b2_lo=ci[1, 0], b2_hi=ci[1, 1], b2_p=fit.pvalues[1],
                b2_p_onesided=stats.norm.sf(fit.params[1] / fit.bse[1]))


def gates(G, tau, q=5, cuts=None):
    tau = np.asarray(tau); G = np.asarray(G)
    if cuts is None:
        cuts = np.quantile(tau, np.linspace(0, 1, q + 1)[1:-1])
    grp = np.digitize(tau, cuts)
    rows = []
    for g in range(q):
        m = grp == g
        r = mean_ci(G[m]); r.update(group=g + 1, n=int(m.sum()), tau_mean=float(tau[m].mean()))
        rows.append(r)
    top, bot = grp == q - 1, grp == 0
    d = G[top].mean() - G[bot].mean()
    se = np.sqrt(G[top].var(ddof=1) / top.sum() + G[bot].var(ddof=1) / bot.sum())
    diff = dict(est=d, se=se, lo=d - 1.96 * se, hi=d + 1.96 * se, p=2 * stats.norm.sf(abs(d / se)))
    return pd.DataFrame(rows), diff


def toc_curve(G, tau, grid=None):
    order = np.argsort(-np.asarray(tau), kind="stable")
    Gs = np.asarray(G)[order]
    n = len(Gs)
    cm = np.cumsum(Gs) / np.arange(1, n + 1)
    toc = cm - Gs.mean()
    u = np.arange(1, n + 1) / n
    autoc = toc.mean(); qini = np.mean(u * toc)
    if grid is not None:
        idx = np.clip((np.asarray(grid) * n).astype(int) - 1, 0, n - 1)
        return autoc, qini, toc[idx]
    return autoc, qini, toc


def rate_bootstrap(G, tau, B=500, seed=0, grid=None):
    rng = np.random.default_rng(seed)
    G = np.asarray(G); tau = np.asarray(tau); n = len(G)
    a0, q0, toc0 = toc_curve(G, tau, grid)
    A = np.zeros(B); Q = np.zeros(B); T = []
    for b in range(B):
        i = rng.integers(0, n, n)
        a, qv, tc = toc_curve(G[i], tau[i] + rng.uniform(0, 1e-12, n), grid)
        A[b] = a; Q[b] = qv
        if grid is not None:
            T.append(tc)
    res = dict(autoc=a0, autoc_se=A.std(ddof=1), qini=q0, qini_se=Q.std(ddof=1))
    for k in ("autoc", "qini"):
        res[k + "_lo"] = res[k] - 1.96 * res[k + "_se"]; res[k + "_hi"] = res[k] + 1.96 * res[k + "_se"]
        res[k + "_p"] = 2 * stats.norm.sf(abs(res[k] / res[k + "_se"]))
        res[k + "_p_onesided"] = stats.norm.sf(res[k] / res[k + "_se"])
    if grid is not None:
        T = np.array(T); res["toc"] = toc0; res["toc_lo"] = toc0 - 1.96 * T.std(0, ddof=1)
        res["toc_hi"] = toc0 + 1.96 * T.std(0, ddof=1)
    return res


def subgroup_effects(G, groups: pd.Series, A=None, min_treated_flag=20):
    G = pd.Series(np.asarray(G), index=groups.index)
    ok = groups.notna()
    g = groups[ok]; Gv = G[ok]
    rows = []
    for lev in sorted(g.unique(), key=str):
        m = g == lev
        r = mean_ci(Gv[m].values); r.update(level=lev, n=int(m.sum()))
        if A is not None:
            r["n_treated"] = int(np.asarray(A)[ok.values][m.values].sum())
            r["unstable"] = r["n_treated"] < min_treated_flag
        rows.append(r)
    D = pd.get_dummies(g, drop_first=True).astype(float)
    Z = sm.add_constant(D.values)
    fit = sm.OLS(Gv.values, Z).fit(cov_type="HC3")
    k = D.shape[1]
    R = np.hstack([np.zeros((k, 1)), np.eye(k)])
    w = fit.wald_test(R, scalar=True)
    return pd.DataFrame(rows), dict(wald_chi2=float(w.statistic), df=k, p=float(w.pvalue))


def holm(pvals):
    p = np.asarray(pvals, float); m = len(p); order = np.argsort(p)
    adj = np.empty(m); run = 0
    for i, j in enumerate(order):
        run = max(run, (m - i) * p[j]); adj[j] = min(1.0, run)
    return adj


# ---------------------------------------------------------------------------------------------
# Policy learning
# ---------------------------------------------------------------------------------------------
def fit_policy_tree(Xp: pd.DataFrame, G0, G1, min_leaf=150, seed=0):
    from econml.policy import PolicyTree
    pt = PolicyTree(max_depth=2, min_samples_leaf=min_leaf, honest=False, random_state=seed)
    pt.fit(Xp.values, np.column_stack([G0, G1]))
    return pt


def exact_depth2_tree(Xp: pd.DataFrame, G, min_leaf=150):
    """Exhaustive depth-2 search maximising sum_i pi(x_i)*Gamma_i (as in Athey & Wager 2021 /
    R package policytree). Each leaf treats iff the leaf sum of Gamma is positive.
    Node encoding: ('leaf', action) or ('split', j, t, left_node, right_node)."""
    X = Xp.values; G = np.asarray(G, float); n, p = X.shape
    thr = [np.unique(X[:, j])[:-1] for j in range(p)]

    def leaf(idx):
        s = G[idx].sum()
        return max(s, 0.0), ("leaf", int(s > 0))

    def best_depth1(idx):
        best = leaf(idx)
        Gi = G[idx]
        for j in range(p):
            xj = X[idx, j]
            for t in thr[j]:
                L = xj <= t
                nl = int(L.sum())
                if nl < min_leaf or (len(idx) - nl) < min_leaf:
                    continue
                sl = Gi[L].sum(); sr = Gi[~L].sum()
                val = max(sl, 0) + max(sr, 0)
                if val > best[0] + 1e-12:
                    best = (val, ("split", j, t, ("leaf", int(sl > 0)), ("leaf", int(sr > 0))))
        return best

    best = leaf(np.arange(n))
    all_idx = np.arange(n)
    for j in range(p):
        for t in thr[j]:
            L = all_idx[X[:, j] <= t]; Rr = all_idx[X[:, j] > t]
            if len(L) < min_leaf or len(Rr) < min_leaf:
                continue
            vl, nl_ = best_depth1(L); vr, nr_ = best_depth1(Rr)
            if vl + vr > best[0] + 1e-12:
                best = (vl + vr, ("split", j, t, nl_, nr_))
    return dict(value_sum=best[0], node=best[1], features=list(Xp.columns))


def apply_exact_tree(tree, Xp: pd.DataFrame):
    X = Xp.values

    def go(node, idx):
        out = np.zeros(len(idx), int)
        if node[0] == "leaf":
            out[:] = node[1]; return out
        _, j, t, l, r = node
        m = X[idx, j] <= t
        out[m] = go(l, idx[m]); out[~m] = go(r, idx[~m])
        return out
    return go(tree["node"], np.arange(len(X)))


def describe_exact_tree(tree):
    f = tree["features"]

    def d(node, depth=0):
        pad = "  " * depth
        if node[0] == "leaf":
            return pad + ("TREAT" if node[1] else "do not treat") + "\n"
        _, j, t, l, r = node
        return (pad + f"if {f[j]} <= {t:g}:\n" + d(l, depth + 1) + pad + "else:\n" + d(r, depth + 1))
    return d(tree["node"])


def policy_value(pi, G0, G1):
    pi = np.asarray(pi, float); G0 = np.asarray(G0); G1 = np.asarray(G1); G = G1 - G0
    gain_none = mean_ci(pi * G)                        # V(pi) - V(treat none)
    gain_all = mean_ci(-(1 - pi) * G)                  # V(pi) - V(treat all)
    frac = pi.mean()
    gain_rand = mean_ci(pi * G - frac * G)             # vs random rule with same treated share
    v = mean_ci(pi * G1 + (1 - pi) * G0)
    return dict(frac_treated=frac, value=v, gain_vs_none=gain_none, gain_vs_all=gain_all,
                gain_vs_random=gain_rand)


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
            v1, v0 = x[A == 1].var(ddof=1), x[A == 0].var(ddof=1)
        else:
            w1, w0 = w[A == 1], w[A == 0]
            m1 = np.average(x[A == 1], weights=w1); m0 = np.average(x[A == 0], weights=w0)
            v1 = np.average((x[A == 1] - m1) ** 2, weights=w1); v0 = np.average((x[A == 0] - m0) ** 2, weights=w0)
        # pooled SD from the UNWEIGHTED groups (standard practice) for comparability
        s = np.sqrt((x[A == 1].var(ddof=1) + x[A == 0].var(ddof=1)) / 2)
        rows.append(dict(variable=c, mean_treated=m1, mean_control=m0,
                         smd=(m1 - m0) / s if s > 0 else 0.0))
    return pd.DataFrame(rows)
