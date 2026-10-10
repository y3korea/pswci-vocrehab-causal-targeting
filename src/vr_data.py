"""
vr_data.py — analysis datasets for the vocational-rehabilitation (VR) causal study.

Builds one person-level frame per PSWCI cohort from
  (i) the harmonized long file produced by pswci_harmonize.build_harmonized(), and
  (ii) a few extra wave-1 raw items read directly from the cohort long SPSS files
       (marital status at injury, pre-injury wage, employer-side proxies, wave-2 service flag).

No data are written by this module; it only returns pandas objects.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pyreadstat

from pswci_harmonize import build_harmonized, cohort_paths

# ---------------------------------------------------------------------------------------------
# Extra raw items (wave-1 rows) — names differ by cohort (verified against SPSS variable labels)
# ---------------------------------------------------------------------------------------------
EXTRA = {
    1: dict(marital_inj="A003001"),
    2: dict(marital_inj="A002001", wage_raw="C021001", emp_contact_raw="B013001",
            job_cover_raw="B006001"),
    3: dict(marital_inj="A002001", wage_raw="C026001", emp_contact_raw="B015001",
            job_cover_raw="B008001"),
}

INJ_TYPE_GROUP = {1: "fracture", 3: "msd_back", 4: "amputation", 8: "rupture_lacer",
                  13: "internal_organ"}  # all other codes -> "other"


def load_harmonized(data_root: str, parquet: str | None = None) -> pd.DataFrame:
    """Read the shared parquet if given and present, else rebuild from raw SPSS files."""
    if parquet and os.path.exists(parquet):
        return pd.read_parquet(parquet)
    return build_harmonized(data_root)


def _extra_raw(data_root: str) -> dict[int, pd.DataFrame]:
    paths = cohort_paths(data_root)
    out = {}
    for c, path in paths.items():
        m = EXTRA[c]
        cols = ["pid", "wave", "jobservice"] + list(m.values())
        df, _ = pyreadstat.read_sav(path, usecols=cols)
        w1 = df[df["wave"] == 1].set_index("pid")
        w2 = df[df["wave"] == 2].set_index("pid")
        e = pd.DataFrame(index=w1.index)
        for k, src in m.items():
            e[k] = pd.to_numeric(w1[src], errors="coerce")
        js2 = pd.to_numeric(w2["jobservice"], errors="coerce")
        # service flag coding: cohort 2 = 1/0, cohorts 1 and 3 = 1/2
        e["svc_job_w2ext"] = js2.map({1: 1.0, 0: 0.0}) if c == 2 else js2.map({1: 1.0, 2: 0.0})
        e["cohort"] = c
        out[c] = e.reset_index()
    return out


def build_cohort_frames(data_root: str, parquet: str | None = None) -> dict[int, pd.DataFrame]:
    """Return {cohort: person-level DataFrame} with treatment, outcomes, covariates."""
    d = load_harmonized(data_root, parquet)
    extra = _extra_raw(data_root)
    frames = {}
    for c in (1, 2, 3):
        dc = d[d["cohort"] == c]
        base = dc[dc["wave"] == 1].copy().set_index("pid")
        base = base[base["participated"] == 1]
        # outcomes at later waves
        for w in range(2, 6):
            dw = dc[dc["wave"] == w].set_index("pid")
            if len(dw) == 0:
                continue
            base[f"emp_w{w}"] = dw["employed"]
            base[f"rtw_w{w}"] = dw["rtw_original"]
            base[f"part_w{w}"] = dw["participated"]
            base[f"wtlong_w{w}"] = dw["wt_long"]
        base["wt_cross_w1"] = base["wt_cross"]
        e = extra[c].set_index("pid")
        base = base.join(e.drop(columns=["cohort"]), how="left")
        # ---- derived covariates ------------------------------------------------------------
        base["married_inj"] = (base["marital_inj"] == 2).astype(float).where(base["marital_inj"].between(1, 5))
        it = base["injury_type"]
        base["inj_type_grp"] = it.map(lambda v: INJ_TYPE_GROUP.get(int(v), "other") if pd.notna(v) else np.nan)
        if "wage_raw" in base:
            wg = base["wage_raw"].where((base["wage_raw"] > 0) & (base["wage_raw"] < 9_000_000))
            base["log_wage"] = np.log(wg)
            base["emp_contact"] = base["emp_contact_raw"].map({1: 1.0, 2: 0.0})
            jc = base["job_cover_raw"]
            base["job_cover"] = jc.map({1: "coworker_employer", 2: "new_hire", 3: "temp_replacement",
                                        4: "self", 5: "other", 6: "other"})
        # ---- outcomes ----------------------------------------------------------------------
        base["y_emp2"] = base.get("emp_w2")
        base["y_rtw2"] = base.get("rtw_w2")
        if c in (1, 2):
            ew = base[[f"emp_w{w}" for w in range(2, 6)]]
            allobs = ew.notna().all(axis=1)
            base["y_sustained"] = (ew.sum(axis=1) == 4).astype(float).where(allobs)
            base["y_nemp"] = ew.sum(axis=1).where(allobs)
        # ---- treatment and timing helpers ----------------------------------------------------
        base["A"] = base["svc_job"]
        base["late_user"] = ((base["A"] == 0) & (base["svc_job_w2ext"] == 1)).astype(float)
        base["cohort"] = c
        frames[c] = base.reset_index()
    return frames


# ---------------------------------------------------------------------------------------------
# Feature matrices
# ---------------------------------------------------------------------------------------------
ORDINAL = ["female", "age_grp", "edu", "married_inj", "disease", "commuting", "care_dur", "tenure",
           "disab_cat", "firm_size", "union", "preinj_poor_health"]
CATEG = {"injury_region": ["upper_limb", "lower_limb", "spine", "head_face", "trunk", "multiple",
                           "systemic_other"],
         "inj_type_grp": ["fracture", "msd_back", "amputation", "rupture_lacer", "internal_organ", "other"],
         "job_status": [1, 2, 3, 4],
         "industry": ["manufacturing", "construction", "transport", "other"]}
IMPUTE_WITH_INDICATOR = ["union", "firm_size"]
POLICY_ORD = ["age_grp", "female", "edu", "disab_cat", "care_dur", "disease", "commuting",
              "firm_size", "tenure"]
POLICY_CAT = ["injury_region", "job_status", "industry"]


def make_X(df: pd.DataFrame, cohort: int, extra_cols: list[str] | None = None,
           complete_case: bool = False, ordinal=None, categ=None) -> tuple[pd.DataFrame, pd.Series]:
    """Encode the adjustment set. Returns (X, keep_mask). Cohort 1 lacks region/type/commuting."""
    ordinal = list(ORDINAL if ordinal is None else ordinal)
    categ = dict(CATEG if categ is None else categ)
    if cohort == 1:
        ordinal = [v for v in ordinal if v != "commuting"]
        categ = {k: v for k, v in categ.items() if k not in ("injury_region", "inj_type_grp")}
    X = pd.DataFrame(index=df.index)
    keep = pd.Series(True, index=df.index)
    for v in ordinal:
        s = df[v].astype(float)
        if s.isna().any():
            if complete_case:
                keep &= s.notna()
            else:
                X[v + "_miss"] = s.isna().astype(float)
                s = s.fillna(s.mode().iloc[0])
        X[v] = s
    for v, levels in categ.items():
        s = df[v]
        if s.isna().any() and complete_case:
            keep &= s.notna()
        for lev in levels:
            X[f"{v}={lev}"] = (s == lev).astype(float)
    for v in (extra_cols or []):
        s = df[v]
        if s.dtype == object:
            for lev in sorted(s.dropna().unique()):
                X[f"{v}={lev}"] = (s == lev).astype(float)
            if s.isna().any():
                X[v + "_miss"] = s.isna().astype(float)
        else:
            s = s.astype(float)
            if s.isna().any():
                if complete_case:
                    keep &= s.notna()
                else:
                    X[v + "_miss"] = s.isna().astype(float)
                    s = s.fillna(s.median())
            X[v] = s
    return X, keep


def harmonize_columns(Xa: pd.DataFrame, Xb: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Give two cohorts' feature matrices identical columns (missing columns filled with 0)."""
    cols = list(dict.fromkeys(list(Xa.columns) + list(Xb.columns)))
    return Xa.reindex(columns=cols, fill_value=0.0), Xb.reindex(columns=cols, fill_value=0.0)


def policy_X(df: pd.DataFrame) -> pd.DataFrame:
    X = pd.DataFrame(index=df.index)
    for v in POLICY_ORD:
        s = df[v].astype(float)
        X[v] = s.fillna(s.mode().iloc[0])
    for v in POLICY_CAT:
        for lev in CATEG[v]:
            X[f"{v}={lev}"] = (df[v] == lev).astype(float)
    return X


# Pre-specified effect-modifier groupings (fixed before outcome analysis)
def modifier_groups(df: pd.DataFrame) -> pd.DataFrame:
    g = pd.DataFrame(index=df.index)
    g["Age group"] = df["age_grp"].map({1: "<=39", 2: "40-49", 3: "50-59", 4: ">=60"})
    g["Disability grade"] = df["disab_cat"].map({1: "1-7", 2: "1-7", 3: "8-9", 4: "10-12",
                                                 5: "13-14/none", 6: "13-14/none"})
    g["Firm size"] = df["firm_size"].map({1: "<10", 2: "<10", 3: "10-99", 4: "10-99",
                                          5: ">=100", 6: ">=100"})
    g["Employment status"] = df["job_status"].map({1: "Regular", 2: "Non-regular", 3: "Non-regular",
                                                   4: "Non-regular"})
    g["Occupational disease"] = df["disease"].map({0: "No", 1: "Yes"})
    if df["injury_region"].notna().any():
        g["Injury region"] = df["injury_region"].map(
            lambda r: r if r in ("upper_limb", "lower_limb", "spine") else ("other" if pd.notna(r) else np.nan))
        g["Injury region"] = g["Injury region"].map({"upper_limb": "Upper limb", "lower_limb": "Lower limb",
                                                     "spine": "Spine", "other": "Other"})
    return g
