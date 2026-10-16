"""
vr_data.py (version 2) — person-level analysis frames for the vocational-rehabilitation (VR) study.

Builds one frame per PSWCI cohort from (i) the harmonized long file (pswci_harmonize.build_harmonized)
and (ii) extra wave-1 raw items read from the cohort long SPSS files:
  marital status at injury, pre-injury wage, employer-side proxies, wave-2 service flag (late users),
  separation from the injury employer (F001001 and its date), work-ability evaluation (B023001),
  self-reported training funded by KCOMWEL (B024x04 == 1).
Nothing is written to disk by this module.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pyreadstat

from pswci_harmonize import build_harmonized, cohort_paths

TRAIN_AGENCY = [f"B024{x}04" for x in "ABCDEFGHIJ"]  # 1 = KCOMWEL, 2 = other agency, 3 = self-paid
EXTRA = {
    1: dict(marital_inj="A003001"),
    2: dict(marital_inj="A002001", wage_raw="C021001", emp_contact_raw="B013001", job_cover_raw="B006001",
            left_raw="F001001", left_year="F001002", left_month="F001003", wa_eval_raw="B023001"),
    3: dict(marital_inj="A002001", wage_raw="C026001", emp_contact_raw="B015001", job_cover_raw="B008001",
            left_raw="F001001", left_year="F001002", left_month="F001003", wa_eval_raw="B023001"),
}
EXTRACT_FRAME = {2: (2018, 4), 3: (2023, 4)}   # extraction month of the wave-1 service flag (2018 and 2023 user guides)

INJ_TYPE_GROUP = {1: "fracture", 3: "msd_back", 4: "amputation", 8: "rupture_lacer", 13: "internal_organ"}


def load_harmonized(data_root: str, parquet: str | None = None) -> pd.DataFrame:
    if parquet and os.path.exists(parquet):
        return pd.read_parquet(parquet)
    return build_harmonized(data_root)


def _extra_raw(data_root: str) -> dict[int, pd.DataFrame]:
    paths = cohort_paths(data_root)
    out = {}
    for c, path in paths.items():
        m = EXTRA[c]
        _, meta = pyreadstat.read_sav(path, metadataonly=True)
        train = [v for v in TRAIN_AGENCY if v in meta.column_names] if c in (2, 3) else []
        cols = ["pid", "wave", "jobservice"] + list(m.values()) + train
        df, _ = pyreadstat.read_sav(path, usecols=cols)
        w1 = df[df["wave"] == 1].set_index("pid")
        w2 = df[df["wave"] == 2].set_index("pid")
        e = pd.DataFrame(index=w1.index)
        for k, src in m.items():
            e[k] = pd.to_numeric(w1[src], errors="coerce")
        js2 = pd.to_numeric(w2["jobservice"], errors="coerce")
        e["svc_job_w2ext"] = js2.map({1: 1.0, 0: 0.0}) if c == 2 else js2.map({1: 1.0, 2: 0.0})
        if train:
            t = np.zeros(len(w1), bool)
            for v in train:
                t |= (pd.to_numeric(w1[v], errors="coerce") == 1).values
            e["ktrain"] = t.astype(float)
        e["cohort"] = c
        out[c] = e.reset_index()
    return out


def build_cohort_frames(data_root: str, parquet: str | None = None) -> dict[int, pd.DataFrame]:
    d = load_harmonized(data_root, parquet)
    extra = _extra_raw(data_root)
    frames = {}
    for c in (1, 2, 3):
        dc = d[d["cohort"] == c]
        base = dc[dc["wave"] == 1].copy().set_index("pid")
        base = base[base["participated"] == 1]
        for w in range(2, 6):
            dw = dc[dc["wave"] == w].set_index("pid")
            if len(dw) == 0:
                continue
            base[f"emp_w{w}"] = dw["employed"]
            base[f"rtw_w{w}"] = dw["rtw_original"]
            base[f"wtlong_w{w}"] = dw["wt_long"]
            base[f"part_w{w}"] = dw["participated"]
        base["emp_w1"] = base["employed"]
        base["wt_cross_w1"] = base["wt_cross"]
        base = base.join(extra[c].set_index("pid").drop(columns=["cohort"]), how="left")
        # ---- covariates ---------------------------------------------------------------
        base["married_inj"] = (base["marital_inj"] == 2).astype(float).where(base["marital_inj"].between(1, 5))
        it = base["injury_type"]
        base["inj_type_grp"] = it.map(lambda v: INJ_TYPE_GROUP.get(int(v), "other") if pd.notna(v) else np.nan)
        if c in (2, 3):
            wg = base["wage_raw"].where((base["wage_raw"] > 0) & (base["wage_raw"] < 9_000_000))
            base["log_wage"] = np.log(wg)
            base["emp_contact"] = base["emp_contact_raw"].map({1: 1.0, 2: 0.0})
            base["job_cover"] = base["job_cover_raw"].map({1: "coworker_employer", 2: "new_hire", 3: "temp_replacement",
                                                           4: "self", 5: "other", 6: "other"})
            base["wa_eval"] = base["wa_eval_raw"].map({1: 1.0, 2: 0.0})
            # ---- referral-related job attachment (L) -----------------------------------
            # L_notinj: not working for the injury employer at the wave-1 interview (harmonized, both cohorts)
            base["L_notinj"] = (base["emp6"] != 1).astype(float).where(base["emp6"].notna())
            # L_left: ever left the injury employer by wave 1. C2: F001001 (asked of everyone). C3: F001001 asked only of
            # returners to the injury employer/business; everyone else who left is routed to the date items F001002/F001003.
            # (Corrected 2026-10-15: until then L_left/L_left_pre were built for cohort 2 only; analysis plan amendment 12.)
            base["L_left"] = (base["left_raw"].map({1: 1.0, 2: 0.0}) if c == 2
                              else ((base["left_raw"] == 1) | base["left_year"].notna()).astype(float))
            y, mth = base["left_year"], base["left_month"].where(base["left_month"].between(1, 12))
            yy, mm = EXTRACT_FRAME[c]
            before = (y < yy) | ((y == yy) & (mth < mm))
            base["L_left_pre"] = ((base["L_left"] == 1) & before.fillna(False)).astype(float)
        base["graded"] = (base["disab_cat"] != 6).astype(float)
        base["grade1_12"] = (base["disab_cat"] <= 4).astype(float)
        # ---- outcomes ---------------------------------------------------------------------
        base["y_emp2"] = base.get("emp_w2")
        base["y_rtw2"] = base.get("rtw_w2")
        # (the version-1 secondary outcome y_sustained was removed as unused on 2026-10-15; analysis plan amendment 12)
        # ---- treatment ----------------------------------------------------------------------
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
ORD_MULTI = ["age_grp", "edu", "care_dur", "tenure", "disab_cat", "firm_size"]   # one-hot for logistic learners
CATEG = {"injury_region": ["upper_limb", "lower_limb", "spine", "head_face", "trunk", "multiple", "systemic_other"],
         "inj_type_grp": ["fracture", "msd_back", "amputation", "rupture_lacer", "internal_organ", "other"],
         "job_status": [1, 2, 3, 4],
         "industry": ["manufacturing", "construction", "transport", "other"]}
ADMIN_ONLY = ["female", "age_grp", "disease", "commuting", "care_dur", "tenure", "disab_cat"]
ADMIN_CATEG = ["injury_region", "inj_type_grp"]
CATE_EXCLUDE = ["female", "married_inj"]   # not used as targeting / effect-modifier features (fairness)


def make_X(df: pd.DataFrame, cohort: int, extra_cols: list[str] | None = None, complete_case: bool = False,
           ordinal=None, categ=None) -> tuple[pd.DataFrame, pd.Series]:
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
    cols = list(dict.fromkeys(list(Xa.columns) + list(Xb.columns)))
    return Xa.reindex(columns=cols, fill_value=0.0), Xb.reindex(columns=cols, fill_value=0.0)


def ord_multi_index(X: pd.DataFrame) -> list[int]:
    return [i for i, c in enumerate(X.columns) if c in ORD_MULTI]


def modifier_groups(df: pd.DataFrame) -> pd.DataFrame:
    g = pd.DataFrame(index=df.index)
    g["Age group"] = df["age_grp"].map({1: "<=39", 2: "40-49", 3: "50-59", 4: ">=60"})
    g["Disability grade"] = df["disab_cat"].map({1: "1-7", 2: "1-7", 3: "8-9", 4: "10-12", 5: "13-14", 6: "none"})
    g["Firm size"] = df["firm_size"].map({1: "<10", 2: "<10", 3: "10-99", 4: "10-99", 5: ">=100", 6: ">=100"})
    g["Employment status"] = df["job_status"].map({1: "Regular", 2: "Non-regular", 3: "Non-regular", 4: "Non-regular"})
    g["Occupational disease"] = df["disease"].map({0: "No", 1: "Yes"})
    if df["injury_region"].notna().any():
        g["Injury region"] = df["injury_region"].map(
            lambda r: {"upper_limb": "Upper limb", "lower_limb": "Lower limb", "spine": "Spine"}.get(r, "Other")
            if pd.notna(r) else np.nan)
    return g
