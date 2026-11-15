"""
revision_r1_outcome_measure.py — descriptive check added at the first revision (2026-11-13; Reviewer 4, comment 9).
Written and run by generative AI (Anthropic Claude Opus 5.5).

Among workers with a disability grade and a wave-2 outcome (the primary analysis populations), by cohort and service
use: share still in the job reported at wave 1 (D001000 = 1; economic activity classified as of the interview),
share answering the "last week" item D001001 (others; reference week = week before the interview in cohort 2, week
containing 1 August 2024 in cohort 3), and the wave-2 employment rate (Y). Aggregated shares and group sizes only
(also printed). Docstring corrected on 2026-11-15 (generative AI, Anthropic Claude Opus 5.5; no code change).
Run from the repository root:
    DATA_ROOT=/path/to/industrial_pannel python src/revision_r1_outcome_measure.py
Aggregated outputs go to OUT_DIR/revision_r1/ (default outputs/revision_r1/, git-ignored).
"""
import os
import sys
import warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # src/ (also when run with python -I)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyreadstat  # noqa: E402
from vr_data import build_cohort_frames  # noqa: E402
from pswci_harmonize import cohort_paths  # noqa: E402

DATA_ROOT = os.environ.get("DATA_ROOT", ".")
OUT = os.path.join(os.environ.get("OUT_DIR", "outputs"), "revision_r1")
os.makedirs(OUT, exist_ok=True)
F = build_cohort_frames(DATA_ROOT, None)
P = cohort_paths(DATA_ROOT)
rows = []
for c in (2, 3):
    df, _ = pyreadstat.read_sav(P[c], usecols=["pid", "wave", "D001000", "D001001"])
    w2 = df[df["wave"] == 2].set_index("pid")
    o = F[c][F[c]["y_emp2"].notna() & (F[c]["graded"] == 1)].copy()
    o["cont"] = pd.to_numeric(o["pid"].map(w2["D001000"]), errors="coerce")
    o["lastweek_answered"] = o["pid"].map(w2["D001001"]).notna().astype(float)
    for lab, m in (("all", np.ones(len(o), bool)), ("users", o["A"].values == 1), ("non-users", o["A"].values == 0)):
        s = o[m]
        rows.append(dict(cohort=c, group=lab, n=int(len(s)),
                         share_still_in_wave1_job=float((s["cont"] == 1).mean()),
                         share_answered_lastweek_item=float(s["lastweek_answered"].mean()),
                         employment_rate_w2=float(s["y_emp2"].mean())))
R = pd.DataFrame(rows)
R.to_csv(os.path.join(OUT, "r1_outcome_measurement.csv"), index=False)
print(R.round(3).to_string(index=False))
