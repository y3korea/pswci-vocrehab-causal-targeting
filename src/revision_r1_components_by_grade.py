"""
revision_r1_components_by_grade.py — descriptive check added at the first revision (2026-11-13; Reviewer 4, comment 2).
Written and run by generative AI (Anthropic Claude Opus 5.5). Workers with a disability grade and a wave-2 outcome:
users and service components (self-reported KCOMWEL-funded training, work-ability evaluation, administrative social
rehabilitation), training among non-users and employment at wave 2, by grade group (1-12 vs 13-14) and cohort.
Aggregated counts and shares only; they are not suppressed here (the output contains cells below 5, see the README).
Docstring corrected on 2026-11-15 (generative AI, Anthropic Claude Fable 5.2 and Claude Opus 5.5; no code change).
Run from the repository root:
    DATA_ROOT=/path/to/industrial_pannel python src/revision_r1_components_by_grade.py
Aggregated outputs go to OUT_DIR/revision_r1/ (default outputs/revision_r1/, git-ignored).
"""
import os, sys, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # src/ (also when run with python -I)
import numpy as np, pandas as pd
from vr_data import build_cohort_frames
DATA_ROOT = os.environ.get("DATA_ROOT", ".")
OUT = os.path.join(os.environ.get("OUT_DIR", "outputs"), "revision_r1")
os.makedirs(OUT, exist_ok=True)
F = build_cohort_frames(DATA_ROOT, None)
rows = []
for c in (2, 3):
    o = F[c][F[c]["y_emp2"].notna() & (F[c]["graded"] == 1)].copy()
    o["gg"] = np.where(o["grade1_12"] == 1, "grades 1-12", "grades 13-14")
    for gg, s in o.groupby("gg"):
        u = s[s["A"] == 1]
        rows.append(dict(cohort=c, grade_group=gg, n=len(s), users=int(len(u)), pct_users=100 * len(u) / len(s),
                         users_ktrain_pct=100 * u["ktrain"].mean(), users_ktrain_n=int(u["ktrain"].sum()),
                         users_wa_eval_pct=100 * u["wa_eval"].mean(), users_social_pct=100 * u["svc_soc"].mean(),
                         nonusers_ktrain_pct=100 * s.loc[s["A"] == 0, "ktrain"].mean(),
                         emp2_users=100 * u["y_emp2"].mean(), emp2_nonusers=100 * s.loc[s["A"] == 0, "y_emp2"].mean()))
R = pd.DataFrame(rows)
R.to_csv(os.path.join(OUT, "r1_components_by_grade.csv"), index=False)
print(R.round(1).to_string(index=False))
