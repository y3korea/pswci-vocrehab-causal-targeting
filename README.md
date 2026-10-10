# Cross-cohort evaluation of effect-based targeting of vocational rehabilitation (PSWCI)

Analysis code for the manuscript *"Is There Exploitable Heterogeneity in the Employment Effects of Vocational
Rehabilitation? A Cross-Cohort Causal Machine-Learning Evaluation in Two Korean National Panels"* (working title).
The manuscript text is written by the authors; this repository contains the analysis only.

## Aim
Using two national cohorts of the Panel Study of Workers' Compensation Insurance (PSWCI; care ended in 2017 and 2022),
estimate the employment effect of KCOMWEL vocational-rehabilitation (employment-support) services among workers with a
disability grade, test whether machine-learned conditional effects carry usable signal within a cohort and when
transported to a later cohort, evaluate capacity-constrained prioritisation, and quantify what the tests can detect at
the available sample sizes by semi-synthetic simulation.

## Pipeline
1. `src/pswci_harmonize.py` — harmonizes the three PSWCI cohorts (shared code).
2. `src/vr_data.py` — analysis frames; eligible population (disability grade 1-14); job-attachment variables (L);
   self-reported training and work-ability evaluation; marital status at injury; employer-side proxies.
3. `src/vr_methods.py` — cross-fitted nuisances from LightGBM, random forest, ridge-logistic and intercept-only learners,
   short-stacked by out-of-fold log-loss; AIPW scores; ATE/ATT/ATO; TOST equivalence; pooling; CDDF main/auxiliary-split
   heterogeneity tests with valid (median of 97.5%) intervals; cross-cohort transport test; TOC(q) prioritisation values
   and a budget-neutral comparison with the current allocation; DoubleML omitted-variable-bias bounds.
4. `src/run_analysis.py` — runs all analyses and writes aggregated tables, `results.json`, `run_log.txt`.
5. `src/vr_sim.py` — semi-synthetic simulation (size, power, optimism of the heterogeneity tests).
6. `src/vr_report.py` — small-cell suppression and derivation of every manuscript number (`tables/key_numbers.csv`).
7. `src/vr_figures.py` — figures (grayscale) from the aggregated outputs.

## Data access
PSWCI microdata (산재보험패널조사) belong to the Labor Welfare Research Institute of the Korea Workers' Compensation &
Welfare Service (근로복지공단 근로복지연구원) and **may not be redistributed**. Apply at
<https://www.pswci.or.kr/Data/Download.aspx> ("산재보험패널 데이터 신청하기"; research use only; no commercial use or
transfer; cite the source and notify the institute after publication). No microdata or person-level outputs are included.

## Reproduce
```bash
pip install -r requirements.txt
export DATA_ROOT="/path/to/industrial_pannel"   # folder containing the three cohort folders
export OUT_DIR="./outputs"                      # aggregated results only (git-ignored)
python src/run_analysis.py      # about 35 min on 4 cores
python src/vr_sim.py            # about 50 min on 4 cores
python src/vr_report.py         # small-cell suppression + manuscript numbers
python src/vr_figures.py
```
Optionally set `PARQUET` to a pre-built harmonized file. `QUICK=1` runs a fast smoke test (not for reporting).
Seeds are fixed (20261010); parallelism is capped at 4 workers.

## Notes
* The analysis plan (`docs/analysis_plan.md`) was written before outcome modelling but was not time-stamped or
  registered; post-analysis changes are listed in dated amendments.
* `notebooks`: the Colab notebook distributed with the manuscript (`03_colab/`) writes the same modules with `%%writefile`
  and rebuilds the harmonized file from the raw SPSS files. It was executed locally (macOS, Python 3.13) with
  `DATA_ROOT` overridden, not on a Colab runtime; on a 2-core Colab runtime expect several hours.
* For blind review, share an anonymised copy of this repository.

## License
MIT (code only). Data are subject to the provider's terms.
