# Vocational rehabilitation, employment and targeting after occupational injury (PSWCI)

Analysis code for the manuscript *"Heterogeneous Effects of Vocational Rehabilitation Services on
Employment After Occupational Injury: Causal Forests and Policy Learning in Two National Cohorts"*
(submitted to the Journal of the Korea Society of Computer and Information; AI-assisted working draft).

## Aim
Estimate (i) the average effect of using Korea Workers' Compensation & Welfare Service (KCOMWEL)
vocational-rehabilitation services on employment one year later, (ii) for whom the effect is larger
(conditional average treatment effects from causal forests, calibrated with doubly robust scores),
and (iii) whether a transparent depth-2 targeting rule learned in one national cohort (2nd PSWCI
cohort, care closed 2017) improves employment when applied to a later cohort (3rd cohort, care
closed 2022).

## Pipeline (one set of cross-fitted nuisances feeds every estimate)
1. `src/pswci_harmonize.py` — harmonizes the three PSWCI cohorts into a long file (shared code).
2. `src/vr_data.py` — person-level analysis frames; adds marital status at injury, pre-injury wage,
   employer-side proxies and the wave-2 service flag from the raw SPSS files.
3. `src/vr_methods.py` — cross-fitted AIPW scores, DoubleML IRM wrappers, causal-forest
   calibration (BLP, GATES, TOC/AUTOC/Qini), subgroup tests (Holm), policy trees (econml greedy and an
   exact depth-2 search), OVB sensitivity, E-values, balance diagnostics.
4. `src/run_analysis.py` — runs everything and writes aggregated tables, `results.json`, `run_log.txt`.
5. `src/vr_figures.py` — publication figures from the aggregated outputs.
6. `src/vr_report.py` — derives every manuscript number (`tables/key_numbers.csv`) from the outputs.

## Data access
PSWCI microdata (산재보험패널조사) are owned by the Labor Welfare Research Institute of the Korea
Workers' Compensation & Welfare Service (근로복지공단 근로복지연구원) and **may not be redistributed**.
Researchers can apply for the data on the official PSWCI site:
<https://www.pswci.or.kr/Data/Download.aspx> ("산재보험패널 데이터 신청하기"; research use only, no
commercial use or transfer; cite the source and notify the institute after publication).
This repository contains no microdata and no person-level outputs.

## Reproduce
```bash
pip install -r requirements.txt
export DATA_ROOT="/path/to/industrial_pannel"   # folder containing the three cohort folders
export OUT_DIR="./outputs"                      # aggregated results only (git-ignored)
python src/run_analysis.py                       # ~12-15 min on 4 cores (longer on Colab)
python src/vr_report.py      # small-cell suppression + manuscript numbers
python src/vr_figures.py
```
`DATA_ROOT` must contain the cohort folders as distributed by the institute
(`1차 코호트 ...`, `2차 코호트 ...`, `3차 코호트 ...`); file discovery is Unicode-normalised.
Optionally set `PARQUET` to a pre-built harmonized file to skip harmonization. `QUICK=1` runs a fast
smoke test (not for reporting). A Google Colab notebook reproducing all tables and figures is
provided with the manuscript materials.

## Key design decisions (pre-specified; see `docs/analysis_plan.md`)
* Treatment: administrative flag for any KCOMWEL vocational-rehabilitation service (job training,
  work-ability programmes/evaluation, RTW counselling, job placement, WorkNet registration) recorded
  before the wave-1 interview; outcome: employment at wave 2 (one year later).
* Adjustment set: pre-treatment covariates only; wave-1 health/employment are treated as mediators.
* Estimators: DoubleML IRM (LightGBM, random forest), AIPW; econml `CausalForestDML`; depth-2 policy
  trees; cross-cohort transport of the CATE model and policy rule.
* Seeds fixed (20261010); parallelism capped at 4 jobs.

## License
MIT (code only). Data are subject to the provider's terms.
