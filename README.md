# Cross-cohort evaluation of effect-based targeting of vocational rehabilitation (PSWCI)

Analysis code for the manuscript *"Do Machine-Learned Targeting Rules Transport? Cross-Cohort Evaluation of Vocational-Rehabilitation Targeting in Two Korean Workers' Compensation Panels"*.
The manuscript text was drafted by generative AI (Anthropic Claude: Opus 5.5, claude-opus-5-5, and Fable 5.1, claude-fable-5-1) and is under the authors' review before submission (see the manuscript's Acknowledgement); this repository contains the analysis code only.

## Aim
Using two national cohorts of the Panel Study of Workers' Compensation Insurance (PSWCI; care ended in 2017 and 2022),
estimate the employment effect of KCOMWEL vocational-rehabilitation (employment-support) services among workers with a
disability grade (an overlap restriction chosen after the first analysis), test whether machine-learned conditional effects carry usable signal within a cohort and when
transported to a later cohort, evaluate budget-constrained prioritisation, and quantify what the tests can detect at
the available sample sizes by semi-synthetic simulation.

## Pipeline
1. `src/pswci_harmonize.py` — harmonizes the three PSWCI cohorts (shared code).
2. `src/vr_data.py` — analysis frames; workers with a disability grade (1-14); separation from the injury employer (L, dated
   before the service-flag extraction, and its wave-1 version);
   self-reported training and work-ability evaluation; marital status at injury; employer-side proxies.
3. `src/vr_methods.py` — cross-fitted nuisances from LightGBM, random forest, ridge-logistic and intercept-only learners,
   short-stacked by out-of-fold log-loss; AIPW scores; ATE/ATT/ATO; TOST equivalence; pooling; CDDF main/auxiliary-split
   heterogeneity tests with valid (median of 97.5%) intervals; cross-cohort transport test; TOC(q) prioritisation values
   and a budget-neutral comparison with the current allocation; DoubleML omitted-variable-bias bounds.
4. `src/run_analysis.py` — runs all analyses and writes aggregated tables, `results.json`, `run_log.txt`.
5. `src/vr_sim.py` — semi-synthetic simulation (size, power, optimism of the heterogeneity tests; simplified
   within-cohort test with 3 splits). `src/vr_sim_check.py` — reduced but faithful check of the analysed within-cohort
   test (100 splits, 1,000 trees; 20 null and 20 non-null replicates).
6. `src/vr_report.py` — small-cell suppression and derivation of every manuscript number (`tables/key_numbers.csv`).
7. `src/vr_figures.py` — supplementary Figs. S1-S9 (grayscale) from the aggregated outputs (the condensed main text has no figure).
8. `src/revision_r1_rules.py`, `src/revision_r1_outcome_measure.py`, `src/revision_r1_components_by_grade.py` — post hoc
   analyses added at the first revision (2026-11-13) in response to the reviewers: the transported forests versus simpler
   rankings and the profile of the forests' top 20% (Table 3; Sections V.3, VI.1-VI.2), outcome measurement by cohort
   (Table 2; Section VI.3), and service components by disability-grade group (Section III.3; Table 2). They reuse the
   modules above with the same seed and write aggregated results to `OUT_DIR/revision_r1/`. They do not apply the
   small-cell suppression of `vr_report.py`; cells below 5 were suppressed when the numbers were entered in the manuscript.

## Data access
The PSWCI microdata (산재보험패널조사) are public-use data released free of charge by the Labor Welfare Research Institute of the Korea Workers' Compensation & Welfare Service (근로복지공단 근로복지연구원). Anyone can download them from <https://www.pswci.or.kr/Data/Download.aspx> (button "산재보험패널 데이터 신청하기": online application with identity verification, then immediate download) after accepting the conditions of use: research purposes only (no commercial use), no lending or transfer to third parties, citation of the source ("Panel Study of Workers' Compensation Insurance, Korea Workers' Compensation & Welfare Service Labor Welfare Research Institute"), and notification of resulting theses, papers or presentations to the institute (pswci@comwel.or.kr). Because of the no-transfer condition the raw files are not included here; this repository contains no data and no person-level outputs. Place the downloaded cohort folders under `DATA_ROOT`. The code finds the files by name: a .sav file whose path contains `1차 코호트` and `LONG_DATA` (`PSWCI_5TH_03_LONG_DATA_V4.sav`), one whose path contains `2차 코호트` and `pswci2_05_long` (`pswci2_05_long.sav`), and one whose path contains `3차 코호트` and `(4. 통합 데이터_long)` (`(4. 통합 데이터_long) 2024 PSWCI_3차 코호트 1-2차년도.sav`). Folder names are free if they contain these substrings; folders whose names start with `original` are skipped.

Data version: cohort 1, 5th-wave integrated long file V4 (`PSWCI_5TH_03_LONG_DATA_V4.sav`; V4 release of 2018-12-05, which corrected work ability for two respondents); cohort 2, `pswci2_05_long` (5th-wave integrated long file, 2022 survey; waves 1–5; SPSS file dated 2023-10-31); cohort 3, the 2024 integrated long file of waves 1–2 (`(4. 통합 데이터_long) 2024 PSWCI_3차 코호트 1-2차년도`; SPSS file dated 2025-10-29, whose wave-1 values of every analysed variable equal those of the V6 single-year release of 2025-10-30, which incorporates the V2–V5 corrections of care duration, economic activity, firm size and marital status); downloaded from https://www.pswci.or.kr/Data/Download.aspx [download date — authors to confirm].

## Reproduce
```bash
pip install -r requirements.txt
export DATA_ROOT="/path/to/industrial_pannel"   # folder containing the three cohort folders
export OUT_DIR="./outputs"                      # aggregated results only (git-ignored)
python src/run_analysis.py      # about 35 min on 4 cores
python src/vr_sim.py            # about 20 min on 4 cores
python src/vr_sim_check.py      # about 50 min on 4 cores
python src/vr_report.py         # small-cell suppression + manuscript numbers
python src/vr_figures.py
python src/revision_r1_rules.py                 # first revision (post hoc); about 2-3 min
python src/revision_r1_outcome_measure.py
python src/revision_r1_components_by_grade.py
```
Optionally set `PARQUET` to a pre-built harmonized file. `QUICK=1` runs a fast smoke test (not for reporting).
Seeds are fixed (20261010); parallelism is capped at 4 workers.

## Notes
* The analysis plan (`docs/analysis_plan.md`) was written before outcome modelling but was not time-stamped or
  registered; post-analysis changes are listed in dated amendments.
* `notebooks/vocrehab_causalforest_colab.ipynb`: the Colab notebook distributed with the manuscript (same file as the paper's `03_colab/`; no outputs, no data) writes the same modules with `%%writefile`
  and rebuilds the harmonized file from the raw SPSS files. An earlier version of this notebook was executed locally on 2026-10-13 (macOS, Python 3.13, `DATA_ROOT`
  overridden; not on a Colab runtime) and reproduced the tables of that date. The reported results come from running the
  modules as scripts on 2026-10-15, after later code changes (cohort-3 dated separation, weighted share of users); later
  commits changed only file discovery and the figure functions, whose figures were verified byte-identical. The current
  notebook embeds the current `src/` modules byte-identically but has not itself been executed end to end. On a 2-core
  Colab runtime expect several hours.
* For blind review, share an anonymised copy of this repository.

## Generative AI use
Generative AI (Anthropic Claude: Opus 5.5, claude-opus-5-5, and Fable 5.1, claude-fable-5-1) proposed the research questions and analyses, wrote and ran this code (which produced all numerical results), searched and screened the literature, conducted an internal pre-submission review with AI-simulated reviewers, carried out internal consistency audits of data, code, text and references, whose findings led to corrections, and drafted and condensed the manuscript text; the text is under the authors' review before submission, and the authors are responsible for reviewing, editing and approving it and for verifying it. The first-revision scripts (`src/revision_r1_*.py`, 2026-11-13) were likewise written and run by generative AI (Claude Opus 5.5, claude-opus-5-5) at the authors' request. [Authors: update this statement after your own code review.]

## License
MIT (code only). Data are subject to the provider's terms.
