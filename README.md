# Cross-cohort evaluation of effect-based targeting of vocational rehabilitation (PSWCI)

Analysis code for the manuscript *"Forward Transport Not Established: Cross-Cohort Evaluation of Machine-Learned Vocational-Rehabilitation Targeting in Two Korean Workers' Compensation Panels"* (title of the first revision; the first submission, and the first cell of the notebook, carry the earlier title *"Do Machine-Learned Targeting Rules Transport? Cross-Cohort Evaluation of Vocational-Rehabilitation Targeting in Two Korean Workers' Compensation Panels"*).
The manuscript, its supplementary material, its first revision and the responses to the reviewers were drafted by generative AI (Anthropic Claude: Opus 5.5, claude-opus-5-5; Fable 5.1, claude-fable-5-1; Fable 5.2, claude-fable-5-2); see "Generative AI use" below and the manuscript's Acknowledgement and reference [31]. This repository contains the analysis code, the notebook and the analysis plan; it contains no data and no manuscript files.

## Aim
Using two national cohorts of the Panel Study of Workers' Compensation Insurance (PSWCI; care ended in 2017 and 2022),
estimate the employment effect of KCOMWEL vocational-rehabilitation (employment-support) services among workers with a
disability grade (an overlap restriction chosen after the first analysis), test whether machine-learned conditional effects carry usable signal within a cohort and when
transported to a later cohort, evaluate hypothetical budget-constrained prioritisation, compare the transported forests
with simpler rankings (post hoc, at the first revision), and quantify what the tests can detect at the available sample
sizes by semi-synthetic simulation.

## Pipeline
1. `src/pswci_harmonize.py` — harmonizes the three PSWCI cohorts (shared code).
2. `src/vr_data.py` — analysis frames; workers with a disability grade (1-14); separation from the injury employer (L, dated
   before the service-flag extraction, and its wave-1 version);
   self-reported training and work-ability evaluation; marital status at injury; employer-side proxies.
3. `src/vr_methods.py` — cross-fitted nuisances from LightGBM, random forest, ridge-logistic and intercept-only learners,
   short-stacked by out-of-fold log-loss; AIPW scores; ATE/ATT/ATO; TOST equivalence; pooling; CDDF main/auxiliary-split
   heterogeneity tests with valid (median of 97.5%) intervals; cross-cohort transport test; TOC(q) prioritisation values
   and a budget-neutral comparison with the current allocation; DoubleML omitted-variable-bias bounds.
4. `src/run_analysis.py` — runs the main analysis (all models of the first submission except the simulations of item 5;
   `vr_report.py` adds the Holm adjustment across both cohorts and the Monte Carlo SEs) and writes aggregated tables,
   `results.json`, `run_log.txt`.
5. `src/vr_sim.py` — semi-synthetic simulation (size, power, optimism of the heterogeneity tests; simplified
   within-cohort test with 3 splits). `src/vr_sim_check.py` — reduced but faithful check of the analysed within-cohort
   test (100 splits, 1,000 trees; 20 null and 20 non-null replicates).
6. `src/vr_report.py` — suppresses counts below 5 in the propensity-histogram table and writes the key-number table
   `OUT_DIR/tables/key_numbers.csv`, from which the numbers of the main analysis are rendered in the manuscript and
   supplement. Run it once per run of `run_analysis.py`: it overwrites `tables/t_propensity_hist.csv` with the
   suppressed table, and a second run on the same folder leaves out, without an error, the seven
   `hist/…/n_in_suppressed_bins` keys of the Fig. S2 caption. Of the numbers that the first revision added, Table 3, the
   first-revision entries of Table 2 and those of Supplement S1 come from the outputs of item 8; the others come from
   the key-number table (read directly, or derived, such as late users among non-users and the shares of users and of
   the survey weight held by workers with a grade) or from the PSWCI user guides and questionnaires.
7. `src/vr_figures.py` — supplementary Figs. S1-S9 (grayscale) from the aggregated outputs.
   `src/vr_fig1_effects.py` — main-text Fig. 1 (grayscale): a column-width plot of the 26 average-effect estimates
   printed in Supplement Table S6, rows 1-10 (cohort 2, cohort 3 and, in six rows, the pooled estimate; thin bars 95%
   CI, thick bars 90% CI, shaded ±5-pp equivalence margin), drawn from `OUT_DIR/tables/key_numbers.csv` only.
8. `src/revision_r1_rules.py`, `src/revision_r1_outcome_measure.py`, `src/revision_r1_components_by_grade.py` — post hoc,
   exploratory analyses added at the first revision (run on 2026-11-13) in response to the reviewers; Supplement S1
   refers to this README for their description. They reuse the modules above and the package versions of the main
   analysis (`revision_r1_rules.py` also its seed and settings; the other two fit no model) and write aggregated
   results to `OUT_DIR/revision_r1/` (`r1_rules_target_metrics.csv`, `r1_rules_forest_minus_rule.csv`,
   `r1_forest_age_dependence.csv`, `r1_top20_profile.csv`, `r1_top20_profile_counts.csv`, `r1_outcome_measurement.csv`,
   `r1_components_by_grade.csv`, and `run_log.txt`, to which `revision_r1_rules.py` appends on every run). They do not
   apply the small-cell suppression of `vr_report.py`: the output file and the console table of
   `revision_r1_components_by_grade.py` contain cells of 1-4 workers (one count, and one share from which such a count
   follows; the counts behind the top-20% profile have no cell of 1-4, and their only zeros are in the row "Occupation
   missing"), so these working outputs must not be passed on as they are. In the manuscript the one such cell that is
   reported reads "fewer than 5 users", and the share next to it is given as a range.
   * `revision_r1_rules.py` re-creates the primary AIPW scores and the two transported forests of `run_analysis.py`
     (same seed, learners, repetitions and trees; it logs the transport slopes, 0.436 and 2.308, as in the main
     analysis) and compares each forest, in its target cohort, with six simpler rankings: age group (older first);
     aged 60 or older first; source-cohort age-group effects; disability grade (more severe first); a linear
     regression of source-cohort AIPW scores on the six planned modifiers; and the forest ranked within age groups
     (predictions centred on target-cohort age-group means). It writes AUTOC, TOC(20%) and TOC(10%) (tie-averaged) with
     SEs from 500 bootstrap resamples shared by all rankings (paired forest-minus-ranking differences) and one-sided p
     for AUTOC > 0 (uncorrected); calibration slopes of the forest, the linear model and the age-group effects; the
     Spearman correlation of the forest's predictions with age group and their R² on age group and on the six planned
     modifiers; and the profile of the forest's top 20% versus the rest, with occupation at injury (KSCO major group;
     wave-1 items C003002 in cohort 2 and C003004 in cohort 3) read from the raw files. Manuscript: Table 3; both
     abstracts; Sections IV.3, V.3, VI.1, VI.2 and VII; Supplement S1.
   * `revision_r1_outcome_measure.py` tabulates, by cohort and service use, the share of workers still in the job
     reported at wave 1 (classified as of the interview), the share answering the "last week" items (item D001001
     answered) and employment at wave 2. Manuscript: Table 2; Section VI.3.
   * `revision_r1_components_by_grade.py` tabulates users, service components (self-reported KCOMWEL-funded training,
     work-ability evaluation, administrative social rehabilitation), training among non-users and employment at wave 2
     by cohort and disability-grade group (1-12 versus 13-14). Manuscript: Section III.3; Table 2.

## Data access
The PSWCI microdata (산재보험패널조사) are public-use data released free of charge by the Labor Welfare Research Institute of the Korea Workers' Compensation & Welfare Service (근로복지공단 근로복지연구원). Anyone can download them from <https://www.pswci.or.kr/Data/Download.aspx> (button "산재보험패널 데이터 신청하기": online application with identity verification, then immediate download) after accepting the conditions of use: research purposes only (no commercial use), no lending or transfer to third parties, citation of the source ("Panel Study of Workers' Compensation Insurance, Korea Workers' Compensation & Welfare Service Labor Welfare Research Institute"), and notification of resulting theses, papers or presentations to the institute (pswci@comwel.or.kr). Because of the no-transfer condition the raw files are not included here; this repository contains no data and no person-level outputs. Place the downloaded cohort folders under `DATA_ROOT`. The code finds the files by name: a .sav file whose path contains `1차 코호트` and `LONG_DATA` (`PSWCI_5TH_03_LONG_DATA_V4.sav`), one whose path contains `2차 코호트` and `pswci2_05_long` (`pswci2_05_long.sav`), and one whose path contains `3차 코호트` and `(4. 통합 데이터_long)` (`(4. 통합 데이터_long) 2024 PSWCI_3차 코호트 1-2차년도.sav`). The path of each file must contain both substrings (the cohort-1 and cohort-2 file names do not contain `1차 코호트` or `2차 코호트`, so a folder on the path must); other parts of the names do not matter, folders whose names start with `original` are skipped, and if several files match, the one with the shortest path is used. Every script that reads the data (`run_analysis.py`, `vr_sim.py`, `vr_sim_check.py` and the three first-revision scripts) needs all three files.

Data version: cohort 1, 5th-wave integrated long file V4 (`PSWCI_5TH_03_LONG_DATA_V4.sav`; V4 release of 2018-12-05, which corrected work ability for two respondents); cohort 2, `pswci2_05_long` (5th-wave integrated long file, 2022 survey; waves 1–5; SPSS file dated 2023-10-31); cohort 3, the 2024 integrated long file of waves 1–2 (`(4. 통합 데이터_long) 2024 PSWCI_3차 코호트 1-2차년도`; SPSS file dated 2025-10-29, whose wave-1 values of every analysed variable equal those of the V6 single-year release of 2025-10-30, which incorporates the V2–V5 corrections of care duration, economic activity, firm size and marital status); downloaded from https://www.pswci.or.kr/Data/Download.aspx on 2026-08-17.

## Reproduce
Python 3.11 or later is needed (the reported results used Python 3.13.6 on macOS arm64); the full pipeline takes about
1.5 h on 4 cores. Run the commands from the repository root, preferably in a virtual environment outside the repository.
```bash
pip install -r requirements.txt
export DATA_ROOT="/path/to/industrial_pannel"   # folder containing the three cohort folders
export OUT_DIR="./outputs"                      # aggregated results; git-ignored under this name only
python src/run_analysis.py      # about 30 min on 4 cores
python src/vr_sim.py            # about 20 min on 4 cores
python src/vr_sim_check.py      # about 45 min on 4 cores
python src/vr_report.py         # small-cell suppression + key numbers (once per run_analysis.py)
python src/vr_figures.py        # supplementary Figs. S1-S9
python src/vr_fig1_effects.py   # main-text Fig. 1 (needs tables/key_numbers.csv; a few seconds)
python src/revision_r1_rules.py                 # first revision (post hoc); about 2-3 min
python src/revision_r1_outcome_measure.py
python src/revision_r1_components_by_grade.py
```
Run the commands in this order: `run_analysis.py` creates `OUT_DIR/tables`, into which `vr_sim.py` and
`vr_sim_check.py` write; `vr_report.py` needs `results.json`, skips simulation tables that do not exist yet without an
error, and must run before `vr_figures.py`, whose Fig. S2 relies on the suppressed propensity table (run earlier, it
would draw bins of 1-4 persons); `vr_fig1_effects.py` needs `tables/key_numbers.csv`. Check of the main pipeline:
`run_analysis.py` writes `DONE in …s` to `OUT_DIR/run_log.txt`, `OUT_DIR/tables/t_transport.csv` has `blp_b2` 0.4357
(source 2, target 3) and 2.3077 (source 3, target 2), and the first `vr_report.py` run after the full pipeline prints
`key numbers: 3810`.

Optionally set `PARQUET` to a pre-built harmonized file, made with
`python src/pswci_harmonize.py "$DATA_ROOT" /path/outside/the/repository/pswci_harmonized_long.parquet` (person-level
data; keep it outside the repository); it is used by `run_analysis.py`, `vr_sim.py` and `vr_sim_check.py`, and the raw
files are still needed. `QUICK=1` runs a fast smoke test of these three scripts (not for reporting).
Seeds are fixed (20261010); parallelism is capped at 4 workers.

The three first-revision scripts need only `DATA_ROOT`: they do not read the outputs of the commands above, and `PARQUET`
and `QUICK` have no effect on them. After `revision_r1_rules.py`, its last run in `OUT_DIR/revision_r1/run_log.txt` must
contain `transport 2->3: b2=0.436 [-0.161,1.032] one-sided p=0.0761` and
`transport 3->2: b2=2.308 [0.947,3.668] one-sided p=0.0004` (printed in Table 1 as 0.44 and 2.31). Repeated runs give the
same tables up to floating-point noise, not byte-identical files: the predictions of the trees of a forest are summed
over 4 threads in the order in which the threads finish, so the forest's calibration slope (with its CI and p-value)
and the R² and SD of its predictions can differ in the last digits (by at most about 1e-15 in the re-runs of
2026-11-15); the other five of the seven CSV files are byte-identical between runs. The reported values were obtained
with the versions pinned in `requirements.txt`.

## Notes
* The analysis plan (`docs/analysis_plan.md`) was written before outcome modelling but was not time-stamped or
  registered; post-analysis changes are listed in its dated amendments (sections 8-12) and addenda. The first-revision
  analyses are post hoc and not a numbered section of the plan; its addendum of 2026-11-15 cross-references them
  (item 8) and records the display numbering since 2026-10-19.
* `notebooks/vocrehab_causalforest_colab.ipynb` is the notebook named in the manuscript's Acknowledgement (no outputs,
  no data). It writes `pswci_harmonize.py`, `vr_data.py`, `vr_methods.py`, `run_analysis.py`, `vr_sim.py`,
  `vr_sim_check.py`, `vr_report.py` and `vr_figures.py` with `%%writefile`, byte-identical to `src/`, rebuilds the
  harmonized file from the raw SPSS files and runs the analysis pipeline of the first submission without main-text
  Fig. 1. It does not contain `vr_fig1_effects.py` or the first-revision scripts (item 8), so it does not reproduce
  main-text Fig. 1, Table 3, the first-revision entries of Table 2 or the first-revision numbers of Supplement S1, and
  its first cell carries the title of the first submission and still says that it reproduces every table and figure.
  An earlier version of the notebook was executed locally on 2026-10-13 (macOS, Python 3.13, `DATA_ROOT` overridden;
  not on a Colab runtime) and reproduced the tables of that date; the current notebook has not itself been executed
  end to end. On a 2-core Colab runtime expect several hours.
* Provenance of the reported results: `run_analysis.py`, `vr_report.py` and `vr_figures.py` were run as scripts on
  2026-10-15, after the code changes of that date (cohort-3 dated separation, weighted share of users). The simulation
  tables come from `vr_sim.py` (run on 2026-10-11) and `vr_sim_check.py` (run on 2026-10-13) and were not re-run on
  2026-10-15. Later commits changed file discovery (folders whose names start with `original` are skipped), a
  docstring, a comment and the figure functions (figures verified byte-identical) and added the scripts of item 8,
  which were run on 2026-11-13, and `vr_fig1_effects.py`. Main-text Fig. 1 was drawn on 2026-10-19 from
  `tables/key_numbers.csv`.
* `pswci_harmonize.py`, `vr_data.py`, `vr_methods.py`, `run_analysis.py`, `vr_sim.py`, `vr_sim_check.py`, `vr_report.py`
  and `vr_figures.py` and the notebook are unchanged since 2026-10-17 (commit f548441). Some of their comments, a log
  message and two output file names use earlier display numbers: "Table 1" in `run_analysis.py` and `vr_report.py`
  (file `t1_baseline_graded.csv`) is the table of characteristics, now Supplement Table S2; `t2_effects.csv` holds the
  effects of main-text Fig. 1 and Supplement Table S6, not the current Table 2; "Fig. S1" in `vr_report.py` is the
  propensity figure, now Fig. S2; the docstring of `vr_report.py` says "every manuscript number", which does not cover
  the numbers added at the first revision (item 6); "version-2 pipeline" in the log of `run_analysis.py` and
  "(version 2)" in the docstrings of `vr_data.py`, `vr_methods.py`, `vr_sim.py` and `vr_report.py` are module labels
  (the reported analysis is the one the plan calls version 3). The docstring of `vr_figures.py` says that the main
  text has no figure, which held only from the condensation of 2026-10-16/17 to 2026-10-19; since then the main text
  has had Fig. 1, which replaced the effects table of the condensed manuscript and is unchanged in the first revision.
  `vr_fig1_effects.py` was added on 2026-11-15 as a port of the plotting code of 2026-10-19 (drawing unchanged).
* Main-text Fig. 1: run on the saved `tables/key_numbers.csv` of the reported results (test of 2026-11-15; macOS arm64,
  Python 3.13.6, matplotlib 3.10.8, Pillow 12.2.0), `src/vr_fig1_effects.py` writes a PNG (938 x 826 px, 300 dpi)
  byte-identical (md5 3c088dc76c04ebc58093550a44fd17a4) to the image in the manuscript files, and a PDF that differs
  from the one made on 2026-10-19 only in its CreationDate. The separate figure file submitted with the manuscript is
  the same drawing saved at 600 dpi without an alpha channel (1877 x 1653 px; identical pixels). On another platform or
  with another matplotlib or Pillow version the bytes can differ (Pillow, which matplotlib uses to write PNG files, is
  not pinned in `requirements.txt`; the test used Pillow 12.2.0).
* First-revision scripts: run again from this repository on 2026-11-15 (same platform and versions), the three scripts
  reproduced the seven CSV files of 2026-11-13 (five byte-identical; in the other two a few cells differ by at most
  about 1e-15) and with them Table 3 and the first-revision numbers of Table 2 and of Supplement S1. The scripts run on
  2026-11-13 differ from the committed ones only in their import path, data path, output folder and docstrings. The
  docstrings of the three scripts (and one comment of `revision_r1_rules.py`) were corrected on 2026-11-15 without any
  change of code.
* Versions: tag `v1.0.1` (2026-10-17) marks the code state used by the condensed manuscript and supplement of
  2026-10-17, on which the first submission rests (one later commit of the same day, f548441, changed a code comment,
  its copy in the notebook and the plan; the plotting code of main-text Fig. 1, written on 2026-10-19, stayed outside
  this repository until 2026-11-15). Tag `v1.1.0` (2026-11-15) marks the code state of the first revision: compared
  with v1.0.1 it adds the first-revision scripts (commit e77a25a, 2026-11-14), the Fig. 1 script and the
  documentation of the first revision.
* The repository is private during peer review (access for the editorial office on request) and public on acceptance
  (manuscript Acknowledgement). `CITATION.cff` and `LICENSE` name the six authors; in the git history the author,
  committer and tagger fields carry the name and e-mail address of the first author, and two commit messages of 13
  and 14 October 2026 name authors, one of them with an ORCID iD. No other file names an author. If the code is passed
  on during double-blind review, pass on an anonymised copy of the tracked files only (for example
  `git archive --format=zip -o ../review_copy.zip HEAD`, which leaves out the git history and untracked local files
  such as `src/__pycache__/`), with the author entries and the repository URL removed from `CITATION.cff` and the
  copyright holders removed from `LICENSE`.

## Generative AI use
Generative AI (Anthropic Claude: Opus 5.5, claude-opus-5-5; Fable 5.1, claude-fable-5-1; Fable 5.2, claude-fable-5-2)
proposed the research questions and analyses, wrote and executed the analysis code that produced all numerical results
and figures, searched and screened the literature, conducted an internal pre-submission review with AI-simulated
reviewers and internal consistency audits of the data, code, text and references, leading to corrections, and drafted
the manuscript, including both abstracts and the supplementary material, its revision with the additional analyses and
the language editing of the revised text, and the responses to the reviewers. This paragraph follows the manuscript's
Acknowledgement, which also carries the authors' statement on verification and responsibility; this README itself
makes no statement about what the authors did. Reference [31] of the manuscript names the models, the dates of use and
where the usage records are kept (the review version of the manuscript anonymises the link).

For the files in this repository:
* The code, the notebook and the documentation were written by generative AI. Each commit names a model in a
  `Co-Authored-By` trailer: Opus 5.5 (commits of 10, 11, 15 and 17 October and 14 and 15 November 2026) and Fable 5.1
  (13 and 14 October 2026). The changes committed on 15 November 2026 were prepared with Fable 5.2 and checked,
  completed and committed with Opus 5.5. The author, committer and tagger fields show the git identity configured on
  the computer where the AI tool worked; they do not mean that this person wrote the change.
* First submission: Opus 5.5 and Fable 5.1 wrote and ran the modules of Pipeline items 1-6 and `src/vr_figures.py`.
  Opus 5.5 wrote the plotting code of main-text Fig. 1 on 19 October 2026 (no new analysis); Fable 5.2 ported it to
  `src/vr_fig1_effects.py` on 15 November 2026.
* First revision: on 13 November 2026 Opus 5.5 drafted the revised manuscript and the responses to the reviewers and
  wrote and ran the three `src/revision_r1_*.py` scripts; it added the scripts to this repository on 14 November 2026.
  On 14 and 15 November 2026 Fable 5.2 checked and corrected the revised manuscript and the supplement (including the
  first-revision paragraph of S1), rewrote the responses to the reviewers and edited the English of the revised text,
  without running a new analysis. On 15 November 2026 Fable 5.2 re-ran the three scripts as a check of the reported
  numbers, corrected the docstrings of `revision_r1_rules.py` and `revision_r1_components_by_grade.py` and drafted the
  updates of this README, `CITATION.cff`, `LICENSE`, `.gitignore` and the analysis plan (addendum); Opus 5.5 checked
  them with sub-agents, completed them (including further docstring corrections in all three scripts) and made the
  commit.

## License
MIT (code only). Data are subject to the provider's terms.
