# Pre-specified analysis plan — KSCI_P2_CausalForest_VocRehab

Status: written 2026-10-10 BEFORE any outcome model was fitted. Only treatment counts, covariate
missingness, treatment-by-covariate cross-tabulations (no outcomes) and the crude descriptive
comparisons already listed in the brief/harmonization notes had been inspected. Any later deviation
is logged at the end of this file and reported in the manuscript.

Working title: *Heterogeneous Effects of Vocational Rehabilitation Services on Employment After
Occupational Injury: Causal Forests and Policy Learning in Two National Cohorts* (PSWCI).

---------------------------------------------------------------------------------------------------
## 0. What the treatment variable is and when it is recorded (established from documentation)

Sources read: cohort-1 user guides (1st wave guide; 4th and 5th wave guides, text-extractable),
cohort-2 user guides for 2019–2022 (2nd–5th waves; the 2018 1st-wave guide has broken font
encoding), the 2023 cohort-3 user guide, the 2023 cohort-3 questionnaire, and the codebooks.

| | Cohort 1 | Cohort 2 | Cohort 3 |
|---|---|---|---|
| Source | KCOMWEL administrative records | same | same |
| Content of `jobservice` | return-to-work subsidy (직장복귀지원금), workplace-adaptation training cost (직장적응훈련비), rehabilitation exercise cost (재활운동비), vocational training, start-up support, work-readiness test/work-ability evaluation, "Naeil-chatgi" (tomorrow-finding) service | >=1 of 6: vocational training, work-ability strengthening programme, work-ability evaluation, support counselling (purpose: return to work), private job placement, WorkNet job-seeking registration | >=1 of: vocational training, work-ability strengthening/evaluation, support counselling (RTW), private job placement, WorkNet job-seeking registration, job fairs, linkage to public employment agencies. Employer-side RTW subsidies are a SEPARATE flag (`ownerservice`) |
| Reference date of the flag used here (wave-1 row) | 31 Dec 2012 (end of the care-closure year), fixed for all waves | Cumulative use up to the data-extraction date. Waves 2–5 were re-extracted each November (2019.11 … 2022.11). The wave-1 value is most plausibly the April-2018 sampling-frame extraction (all other wave-1 administrative variables are dated 2018.4; service use was an implicit stratifier of the frame) — the 2018 guide that would confirm this is unreadable | April 2023 (explicit in the 2023 guide), i.e. before wave-1 field work (21 Aug – 26 Nov 2023) |
| Interview window | waves Aug–Oct each year (2013–2017) | Aug–Oct 2018 (W1), Aug–Oct 2019 (W2) … | Aug–Nov 2023 (W1), 2024 (W2) |
| Users at wave 1 / among wave-2 respondents | 283 / 265 | 317 / 298 | 824 / 765 |
| Wave-1 non-users flagged as users by the wave-2 extraction ("late users") | 0 (flag fixed) | 152 | 60 |
| Role in sampling | explicit stratum with forced over-allocation of users | implicit stratifier (sort variable); explicit strata = disability grade × sex × age | explicit stratum (disability grade × service use × age; square-root allocation over-represents users) |

Consequences for the design (pre-specified):
1. **Treatment** A = wave-1 administrative `jobservice` flag (`svc_job` in the harmonized file,
   broadcast from the wave-1 row). It records *any* use of the vocational-rehabilitation (VR) bundle
   between injury and the extraction date. Exact service dates are not released.
2. **Timing assumption (stated explicitly in the manuscript):** services were delivered during or
   after medical care and before the wave-1 interview; the flag therefore precedes the wave-2
   outcome by >=1 year in all cohorts. For cohort 3 this is documented (extraction 2023.4 <
   W1 interview). For cohort 2 it rests on the inference that the wave-1 flag is the 2018.4 frame
   extraction; even if it were the November-2018 extraction, it still precedes the wave-2 interview
   (Aug–Oct 2019).
3. Control-group contamination: wave-1 non-users who start services before the wave-2 outcome are
   analysed as controls (an "early use vs. no early use" contrast); a sensitivity analysis removes
   them (S9).
4. Cohort 1 is a **secondary** replication only: its flag includes employer-side return-to-work
   subsidies that are paid *because* the worker returned to the original job, so treatment is
   partly defined by the outcome; it also lacks injury region/type and commuting injuries.
5. The bundle includes WorkNet job-seeking registration, which marks people who were job seekers at
   some point after care closure. This is the main source of confounding by indication; it is not
   removable with the available data and is addressed by the sensitivity analyses in §6.

---------------------------------------------------------------------------------------------------
## 1. Populations

* **Primary (discovery) cohort: cohort 2.** Wave-1 participants (n = 3,294) with employment
  observed at wave 2 (n = 2,965; treated n = 298).
* **Replication cohort: cohort 3.** Wave-1 participants (n = 3,691) with wave-2 employment observed
  (n = 3,341; treated n = 765).
* **Secondary replication: cohort 1** (n = 1,803 with wave-2 outcome; treated n = 265); see §0.4.

## 2. Outcomes

* **Primary:** employed at wave 2 (`employed`, from `emp3 == 1`; survey definition = worked >=1 h
  for pay in the reference week, unpaid family work >=18 h, or temporarily absent from a job).
* **Secondary:** (a) return to the original (pre-injury) employer at wave 2 (`rtw_original`,
  `emp6 == 1`); (b) cohort 2 only: sustained employment = employed at every one of waves 2–5, and
  (c) number of employed waves among waves 2–5 (0–4), both among participants observed at all four
  waves.
* **Negative-control (placebo) outcomes** (§6, S5): log pre-injury monthly wage (cohorts 2 and 3;
  raw C021001 / C026001; pre-treatment by definition, not in the adjustment set, shares the
  socio-economic confounding structure of employment); cohort 3 only: pre-injury chronic disease
  (`preinj_chronic`).

## 3. Adjustment set (pre-treatment only)

female; age group (4); education (1–5); married at the time of injury (raw A002001 in cohorts
2–3, A003001 in cohort 1; added by own code); occupational disease; commuting injury (cohorts 2–3);
injury region (7 categories, cohorts 2–3); injury type grouped into 6 categories (fracture,
low-back/musculoskeletal disease, amputation, rupture/laceration, internal-organ incl.
cerebro-cardiovascular, other; cohorts 2–3); care duration (1–6); job tenure at injury (1–14);
disability-grade category (1–6); firm size (1–6); union present; employment status at injury
(regular / temporary / daily / self-employed, one-hot); industry (4, one-hot); pre-injury poor health.

NOT adjusted (possible mediators or co-treatments): wave-1 employment, health, pain, exercise,
work ability; other service flags (`svc_soc`, `svc_med`, `svc_owner`) — they are recorded at the
same administrative extraction as the treatment and are not clearly pre-treatment.
`work_ability_postcare` (recalled work ability right after care closure) only in sensitivity S12.

Missing covariates (union 0.7% in cohort 2; firm size 1.5% and union 1.8% in cohort 3): primary
analysis = single mode imputation plus a missing indicator; complete-case analysis in S7.

## 4. Primary estimation

### 4.1 Average effects
* **DoubleML interactive regression model (IRM)** (Chernozhukov et al. 2018): ATE and ATT (`ATTE`),
  5-fold cross-fitting, 10 repeated sample splits (median aggregation), propensity clipping at
  0.02/0.98 (`trimming_threshold = 0.02`).
  - Primary learner: LightGBM (classifier for both nuisances; fixed hyper-parameters, no tuning on
    outcomes: 400 trees, learning rate 0.02, 15 leaves, min_child_samples 20, subsample 0.8,
    colsample 0.8, L2 = 1.0).
  - Alternative learner: random forest (500 trees, min_samples_leaf 10, max_features "sqrt").
* **AIPW** (own implementation; same LightGBM nuisances, 5-fold × 10 repetitions; nuisance
  predictions averaged over repetitions; influence-function SE). The AIPW doubly robust (DR) scores
  Γi are re-used for all heterogeneity and policy analyses below so that all downstream estimates
  share one set of cross-fitted nuisances.
* Reported: risk differences in percentage points with 95% CI; the naive (unadjusted) difference
  for contrast.

### 4.2 Diagnostics
Cross-fitted propensity distributions by group (plots); proportion of units outside [0.02, 0.98] and
[0.05, 0.95]; covariate balance as absolute standardized mean differences (SMD) before and after
ATE-IPW weighting (target |SMD| < 0.10); learner performance: propensity AUROC and log-loss,
outcome-model log-loss and Brier score (RMSE), all out-of-fold.

### 4.3 Heterogeneity (CATE)
* **Causal forest**: `econml.dml.CausalForestDML` (honest, 2,000 trees, min_samples_leaf 10,
  max_samples 0.45, LightGBM nuisances with cv = 5, `discrete_treatment=True`,
  `discrete_outcome=True`), X = full adjustment set.
* **Out-of-fold CATE predictions** τ̂(-k)(x): 5-fold sample splitting, forest trained on 4 folds and
  predicted on the 5th; repeated over 10 random splits.
* **Tests** (Chernozhukov–Demirer–Duflo–Fernández-Val generic-ML inference, using the DR scores):
  - **BLP / calibration**: OLS of Γi on 1 and (τ̂i − mean τ̂) with HC3 SEs; β2 > 0 ⇒ detectable,
    calibrated heterogeneity (primary heterogeneity test, two-sided α = 0.05). Point estimates,
    CIs and p-values aggregated over the 10 splits by the median (p-value reported as
    min(1, 2 × median p), CDDF adjustment).
  - **GATES**: mean Γ within quintiles of τ̂ (within each split), Q5 − Q1 difference.
  - **RATE**: targeting operator characteristic (TOC) curve, AUTOC and Qini coefficient, SE by
    bootstrap (500 resamples of units, predictions held fixed).
* **Pre-specified effect modifiers** (only six; groups fixed before outcome analysis using the
  treated counts): age group (<=39 / 40s / 50s / >=60); disability grade (1–7 / 8–9 / 10–12 /
  13–14 or none); firm size (<10 / 10–99 / >=100 employees); employment status (regular /
  non-regular); occupational disease (no / yes); injury region (upper limb / lower limb / spine /
  other). Subgroup ATE = mean Γ within level (95% CI); omnibus heterogeneity test = Wald test of
  equality of level means (HC3); Holm correction over the 6 modifiers. Subgroups with < 20 treated
  are flagged as unstable; cells with n < 5 suppressed.

### 4.4 Policy learning
* Depth-2 policy tree (`econml.policy.PolicyTree`, max_depth 2, min_samples_leaf 150) fitted to the
  DR rewards (Γ0i, Γ1i) of cohort 2 using only administratively available features: age group,
  female, education, disability-grade category, care duration, occupational disease, commuting,
  injury region (one-hot), firm size, job tenure, employment status (one-hot), industry (one-hot).
* **Policy value in cohort 2 by cross-fitting**: tree learned on 4 folds, applied to the held-out
  fold, 10 random splits; reported quantities: V(π) − V(treat none) = mean[π(Xi)Γi], V(π) −
  V(treat all) = −mean[(1−π(Xi))Γi], and gain over a random rule treating the same fraction; 95% CI
  from the held-out influence values (median across splits). No cost of services is assumed
  (limitation stated).
* Final tree = tree fitted on all of cohort 2 (reported as a figure).

### 4.5 Cross-cohort replication (cohort 2 → cohort 3)
* Covariates are harmonized identically in both cohorts. The full-sample cohort-2 causal forest
  predicts τ̂_c2(x) for cohort-3 participants; evaluation uses cohort-3 DR scores (own cross-fitted
  nuisances within cohort 3): BLP β2, GATES by cohort-3 quintiles of τ̂_c2, AUTOC/Qini (bootstrap).
  Replication success criterion (pre-specified): β2 > 0 with one-sided p < 0.05 in cohort 3, or
  equivalently AUTOC > 0.
* The final cohort-2 policy tree is applied to cohort 3; its value relative to treat-none/treat-all
  and the effect in the recommended vs. non-recommended groups are estimated with cohort-3 DR scores.
* Cohort 3 also gets its own ATE/ATT (DoubleML, AIPW) and its own internal heterogeneity analysis
  (secondary).
* Cohort 1 (secondary): ATE/ATT and pre-specified modifier GATEs (no injury region); the cohort-2
  forest cannot be transported because cohort 1 lacks injury region/type.

## 5. Survey design, missing outcomes, multiplicity
* Main estimates are unweighted (estimand: effect in the sampled population of each cohort).
  Weighted prevalence of service use uses wave-1 cross-sectional weights. Weighted sensitivity
  analysis S6 uses the wave-2 longitudinal weights (`wt_long` at wave 2, which also adjust for
  attrition) in a weighted AIPW (weighted mean of DR scores; linearization SE ignoring strata/PSU,
  which are not released for cohort 2).
* Missing wave-2 outcome (cohort 2: 10.0%): complete-case on the outcome in the primary analysis;
  inverse-probability-of-censoring weighting (IPCW; logistic model on the adjustment set and
  treatment) in S8.
* Multiplicity: one primary hypothesis (cohort-2 ATE on employment at wave 2) and one primary
  heterogeneity hypothesis (cohort-2 BLP β2) plus the pre-specified replication test; the six
  modifier tests are Holm-adjusted; secondary outcomes and all sensitivity analyses are
  interpreted descriptively.

## 6. Sensitivity analyses (all for the primary ATE in cohort 2; S1–S7 and S9–S12 also in cohort 3 where applicable)
* S1 Learners: random forest; L1-penalized logistic regression (main effects).
* S2 Overlap: clipping at 0.05/0.95; sample trimming to units with cross-fitted propensity in
  [0.05, 0.95] (overlap population; estimand changes).
* S3 Omitted-variable bias (Chernozhukov et al. 2022; DoubleML `sensitivity_analysis`): bounds for
  cf_y = cf_d = 0.03 and ρ = 1; robustness values RV and RVa; benchmarking against observed
  covariate groups (disability grade, care duration, age group).
* S4 E-value for the risk-ratio transformation of the ATE (RR = (p0 + ATE)/p0, p0 = DR mean of Y0)
  and for the CI limit closest to the null.
* S5 Negative-control outcomes (log pre-injury wage; pre-injury chronic disease in cohort 3) with the
  primary adjustment set — expected ATE ≈ 0.
* S6 Survey-weighted AIPW (see §5).
* S7 Complete-case covariates.
* S8 IPCW for wave-2 attrition.
* S9 Exclude late users (wave-1 non-users with a positive flag at the wave-2 extraction).
* S10 Bundled services: (a) additionally adjust for concurrent social-rehabilitation use
  (`svc_soc`); (b) restrict to persons without social-rehabilitation use.
* S11 Extended adjustment for employer-side/labour-market attachment proxies measured at wave 1 but
  referring to the injury/care period: relationship with employer maintained during care (cohort 2
  B013001, cohort 3 B015001), who covered the job during care (cohort 2 B006001, cohort 3 B008001),
  log pre-injury monthly wage. These may partly lie on the causal path (counselling during care),
  so they are not in the primary set.
* S12 Additional adjustment for recalled work ability right after care closure.

## 7. Reporting
STROBE (cohort) checklist; explicit causal assumptions (consistency under a bundled treatment with
multiple versions, conditional exchangeability, positivity, no interference, MAR for attrition);
DAG figure; seeds fixed (global seed 20261010); all numbers traceable to files in `05_results/`.

## 8. Amendments (dated 2026-10-10; added after the outcome analyses)

Everything above this heading is the plan as written before outcome modelling (not time-stamped or registered).

1. Out-of-fold causal forests (heterogeneity tests, §4.3) used 1,000 trees per fold fit instead of 2,000 to keep
   the 50 (cohort 2) + 25 (cohort 3) fits within the compute budget; the full-sample forest used 2,000 trees.
2. Sensitivity refits that required new nuisance models (S1 L1-logistic, S5, S7, S9–S12) used 5 instead of 10
   repeated cross-fitting splits (the plan did not specify the number).
3. p-values of all median-aggregated out-of-fold statistics (BLP, GATES Q5−Q1, AUTOC) are reported doubled
   (CDDF adjustment); the plan stated this explicitly only for the BLP slope.
4. Additions not in the plan (reported as such): an exhaustive depth-2 policy search as a check of the greedy
   EconML tree; in-sample policy values (to show optimism); omitted-variable-bias bounds evaluated at the
   strength of each benchmark covariate; Kish effective sample size of the survey weights; for cohort 1 a subset
   of sensitivity analyses (S1 random forest, S2, S3, S6, S8).
5. A planning note quoted a crude cohort-2 contrast of 62.8% vs 76.4%; the data give 62.8% (users) vs 69.4%
   (non-users). The data values are reported.
6. The pipeline was run twice with identical seeds; the second run only added the benchmark-strength bounds and
   weight diagnostics listed in item 4, and all other outputs were identical to machine precision. All reported numbers come from the second run (see run_log.txt).
7. Working title refined to "Heterogeneity in the Employment Effects of Vocational Rehabilitation After
   Occupational Injury: Causal Forests, Policy Learning and Cross-Cohort Validation in Two National Cohorts",
   because no robust heterogeneity was found.


## 9. Amendments (dated 2026-10-10, evening; after an internal pre-submission review using four AI-simulated reviewers)

These changes were made after all first-version results had been seen; they are therefore post hoc and are reported as such.
1. Primary population: workers with a disability grade (grades 1-14), because positivity fails among workers without a
   grade (cohort 2: 13 users among 582). Grades 1-12 (statutory training eligibility, IACI Act Art. 72; Decree Art. 68)
   is a sensitivity population; all workers are reported for comparison.
2. Estimands reported side by side: ATE, ATT and overlap-weighted ATO; trimming to [0.05, 0.95] and [0.1, 0.9].
3. Nuisance learning: short-stacking of LightGBM, random forest, ridge-logistic (one-hot) and intercept-only learners by
   out-of-fold log-loss replaces the single LightGBM learner; the L1-logistic sensitivity learner (degenerate: no
   covariates selected, penalised intercept) is dropped. Learner diagnostics are reported against an intercept-only baseline.
4. Heterogeneity inference: CDDF main/auxiliary sample splitting (100 splits), medians of per-split 97.5% intervals
   (nominal 95%) and doubled p-values replace K-fold out-of-fold predictions with median 95% intervals (nominally 90%).
   Sex and marital status are excluded from the effect model.
5. Transport test in both directions with covariate-shift diagnostics (cohort classifier, importance-weighted BLP);
   the cohort 3 -> 2 direction is exploratory.
6. Policy learning: unconstrained depth-2 policy trees (which would withhold statutory benefits) are replaced by
   capacity-constrained prioritisation, TOC(q) for q = 5, 10, 20%; trees are kept in the supplement only as an
   illustration of overfitting (bootstrap root-split frequencies, nested cross-fitted value).
7. Semi-synthetic simulation (size, power and optimism of the tests at the observed sample sizes).
8. Equivalence analysis with a smallest effect size of interest of 5 pp (TOST) per cohort and for the pooled estimate.
9. Job attachment L (not with the injury employer at wave 1; cohort 2 also F001001 and its pre-extraction version) as
   confounder-or-mediator sensitivity analysis and OVB benchmark; original-employer outcome with and without L.
10. Treatment composition (self-reported KCOMWEL training, work-ability evaluation, employer-side support in cohort 3);
    cohort-3 analyses excluding employer-supported controls and an exploratory employer-support contrast.
11. Dynamic profile (waves 1-5 in cohort 2, waves 1-2 in cohort 3) with IPCW; alternative treatment definition (use by
    the November-2019 extraction, wave-3 outcome); covariate sets without care duration and administrative-only.
12. Indicator-level balance; disability grades 1-3 and 4-7 merged in Table 1 (complementary disclosure).
13. "Pre-specified" is no longer used; the plan is described as written before outcome modelling but not registered.


## 10. Amendments (dated 2026-10-11; post hoc, after all version-2 results had been seen)

1. Wording: the words "pre-specified" in the original headings above (title line, §0 "Consequences for the design",
   §4.3 "Pre-specified effect modifiers", §4.5 "Replication success criterion") are to be read as "planned before outcome
   modelling (not registered)". The original text is left unchanged. "The brief" in the status line refers to the internal
   project instructions and shared data documentation, which are not part of the public record.
2. Added descriptive analyses: original-employer outcome with and without job attachment L, employment with L, and IPCW for
   wave-2 non-response, all in the population of all workers (including those without a disability grade), for comparison
   with the eligible-population results; attrition counts by service use.
3. Added a budget-neutral comparison with the current allocation: the mean effect among the workers ranked highest by the
   causal forest, in a share equal to the current share of users, minus the effect on the treated (current users);
   computed on the main halves of the within-cohort splits and in the target cohort of the transport test.
4. The illustrative cohort-2 policy tree is also applied to cohort 3 (value relative to serving none), reported only to
   show whether its in-sample value transports.
5. The heterogeneity tests examined in the manuscript are four BLP calibration tests (cohort 2 and cohort 3 within cohort;
   cohort 2 -> 3 planned and cohort 3 -> 2 post hoc transport), with GATES, AUTOC and TOC as descriptive companions; the six
   planned effect modifiers are Holm-adjusted within each cohort (12 tests in total). This multiplicity is reported.


## 11. Correction note and amendments (dated 2026-10-11, about 07:30 KST; post hoc, after the version-3 results and a second internal pre-submission review with AI-simulated reviewers)

Correction note (provenance, stated as found):
- Amendment 8, item 5 was edited in place on 2026-10-10 after its first commit: the committed text (17c3580) began
  "The brief quoted a crude cohort-2 contrast ..."; it was changed to "A planning note quoted ...". The original wording is
  restored here for the record: "5. The brief quoted a crude cohort-2 contrast of 62.8% vs 76.4%; the data give 62.8%
  (users) vs 69.4% (non-users). The data values are reported." Amendment 10's statement that the original text is unchanged
  applies to the plan above section 8 only. No amendment is edited in place from now on.
- Amendments 9 and 10 first appear in the repository in commit 5e25e98 (2026-10-11 06:49 KST). The dates written in their
  headings (2026-10-10 evening; 2026-10-11) rest on run_log.txt and file times, not on a commit. This amendment is committed
  before the analyses it announces are run.

Amendments (all post hoc):
1. Terminology: the primary population is called "workers with a disability grade (grades 1-14)", an overlap (positivity)
   restriction chosen after the first analysis (amendment 9.1), not an eligibility definition.
2. Heterogeneity p-values: the plan specified a two-sided BLP test (section 4.3); version 2 switched to one-sided p for the
   BLP slope, AUTOC and TOC. Both are now reported for the BLP slope.
3. Added analyses: (a) inverse-variance pooled estimate and TOST for the grades 1-12 sensitivity population; (b) a
   balance-enforcing reweighting sensitivity analysis (entropy-balancing weights on the Table-1 indicators combined with the
   stacked outcome models); (c) job attachment measured as separation from the injury employer dated before the April-2018
   extraction (cohort 2) as the main-text version of L, including the original-employer outcome, with the share of
   separations that predate the extraction; (d) seed sensitivity of both transport directions (8 forest seeds) and a BLP
   slope adjusted for age group; (e) the illustrative policy tree's value relative to random allocation of the same share
   (nested cross-fitting and cohort 3); (f) a reduced but faithful simulation check of the within-cohort test with the
   analysed procedure (100 splits, 1,000 trees, full nuisance learners; 20 null and 20 non-null replicates at SD 10 pp).


## 12. Amendments (dated 2026-10-15; post hoc, after an internal consistency audit of data, code, text, tables, figures and references)

Nothing above this heading was edited. Items 1-3 change code and were followed by a full re-run of `src/run_analysis.py`
(2026-10-15; run_log.txt); every earlier output was reproduced except those named in items 1-2.

1. Correction, L in cohort 3. The text, the code comment and amendment 11.3(c) said that separation from the injury
   employer is dated for everyone only in cohort 2. This was wrong: in the cohort-3 wave-1 questionnaire (section F) the
   item "ever left?" (F001001) is asked only of workers back with the injury employer or business, and everyone else who
   left (new-business self-employed, re-employed, unpaid family workers, unemployed, not in the labour force) is routed
   directly to the date items F001002/F001003. `vr_data.py` now sets, for cohort 3, L_left = (F001001 = 1 or a separation
   date is reported) and L_left_pre = separation dated before the April-2023 extraction. Added: the cohort-3 sensitivity row
   "+ left injury employer before April 2023" (now the main-text L in cohort 3, as the April-2018 version is in cohort 2),
   the cohort-3 original-employer outcome with dated L, separation-dating shares for cohort 3, and the pooled L-adjusted
   estimate from the dated versions of both cohorts (previously cohort 2 dated + cohort 3 wave-1 status). The wave-1
   version ("not with the injury employer at wave 1") stays a sensitivity row in both cohorts and remains the OVB benchmark.
2. Correction, weighted share of service users (section 5): computed among all wave-1 participants with the wave-1
   cross-sectional weights; it had been computed among wave-2 respondents (kept as `pct_users_weighted_outcome_pop`).
3. Added descriptive outputs (no new estimands): covariate missingness among workers with a disability grade; prevalence of
   recalled pre-injury poor health among workers with a grade (cross-cohort comparability caveat of the transport test);
   the number of binary covariate indicators per balance table; persons in suppressed propensity-histogram bins (sums of
   at least 5 only).
4. Planned analyses not carried into version 3 (post hoc disclosure; none is re-estimated):
   (a) secondary outcomes (b) sustained employment at waves 2-5 and (c) number of employed waves, cohort 2 (section 2):
   estimated in version 1 (all workers, DoubleML LightGBM: -5.3 pp (-16.4, 5.7) and -0.01 waves (-0.33, 0.30);
   archive_v1/tables/table2_ate.csv) and replaced in version 3 by the IPCW dynamic profile, waves 1-5 (Supplement Table S9);
   the unused variable y_sustained was removed from `vr_data.py`;
   (b) S5 negative control "pre-injury chronic disease" (cohort 3): version 1 gave 2.8 pp (-1.6, 7.2)
   (archive_v1/manuscript_v1.md); not re-estimated; log pre-injury wage is kept as a placebo outcome;
   (c) S4 E-values (version 1: 1.20 for the point estimate, 1.00 for the confidence limit) and the S3 robustness values
   RV/RVa (version 1: 1.3%), replaced by the confounding strength needed for the upper bound to reach +5 pp; the unused
   function evalue_rr was removed from `vr_methods.py`;
   (d) cohort-1 modifier GATEs (section 4.5) and the cohort-1 sensitivity subset (amendment 8.4) were not run in
   version 3; cohort 1 reports ATE and ATT only (unweighted, workers with a disability grade).
5. Version-3 settings recorded (no new analyses): (a) sensitivity refits use 3 cross-fitting repetitions (amendment 8.2
   recorded 5 for version 1); (b) the DoubleML IRM check uses 5 repeated sample splits (section 4.1: 10); (c) the RATE/AUTOC
   bootstrap uses 200 resamples per main/auxiliary split in the within-cohort tests (section 4.3: 500), 500 in the
   transport test and 50 in the faithful simulation check (`vr_sim_check.py`), which also uses the cohort-2/3 harmonised
   design matrix of `vr_sim.py` (one extra all-zero column); (d) survey-weighted SEs use the released cohort-3 strata
   (design-based); cohort-2 strata and clusters are not released, so cohort-2 SEs ignore them (section 5 said ignore).
6. Terminology: "Table-1 indicators" (amendment 11.3(b) and earlier drafts) means the binary indicators of every category
   of the adjustment-set covariates built by `vr_methods.indicator_frame` (Supplement Table S4), not the rows of Table 1.
   The manuscript now says "binary covariate indicators".
7. Documentation only: the docstring of `vr_sim_check.py` now states the two differences of item 5(c) from the analysed
   procedure; supplementary figures are numbered in order of first citation (S1 flow, S2 propensity, S3 estimands,
   S4 modifiers, S5 sensitivity, S6 omitted-variable bias).

### Addendum to amendment 12 (dated 2026-10-17; display numbering only, after the manuscript was condensed to the JKSCI page limit; no analysis, code, output or value changed)

* The manuscript was condensed on 2026-10-16/17 so that the final JKSCI layout fits eight pages (done with generative
  AI; author review pending). Results that left the main text are in the supplement with unchanged values, and the
  displays were renumbered. Table and figure numbers in the amendments above refer to the earlier numbering:
  main Table 1 (characteristics; item 12 of section 9 and item 6 above) is merged into Supplement Table S2; main
  Table 2 (effects) is Table 1; main Table 3 (heterogeneity, transport, prioritisation) is Table 2; Supplement Tables
  S1-S12 keep their numbers. Main Fig. 1(b) (causal diagram) is Supplement Fig. S3, Fig. 1(a) (pipeline) is Fig. S4
  and Fig. 2 (GATES, transported GATES, power) is Fig. S6. The supplementary figures listed in item 7 above are now
  S1 flow, S2 propensity, S5 estimands and dynamic profile, S7 modifiers, S8 sensitivity and S9 omitted-variable bias
  (numbered by first citation in the condensed main text). Algorithm 1 stays in the main text.
* `src/vr_figures.py` still writes the figures under their earlier file names (`fig1_framework`,
  `fig2_heterogeneity_power`, `figS1_flow` ... `figS6_ovb`). The condensed manuscript uses copies redrawn or renamed by
  the paper folder's `05_results/manuscript_build/condense_figures_2026-10-16.py` (outside this repository; same
  aggregated tables; the two schematic panels contain no data). Porting that split to `vr_figures.py` is still open.
* No analysis, model, setting or result changed, and nothing was re-run.

### Addendum (dated 2026-10-17; documentation only, nothing re-run; consistency audit of the condensed text, fix:KSCI_P2)

Nothing above this heading was edited. No analysis, model, setting, output or value changed.

1. Reference week of the outcome. The economic-activity items behind Y (employment at wave 2) are answered as of the
   interview by workers still in their previous job (cohort-3 item D**001000 asks whether the respondent is currently
   still in the previous job) and otherwise for "last week". In cohort 2, "last week" is the week before the interview
   (2019 cohort-2 user guide, p. 94: 조사시점을 기준으로 직전 1주); in the cohort-3 wave-2 (2024) integrated
   questionnaire it is the week containing 1 August (pp. 5 and 54: 매년 8월 1일을 포함한 주간), while the fieldwork ran
   from 21 August to 19 November 2024 (cohort-3 user guide, printed p. 5). For cohort-3 workers who answer the "last
   week" items the outcome therefore refers to about 19-31 months after care closure. Aggregate check (made by the audit
   verifier of finding data-code-01 from the raw cohort-3 long file; graded analysis population of cohort 3, n = 3,016): 1,575 workers (52.2%) answered the "last week" item D001001 at wave 2, 58.6% of
   users and 50.2% of non-users. The change is reported in the Supplement Table S2 note and in the Limitations (VI.3); the
   outcome window in III.2 now reads "about 19-34 months after care closure". Not a re-analysis; the shares above were
   computed once for this note and are not manuscript numbers.
2. Figure code. The open item of the addendum above (porting the condensed figure split to `src/vr_figures.py`) is
   closed: `vr_figures.py` (version 3) now contains `figS3_dag()` and `figS4_pipeline()`, copied from the paper folder's
   `05_results/manuscript_build/condense_figures_2026-10-16.py` (drawings unchanged), `fig1_framework()` is removed, and
   the other functions and files are renamed (`fig2_heterogeneity_power` -> `figS6_gates_power`,
   `figS3_estimands_dynamic` -> `figS5_estimands_dynamic`, `figS4_modifiers` -> `figS7_modifiers`, `figS5_sensitivity`
   -> `figS8_sensitivity`, `figS6_ovb` -> `figS9_ovb`). Run on a copy of the saved aggregated tables, the module writes
   nine PNG files byte-identical (md5) to those used by the manuscript; the PDFs differ only in their CreationDate. The
   embedded module of the Colab notebook (both copies) is byte-identical to `src/vr_figures.py`. Code port only; nothing
   was re-run and no figure file was replaced.
3. Since version 3 (commit 5e25e98) the causal forests (`vr_methods.make_cf`) use a light LightGBM outcome model and a
   200-tree random-forest treatment model as internal nuisances, with 3-fold cross-fitting in the within-cohort (CDDF)
   forests and 5-fold in the transport forests (section 4.3 specified LightGBM nuisances with cv = 5); not recorded in
   amendments 9-12. The within-cohort forests have 1,000 trees per split and the transport forests 2,000 trees
   (`TREES_CDDF`, `TREES_FULL` in `run_analysis.py`).

### Addendum (dated 2026-10-17; documentation only, nothing re-run; second consistency sweep)

Nothing above this heading was edited. No analysis, model, setting, output or value changed.

1. Since version 3 (commit 5e25e98) the DoubleML IRM check (ATE, ATT), the omitted-variable-bias bounds and grid, the
   confounding strength k* and all benchmarks, including job attachment L (wave 1), use the random-forest learner of
   section 4.1 (the planned alternative) instead of the planned primary LightGBM learner (`run_analysis.py`, section 3);
   version 1 ran both learners. Not recorded in amendments 9-12. The supplement already states that DoubleML uses random
   forests (Covariates paragraph; Table S7 title); its section S1 now also lists this deviation.

### Addendum (dated 2026-10-17; documentation only, nothing re-run; extraction date of the cohort-2 wave-1 flags, fix:extraction-date)

Nothing above this heading was edited. No analysis, model, setting, output or value changed. Added by generative AI
(Anthropic Claude Opus 5.5, claude-opus-5-5) for review by the authors.

1. The table at the top of this plan says that the cohort-2 wave-1 flag is "most plausibly" the April-2018 extraction
   and that the 2018 guide is unreadable, and item 2 of the design consequences says that cohort-2 timing "rests on the
   inference" that the wave-1 flag is the 2018.4 extraction. The 2018 cohort-2 wave-1 user guide (text layer not
   extractable; read on rendered pages) prints "자료 추출 기준 시점: 2018. 4." for the disability-grade variables
   (disa2, disa6, disa15; PDF p. 62, printed p. 52) and for the rehabilitation-service flag (service, with jobservice
   and socservice; PDF p. 65, printed p. 55). The April-2018 extraction date of the wave-1 grade and service flags is
   therefore documented, not inferred; the later waves were re-extracted each November (2019-2022 guides). The timing
   assumption of item 2 holds as documented for both cohorts, and the dated version of L (separation before April 2018)
   uses the documented date.
2. The manuscript (III.2 and VI.3) and the Supplement Table S6 row label no longer call the date inferred, and the
   comment on `EXTRACT_FRAME` in `src/vr_data.py` (and in the embedded module of the Colab notebook) now names the 2018
   and 2023 user guides. Comment change only; `EXTRACT_FRAME` itself is unchanged.

### Addendum (dated 2026-11-15; documentation only; display change of 2026-10-19 and the first revision)

Nothing above this heading was edited. This addendum records two earlier changes; no new analysis was run for it.
Written by generative AI (Anthropic Claude Fable 5.2, claude-fable-5-2; checked, completed and committed with
Anthropic Claude Opus 5.5, claude-opus-5-5) for review by the authors. It is not a numbered amendment section: the
first-revision analyses were not planned, and Supplement S1 of the revised manuscript, which was finalised before this
addendum was written, refers to the repository README for them (they are described there in Pipeline, item 8).

1. Display change of 2026-10-19 (before the first submission; no analysis; not recorded here until now). The table of
   effects ("Table 1" in the addendum to amendment 12) became main-text Fig. 1, a plot of its ten rows (26 estimates
   with 95% and 90% confidence intervals); its values are in rows 1-10 of Supplement Table S6, its TOST p-values in
   rows 6-8 and in the ATE row below row 10, and its definitions and list of post hoc analyses in the note of that
   table. The heterogeneity, transport and prioritisation table ("Table 2" there) became Table 1. Fig. 1 was drawn on
   2026-10-19 from the key-number table (`tables/key_numbers.csv`) by the paper folder's
   `05_results/manuscript_build/make_main_fig1.py`; `src/vr_fig1_effects.py`, added with this addendum, is a port of
   that script (drawing unchanged; byte-identical PNG, README Notes). The "Main Fig. 1(b)" and "Fig. 1(a)" of the
   addendum to amendment 12 remain Supplement Figs. S3 and S4. The docstring of the unchanged `src/vr_figures.py`
   still says that the main text has no figure, which held only from the condensation of 2026-10-16/17 to 2026-10-19.
2. First-revision analyses (2026-11-13; in response to the reviewers; post hoc and exploratory; outside the plan written
   before outcome modelling and its amendments; written and run by generative AI, Anthropic Claude Opus 5.5,
   claude-opus-5-5, while it drafted the revision). Three scripts, all on workers with a disability grade and a wave-2
   outcome in cohorts 2 and 3 (n = 2,383 and 3,016), import the unchanged modules and write aggregates only, to
   `OUT_DIR/revision_r1/`; the outputs used are kept with the work files of the revision, outside the `05_results/` of
   section 7, and the scripts run on 2026-11-13 differ from the committed ones only in the import path, the default of
   `DATA_ROOT`, the output folder and the docstrings.
   (a) `src/revision_r1_rules.py` recomputes the primary AIPW scores and both transported forests as `run_analysis.py`
       does (seed 20261010, stacked learners, 10 x 5-fold cross-fitting, 2,000 trees, cv = 5); it logs the slopes of
       the main analysis, 0.436 and 2.308, printed as 0.44 and 2.31 in Table 1. In each target cohort it compares the
       forest with six simpler rankings (age group; aged 60 or older; source-cohort age-group effects; disability
       grade; a linear model of the six planned modifiers; the forest within age groups) by tie-averaged AUTOC with 500
       bootstrap resamples shared by all rankings, and adds BLP slopes of two rankings, the Spearman correlation of the
       forest's predictions with age group and a profile of the forest's top 20% (age, grade, occupation at injury from
       the wave-1 items C003002 and C003004, employment status, industry, firm size, care duration, injury type and
       current service use). Reported: Table 3, both abstracts, Sections IV.3, V.3, VI.1, VI.2 and VII, Supplement S1;
       not reported, e.g.: the rankings' TOC(10%) and TOC(20%), the R-squared values of the forest's predictions on age
       group and on the six modifiers, some profile rows. The forest row of Table 3 uses the tie-averaged curve and
       z = 1.96 and agrees with Table 1 to the printed digits (2.4 (-1.8, 6.5) and 8.5 (3.4, 13.7)); the BLP slopes
       agree with those of the main analysis to 15 significant digits. The script was run twice on 2026-11-13; the
       outputs of the first run were not used (they are kept with the work files of the revision): the second run
       corrected the design matrix of the linear model (work record) and merged the profile rows "temporary" and
       "self-employed", one of which had a cell of 1-4 workers.
   (b) `src/revision_r1_outcome_measure.py` tabulates, by cohort and service use, workers still in their wave-1 job
       (D001000), workers answering the "last week" item (D001001) and employment at wave 2: Table 2, Section VI.3.
   (c) `src/revision_r1_components_by_grade.py` tabulates users, service components, training among non-users and
       employment at wave 2 by cohort and grade group (1-12, 13-14); only the users' training shares are reported:
       Table 2, Section III.3.
   Scripts (b) and (c) fit no model and use no seed. Multiplicity (Supplement S1): the comparisons of (a) are
   uncorrected and additional to the four calibration and twelve modifier tests of amendment 10.5; S1 lists the
   one-sided p for AUTOC > 0 of the forest and the six rankings in the planned direction. Small cells (section 4.3):
   the scripts do not apply the suppression of `vr_report.py`; the profile of (a) has no cell of 1-4 workers; the
   output of (c), file and console, has two, of which the manuscript reports one, as "fewer than 5 users", with the
   share next to it given as a range (18-20%). Other numbers that the revision added to the main text come from the
   main analysis (`tables/key_numbers.csv`), read directly or derived (for example late users among non-users and the
   shares of users and of the survey weight held by workers with a grade), or from the PSWCI user guides and
   questionnaires, not from the scripts.
3. Not re-run. Manuscript VI.3: "the transport test was not rerun without them" (late users). The main pipeline was not
   re-run (last run 2026-10-15) and no earlier output changed; Fig. 1 is the file of the first submission. In git,
   commit e77a25a (2026-11-14) added the three scripts and changed the README; the pipeline modules and the notebook
   are as in commit f548441, whose only code change after tag v1.0.1 is the `EXTRACT_FRAME` comment recorded above.
   The three scripts were run from the repository as a check on 2026-11-14 (message of commit e77a25a) and again on
   2026-11-15, after their docstrings had been corrected without a change of code: five of the seven CSV files were
   byte-identical to those of 2026-11-13, and a few cells of the other two differed by at most about 1e-15
   (floating-point noise). This state was tagged v1.1.0.
4. Revised manuscript: Fig. 1 and Table 1 as in item 1, new Tables 2 (differences between the cohorts) and 3 (item
   2(a)), Algorithm 1. Supplement Tables S1-S12 and Figs. S1-S9 keep their numbers and values; the revision changed
   the supplement's title, opening paragraph and section S1, the notes of Tables S2 and S10 and the labels of the two
   transport rows of Table S12. Limitations moved from VI.3 to VI.4, after a new VI.3 (threats to the transport
   interpretation); Table 2 gives the "last week" shares that the consistency-audit addendum of 2026-10-17 called "not
   manuscript numbers". Title: "Forward Transport Not Established: Cross-Cohort Evaluation of Machine-Learned
   Vocational-Rehabilitation Targeting in Two Korean Workers' Compensation Panels"; when first submitted: "Do
   Machine-Learned Targeting Rules Transport? Cross-Cohort Evaluation of Vocational-Rehabilitation Targeting in Two
   Korean Workers' Compensation Panels". The plan has working titles only (amendment 8.7).
5. Supplement S1 of the revised manuscript and the README (Pipeline) describe the first revision. S1 says "described in
   the repository README, not a numbered section of the plan"; this addendum was added afterwards.
