# Model card: Home Credit application scorecard and LightGBM challenger

## Intended use
- **Use:** rank new consumer-loan applicants by probability of default (PD) to support approve / decline / review
  decisions and to set a profit-based cut-off. The scorecard is the primary, explainable model; LightGBM is a challenger.
- **Users:** credit risk analysts and credit policy teams.
- **Out of scope:** pricing, credit limits, collections, other countries or products without revalidation. This is a
  portfolio project on public competition data, not a production-approved model.

## Data
- Home Credit Default Risk (Kaggle): 307,511 applications, 7 related tables (~58M rows). Target = payment difficulty
  (defined by Home Credit). Bad rate 8.07%.
- Split: 80% development (5-fold stratified CV), 20% holdout (61,503). The holdout is split again 50/50 for
  calibration vs profit/fairness evaluation.
- Drift reference batch: Kaggle `application_test` (48,744 applicants, no labels).

## Model
| | Scorecard | LightGBM |
|---|---|---|
| Inputs | 33 WoE-binned features | 172 raw features |
| Holdout AUC / KS | 0.762 / 0.390 | 0.793 / 0.438 |
| Brier / ECE | 0.0676 / 0.0049 | 0.0656 / 0.0049 |
| Explanations | points per attribute, 3 reason codes | TreeSHAP top 3 |

Scaling: 600 points at 50:1 odds, 20 points to double the odds. All scorecard coefficients are sign-consistent.

## Excluded attributes
`CODE_GENDER`, `NAME_FAMILY_STATUS`, `CNT_CHILDREN` are excluded from both models (prohibited bases under ECOA and
common fair-lending rules) and used only for auditing. Age is **not** a direct scorecard input (birth date was dropped
by the sign-consistency step), but age-correlated features remain (employment length, registration dates).

## Fairness (profit-max cut-off, 10% margin)
- Gender: approval disparity ratio 0.95 (scorecard and LightGBM); equal-opportunity ratio ≥ 0.96.
- Age: under-30s have disparity ratio **0.795 (scorecard)** and 0.847 (LightGBM) vs the 60+ group; their actual
  default rate is 11.6% vs 5.0%.
- Mitigation tested: removing 9 age and age-proxy features from LightGBM lowered AUC (0.791 → 0.789) and did not
  improve the age ratio (0.846 → 0.836). Not adopted.
- **Recommendation:** prefer the LightGBM ranking where explanations are acceptable to the regulator, or add a
  manual-review band for applicants just below the cut-off, and re-audit each quarter.

## Monitoring
- Score PSI dev vs new batch 0.0048 (stable). Thresholds: < 0.1 stable, 0.1–0.25 watch, > 0.25 act.
- `CREDIT_TERM_MONTHS` PSI 0.74 on the new batch (more cash loans, shorter terms): review term bins before use on
  that product mix.
- Recommended cadence: monthly score and feature PSI, quarterly AUC/KS and calibration once outcomes mature,
  quarterly fairness audit.

## Limitations
- Profit uses assumed margin (10%) and LGD (45%), EAD = loan amount, and ignores funding costs, fees and time value.
- Reject inference is not done: the data contains only applicants who were granted loans, so performance on
  previously rejected applicants is unknown.
- Currency and the exact default definition are not published by Home Credit.
- Decline letters: reasons come from the scorecard, not from the LLM; the LLM only rewrites wording and its output is
  rejected if it mentions protected terms or is too long. A human should review templates before real use.
