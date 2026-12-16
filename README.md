# Credit Risk Scorecard: Home Credit Default Risk

> **Business impact (measured on 61,503 held-out applications):** choosing the cut-off by **expected profit**
> instead of a fixed approval rate earns **1,186M vs 1,076M for approving everyone (+10.2%)** at a 10% margin and
> 45% LGD. At 80% approval, the model **avoids 54% of credit losses** and cuts the approved bad rate from 8.1% to 4.3%.
> The probabilities are **calibrated** (ECE 0.005), the score is **stable on a new applicant batch** (PSI 0.005),
> every decline gets **3 plain-English reasons**, and a **fairness audit** by gender and age is part of the pipeline.

This project is an end-to-end retail credit risk model on **307,511 loan applications**. It combines 7 source tables,
about 58M rows of credit bureau, previous loan, instalment, card and POS history. It produces:
- an **interpretable WoE/IV logistic-regression scorecard**, scaled to points,
- a **LightGBM challenger** with SHAP reason codes,
- a **profit-based cut-off strategy**, a **calibration check**, a **fairness audit**, **PSI drift monitoring** and
  **adverse-action (decline) letters**, plus a [model card](MODEL_CARD.md).

**Stack:** DuckDB (SQL feature engineering) · pandas · scikit-learn · LightGBM · SHAP (TreeSHAP) · Gemini (optional, letters) ·
Streamlit + Plotly · Power BI-ready star schema

| Profit & calibration | Fairness audit | Monitoring (PSI) | Decline letters |
|---|---|---|---|
| ![](docs/screenshots/02_profit___calibration.png) | ![](docs/screenshots/03_fairness_audit.png) | ![](docs/screenshots/04_monitoring__psi_.png) | ![](docs/screenshots/05_decline_letters.png) |

## Architecture
```mermaid
flowchart LR
    A[7 Home Credit tables<br/>~58M rows] -->|DuckDB SQL aggregates| B[172 customer features]
    P[Protected attributes<br/>gender, marital status, children] -.excluded from models.-> B
    B --> C[WoE / IV binning<br/>monotonic, from scratch]
    C --> D[Logistic scorecard<br/>sign-consistent, points]
    B --> E[LightGBM challenger<br/>5-fold CV + TreeSHAP]
    D --> F[Calibration<br/>Brier, ECE, isotonic / Platt]
    E --> F
    F --> G[Profit curve<br/>margin vs LGD x EAD]
    G --> H[Cut-off policy]
    H --> I[Fairness audit<br/>gender, age]
    D --> J[PSI monitoring<br/>dev vs holdout vs new batch]
    D --> K[Reason codes<br/>points shortfall]
    K --> L[Decline letters<br/>template + checked LLM rewrite]
    H --> M[Star schema CSVs]
    M --> N[Streamlit / Power BI]
```

## Results (holdout = 61,503 applications never used in training; bad rate 8.07%)

### 1. Discrimination
| Model | Features | 5-fold CV AUC | Holdout AUC | Holdout Gini | Holdout KS |
|---|---|---|---|---|---|
| WoE logistic scorecard | 33 | 0.756 ± 0.004 | **0.762** | 0.524 | 0.390 |
| LightGBM challenger | 172 | 0.785 ± 0.004 | **0.793** | 0.586 | 0.438 |

### 2. Profit-based cut-off (`src/business.py`, evaluated on 30,752 applicants not used for calibration)
Profit per approved loan = margin × EAD if repaid, −LGD × EAD if defaulted. EAD = loan amount, LGD = 45%.
Amounts are in the dataset's (unstated) currency.

| Margin | Model | Profit-max approval rate | Profit at best | Approve everyone | Fixed 80% approval |
|---|---|---|---|---|---|
| 10% | Scorecard (cut-off 529 pts) | 90.2% | 1,162M | 1,076M | 1,132M |
| 10% | **LightGBM** | **90.5%** | **1,186M** | 1,076M | 1,160M |
| 5% | LightGBM | 71.6% | 445M | 227M | 437M |
| 15% | LightGBM | 95.3% | 1,989M | 1,924M | 1,882M |

The best cut-off moves a lot with the margin (72% → 95% approval), so the cut-off should be a business input,
not a fixed 80%. A simple **break-even rule** on calibrated PDs (approve if PD < m / (m + LGD) = 18.2% at a
10% margin) earns 1,180M, within 0.5% of the best cut-off found by search.

### 3. Calibration (`reports/calibration.csv`)
| Model | Brier ↓ | ECE ↓ | Mean predicted PD | Observed bad rate |
|---|---|---|---|---|
| Scorecard | 0.0676 | 0.0049 | 8.10% | 8.07% |
| LightGBM | 0.0656 | 0.0049 | 7.99% | 8.07% |
| LightGBM + Platt | 0.0656 | 0.0054 | 8.18% | 8.07% |
| LightGBM + isotonic | 0.0657 | 0.0040 | 8.18% | 8.07% |

Both models are already well calibrated. Isotonic lowers ECE slightly; Platt does not help; neither improves Brier.

### 4. Approval strategy at fixed rates (`reports/cutoff_strategy_*.csv`)
| Approval rate | Scorecard cut-off | Bad rate of approved | Defaulters declined | Credit loss avoided |
|---|---|---|---|---|
| 100% (approve all) | n/a | 8.07% | 0% | 0% |
| 90% | 530 pts | 5.96% | 33.6% | 28.9% |
| **80%** | **544 pts** | **4.85%** | **51.9%** | **46.3%** |
| 70% | 554 pts | 3.96% | 65.7% | 60.3% |

At 80% approval, ranking by **LightGBM** gives a 4.30% approved bad rate, declines 57.4% of defaulters and avoids
54.0% of loss: realised loss is **14.2% lower** than the scorecard's (572M vs 667M).

### 5. Fairness audit at the profit-max cut-off (`reports/fairness_audit.csv`)
Disparity ratio = a group's approval rate / the most-approved group's rate (the "4/5 rule" flags < 0.8).
Equal-opportunity ratio = the same, among applicants who actually repaid.

| Group | Actual default rate | Scorecard approval | LightGBM approval | Disparity (SC / LGBM) | Equal opp. (SC / LGBM) |
|---|---|---|---|---|---|
| Women | 7.1% | 92.3% | 92.1% | 1.00 / 1.00 | 1.00 / 1.00 |
| Men | 9.9% | 88.1% | 87.4% | 0.95 / 0.95 | 0.97 / 0.96 |
| Age < 30 | 11.6% | 78.2% | 82.3% | **0.80** / 0.85 | 0.83 / 0.88 |
| Age 60+ | 5.0% | 98.4% | 97.3% | 1.00 / 1.00 | 1.00 / 1.00 |

- Gender gaps are small (ratio ≥ 0.95) and in line with real default-rate differences.
- **Under-30s sit right at the 4/5 threshold under the scorecard (0.795).** LightGBM is both more accurate and
  fairer to them (0.847), likely because it uses more behavioural data.
- **Mitigation tried:** retraining LightGBM without age and age-proxy features (9 features: birth date, employment
  length, car age, ID and registration dates) **did not help**: AUC 0.791 → 0.789 and the under-30 ratio got slightly
  worse (0.846 → 0.836). The gap follows a real difference in default rates rather than age being an input.
  The remaining levers are policy ones (for example a manual-review band near the cut-off, or alternative data).
  Recorded in the [model card](MODEL_CARD.md).

### 6. Monitoring: PSI (`src/monitoring.py`)
| Comparison | Score PSI | Status |
|---|---|---|
| Development vs holdout | 0.0001 | stable |
| Development vs new batch (Kaggle `application_test`, 48,744 applicants) | 0.0048 | stable |

Feature PSI: 32 of 33 scorecard features are stable. **`CREDIT_TERM_MONTHS` has PSI 0.74 (act).** The new batch is
99.1% cash loans vs 90.5% in development and has shorter terms (median 16 vs 20 months). The score itself is still
stable, but this would trigger a review of the term bins before using the model on that product mix.

### 7. Adverse-action letters (`src/explain.py`)
For every declined applicant, the 3 reasons are the scorecard features where they lost the most points vs the best
bin. A template letter is always produced. An LLM (Gemini, free tier, cached) rewrites it in plain English; the
rewrite is used only if it passes checks (≤ 110 words, no protected terms such as gender, marital status, age, race,
religion). **40/40 sample rewrites passed.** The external bureau score was the top reason for all 40, as expected
for the strongest feature.

## Problems found and fixed
1. **Gender was driving the model.** In the first LightGBM run, `CODE_GENDER` was the **#2 SHAP driver**, and the
   WoE selection had picked it for the scorecard. Fix: a `PROTECTED` list in `src/config.py` removes it.
   Cost: holdout AUC 0.794 → 0.793 (LightGBM), 0.7635 → 0.7625 (scorecard).
2. **Marital status was in the scorecard too.** A second review found `NAME_FAMILY_STATUS` among the selected
   features. US fair-lending law (ECOA) prohibits using marital status, so it and `CNT_CHILDREN` were added to
   `PROTECTED` and everything was retrained. Holdout AUC changed by less than 0.001.
3. **Scorecard points ran backwards.** 5 of 40 features had positive coefficients on WoE (collinearity), so a riskier
   bin earned *more* points. Fix: `fit_sign_consistent()` drops the worst offender and refits until every
   coefficient has the right sign (6 features removed). Cost: AUC −0.0004.
4. **Recalibration was not needed.** I expected the LightGBM probabilities to need fixing; they did not
   (mean PD 7.99% vs 8.07% observed, ECE 0.005). I report that instead of shipping an unnecessary layer.
5. **Data sentinel.** `DAYS_EMPLOYED = 365243` (about 1,000 years) is a code for pensioners and the unemployed. It is
   turned into a flag plus a missing value so it doesn't distort bins and ratios.
6. **Reason-code bug.** Missing values in nullable integer columns crashed the reason-code lookup; fixed by casting
   per feature before binning.

## How it works
1. **Load** (`src/load.py`): 8 CSVs go into one DuckDB file (2.5 minutes).
2. **SQL features** (`sql/customer_features.sql`): customer-level aggregates per applicant from bureau, previous
   applications, instalments, credit card and POS tables.
3. **pandas features** (`src/features.py`): credit/income, annuity/income, credit/goods, term, EXT_SOURCE mean/min,
   employment-to-age ratio. Also builds the same features for the Kaggle test batch for drift monitoring.
4. **WoE binning, from scratch** (`src/woe.py`): monotonic bins with ≥5% of applicants each; IV ≥ 0.02,
   |r| < 0.7 filter and the sign-consistency refit. **Binning is refit inside every CV fold.**
5. **LightGBM challenger** (`src/challenger.py`): 5-fold stratified CV with early stopping; TreeSHAP reason codes.
6. **Business layer** (`src/business.py`, `src/strategy.py`): calibration and profit curves on a split holdout.
7. **Fairness** (`src/fairness.py`), **monitoring** (`src/monitoring.py`), **letters** (`src/explain.py`).
8. **Exports and dashboard**: a Power BI star schema in `exports/` (fact_applications, dim_customer, fact_reason_codes,
   dim_score_band) is generated locally. Applicant-level files are **not committed** because the Kaggle competition
   data must not be redistributed; `src/public_exports.py` writes aggregated grids (`exports/public/`) that the
   Streamlit app (7 tabs) runs on.

## Run it
```bash
pip install -r requirements.txt
kaggle competitions download -c home-credit-default-risk -p data   # accept the competition rules first; unzip into data/
python run_all.py            # load -> features -> scorecard -> challenger -> strategy -> exports (~35 min)
python -m src.business && python -m src.monitoring && python -m src.fairness && python -m src.public_exports
python -m src.explain        # optional: GEMINI_API_KEY in .env for LLM rewrites; template letters otherwise
streamlit run app/streamlit_app.py
pytest -q
```
The dashboard reads only aggregated files in `exports/` and `reports/` (under 2 MB), so it runs on Streamlit Community
Cloud without the raw data or any API key.

**Data:** [Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk) (Kaggle competition data;
download it yourself after accepting the rules). This repo contains only code, aggregated results and 40 sample
decline letters with model-derived reason codes.

## CV bullets
- Built a credit-risk scorecard and LightGBM challenger on 307K Home Credit applications (SQL features from 7 tables, ~58M rows); holdout AUC 0.76 / 0.79, both calibrated (ECE 0.005).
- Replaced a fixed approval rate with a profit-maximising cut-off (margin vs 45% LGD), lifting expected profit 10% over approve-all while avoiding 54% of credit losses at 80% approval.
- Audited fairness by gender and age (4/5 rule), removed gender and marital status after finding them among model drivers, monitored drift with PSI on a 48K new-applicant batch, and generated 3-reason decline letters with a checked LLM rewrite.

See also [MODEL_CARD.md](MODEL_CARD.md), [CASE_STUDY.md](CASE_STUDY.md) and [INTERVIEW_PREP.md](INTERVIEW_PREP.md).
