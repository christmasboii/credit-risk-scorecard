"""Power BI-ready star schema for the holdout applicants (CSV in exports/)."""
import numpy as np
import pandas as pd

from src.config import DATA_DIR, EXPORTS_DIR, FEATURES_PATH, ID, LGD, REPORTS_DIR, TARGET

DIM_COLS = ["CODE_GENDER", "NAME_INCOME_TYPE", "NAME_EDUCATION_TYPE", "NAME_FAMILY_STATUS",
            "NAME_HOUSING_TYPE", "REGION_RATING_CLIENT", "NAME_CONTRACT_TYPE", "AGE_YEARS",
            "AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY"]


def main() -> None:
    sc = pd.read_parquet(DATA_DIR / "preds_scorecard.parquet")
    lg = pd.read_parquet(DATA_DIR / "preds_lgbm.parquet")
    raw = pd.read_parquet(FEATURES_PATH, columns=[ID, *DIM_COLS])
    d = sc.merge(lg, on=ID).merge(raw, on=ID)

    # score bands: 10 equal-population bands on the holdout, band 1 = riskiest
    d["score_band_id"] = pd.qcut(d["score"].rank(method="first"), 10, labels=range(1, 11)).astype(int)
    bands = d.groupby("score_band_id").agg(score_min=("score", "min"), score_max=("score", "max"),
                                           n=(ID, "size"), bad_rate=(TARGET, "mean")).reset_index()
    bands["band_label"] = bands.apply(lambda r: f"B{int(r.score_band_id):02d} ({r.score_min:.0f}-{r.score_max:.0f})", axis=1)

    cut80 = pd.read_csv(REPORTS_DIR / "cutoff_strategy_scorecard.csv")
    cut80 = float(cut80.loc[np.isclose(cut80.approval_rate, 0.80), "cutoff"].iloc[0])

    fact = d[[ID, "score", "score_band_id", "pd_scorecard", "pd_lgbm", TARGET, "AMT_CREDIT", "AMT_ANNUITY"]].copy()
    fact["expected_loss"] = (fact["pd_scorecard"] * LGD * fact["AMT_CREDIT"]).round(2)
    fact["decision_at_80pct"] = np.where(fact["score"] >= cut80, "Approve", "Decline")
    fact = fact.rename(columns={TARGET: "defaulted"})

    dim = d[[ID, *[c for c in DIM_COLS if c not in ("AMT_CREDIT", "AMT_ANNUITY")]]].copy()
    dim["age_band"] = pd.cut(dim["AGE_YEARS"], [0, 25, 35, 45, 55, 65, 120],
                             labels=["<25", "25-34", "35-44", "45-54", "55-64", "65+"]).astype(str)
    dim["income_band"] = pd.qcut(dim["AMT_INCOME_TOTAL"], 5,
                                 labels=["Q1 low", "Q2", "Q3", "Q4", "Q5 high"]).astype(str)
    dim = dim.drop(columns=["AGE_YEARS"])

    reasons = pd.read_parquet(DATA_DIR / "reason_codes.parquet")

    fact.to_csv(EXPORTS_DIR / "fact_applications.csv", index=False)
    dim.to_csv(EXPORTS_DIR / "dim_customer.csv", index=False)
    bands.to_csv(EXPORTS_DIR / "dim_score_band.csv", index=False)
    reasons.to_csv(EXPORTS_DIR / "fact_reason_codes.csv", index=False)
    for name in ["cutoff_strategy_scorecard.csv", "scorecard_points.csv"]:
        pd.read_csv(REPORTS_DIR / name).to_csv(EXPORTS_DIR / name, index=False)
    print(f"exports: fact {len(fact):,}, dim {len(dim):,}, bands {len(bands)}, reasons {len(reasons):,}")


if __name__ == "__main__":
    main()
