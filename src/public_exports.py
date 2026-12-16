"""Aggregated, shareable exports for the dashboard (no applicant-level rows).

The Kaggle competition data must not be redistributed, so the public dashboard runs on grids:
counts of applicants, defaulters and credit amounts per score point (scorecard) and per
1/1000 PD quantile (LightGBM). ROC curves and cut-off tables computed from these grids match the
row-level numbers up to the grid resolution. Run after src.exports: python -m src.public_exports
"""
import numpy as np
import pandas as pd

from src.config import EXPORTS_DIR, LGD

OUT = EXPORTS_DIR / "public"


def grid(fact: pd.DataFrame, key: pd.Series) -> pd.DataFrame:
    f = fact.assign(key=key, bad_credit=fact.AMT_CREDIT * fact.defaulted)
    return f.groupby("key").agg(n=("defaulted", "size"), bads=("defaulted", "sum"), credit=("AMT_CREDIT", "sum"),
                                bad_credit=("bad_credit", "sum"), pd_scorecard=("pd_scorecard", "mean"),
                                pd_lgbm=("pd_lgbm", "mean")).reset_index()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    fact = pd.read_csv(EXPORTS_DIR / "fact_applications.csv")
    # scorecard: one row per score point, safest first
    sc = grid(fact, fact.score.round()).rename(columns={"key": "score"}).sort_values("score", ascending=False)
    sc.to_csv(OUT / "scorecard_grid.csv", index=False)
    # LightGBM: 1,000 equal-count PD bins, safest first
    rank = fact.pd_lgbm.rank(method="first")
    lg = grid(fact, np.ceil(rank / len(fact) * 1000).astype(int)).rename(columns={"key": "pd_bin"})
    lg.sort_values("pd_bin").to_csv(OUT / "lgbm_grid.csv", index=False)
    band = fact.groupby("score_band_id").agg(n=("defaulted", "size"), bad_rate=("defaulted", "mean")).reset_index()
    band.to_csv(OUT / "score_band_summary.csv", index=False)
    loss = (fact.defaulted * LGD * fact.AMT_CREDIT).sum()
    print(f"grids written: scorecard {len(sc)} rows, lgbm {len(lg)} rows; total loss {loss / 1e6:,.1f}M")


if __name__ == "__main__":
    main()
