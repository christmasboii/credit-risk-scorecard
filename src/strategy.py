"""Approval cut-off strategy on the holdout: approval rate vs bad rate vs loss.

Assumptions (also in README): EAD = AMT_CREDIT, LGD = 0.45, expected loss = PD x LGD x EAD.
"Realised loss" uses the actual TARGET of the holdout applicants instead of the predicted PD.
"""
import json

import numpy as np
import pandas as pd

from src.config import DATA_DIR, FEATURES_PATH, ID, LGD, REPORTS_DIR, TARGET


def cutoff_table(d: pd.DataFrame, score_col: str, pd_col: str, rates=None) -> pd.DataFrame:
    """Approve the best-scoring `rate` share of applicants (higher score = safer)."""
    rates = rates if rates is not None else np.round(np.arange(0.50, 1.0001, 0.05), 2)
    d = d.sort_values(score_col, ascending=False).reset_index(drop=True)
    total_bad_loss = (d[TARGET] * LGD * d["AMT_CREDIT"]).sum()
    rows = []
    for r in rates:
        k = int(round(r * len(d)))
        a = d.iloc[:k]
        rows.append({
            "approval_rate": r,
            "cutoff": a[score_col].iloc[-1],
            "n_approved": k,
            "bad_rate_approved": a[TARGET].mean(),
            "bads_rejected_share": 1 - a[TARGET].sum() / d[TARGET].sum(),
            "expected_loss_mn": (a[pd_col] * LGD * a["AMT_CREDIT"]).sum() / 1e6,
            "realised_loss_mn": (a[TARGET] * LGD * a["AMT_CREDIT"]).sum() / 1e6,
            "loss_avoided_share": 1 - (a[TARGET] * LGD * a["AMT_CREDIT"]).sum() / total_bad_loss,
            "approved_volume_mn": a["AMT_CREDIT"].sum() / 1e6,
        })
    return pd.DataFrame(rows)


def main() -> None:
    sc = pd.read_parquet(DATA_DIR / "preds_scorecard.parquet")
    lg = pd.read_parquet(DATA_DIR / "preds_lgbm.parquet")
    amt = pd.read_parquet(FEATURES_PATH, columns=[ID, "AMT_CREDIT", "CODE_GENDER"])
    d = sc.merge(lg, on=ID).merge(amt, on=ID)
    d["score_lgbm"] = -d["pd_lgbm"]  # rank-only score for the challenger

    t_sc = cutoff_table(d, "score", "pd_scorecard")
    t_lg = cutoff_table(d, "score_lgbm", "pd_lgbm").drop(columns=["cutoff"])
    t_sc.round(4).to_csv(REPORTS_DIR / "cutoff_strategy_scorecard.csv", index=False)
    t_lg.round(4).to_csv(REPORTS_DIR / "cutoff_strategy_lgbm.csv", index=False)

    base_bad = d[TARGET].mean()
    at = lambda t, r: t.loc[np.isclose(t.approval_rate, r)].iloc[0]  # noqa: E731
    summary = {
        "holdout_bad_rate_all": round(base_bad, 4),
        "currency_note": "amounts are in the dataset's currency units (not stated by Home Credit)",
        "lgd": LGD,
        "at_80pct_approval": {
            "scorecard": at(t_sc, 0.80)[["cutoff", "bad_rate_approved", "bads_rejected_share",
                                         "loss_avoided_share", "realised_loss_mn"]].round(4).to_dict(),
            "lgbm": at(t_lg, 0.80)[["bad_rate_approved", "bads_rejected_share",
                                    "loss_avoided_share", "realised_loss_mn"]].round(4).to_dict(),
        },
    }
    # fairness check: gender is not a model input, but outcomes are still monitored by gender
    cut = at(t_sc, 0.80)["cutoff"]
    fair = (d.assign(approved=d["score"] >= cut).groupby("CODE_GENDER")
            .agg(n=(ID, "size"), actual_bad_rate=(TARGET, "mean"), approval_rate=("approved", "mean")))
    fair["approved_bad_rate"] = d[d["score"] >= cut].groupby("CODE_GENDER")[TARGET].mean()
    fair.round(4).to_csv(REPORTS_DIR / "fairness_by_gender_80pct.csv")
    summary["fairness_by_gender_80pct"] = fair.round(4).to_dict(orient="index")
    (REPORTS_DIR / "strategy_summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(t_sc.round(4).to_string(index=False))
    print(json.dumps(summary, indent=2, default=float))


if __name__ == "__main__":
    main()
