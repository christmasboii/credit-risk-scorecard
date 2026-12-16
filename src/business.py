"""Profit-based cut-off and probability calibration, on the holdout.

Calibration: the holdout is split 50/50 (stratified). Calibrators are fit on the first half and every
calibration metric is reported on the second half only. Profit curves use the second half too,
with realised outcomes (actual defaults), so nothing is tuned and evaluated on the same applicants.
"""
import json

import matplotlib
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split

from src.config import DATA_DIR, FEATURES_PATH, ID, LGD, MARGIN, MARGIN_SENSITIVITY, REPORTS_DIR, SEED, TARGET

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def ece(y, p, bins=10) -> float:
    """Expected calibration error with equal-population bins."""
    df = pd.DataFrame({"y": y, "p": p})
    df["b"] = pd.qcut(df.p.rank(method="first"), bins, labels=False)
    g = df.groupby("b").agg(p=("p", "mean"), y=("y", "mean"), n=("y", "size"))
    return float(np.sum(g.n / g.n.sum() * np.abs(g.p - g.y)))


def reliability(y, p, bins=10) -> pd.DataFrame:
    df = pd.DataFrame({"y": y, "p": p})
    df["b"] = pd.qcut(df.p.rank(method="first"), bins, labels=False)
    return df.groupby("b").agg(predicted=("p", "mean"), observed=("y", "mean")).reset_index()


def profit_curve(d: pd.DataFrame, rank_col: str, margin: float, ascending: bool) -> pd.DataFrame:
    d = d.sort_values(rank_col, ascending=ascending).reset_index(drop=True)
    gain = np.where(d[TARGET] == 1, -LGD * d["AMT_CREDIT"], margin * d["AMT_CREDIT"])
    cum = np.cumsum(gain)
    n = len(d)
    rates = np.arange(1, n + 1) / n
    return pd.DataFrame({"approval_rate": rates, "profit": cum, "cutoff_value": d[rank_col].values})


def main() -> None:
    sc = pd.read_parquet(DATA_DIR / "preds_scorecard.parquet")
    lg = pd.read_parquet(DATA_DIR / "preds_lgbm.parquet")
    amt = pd.read_parquet(FEATURES_PATH, columns=[ID, "AMT_CREDIT"])
    d = sc.merge(lg, on=ID).merge(amt, on=ID)
    cal, ev = train_test_split(d, test_size=0.5, stratify=d[TARGET], random_state=SEED)
    ev = ev.copy()

    # ---------------- calibration ----------------
    iso = IsotonicRegression(out_of_bounds="clip").fit(cal.pd_lgbm, cal[TARGET])
    platt = LogisticRegression().fit(np.log(cal[["pd_lgbm"]] / (1 - cal[["pd_lgbm"]])), cal[TARGET])
    ev["pd_lgbm_isotonic"] = iso.predict(ev.pd_lgbm)
    ev["pd_lgbm_platt"] = platt.predict_proba(np.log(ev[["pd_lgbm"]] / (1 - ev[["pd_lgbm"]])))[:, 1]
    rows = []
    for col in ["pd_scorecard", "pd_lgbm", "pd_lgbm_platt", "pd_lgbm_isotonic"]:
        rows.append({"model": col, "brier": brier_score_loss(ev[TARGET], ev[col]), "ece": ece(ev[TARGET], ev[col]),
                     "mean_pd": ev[col].mean(), "observed_bad_rate": ev[TARGET].mean(),
                     "auc": roc_auc_score(ev[TARGET], ev[col])})
    calib = pd.DataFrame(rows).round(5)
    calib.to_csv(REPORTS_DIR / "calibration.csv", index=False)
    fig, ax = plt.subplots(figsize=(6, 5))
    for col, lab in [("pd_scorecard", "Scorecard"), ("pd_lgbm", "LightGBM raw"), ("pd_lgbm_isotonic", "LightGBM isotonic")]:
        r = reliability(ev[TARGET], ev[col])
        ax.plot(r.predicted, r.observed, marker="o", label=lab)
    m = max(ev[["pd_lgbm", "pd_scorecard"]].quantile(0.99).max(), 0.4)
    ax.plot([0, m], [0, m], "k--", lw=1, label="perfect")
    ax.set_xlabel("predicted PD (decile mean)")
    ax.set_ylabel("observed default rate")
    ax.set_title("Reliability (calibration evaluation half of holdout)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "reliability.png", dpi=150)

    # ---------------- profit-based cut-off ----------------
    out = {"assumptions": {"margin_on_good": MARGIN, "lgd": LGD, "ead": "AMT_CREDIT",
                           "breakeven_pd": round(MARGIN / (MARGIN + LGD), 4),
                           "evaluation": f"{len(ev):,} holdout applicants (calibration-evaluation half)"}}
    curves = []
    for margin in MARGIN_SENSITIVITY:
        for name, col, asc in [("scorecard", "score", False), ("lgbm", "pd_lgbm", True)]:
            c = profit_curve(ev, col, margin, asc)
            i = int(c.profit.idxmax())
            p80 = c.profit.iloc[int(0.8 * len(c)) - 1]
            pall = c.profit.iloc[-1]
            key = f"{name}_margin_{margin:.2f}"
            out[key] = {"best_approval_rate": round(float(c.approval_rate[i]), 4),
                        "best_cutoff": float(c.cutoff_value[i]), "profit_best_mn": round(c.profit[i] / 1e6, 2),
                        "profit_approve_all_mn": round(pall / 1e6, 2), "profit_at_80pct_mn": round(p80 / 1e6, 2)}
            curves.append(c.iloc[::50].assign(model=name, margin=margin))
        # decision rule straight from calibrated PD: approve if PD < break-even
        be = margin / (margin + LGD)
        appr = ev[ev.pd_lgbm_isotonic < be]
        prof = np.where(appr[TARGET] == 1, -LGD * appr.AMT_CREDIT, margin * appr.AMT_CREDIT).sum()
        out[f"lgbm_isotonic_breakeven_rule_margin_{margin:.2f}"] = {
            "breakeven_pd": round(be, 4), "approval_rate": round(len(appr) / len(ev), 4), "profit_mn": round(prof / 1e6, 2)}
    pd.concat(curves).to_csv(REPORTS_DIR / "profit_curves.csv", index=False)
    (REPORTS_DIR / "profit_summary.json").write_text(json.dumps(out, indent=2))

    fig, ax = plt.subplots(figsize=(7, 4.5))
    cc = pd.concat(curves)
    for (name, margin), g in cc[cc.margin == MARGIN].groupby(["model", "margin"]):
        ax.plot(g.approval_rate, g.profit / 1e6, label=f"{name}")
    ax.axvline(0.8, ls=":", c="grey")
    ax.set_xlabel("approval rate")
    ax.set_ylabel("realised profit (millions)")
    ax.set_title(f"Profit vs approval rate (margin {MARGIN:.0%}, LGD {LGD:.0%})")
    ax.legend()
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "profit_curve.png", dpi=150)
    ev[[ID, "pd_lgbm_isotonic"]].to_parquet(DATA_DIR / "preds_lgbm_calibrated.parquet", index=False)
    print(calib.to_string(index=False))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
