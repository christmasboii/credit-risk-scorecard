"""Population stability (PSI) monitoring for the scorecard.

Development sample = the training split. Compared against:
- the holdout (same period, random split: should be stable, a sanity check)
- Kaggle's application_test: 48,744 separate applicants with no labels, i.e. what production looks like.
PSI = sum((a - e) * ln(a / e)) over bins. Rule of thumb: < 0.10 stable, 0.10-0.25 watch, > 0.25 act.
Score PSI uses 10 bins cut on development deciles; feature PSI uses each feature's WoE bins.
"""
import json
import pickle

import numpy as np
import pandas as pd

from src.config import DATA_DIR, FEATURES_PATH, ID, MODELS_DIR, REPORTS_DIR
from src.scorecard import score_from_logodds_bad
from src.woe import transform_all


def psi(expected: pd.Series, actual: pd.Series) -> float:
    e = expected.value_counts(normalize=True)
    a = actual.value_counts(normalize=True).reindex(e.index).fillna(0)
    e, a = e.clip(lower=1e-4), a.clip(lower=1e-4)
    return float(((a - e) * np.log(a / e)).sum())


def status(v: float) -> str:
    return "stable" if v < 0.10 else ("watch" if v < 0.25 else "act")


def main() -> None:
    m = pickle.loads((MODELS_DIR / "scorecard.pkl").read_bytes())
    bins, feats, lr = m["binnings"], m["features"], m["lr"]
    df = pd.read_parquet(FEATURES_PATH).merge(pd.read_parquet(DATA_DIR / "split.parquet"), on=ID)
    batches = {"development": df[df.split == "train"], "holdout": df[df.split == "test"],
               "kaggle_application_test": pd.read_parquet(FEATURES_PATH.with_name("features_test.parquet"))}
    scores = {k: pd.Series(score_from_logodds_bad(lr.decision_function(transform_all(v, bins)[feats])))
              for k, v in batches.items()}
    edges = np.unique(np.quantile(scores["development"], np.linspace(0, 1, 11)))
    edges[0], edges[-1] = -np.inf, np.inf
    sb = {k: pd.cut(v, edges) for k, v in scores.items()}
    out = {"score": {}, "features": {}}
    for k in ["holdout", "kaggle_application_test"]:
        out["score"][k] = {"psi": round(psi(sb["development"], sb[k]), 4), "mean_score": round(float(scores[k].mean()), 1)}
    out["score"]["development_mean_score"] = round(float(scores["development"].mean()), 1)
    rows = []
    for f in feats:
        dev_bins = bins[f].assign(batches["development"][f])
        for k in ["holdout", "kaggle_application_test"]:
            rows.append({"feature": f, "batch": k, "psi": psi(dev_bins, bins[f].assign(batches[k][f]))})
    fp = pd.DataFrame(rows).pivot(index="feature", columns="batch", values="psi").sort_values(
        "kaggle_application_test", ascending=False).round(4)
    fp["status"] = fp["kaggle_application_test"].map(status)
    fp.to_csv(REPORTS_DIR / "psi_features.csv")
    out["features"] = {"n_stable": int((fp.status == "stable").sum()), "n_watch": int((fp.status == "watch").sum()),
                       "n_act": int((fp.status == "act").sum()), "top5": fp.head(5)["kaggle_application_test"].to_dict()}
    out["score"]["kaggle_application_test"]["status"] = status(out["score"]["kaggle_application_test"]["psi"])
    dist = pd.DataFrame({k: v.value_counts(normalize=True).sort_index() for k, v in sb.items()})
    dist.index = dist.index.astype(str)
    dist.round(4).to_csv(REPORTS_DIR / "psi_score_distribution.csv", index_label="score_bin")
    (REPORTS_DIR / "psi_summary.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    print(fp.head(10))


if __name__ == "__main__":
    main()
