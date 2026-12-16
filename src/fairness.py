"""Fairness audit at the profit-maximising scorecard cut-off, and one mitigation experiment.

Gender and age are used here only to audit outcomes, never as model inputs (gender is excluded from
both models; age was dropped from the scorecard by the sign check, but LightGBM still uses it).
Metrics per group:
- approval rate (demographic parity) and disparity ratio = group rate / best group rate (4/5ths rule: >= 0.8)
- approval rate among applicants who repaid (equal opportunity / true-positive rate for 'good')
- decline rate among applicants who defaulted
Mitigation tried: retrain LightGBM without age and age-proxy features and re-measure the age gap.
"""
import json

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.challenger import PARAMS, prep
from src.config import DATA_DIR, FEATURES_PATH, ID, PROTECTED, REPORTS_DIR, TARGET

AGE_FEATURES = ["DAYS_BIRTH", "AGE_YEARS", "EMPLOYED_TO_AGE", "DAYS_EMPLOYED", "YEARS_EMPLOYED", "FLAG_NOT_EMPLOYED",
                "OWN_CAR_AGE", "DAYS_ID_PUBLISH", "DAYS_REGISTRATION"]


def group_table(d: pd.DataFrame, group: str, approved: str) -> pd.DataFrame:
    g = d.groupby(group, observed=True)
    t = pd.DataFrame({
        "n": g.size(),
        "default_rate": g[TARGET].mean(),
        "approval_rate": g[approved].mean(),
        "approval_rate_repaid": d[d[TARGET] == 0].groupby(group, observed=True)[approved].mean(),
        "decline_rate_defaulted": 1 - d[d[TARGET] == 1].groupby(group, observed=True)[approved].mean(),
    })
    t["disparity_ratio"] = t.approval_rate / t.approval_rate.max()
    t["equal_opp_ratio"] = t.approval_rate_repaid / t.approval_rate_repaid.max()
    return t.round(4)


def lgbm_fit_predict(train, test, feats, n_estimators):
    Xtr, Xte = prep(train, feats), prep(test, feats)
    for c in Xtr.select_dtypes("category").columns:
        Xte[c] = pd.Categorical(Xte[c], categories=Xtr[c].cat.categories)
    m = lgb.LGBMClassifier(**{**PARAMS, "n_estimators": n_estimators}).fit(Xtr, train[TARGET])
    return m.predict_proba(Xte)[:, 1]


def main() -> None:
    prof = json.loads((REPORTS_DIR / "profit_summary.json").read_text())
    cut = prof["scorecard_margin_0.10"]["best_cutoff"]
    rate = prof["lgbm_margin_0.10"]["best_approval_rate"]
    df = pd.read_parquet(FEATURES_PATH)
    split = pd.read_parquet(DATA_DIR / "split.parquet")
    df = df.merge(split, on=ID)
    sc = pd.read_parquet(DATA_DIR / "preds_scorecard.parquet")
    lg = pd.read_parquet(DATA_DIR / "preds_lgbm.parquet")
    test = df[df.split == "test"].merge(sc[[ID, "score"]], on=ID).merge(lg, on=ID)
    test["age_band"] = pd.cut(test.AGE_YEARS, [0, 30, 40, 50, 60, 120], labels=["<30", "30-39", "40-49", "50-59", "60+"])
    test["approved_scorecard"] = test.score >= cut
    thr = test.pd_lgbm.quantile(rate)
    test["approved_lgbm"] = test.pd_lgbm <= thr

    out = {"policy": f"scorecard cut-off {cut:.0f} pts / LightGBM top {rate:.1%} (profit-maximising at 10% margin)"}
    tables = []
    for model in ["scorecard", "lgbm"]:
        for grp in ["CODE_GENDER", "age_band"]:
            t = group_table(test[test.CODE_GENDER != "XNA"], grp, f"approved_{model}")
            tables.append(t.reset_index().rename(columns={grp: "group"}).assign(model=model, attribute=grp))
            out[f"{model}_{grp}_min_disparity_ratio"] = float(t.disparity_ratio.min())
            out[f"{model}_{grp}_min_equal_opp_ratio"] = float(t.equal_opp_ratio.min())

    # ---- mitigation: LightGBM without age and age proxies (same approval rate) ----
    lgm = json.loads((REPORTS_DIR / "lgbm_metrics.json").read_text())
    n_est = int(lgm["mean_best_iteration"])
    train = df[df.split == "train"]
    base_feats = [c for c in df.columns if c not in (ID, TARGET, "split", *PROTECTED)]
    no_age = [c for c in base_feats if c not in AGE_FEATURES]
    p_base = lgbm_fit_predict(train, test, base_feats, n_est)
    p_noage = lgbm_fit_predict(train, test, no_age, n_est)
    for name, p in [("lgbm_single", p_base), ("lgbm_no_age", p_noage)]:
        test[f"approved_{name}"] = p <= np.quantile(p, rate)
        t = group_table(test[test.CODE_GENDER != "XNA"], "age_band", f"approved_{name}")
        tables.append(t.reset_index().rename(columns={"age_band": "group"}).assign(model=name, attribute="age_band"))
        out[f"{name}_auc"] = round(roc_auc_score(test[TARGET], p), 4)
        out[f"{name}_age_min_disparity_ratio"] = float(t.disparity_ratio.min())
        out[f"{name}_age_min_equal_opp_ratio"] = float(t.equal_opp_ratio.min())
        out[f"{name}_bad_rate_approved"] = round(float(test.loc[test[f"approved_{name}"], TARGET].mean()), 4)
    out["removed_features"] = AGE_FEATURES
    pd.concat(tables).to_csv(REPORTS_DIR / "fairness_audit.csv", index=False)
    (REPORTS_DIR / "fairness_summary.json").write_text(json.dumps(out, indent=2))
    print(pd.concat(tables).to_string(index=False))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
