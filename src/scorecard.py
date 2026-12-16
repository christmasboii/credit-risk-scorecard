"""WoE/IV logistic-regression scorecard with points scaling."""
import json
import pickle

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split

from src import metrics
from src.config import (
    BASE_ODDS,
    BASE_SCORE,
    DATA_DIR,
    FEATURES_PATH,
    ID,
    MODELS_DIR,
    N_FOLDS,
    PDO,
    PROTECTED,
    REPORTS_DIR,
    SEED,
    TARGET,
    TEST_SIZE,
)
from src.woe import fit_all, transform_all

IV_MIN = 0.02
IV_MAX = 0.8   # anything above this is suspicious (leakage)
CORR_MAX = 0.7
FACTOR = PDO / np.log(2)
OFFSET = BASE_SCORE - FACTOR * np.log(BASE_ODDS)


def split(df: pd.DataFrame):
    tr, te = train_test_split(df, test_size=TEST_SIZE, stratify=df[TARGET], random_state=SEED)
    return tr.reset_index(drop=True), te.reset_index(drop=True)


def select_features(binnings, woe_train: pd.DataFrame) -> tuple[list[str], pd.DataFrame]:
    iv = pd.Series({f: b.iv for f, b in binnings.items()}).sort_values(ascending=False)
    cands = [f for f in iv.index if IV_MIN <= iv[f] <= IV_MAX]
    corr = woe_train[cands].corr().abs()
    kept: list[str] = []
    for f in cands:  # greedy: highest IV first, drop anything too correlated with a kept one
        if all(corr.loc[f, k] < CORR_MAX for k in kept):
            kept.append(f)
    ivt = iv.rename("iv").to_frame()
    ivt["status"] = np.where(ivt.index.isin(kept), "selected",
                     np.where(ivt["iv"] < IV_MIN, "low IV",
                     np.where(ivt["iv"] > IV_MAX, "IV too high", "correlated")))
    return kept, ivt


def fit_lr(X, y):
    return LogisticRegression(max_iter=2000).fit(X, y)


def fit_sign_consistent(W: pd.DataFrame, y, feats: list[str]):
    """Refit until every WoE coefficient is negative.

    With WoE = ln(good/bad), a positive coefficient means a riskier bin earns *more* points, which
    happens when correlated features fight each other. Drop the worst offender and refit.
    """
    feats = list(feats)
    dropped = []
    while True:
        lr = fit_lr(W[feats], y)
        coefs = pd.Series(lr.coef_[0], index=feats)
        if (coefs <= 0).all():
            return lr, feats, dropped
        worst = coefs.idxmax()
        feats.remove(worst)
        dropped.append(worst)


def score_from_logodds_bad(logit_bad: np.ndarray) -> np.ndarray:
    # ln(good/bad) = -logit_bad ; score = offset + factor * ln(good/bad)
    return OFFSET + FACTOR * (-logit_bad)


def points_table(binnings, feats, lr) -> pd.DataFrame:
    n = len(feats)
    b0 = lr.intercept_[0]
    rows = []
    for f, coef in zip(feats, lr.coef_[0]):
        for _, r in binnings[f].table.iterrows():
            pts = -(coef * r["woe"] + b0 / n) * FACTOR + OFFSET / n
            rows.append({"feature": f, "bin": r["bin"], "n": int(r["n"]), "bad_rate": r["bad_rate"],
                         "woe": r["woe"], "coef": coef, "points": round(pts)})
    return pd.DataFrame(rows)


def main() -> None:
    df = pd.read_parquet(FEATURES_PATH)
    feats_all = [c for c in df.columns if c not in (ID, TARGET, *PROTECTED)]
    train, test = split(df)
    pd.concat([train[[ID]].assign(split="train"), test[[ID]].assign(split="test")]).to_parquet(
        DATA_DIR / "split.parquet", index=False)

    # --- cross-validation on the training part: binning refit inside every fold (no leakage)
    skf = StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED)
    cv = []
    for k, (i_tr, i_va) in enumerate(skf.split(train, train[TARGET])):
        a, b = train.iloc[i_tr], train.iloc[i_va]
        bins = fit_all(a, a[TARGET], feats_all)
        wa = transform_all(a, bins)
        sel, _ = select_features(bins, wa)
        lr, sel, _ = fit_sign_consistent(wa, a[TARGET], sel)
        p = lr.predict_proba(transform_all(b, {f: bins[f] for f in sel}))[:, 1]
        m = metrics.summary(b[TARGET], p)
        cv.append(m)
        print(f"fold {k}: AUC {m['auc']:.4f}  Gini {m['gini']:.4f}  KS {m['ks']:.4f}  ({len(sel)} feats)")
    cv = pd.DataFrame(cv)

    # --- final fit on full training part, evaluate once on the holdout
    bins = fit_all(train, train[TARGET], feats_all)
    wtr = transform_all(train, bins)
    sel, ivt = select_features(bins, wtr)
    lr, sel, sign_dropped = fit_sign_consistent(wtr, train[TARGET], sel)
    ivt.loc[sign_dropped, "status"] = "dropped: wrong coefficient sign"
    print("dropped for wrong sign:", sign_dropped)
    wte = transform_all(test, {f: bins[f] for f in sel})
    p_test = lr.predict_proba(wte)[:, 1]
    hold = metrics.summary(test[TARGET], p_test)
    score = score_from_logodds_bad(lr.decision_function(wte))

    pts = points_table(bins, sel, lr)
    pts.to_csv(REPORTS_DIR / "scorecard_points.csv", index=False)
    ivt.to_csv(REPORTS_DIR / "information_value.csv", index_label="feature")
    pd.DataFrame({ID: test[ID], TARGET: test[TARGET], "pd_scorecard": p_test,
                  "score": score.round(0)}).to_parquet(DATA_DIR / "preds_scorecard.parquet", index=False)
    with open(MODELS_DIR / "scorecard.pkl", "wb") as fh:
        pickle.dump({"binnings": {f: bins[f] for f in sel}, "features": sel, "lr": lr}, fh)

    res = {
        "n_train": len(train), "n_test": len(test), "bad_rate_train": float(train[TARGET].mean()),
        "n_candidate_features": len(feats_all), "n_selected": len(sel), "dropped_wrong_sign": sign_dropped,
        "cv_mean": cv.mean().round(4).to_dict(), "cv_std": cv.std().round(4).to_dict(),
        "holdout": {k: round(v, 4) for k, v in hold.items()},
        "score_range_test": [float(score.min()), float(score.max())],
    }
    (REPORTS_DIR / "scorecard_metrics.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
    print("\nTop selected features by IV:\n", ivt[ivt.status == "selected"].head(15))
    print("\nIV too high (check for leakage):\n", ivt[ivt.status == "IV too high"])


if __name__ == "__main__":
    main()
