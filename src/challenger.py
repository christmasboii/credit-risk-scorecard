"""LightGBM challenger: stratified CV, holdout metrics and SHAP reason codes."""
import json

import lightgbm as lgb
import matplotlib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from src import metrics
from src.config import DATA_DIR, FEATURES_PATH, ID, MODELS_DIR, N_FOLDS, PROTECTED, REPORTS_DIR, SEED, TARGET

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PARAMS = dict(
    objective="binary", learning_rate=0.03, num_leaves=31, min_child_samples=100,
    subsample=0.8, subsample_freq=1, colsample_bytree=0.5, reg_lambda=5.0,
    n_estimators=5000, random_state=SEED, verbose=-1,
)


def prep(df: pd.DataFrame, feats: list[str]) -> pd.DataFrame:
    X = df[feats].copy()
    for c in X.columns:
        if not pd.api.types.is_numeric_dtype(X[c]):
            X[c] = X[c].astype("category")
    return X


def main() -> None:
    df = pd.read_parquet(FEATURES_PATH)
    split = pd.read_parquet(DATA_DIR / "split.parquet")
    df = df.merge(split, on=ID)
    feats = [c for c in df.columns if c not in (ID, TARGET, "split", *PROTECTED)]
    train, test = df[df.split == "train"].reset_index(drop=True), df[df.split == "test"].reset_index(drop=True)
    Xtr, ytr, Xte, yte = prep(train, feats), train[TARGET], prep(test, feats), test[TARGET]
    # make test categories match train
    for c in Xtr.select_dtypes("category").columns:
        Xte[c] = pd.Categorical(Xte[c], categories=Xtr[c].cat.categories)

    skf = StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED)
    cv, iters, p_test = [], [], np.zeros(len(Xte))
    for k, (i_tr, i_va) in enumerate(skf.split(Xtr, ytr)):
        m = lgb.LGBMClassifier(**PARAMS)
        m.fit(Xtr.iloc[i_tr], ytr.iloc[i_tr], eval_set=[(Xtr.iloc[i_va], ytr.iloc[i_va])],
              eval_metric="auc", callbacks=[lgb.early_stopping(200, verbose=False)])
        p = m.predict_proba(Xtr.iloc[i_va])[:, 1]
        s = metrics.summary(ytr.iloc[i_va], p)
        cv.append(s)
        iters.append(m.best_iteration_)
        p_test += m.predict_proba(Xte)[:, 1] / N_FOLDS
        print(f"fold {k}: AUC {s['auc']:.4f}  Gini {s['gini']:.4f}  KS {s['ks']:.4f}  iters {m.best_iteration_}")
    cv = pd.DataFrame(cv)

    # one model on the whole training part for explanations (fold-average iterations)
    final = lgb.LGBMClassifier(**{**PARAMS, "n_estimators": int(np.mean(iters))}).fit(Xtr, ytr)
    final.booster_.save_model(str(MODELS_DIR / "lgbm.txt"))
    hold = metrics.summary(yte, p_test)

    # TreeSHAP via LightGBM's built-in pred_contrib (exact, much faster than shap.TreeExplainer here)
    contrib = final.booster_.predict(Xte, pred_contrib=True)[:, :-1]  # drop bias column
    shap_df = pd.DataFrame(contrib, columns=feats)
    top = np.argsort(-contrib, axis=1)[:, :3]  # largest positive pushes towards default
    reasons = pd.DataFrame({
        ID: np.repeat(test[ID].values, 3),
        "rank": np.tile([1, 2, 3], len(test)),
        "feature": np.array(feats)[top.ravel()],
        "shap_value": np.take_along_axis(contrib, top, axis=1).ravel().round(4),
    })
    reasons.to_parquet(DATA_DIR / "reason_codes.parquet", index=False)
    imp = shap_df.abs().mean().sort_values(ascending=False)
    imp.rename("mean_abs_shap").to_csv(REPORTS_DIR / "shap_importance.csv", index_label="feature")

    fig, ax = plt.subplots(figsize=(7, 6))
    imp.head(20)[::-1].plot.barh(ax=ax, color="#3b6ea5")
    ax.set_xlabel("mean |SHAP| (log-odds)")
    ax.set_title("LightGBM challenger: top 20 drivers of default risk")
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "shap_top20.png", dpi=150)

    pd.DataFrame({ID: test[ID], "pd_lgbm": p_test}).to_parquet(DATA_DIR / "preds_lgbm.parquet", index=False)
    res = {"cv_mean": cv.mean().round(4).to_dict(), "cv_std": cv.std().round(4).to_dict(),
           "holdout": {k: round(v, 4) for k, v in hold.items()}, "mean_best_iteration": int(np.mean(iters)),
           "n_features": len(feats)}
    (REPORTS_DIR / "lgbm_metrics.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
    print(imp.head(10))


if __name__ == "__main__":
    main()
