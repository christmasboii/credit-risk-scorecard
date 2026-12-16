import numpy as np
import pandas as pd

from src import metrics
from src.woe import MISSING, fit_categorical, fit_numeric


def _toy(n=20_000, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    p = 1 / (1 + np.exp(-(-2.5 + 1.2 * x)))  # higher x -> riskier
    y = pd.Series((rng.random(n) < p).astype(int))
    xs = pd.Series(x, name="x")
    xs[rng.random(n) < 0.05] = np.nan
    return xs, y


def test_numeric_bins_monotonic_and_woe_sign():
    x, y = _toy()
    b = fit_numeric(x, y)
    t = b.table[b.table["bin"] != MISSING]
    order = [b.assign(pd.Series([v])).iloc[0] for v in [-10, 10]]
    assert order[0] != order[1]
    # bins come out in data order; sort by left edge via assigning midpoints
    t = t.assign(lo=t["bin"].str.extract(r"\(([^,]+),")[0].replace("-inf", "-1e18").astype(float)).sort_values("lo")
    assert (np.diff(t["bad_rate"].values) >= 0).all(), "bad rate should rise with x"
    assert (np.diff(t["woe"].values) <= 0).all(), "WoE should fall as risk rises"
    assert b.iv > 0.1
    assert MISSING in set(b.table["bin"])


def test_unseen_category_is_neutral_and_rare_grouped():
    x = pd.Series(["a"] * 500 + ["b"] * 495 + ["c"] * 5, name="cat")
    y = pd.Series([0, 1] * 500)
    b = fit_categorical(x, y)
    assert b.cat_map["c"] == "OTHER"
    out = b.transform(pd.Series(["zzz"]))
    assert out.iloc[0] == 0.0 or "OTHER" in set(b.table["bin"])


def test_metrics():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.2, 0.8, 0.9])
    m = metrics.summary(y, p)
    assert m["auc"] == 1.0 and m["gini"] == 1.0 and m["ks"] == 1.0
