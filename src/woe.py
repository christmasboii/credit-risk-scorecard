"""Weight-of-Evidence binning with monotonic bad-rate merging, written from scratch.

Convention: WoE = ln(%good / %bad). Higher WoE = safer bin.
Missing values always get their own bin. Bins are fit on training data only.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

EPS = 0.5  # additive smoothing so empty cells don't give infinite WoE
MISSING = "MISSING"
OTHER = "OTHER"


@dataclass
class Binning:
    feature: str
    kind: str  # "numeric" | "categorical"
    edges: list[float] = field(default_factory=list)  # numeric: inner cut points
    cat_map: dict[str, str] = field(default_factory=dict)  # categorical: raw -> group
    table: pd.DataFrame | None = None  # per-bin stats
    iv: float = 0.0

    def assign(self, s: pd.Series) -> pd.Series:
        if self.kind == "numeric":
            edges = [-np.inf, *self.edges, np.inf]
            idx = pd.cut(s.astype(float), bins=edges, right=True, labels=False)
            labels = [_interval_label(edges[i], edges[i + 1]) for i in range(len(edges) - 1)]
            out = pd.Series(np.where(idx.isna(), MISSING, None), index=s.index, dtype=object)
            ok = idx.notna()
            out[ok] = [labels[int(i)] for i in idx[ok]]
            return out
        raw = s.astype("string").fillna(MISSING)
        return raw.map(lambda v: self.cat_map.get(v, OTHER)).astype(object)

    def transform(self, s: pd.Series) -> pd.Series:
        woe = dict(zip(self.table["bin"], self.table["woe"]))
        bins = self.assign(s)
        # unseen bins (e.g. MISSING never seen in train) -> neutral 0
        return bins.map(woe).fillna(0.0).astype(float)


def _interval_label(lo: float, hi: float) -> str:
    f = lambda x: "-inf" if x == -np.inf else ("inf" if x == np.inf else f"{x:.4g}")  # noqa: E731
    return f"({f(lo)}, {f(hi)}]"


def _stats(bins: pd.Series, y: pd.Series) -> pd.DataFrame:
    g = pd.DataFrame({"bin": bins.values, "y": y.values}).groupby("bin", sort=False)["y"]
    t = pd.DataFrame({"n": g.size(), "bad": g.sum()}).reset_index()
    t["good"] = t["n"] - t["bad"]
    tot_good, tot_bad = t["good"].sum(), t["bad"].sum()
    t["pct_good"] = (t["good"] + EPS) / (tot_good + EPS * len(t))
    t["pct_bad"] = (t["bad"] + EPS) / (tot_bad + EPS * len(t))
    t["woe"] = np.log(t["pct_good"] / t["pct_bad"])
    t["iv"] = (t["pct_good"] - t["pct_bad"]) * t["woe"]
    t["bad_rate"] = t["bad"] / t["n"]
    t["share"] = t["n"] / t["n"].sum()
    return t


def fit_numeric(x: pd.Series, y: pd.Series, max_bins: int = 10, min_share: float = 0.05) -> Binning:
    name = x.name
    x = x.astype(float)
    present = x.notna()
    xs, ys = x[present], y[present]
    if xs.nunique() <= 1:
        b = Binning(name, "numeric", [])
    else:
        qs = np.unique(np.nanquantile(xs, np.linspace(0, 1, max_bins + 1)[1:-1]))
        edges = list(qs)
        # merge adjacent bins until bad rate is monotonic (direction from Spearman sign)
        direction = np.sign(pd.Series(xs.values).corr(pd.Series(ys.values), method="spearman")) or 1.0
        while True:
            full = [-np.inf, *edges, np.inf]
            idx = pd.cut(xs, bins=full, labels=False, duplicates="drop")
            br = ys.groupby(idx).mean()
            cnt = idx.value_counts().reindex(br.index)
            diffs = np.diff(br.values) * direction
            small = (cnt / len(xs)).values < min_share
            if len(edges) == 0:
                break
            if (diffs < 0).any():
                i = int(np.argmin(diffs))  # worst violation between bin i and i+1
                edges.pop(min(i, len(edges) - 1))
                continue
            if small.any():
                i = int(np.argmax(small))
                edges.pop(min(max(i - 1, 0) if i == len(small) - 1 else i, len(edges) - 1))
                continue
            break
        b = Binning(name, "numeric", edges)
    bins = b.assign(x)
    b.table = _stats(bins, y)
    b.iv = float(b.table["iv"].sum())
    return b


def fit_categorical(x: pd.Series, y: pd.Series, min_share: float = 0.01) -> Binning:
    name = x.name
    raw = x.astype("string").fillna(MISSING)
    share = raw.value_counts(normalize=True)
    keep = set(share[share >= min_share].index)
    cat_map = {v: (v if v in keep else OTHER) for v in share.index}
    b = Binning(name, "categorical", cat_map=cat_map)
    b.table = _stats(b.assign(x), y)
    b.iv = float(b.table["iv"].sum())
    return b


def fit_all(df: pd.DataFrame, y: pd.Series, features: list[str]) -> dict[str, Binning]:
    out = {}
    for f in features:
        s = df[f]
        if pd.api.types.is_numeric_dtype(s) and s.nunique() > 10:
            out[f] = fit_numeric(s, y)
        else:
            out[f] = fit_categorical(s, y)
    return out


def transform_all(df: pd.DataFrame, binnings: dict[str, Binning]) -> pd.DataFrame:
    return pd.DataFrame({f: b.transform(df[f]) for f, b in binnings.items()}, index=df.index)
