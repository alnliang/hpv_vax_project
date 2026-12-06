"""Fold-wise binarizer: turns predictors into 0/1 features RiskSLIM can score.

Everything learned (levels, thresholds, which features are kept) comes from the rows passed to
fit(), so fitting on a training fold never sees validation or test rows.

Per column kind (inferred; override with spec={col: {"kind": ..., "positive": ..., "labels": ...}}):
  categorical  one feature per level `col = level`; a column with exactly two levels keeps one
  numeric      `col >= t` at training quantiles; columns with <= 8 distinct values use every value
               (spec "labels" {rank: text} names the cuts, e.g. `Q31 >= Somewhat agree`; the cut at
               the scale's top rank is named `Q31 = Strongly agree`: same rows, nothing ranks above it)
  indicator    a 0/1 column (a multi-select option): one feature named exactly `col`
A `col is missing` feature is added when enough training rows are missing. Every feature must be
true for at least min_count and false for at least min_count training rows; levels that fail are
folded into the baseline (all-zero) group.
"""
import numpy as np
import pandas as pd

MAX_ORDINAL_LEVELS = 8


def infer_kind(series):
    nonnull = series.dropna()
    if not pd.api.types.is_numeric_dtype(series) or nonnull.nunique() <= 2:
        return "categorical"
    return "numeric"


class Binarizer:
    def __init__(self, spec=None, min_count=20, quantiles=(0.25, 0.5, 0.75)):
        self.spec, self.min_count, self.quantiles = spec or {}, min_count, quantiles

    def _ok(self, col_values, n):
        s = int(col_values.sum())
        return self.min_count <= s <= n - self.min_count

    def fit(self, X: pd.DataFrame):
        n, feats = len(X), []
        for col in X.columns:
            s = X[col]
            opts = self.spec.get(col, {})
            kind = opts.get("kind") or infer_kind(s)
            nonnull = s.dropna()
            if kind == "indicator":
                if self._ok(s == 1, n):
                    feats.append({"col": col, "op": "eq", "value": 1, "name": col})
            elif kind == "categorical":
                levels = sorted(nonnull.unique(), key=lambda v: (str(type(v)), v))
                if len(levels) == 2:
                    levels = [opts["positive"]] if "positive" in opts else levels[-1:]
                for lv in levels:
                    if self._ok(s == lv, n):
                        feats.append({"col": col, "op": "eq", "value": lv, "name": f"{col} = {lv}"})
            else:
                uniq = np.unique(nonnull.values)
                if len(uniq) <= MAX_ORDINAL_LEVELS:
                    cuts = uniq[1:]
                else:
                    cuts = np.unique(np.quantile(nonnull.values, self.quantiles, method="higher"))
                seen, labels = set(), opts.get("labels", {})
                top = max(labels) if labels else None   # highest rank of the scale, not just of the training rows
                for t in cuts:
                    v = s >= t
                    key = v.values.tobytes()
                    if key not in seen and self._ok(v, n):
                        seen.add(key)
                        text = labels.get(int(t)) if float(t).is_integer() else None
                        if text is None:
                            name = f"{col} >= {t:g}"
                        elif int(t) == top:             # nothing ranks above it, so ">=" would read oddly
                            name = f"{col} = {text}"
                        else:
                            name = f"{col} >= {text}"
                        feats.append({"col": col, "op": "ge", "value": t, "name": name})
            if self._ok(s.isna(), n):
                feats.append({"col": col, "op": "na", "value": None, "name": f"{col} is missing"})
        names = [f["name"] for f in feats]
        if len(set(names)) != len(names):
            raise ValueError("duplicate feature names; rename columns or use spec overrides")
        self.features_ = feats
        return self

    def restrict(self, keep):
        """Keep only the features at these positions (e.g. chosen by a screen on the training rows)."""
        self.features_ = [self.features_[i] for i in keep]
        return self

    @property
    def names_(self):
        return [f["name"] for f in self.features_]

    def transform(self, X: pd.DataFrame):
        cols = []
        for f in self.features_:
            s = X[f["col"]]
            if f["op"] == "eq":
                v = s == f["value"]
            elif f["op"] == "ge":
                v = s >= f["value"]
            else:
                v = s.isna()
            cols.append(v.values.astype(np.int8))
        return np.column_stack(cols) if cols else np.zeros((len(X), 0), dtype=np.int8)

    def fit_transform(self, X):
        return self.fit(X).transform(X)
