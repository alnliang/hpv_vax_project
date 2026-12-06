"""Metrics on predicted risks. y is +1 (unvaccinated) / -1; p = P(unvaccinated)."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

MIN_CELL = 10  # smaller counts are suppressed in anything written to outputs/


def show_n(n):
    """A count for output: the number, or "<10" when it is too small to publish."""
    return int(n) if n >= MIN_CELL else f"<{MIN_CELL}"


def round10(n):
    """A count that is not meant to be exact: '<10', or the number rounded to the nearest 10 ('~120')."""
    n = int(n)
    return f"<{MIN_CELL}" if n < MIN_CELL else f"~{(n + 5) // 10 * 10}"


def _hide_more(counts, hidden):
    """Hide further cells (smallest visible first) until the hidden ones cannot be got back from a known
    total: a lone hidden non-empty cell equals the total minus the visible ones, and several hidden cells
    whose sum is below 10 give that small sum away. `hidden` is changed in place."""
    while True:
        k = sum(1 for c, h in zip(counts, hidden) if h and c > 0)
        s = sum(c for c, h in zip(counts, hidden) if h)
        visible = [i for i, h in enumerate(hidden) if not h]
        if not visible or k == 0 or (k >= 2 and s >= MIN_CELL):
            return hidden
        hidden[min(visible, key=lambda i: counts[i])] = True


def show_cells(counts):
    """Display values for counts that add up to a total the reader may know. Every n<10 is hidden, and so
    are further cells until the hidden ones can no longer be recovered by subtraction (see _hide_more)."""
    counts = [int(c) for c in counts]
    hidden = _hide_more(counts, [c < MIN_CELL for c in counts])
    return [f"<{MIN_CELL}" if h else c for c, h in zip(counts, hidden)]


def show_table(t):
    """show_cells for a table whose row and column totals are known: the rule holds for every row and column."""
    v = t.values.astype(int)
    hidden = v < MIN_CELL
    changed = True
    while changed:
        before = hidden.sum()
        for axis in (0, 1):
            for i in range(v.shape[axis]):
                line, h = (v[i], hidden[i]) if axis == 0 else (v[:, i], hidden[:, i])
                hl = list(h)
                _hide_more(list(line), hl)
                h[:] = hl                                  # h is a view of `hidden`
        changed = hidden.sum() != before
    return pd.DataFrame(np.where(hidden, f"<{MIN_CELL}", v.astype(str)), index=t.index, columns=t.columns)


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.asarray(z, dtype=float)))


def to01(y):
    return (np.asarray(y) == 1).astype(float)


def log_loss(y, p, eps=1e-12):
    p = np.clip(p, eps, 1 - eps)
    y01 = to01(y)
    return float(-np.mean(y01 * np.log(p) + (1 - y01) * np.log(1 - p)))


def brier(y, p):
    return float(np.mean((to01(y) - p) ** 2))


def auc(y, p):
    y01 = to01(y)
    return float("nan") if y01.min() == y01.max() else float(roc_auc_score(y01, p))


def calibration_error(y, p):
    """Ustun & Rudin CAL: mean over rows of |predicted risk - observed rate among rows with that risk|."""
    df = pd.DataFrame({"y": to01(y), "p": np.round(p, 12)})
    g = df.groupby("p")["y"].agg(["mean", "size"])
    return float(np.sum(g["size"] * np.abs(g.index.values - g["mean"].values)) / len(df))


def reliability_table(score, y, p):
    """Per distinct score: n, predicted, observed. Rows with n < MIN_CELL are suppressed (NaN)."""
    df = pd.DataFrame({"score": score, "y": to01(y), "p": p})
    t = df.groupby("score").agg(n=("y", "size"), predicted=("p", "mean"), observed=("y", "mean"))
    t.loc[t.n < MIN_CELL, ["predicted", "observed"]] = np.nan
    return t.reset_index()


def bootstrap_ci(fn, y, p, n_boot=1000, seed=0, alpha=0.05):
    """Participant-level percentile bootstrap of fn(y, p)."""
    y, p = np.asarray(y), np.asarray(p)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        v = fn(y[i], p[i])
        if not np.isnan(v):
            vals.append(v)
    return tuple(np.quantile(vals, [alpha / 2, 1 - alpha / 2]))
