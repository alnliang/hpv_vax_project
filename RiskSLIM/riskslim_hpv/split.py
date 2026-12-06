"""Shared participant-level split: stratified 80/20 dev/test, then stratified K folds on dev.

Written once and reused by every model (sparse LR, RiskSLIM, OCT, FairOCT) so participants
and folds are identical. fold = 1..K for development rows (validation fold), 0 for test rows,
matching the risk-slim fold convention.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split


def _merge_small_strata(strata, y, need):
    """A stratum with fewer than `need` rows cannot be spread over the test set and every fold, and
    would stop the split. Its rows join the largest stratum with the same outcome y (the outcome
    classes themselves are always kept). Returns labels as text."""
    labels = np.asarray([f"{s}" for s in strata])
    size = pd.Series(labels).value_counts()
    small = set(size.index[size < need])
    if not small:
        return labels
    big = {k: labels[(~np.isin(labels, list(small))) & (y == k)] for k in (-1, 1)}
    target = {k: (pd.Series(v).value_counts().index[0] if len(v) else f"y={k}") for k, v in big.items()}
    return np.asarray([target[k] if lab in small else lab for lab, k in zip(labels, y)])


def make_splits(row_ids, y, seed=0, test_frac=0.2, n_folds=5, strata=None):
    """strata: optional finer labels to stratify on (default y). Used to give two outcome codings
    of the same participants (e.g. "not sure" excluded vs counted) one common split."""
    row_ids, y = np.asarray(row_ids), np.asarray(y)
    if set(np.unique(y)) - {-1, 1}:
        raise ValueError("y must be in {-1, +1}")
    strata = y if strata is None else np.asarray(strata)
    if len(strata) != len(y):
        raise ValueError("strata and y have different lengths")
    need = int(np.ceil(n_folds / (1 - test_frac))) + 2
    too_few = f"the smaller class has fewer than n_folds={n_folds} development rows"   # never the exact count
    if min(np.sum(y == 1), np.sum(y == -1)) < need:
        raise ValueError(too_few)
    merged = _merge_small_strata(strata, y, need)
    note_merged = len(set(merged)) < len(set(f"{x}" for x in strata))
    strata = merged
    dev_idx, test_idx = train_test_split(np.arange(len(y)), test_size=test_frac,
                                         stratify=strata, random_state=seed)
    if min(np.sum(y[dev_idx] == 1), np.sum(y[dev_idx] == -1)) < n_folds:
        raise ValueError(too_few)
    fold = np.zeros(len(y), dtype=int)
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for k, (_, val) in enumerate(skf.split(dev_idx, strata[dev_idx]), start=1):
        fold[dev_idx[val]] = k
    split = np.where(np.isin(np.arange(len(y)), test_idx), "test", "dev")
    out = pd.DataFrame({"row_id": row_ids, "split": split, "fold": fold})
    out.attrs["merged_strata"] = note_merged
    return out


def fold_indices(splits, k):
    """(train row_ids, validation row_ids) for fold k within the development set."""
    dev = splits[splits.split == "dev"]
    return dev.loc[dev.fold != k, "row_id"].values, dev.loc[dev.fold == k, "row_id"].values
