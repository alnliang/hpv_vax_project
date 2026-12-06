"""Test-set evaluation: discrimination, calibration, bootstrap CIs, subgroup (fairness) audit.

Everything returned is aggregate. Any count below MIN_CELL is suppressed (NaN, or "<10" for n).
"""
import numpy as np
import pandas as pd

from .metrics import MIN_CELL, auc, bootstrap_ci, brier, calibration_error, log_loss, reliability_table, show_n

METRICS = {"auc": auc, "brier": brier, "log_loss": log_loss, "calibration_error": calibration_error}


def metrics_table(y, risks, n_boot=1000, seed=0):
    """One row per model: each metric with a participant-level bootstrap 95% CI."""
    y = np.asarray(y)
    rows = []
    for name, p in risks.items():
        row = {"model": name, "n_test": len(y), "n_unvaccinated": show_n(np.sum(y == 1))}
        for m, fn in METRICS.items():
            lo, hi = bootstrap_ci(fn, y, p, n_boot=n_boot, seed=seed)
            row.update({m: fn(y, p), f"{m}_lo": lo, f"{m}_hi": hi})
        rows.append(row)
    return pd.DataFrame(rows)


def score_table(score, y, p):
    """Reliability by integer score (n < MIN_CELL suppressed)."""
    t = reliability_table(score, y, p)
    t["n"] = t["n"].map(show_n)
    return t


def _group_labels(s, bins=None):
    if bins is not None:
        return pd.cut(s, bins=bins, right=False).astype(object).where(s.notna(), "missing")
    return s.astype(object).where(s.notna(), "missing")


def _rate(mask_num, n_den):
    return float(np.sum(mask_num) / n_den) if n_den >= MIN_CELL else np.nan


def _stats(y, p, flagged, idx):
    """Aggregates for the rows `idx` (boolean mask); anything resting on fewer than MIN_CELL people is NaN."""
    yy, pp, ff = y[idx], p[idx], flagged[idx]
    n, pos, neg = len(yy), int(np.sum(yy == 1)), int(np.sum(yy == -1))
    return {"n": show_n(n), "prevalence": _rate(yy == 1, n),
            "mean_risk": float(pp.mean()) if n >= MIN_CELL else np.nan,
            "auc": auc(yy, pp) if min(pos, neg) >= MIN_CELL else np.nan,
            "selection_rate": _rate(ff, n),
            "fnr": _rate((yy == 1) & ~ff, pos), "fpr": _rate((yy == -1) & ff, neg)}


def fairness_table(audit, y, p, cutoff, bins=None):
    """Subgroup audit at the outreach cutoff (predict unvaccinated when risk >= cutoff).

    FNR = share of unvaccinated people the score would not flag (the "overlooked" gap).
    Rates need >= MIN_CELL people in the denominator; groups smaller than MIN_CELL show only "<10".
    gap_fnr / gap_calibration compare each group with the whole test set.
    """
    bins = bins or {}
    y, p = np.asarray(y), np.asarray(p)
    flagged = p >= cutoff
    overall = _stats(y, p, flagged, np.ones(len(y), dtype=bool))
    rows = [{"variable": "(all)", "group": "(all)", **overall}]
    for col in audit.columns:
        labels = _group_labels(audit[col].reset_index(drop=True), bins.get(col))
        for g in sorted(labels.unique(), key=str):
            r = {"variable": col, "group": str(g), **_stats(y, p, flagged, (labels == g).values)}
            r["gap_fnr"] = r["fnr"] - overall["fnr"]
            r["gap_calibration"] = (r["mean_risk"] - r["prevalence"]) - (overall["mean_risk"] - overall["prevalence"])
            rows.append(r)
    return pd.DataFrame(rows)


def wilson(k, n, z=1.96):
    """95% Wilson interval for a share k / n (NaN when n < MIN_CELL, like the rate itself)."""
    if n < MIN_CELL:
        return np.nan, np.nan
    ph, d = k / n, 1 + z * z / n
    centre = (ph + z * z / (2 * n)) / d
    half = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / d
    return float(centre - half), float(centre + half)


def pool_small(cells, strata=None):
    """Merge cells (label -> boolean mask over the same rows) until each has at least MIN_CELL rows in every one
    of `strata` (row masks, e.g. the two outcome classes; default: all rows).

    The two smallest cells are merged again and again. The cells then tile the same rows as before, and none
    is hidden, so no count can be got back by subtraction from the (public) total. A merged cell is labelled
    "pooled: A + B". An empty cell is merged like any other small one: its absence would show a count of 0.
    """
    cells = {k: np.asarray(m, dtype=bool) for k, m in cells.items()}
    members = {k: [k] for k in cells}

    def size(k):
        return min(int(np.sum(cells[k] & s)) for s in ([cells[k]] if strata is None else strata))

    while len(cells) > 1 and min(map(size, cells)) < MIN_CELL:
        a, b = sorted(cells, key=lambda k: (size(k), cells[k].sum(), str(k)))[:2]
        label = "pooled: " + " + ".join(members[a] + members[b])
        cells[label], members[label] = cells.pop(a) | cells.pop(b), members.pop(a) + members.pop(b)
    return cells


def _blank(groups, counts, blank=False):
    """Which groups must not show a rate -> (one flag per group, flag for the "(all)" row).

    `groups` are row masks that tile the rows. `counts` are row masks for every count the rate gives away: its
    numerator and the rest of its denominator, within each set of rows a reader can isolate. A group is blank if
    `blank` says so or one of its counts is under MIN_CELL. Then more groups are blanked, smallest first, until
    at least two are and each count summed over the blank ones is MIN_CELL or more; otherwise "(all)" minus the
    shown groups would give a small count back.
    """
    if any(np.sum(m) < MIN_CELL for m in counts):
        return np.ones(len(groups), dtype=bool), True
    c = np.array([[np.sum(g & m) for m in counts] for g in groups])
    blank = (c < MIN_CELL).any(axis=1) | blank
    while blank.any() and not blank.all() and (blank.sum() < 2 or (c[blank].sum(axis=0) < MIN_CELL).any()):
        shown = np.flatnonzero(~blank)
        blank[shown[np.argmin(c[shown].sum(axis=1))]] = True
    return blank, False


def audit_table(cells, y, p, cutoff, n_boot=1000, seed=0, parts=()):
    """Per-group audit of the scored rows with 95% intervals (Wilson for the three rates, bootstrap for AUC and xAUC).

    `cells` maps a group label to a boolean mask over the scored rows; the groups must tile them (each row in
    exactly one). A group of fewer than MIN_CELL people shows only n = "<10". gap_fnr and gap_calibration compare
    with all rows.

    Hidden numbers (NaN), so that no count under MIN_CELL is shown or follows by subtraction (see _blank):
    prevalence, gap_calibration, auc and xauc0 where a group's two outcome classes are not both publishable (which
    pool_small(cells, strata=classes) prevents), and then fnr and fpr too; otherwise fnr (with gap_fnr) and fpr each
    depend on their own two counts; selection_rate wherever fnr or fpr is hidden, since with the other one it would
    give the hidden one back. `parts` are further row masks whose counts a reader can work out (the development
    rows, as the dev+test table minus the test table), so the same minimum applies within them.
    mean_risk, auc and xauc0 are rounded to 2 decimals: a card has few possible risks, and with more digits these
    averages can be solved for the hidden counts. Rounding makes that impractical; it is not a proof.

    xauc0 is the balanced xAUC_0(a) of Kallus & Zhou (2019), Pr[R1 > R0^a]: the positives (y = +1) of every
    group against the negatives (y = -1) of group a only, ties counting 1/2 as in the AUC. Weighted by each
    group's share of the negatives, it adds up to the overall AUC.
    """
    y, p = np.asarray(y), np.asarray(p)
    flagged = p >= cutoff
    everyone = np.ones(len(y), dtype=bool)
    overall = _stats(y, p, flagged, everyone)
    rows = []
    for label, mask in [("(all)", everyone), *cells.items()]:
        mask = np.asarray(mask, dtype=bool)
        r = {"group": label, **_stats(y, p, flagged, mask)}
        yy, pp, ff = y[mask], p[mask], flagged[mask]
        n, pos, neg = len(yy), int(np.sum(yy == 1)), int(np.sum(yy == -1))
        for name, k, den in (("selection_rate", ff.sum(), n), ("fnr", ((yy == 1) & ~ff).sum(), pos),
                             ("fpr", ((yy == -1) & ff).sum(), neg)):
            r[f"{name}_lo"], r[f"{name}_hi"] = wilson(int(k), den)
        r["auc_lo"], r["auc_hi"] = (bootstrap_ci(auc, yy, pp, n_boot=n_boot, seed=seed)
                                   if min(pos, neg) >= MIN_CELL else (np.nan, np.nan))
        cross = (y == 1) | (mask & (y == -1))                 # every positive, this group's negatives
        enough = min(neg, int(np.sum(y == 1))) >= MIN_CELL
        r["xauc0"] = auc(y[cross], p[cross]) if enough else np.nan
        r["xauc0_lo"], r["xauc0_hi"] = (bootstrap_ci(auc, y[cross], p[cross], n_boot=n_boot, seed=seed)
                                       if enough else (np.nan, np.nan))
        r["gap_fnr"] = r["fnr"] - overall["fnr"]
        rows.append(r)
    t = pd.DataFrame(rows)
    coarse = ["mean_risk", "auc", "auc_lo", "auc_hi", "xauc0", "xauc0_lo", "xauc0_hi"]
    t[coarse] = t[coarse].astype(float).round(2)          # finer values let a reader solve for hidden counts
    miss = t["mean_risk"] - t["prevalence"]
    t["gap_calibration"] = miss - miss[0]                 # row 0 is "(all)"; uses only what the table shows

    masks = [np.asarray(m, dtype=bool) for m in cells.values()]
    pos, neg = y == 1, y == -1

    def blank_rows(a, b, already=False):
        groups, whole = _blank(masks, [s & m for s in (everyone, *parts) for m in (a, b)], already)
        return np.array([whole, *groups]), groups

    no_class, no_class_groups = blank_rows(pos, neg)
    no_fnr = blank_rows(pos & ~flagged, pos & flagged, no_class_groups)[0] | no_class
    no_fpr = blank_rows(neg & flagged, neg & ~flagged, no_class_groups)[0] | no_class
    for hidden, names in ((no_class, ["prevalence", "gap_calibration", "auc", "auc_lo", "auc_hi", "xauc0", "xauc0_lo",
                                      "xauc0_hi"]),
                          (no_fnr, ["fnr", "fnr_lo", "fnr_hi", "gap_fnr"]), (no_fpr, ["fpr", "fpr_lo", "fpr_hi"]),
                          (no_fnr | no_fpr, ["selection_rate", "selection_rate_lo", "selection_rate_hi"])):
        t.loc[hidden, names] = np.nan
    order = ["group", "n", "prevalence", "mean_risk", "auc", "auc_lo", "auc_hi", "xauc0", "xauc0_lo", "xauc0_hi",
             "selection_rate", "selection_rate_lo",
             "selection_rate_hi", "fnr", "fnr_lo", "fnr_hi", "fpr", "fpr_lo", "fpr_hi", "gap_fnr", "gap_calibration"]
    return t[order]
