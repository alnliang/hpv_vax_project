"""Apply the key's cell-flag policy and keep only outcome and predictor columns."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .load import CELL_FLAGS, Sheet, code_set, norm_series

# missing: set the cell to missing | keep: leave it | drop_respondent: drop the whole row.
# drop_respondent applies to flags in ANY column (an attention check column is excluded from
# the model but its failures still remove the respondent); missing applies to kept columns.
DEFAULT_POLICY = {"pink": "missing", "yellow": "drop_respondent", "red": "missing",
                  "purple": "keep", "orange": "missing"}
_ACTIONS = {"missing", "keep", "drop_respondent"}


@dataclass
class Cleaned:
    outcome_sources: pd.DataFrame  # blue columns
    predictors: pd.DataFrame       # green columns
    audit: pd.DataFrame            # columns requested for subgroup audits (any role), same cleaning
    report: dict                   # exact aggregate counts; suppress small cells when printing


def define_outcome(outcome_sources, column, unvaccinated, vaccinated, fallback=None):
    """y = +1 unvaccinated, -1 vaccinated; NaN where the source holds any other value or is missing.

    Values are compared as normalized codes, so YAML 1, "1" and an Excel 1.0 are the same answer.
    With `fallback` (another outcome column), its answer is used wherever `column` is blank; an answer
    in `column` that is neither list stays undefined, it is not replaced by the fallback.
    """
    unv, vac = code_set(unvaccinated), code_set(vaccinated)
    if unv & vac:
        raise ValueError("a value is listed as both unvaccinated and vaccinated")
    s = norm_series(outcome_sources[column])
    if fallback:
        s = s.where(s.notna(), norm_series(outcome_sources[fallback]))
    y = pd.Series(np.nan, index=s.index, name="y")
    y[s.isin(unv)] = 1
    y[s.isin(vac)] = -1
    return y


def clean(sheet: Sheet, policy=None, audit_columns=()):
    policy = {**DEFAULT_POLICY, **(policy or {})}
    bad = {f: a for f, a in policy.items() if f not in CELL_FLAGS or a not in _ACTIONS}
    if bad:
        raise ValueError(f"invalid policy entries: {bad}")
    unknown = [c for c in audit_columns if c not in sheet.roles]
    if unknown:
        raise ValueError(f"audit columns not in the workbook: {unknown}")

    roles, flags = sheet.roles, sheet.flags.copy()
    flags["role"] = flags["column"].map(roles)
    flags["action"] = flags["flag"].map(policy)

    drop = set(flags.loc[flags.action == "drop_respondent", "row_id"])
    df = sheet.values.copy()
    kept_cols = [c for c, r in roles.items() if r in ("outcome", "predictor")]
    used_cols = list(dict.fromkeys(kept_cols + list(audit_columns)))
    to_mask = flags[(flags.action == "missing") & flags.column.isin(used_cols)]
    for col, rows in to_mask.groupby("column")["row_id"]:
        df.loc[rows.values, col] = np.nan
    df = df.loc[~df.index.isin(drop), used_cols]

    def cols(role):
        return [c for c in kept_cols if roles[c] == role]

    report = {
        "n_rows_in": len(sheet.values),
        "n_rows_out": len(df),
        "rows_dropped_by_flag": {f: int(flags[(flags.flag == f) & (flags.action == "drop_respondent")]
                                        .row_id.nunique()) for f in CELL_FLAGS
                                 if policy[f] == "drop_respondent"},
        "columns_by_role": pd.Series(roles).value_counts().to_dict(),
        "unreviewed_columns": [c for c, r in roles.items() if r == "unreviewed"],
        "flags_by_role": {r: g["flag"].value_counts().to_dict() for r, g in flags.groupby("role")},
        "flags_by_column": flags.groupby(["column", "flag"]).size().to_dict(),
        "policy": policy,
    }
    return Cleaned(df[cols("outcome")], df[cols("predictor")], df[list(audit_columns)], report)
