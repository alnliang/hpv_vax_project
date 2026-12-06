"""The commands run on the real data: inspect, prepare, fit, audit.

They print and write aggregates only (counts below 10 shown as "<10"). Row-level files exist in
exactly one place: derived_dir (cleaned.csv, splits.csv), which should live inside the data folder.
A value is printed only if it is a numeric code, a label from the codebook or (when a questionnaire
is given) one of a question's options, or an answer of an outcome column that has at most
MAX_OUTCOME_ANSWERS answers, each on 10+ cells; any other text appears only as a count of distinct
unlisted values.
"""
import datetime
import re
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .baselines import fasterrisk, rounded_lr
from .clean import clean, define_outcome
from .codebook import (apply_codebook, code_map, code_sort, entry_for, load_codebook, multiselect_counts,
                       multiselect_format, options_entry)
from .evaluate import audit_table, fairness_table, metrics_table, pool_small, score_table
from .features import Binarizer, infer_kind
from .fit import cv_dense_ceiling, cv_select_size, fit_score
from .load import code_set, load_key, load_sheet, norm_code, norm_series
from .metrics import MIN_CELL, auc, brier, log_loss, round10, show_cells, show_n, show_table, sigmoid
from .questionnaire import question_of, read_options
from .report import write_report
from .split import make_splits

AUDIT_PREFIX = "audit::"
MAX_LEVELS_SHOWN = 15
MAX_OUTCOME_ANSWERS = 6            # an outcome column this short has its answers printed by `inspect --levels`
LEAK_AUC = 0.35                    # |single-feature AUC - 0.5| above this is flagged in feature_screen.csv
SENSITIVITY_COLUMN = "y_notsure_unvax"
SENSITIVITY_DIR = "sensitivity_notsure"

DEFAULTS = {
    "sheet": None, "header_row": 1, "key": "key/hpv_key.xlsx", "key_aliases": {}, "codebook": None, "questionnaire": None,
    "policy": {}, "protected_groups": {}, "public_records_columns": [], "only_columns": [],
    "outreach_cutoff": 0.5, "audit_question": None, "audit_age": None, "seed": 0, "test_frac": 0.2, "n_folds": 5,
    "size_grid": [3, 4, 5, 6, 7, 8], "multipliers": [1], "max_coef": 5, "max_runtime": 60.0, "init_max_runtime": 30.0,
    "min_count": 20, "screen_k": 20, "n_boot": 1000,
    "derived_dir": "../data/derived", "output_dir": "outputs",
}
PATH_KEYS = ("data", "key", "codebook", "questionnaire", "derived_dir", "output_dir")
OUTCOME_KEYS = {"column", "fallback_column", "unvaccinated_values", "vaccinated_values", "exclude_if",
                "sensitivity_unvaccinated_values"}


def load_config(path):
    path = Path(path)
    raw = yaml.safe_load(path.read_text()) or {}
    unknown = set(raw) - set(DEFAULTS) - {"data", "outcome"}
    if unknown:
        raise ValueError(f"unknown config keys (typo?): {sorted(unknown)}")
    for k in ("data", "outcome"):
        if k not in raw:
            raise ValueError(f"config is missing '{k}'")
    need = {"column", "unvaccinated_values", "vaccinated_values"} - set(raw["outcome"])
    if need:
        raise ValueError(f"config 'outcome' is missing {sorted(need)}")
    extra = set(raw["outcome"]) - OUTCOME_KEYS
    if extra:
        raise ValueError(f"unknown 'outcome' keys (typo?): {sorted(extra)}")
    cfg = {**DEFAULTS, **raw}
    mult = cfg["multipliers"]
    if (not isinstance(mult, list) or not mult
            or not all(isinstance(m, (int, float)) and not isinstance(m, bool) and 0.1 <= m <= 10 for m in mult)
            or len({float(m) for m in mult}) != len(mult)):
        raise ValueError("multipliers must be a non-empty list of distinct numbers between 0.1 and 10 "
                         f"(1 and 1.0 count as the same), got {mult!r}")
    cfg["outcome"] = {"fallback_column": None, "exclude_if": {}, "sensitivity_unvaccinated_values": [], **raw["outcome"]}
    for k in PATH_KEYS:
        if cfg[k] is not None:
            cfg[k] = (path.parent / cfg[k]).resolve()
    return cfg


class Out:
    """Print a line and keep it, so the same text can be saved under outputs/."""

    def __init__(self):
        self.lines = []

    def __call__(self, text=""):
        print(text)
        self.lines.append(str(text))

    def save(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(self.lines) + "\n")


def _load(cfg):
    return load_sheet(cfg["data"], load_key(cfg["key"], cfg["key_aliases"]), sheet=cfg["sheet"],
                      header_row=cfg["header_row"])


def _alias_line(cfg):
    """Names the extra fills that were read as key colors, so the output shows the mapping in force."""
    a = {str(k).upper(): str(v).lower() for k, v in cfg["key_aliases"].items()}
    return ("key_aliases (data fills read as key colors): " + ", ".join(f"{k}={v}" for k, v in a.items())) if a else None


def _questionnaire(cfg):
    """{question: {code: option text}} from the questionnaire .docx, or None."""
    return read_options(cfg["questionnaire"]) if cfg["questionnaire"] else None


def _codebook(cfg):
    return load_codebook(cfg["codebook"], _questionnaire(cfg)) if cfg["codebook"] else None


def _entry(cfg, cb, roles, column):
    """What describes this column's answers: its codebook entry if it is a predictor, otherwise the bare
    options of its question in the questionnaire (the outcome, an exclude_if column), otherwise None."""
    if roles.get(column) == "predictor":
        hit = entry_for(cb, column) if cb else None
        return hit[1] if hit else None
    qn = _questionnaire(cfg)
    opts = (qn or {}).get(question_of(column))
    return options_entry(opts) if opts else None


# ---------------------------------------------------------------- aggregates that are safe to print
_NUMBER = re.compile(r"-?\d+(\.\d+)?")


def _n_nonnumeric(s):
    """Non-blank cells that are not numbers (a stray header row or text answer in a coded column)."""
    return int(s.notna().sum() - pd.to_numeric(s, errors="coerce").notna().sum())


def _level_lines(series, entry=None, listed=frozenset()):
    """Counts per answer. A value is printed if it is a number (a code) or a codebook label, or if it is
    one of `listed` (the outcome codes named in the config); other text appears only as 'k distinct
    unlisted values'. A numeric code outside the codebook is named only if 10+ cells carry it, and the
    counts are suppressed together (show_cells) so a hidden one cannot be got by subtraction."""
    t = norm_series(series)
    n_blank = int(t.isna().sum())
    vc = t.value_counts()
    num = pd.to_numeric(series, errors="coerce")
    if entry and entry["kind"] in ("exclude", "text"):
        return [f"  (not summarised: {entry['kind']}); non-blank cells: {show_n(len(series) - n_blank)}"]
    if entry and entry["text"]:
        return _option_lines(series, entry, set(listed))
    mostly_numeric = num.notna().sum() > 0.5 * max(1, len(series) - n_blank)
    if (entry and entry["kind"] == "numeric") or (len(vc) > MAX_LEVELS_SHOWN and mostly_numeric):
        nn = int(num.notna().sum())
        c_n, c_blank, c_text = show_cells([nn, n_blank, _n_nonnumeric(series)])
        head = f"  free-entry number: n={c_n}  blank={c_blank}  non-numeric={c_text}"
        if nn < 10:
            return [head]
        q = num.quantile([0.25, 0.5, 0.75])
        return [head, f"  quartiles (25/50/75%): {q.iloc[0]:g} / {q.iloc[1]:g} / {q.iloc[2]:g}"]
    if len(vc) > MAX_LEVELS_SHOWN:
        return [f"  {len(vc)} distinct values (too many to list); blank={show_n(n_blank)}"]
    labels = entry["labels"] if entry else {}
    label_text = {norm_code(v) for v in labels.values()}
    known = (set(entry["order"]) | set(labels) | entry["nonresponse"]) if entry and entry["kind"] != "multiselect" else None
    listed = set(listed)
    first_raw = {}
    for r in series.dropna().unique():
        first_raw.setdefault(norm_code(r), r)
    cells, text_k, text_n, odd_k, odd_n = [], 0, 0, 0, 0
    for v, n in sorted(vc.items(), key=lambda kv: code_sort(kv[0])):
        isnum = bool(_NUMBER.fullmatch(v))
        if not (isnum or v in label_text or v in listed):
            text_k, text_n = text_k + 1, text_n + int(n)
        elif isnum and n < MIN_CELL and v not in listed and not (known and v in known):
            odd_k, odd_n = odd_k + 1, odd_n + int(n)           # a rare code nobody listed: never named
        else:
            shown = v if isnum else str(first_raw[v]).strip()
            if v in labels:
                shown += f" ({labels[v]})"
            flag = "   <- not in codebook" if known is not None and isnum and v not in known and v not in listed else ""
            cells.append((f"  {shown}", int(n), flag))
    groups = []
    if text_k:
        groups.append((f"  {text_k} distinct unlisted value(s) (text not shown)", text_n, " cells"))
    if odd_k:
        groups.append((f"  {odd_k} code(s) not in the codebook, each on fewer than {MIN_CELL} cells", odd_n, " cells"))
    rows = cells + groups + [("  (blank)", n_blank, "")]
    return [f"{label}: {d}{flag}" for (label, _, flag), d in zip(rows, show_cells([n for _, n, _ in rows]))]


def _multi_lines(series, e):
    """Per option, how many cells select it (a cell can select several, so the counts do not add up).
    Blank and unreadable cells are NOT printed here: the storage-format line below reports them with
    complementary suppression, and an exact blank count here would undo it by subtraction."""
    per = multiselect_counts(series, e)[0]
    name = lambda c: e["option"].get(c) or e["labels"].get(c, c)
    return [f"  selects {name(c)}" + (" (nonresponse)" if c in e["nonresponse"] else "") + f": {show_n(n)}"
            for c, n in per.items()]


_SHAPE_KEEP = set("-\u2010\u2011\u2012\u2013\u2014\u2212/:.,%$()+ ")


def _shape(v):
    """How a cell is stored, without what it says: a date/time, a boolean, or text with digits shown as 9,
    letters as a (runs collapsed) and any other character as ?, e.g. '1-5' -> 'text 9-9'."""
    if isinstance(v, (datetime.date, datetime.time)):
        return "a date or time"
    if isinstance(v, str):
        out = []
        for ch in v.strip():
            c = "9" if ch.isdigit() else "a" if ch.isalpha() else ch if ch in _SHAPE_KEEP else "?"
            if not out or out[-1] != c or c not in "9a?":
                out.append(c)
        return "text " + "".join(out)[:24]
    return type(v).__name__


def _option_lines(series, e, listed):
    """Counts per answer of a choice question stored as option text. An answer is named by the questionnaire's
    option (never by the cell), with the codebook's label or 'missing'; a cell that matches no option is only
    counted, unless it is a number carried by 10+ cells or is named in the config (`listed`)."""
    cm, t = code_map(e), norm_series(series)
    by_code, other = {}, []
    for v, n in t.value_counts().items():
        if cm.get(v) is not None:
            by_code[cm[v]] = by_code.get(cm[v], 0) + int(n)
        else:
            other.append((v, int(n)))
    stored = {}                      # cells that match no option, by how they are stored: {shape: {value: cells}}
    for raw, v in zip(series, t):
        if v is not None and cm.get(v) is None and not _NUMBER.fullmatch(v) and v not in listed:
            group = stored.setdefault(_shape(raw), {})
            group[v] = group.get(v, 0) + 1
    rows = []
    for c in sorted(by_code, key=code_sort):
        label = e["labels"].get(c)
        note = " -> missing" if c in e["nonresponse"] else (f" -> {label}" if label and label != e["option"][c] else "")
        rows.append((f"  {e['option'][c]}{note}", by_code[c], ""))
    odd_k = odd_n = 0
    for v, n in sorted(other, key=lambda x: code_sort(x[0])):
        if v in listed or (_NUMBER.fullmatch(v) and n >= MIN_CELL):
            rows.append((f"  {v}", n, "   <- matches no option"))
        elif _NUMBER.fullmatch(v):
            odd_k, odd_n = odd_k + 1, odd_n + n
    for shape, vals in sorted(stored.items()):                      # these groups partition the unmatched text
        rows.append((f"  {len(vals)} distinct value(s) that match no option (text not shown), stored as {shape}",
                     sum(vals.values()), " cells"))
    if odd_k:
        rows.append((f"  {odd_k} number(s) that match no option, each on fewer than {MIN_CELL} cells", odd_n, " cells"))
    rows.append(("  (blank)", int(t.isna().sum()), ""))
    return [f"{label}: {d}{flag}" for (label, _, flag), d in zip(rows, show_cells([n for _, n, _ in rows]))]


def _listed(cfg, col):
    """The outcome answers named in the config for this column: the only text an outcome column may print."""
    o = cfg["outcome"]
    if col in (o["column"], o["fallback_column"]):
        return code_set(o["unvaccinated_values"]) | code_set(o["vaccinated_values"]) | code_set(o["sensitivity_unvaccinated_values"])
    return code_set(o["exclude_if"].get(col, []))


def _bucket(series, listed=frozenset()):
    """Row/column labels for a crosstab: a number carried by 10+ cells, an answer named in the config,
    '(blank)', or 'other'. Rare numbers and other text are never named."""
    t = norm_series(series)
    n = t.map(t.value_counts())
    numeric = t.map(lambda v: v is not None and bool(_NUMBER.fullmatch(v)))
    keep = t.notna() & ((numeric & (n >= MIN_CELL)) | t.isin(set(listed)))
    return t.where(keep | t.isna(), "other").fillna("(blank)")


def _short_answers(series):
    """The answers of an outcome column that has at most MAX_OUTCOME_ANSWERS distinct ones, each carried by
    10+ cells: a status field with a few categories, so its wording is safe to print and the config can be
    filled in from `inspect --levels`. A column with more answers (or a rare one) stays unlisted."""
    vc = norm_series(series).value_counts()
    return {v for v, n in vc.items() if n >= MIN_CELL} if len(vc) <= MAX_OUTCOME_ANSWERS else set()


# ---------------------------------------------------------------- inspect
def inspect(cfg, levels=False):
    """Headers by role, flag counts, and per-column type/missingness. With levels=True, per-answer
    counts for the outcome, exclude_if and predictor columns (see the module docstring for what is shown)."""
    out = Out()
    sheet = _load(cfg)
    df, roles = sheet.values, sheet.roles
    cb = _codebook(cfg)
    if _alias_line(cfg):
        out(_alias_line(cfg))
    out(f"rows: {round10(len(df))}   columns: {len(roles)}   (row counts are rounded: an exact total would "
        "give back the cells hidden in the tables below)")
    for role in ("outcome", "predictor", "excluded", "unreviewed"):
        cols = [c for c, r in roles.items() if r == role]
        out(f"\n== {role} ({len(cols)}) ==")
        if role in ("outcome", "predictor"):
            def kind(c):
                if role != "predictor":
                    return ""
                hit = entry_for(cb, c) if cb else None
                return hit[1]["kind"] if hit else ("(no codebook entry)" if cb else infer_kind(df[c]))
            t = pd.DataFrame({
                "column": cols,
                "dtype": [str(df[c].dtype) for c in cols],
                "n_distinct": [int(df[c].nunique()) for c in cols],
                "n_missing": [round10(df[c].isna().sum()) for c in cols],
                "n_nonnumeric": [round10(_n_nonnumeric(df[c])) for c in cols],
                "kind": [kind(c) for c in cols]})
            out(t.to_string(index=False))
        else:
            out("\n".join(cols) if cols else "(none)")

    if cb:
        green = [c for c, r in roles.items() if r == "predictor"]
        nokey = [c for c in green if entry_for(cb, c) is None]
        used = {entry_for(cb, c)[0] for c in roles if entry_for(cb, c)}
        out(f"\n== codebook vs workbook ==\npredictor columns without a codebook entry ({len(nokey)}): {nokey}")
        out(f"codebook entries matching no column ({len(set(cb) - used)}): {sorted(set(cb) - used)}")

    out("\n== cell flags per column (n < 10 shown as <10) ==")
    f = sheet.flags.groupby(["column", "flag"]).size().rename("n").reset_index()
    if len(f):
        f["n"] = f["n"].map(show_n)
        out(f.to_string(index=False))
    else:
        out("(none)")

    if levels:
        excl = list(cfg["outcome"]["exclude_if"])
        shown = [c for c, r in roles.items() if r in ("outcome", "predictor")]
        shown += [c for c in excl if c in roles and c not in shown]
        out("\n== answers per column (n < 10 shown as <10; numbers are codes, text only if listed in the codebook) ==")
        for c in shown:
            out(f"{c}:")
            e = _entry(cfg, cb, roles, c)
            one_column = bool(cb) and c in cb and cb[c]["kind"] == "multiselect" and cb[c]["text"]
            listed = set(_listed(cfg, c)) | (_short_answers(df[c]) if roles.get(c) == "outcome" else set())
            for line in (_multi_lines(df[c], e) if one_column else _level_lines(df[c], e, listed)):
                out(line)
        if cb:
            out("\n== multi-select questions: how answers are stored ==")
            for q, e in cb.items():
                if e["kind"] != "multiselect":
                    continue
                split = [c for c in roles if re.fullmatch(re.escape(q) + r"_\d+", c)]
                if q in roles:
                    fmt = multiselect_format(df[q], e)
                    out(f"{q}: one column; cells -> "
                        + ", ".join(f"{k}={n}" for k, n in zip(fmt, show_cells(list(fmt.values())))))
                elif split:
                    out(f"{q}: split columns {split}")
                else:
                    out(f"{q}: no column {q} and no columns {q}_<n> in the workbook")
    out.save(cfg["output_dir"] / "inspect.txt")


# ---------------------------------------------------------------- prepare
def _feature_screen(X, y, spec, min_count):
    """One row per binary feature on these (development) rows: counts and single-feature AUC.
    A backstop for leaks: a lone feature that separates the classes almost perfectly is suspect.
    Rates and AUC are rounded to a step that spans 10+ people in the smaller class, and counts to 10, so
    the difference between two nested features (Q >= 2 against Q >= 3) cannot give a small count away."""
    b = Binarizer(spec=spec, min_count=min_count)
    Z = b.fit_transform(X)
    yv = y.values
    n_pos, n_neg = int((yv == 1).sum()), int((yv == -1).sum())
    step = max(0.05, np.ceil(MIN_CELL / min(n_pos, n_neg) / 0.05) * 0.05)

    def coarse(x, st):
        return f"{round(x / st) * st:.2f}"
    rows = []
    for j, name in enumerate(b.names_):
        z = Z[:, j]
        t_pos, t_neg = int(z[yv == 1].sum()), int(z[yv == -1].sum())

        def rate(k, n):
            return coarse(k / n, step) if k >= 10 and n - k >= 10 else "<10"
        a = auc(yv, z)
        r_pos, r_neg = rate(t_pos, n_pos), rate(t_neg, n_neg)
        hide = f"<{MIN_CELL}" in (r_pos, r_neg)       # n_true and the AUC would give the hidden rate away
        rows.append({"feature": name, "n_true": f"<{MIN_CELL}" if hide else round10(t_pos + t_neg),
                     "rate_unvaccinated": r_pos, "rate_vaccinated": r_neg,
                     "auc": coarse(a, 0.1 if hide else step), "flag": "CHECK" if abs(a - 0.5) > LEAK_AUC else "",
                     "_a": a})
    t = pd.DataFrame(rows, columns=["feature", "n_true", "rate_unvaccinated", "rate_vaccinated", "auc", "flag", "_a"])
    t = t.iloc[(t._a - 0.5).abs().argsort()[::-1]].reset_index(drop=True)
    return t.drop(columns="_a"), len(b.names_)


def prepare(cfg):
    """Clean, define the outcome, recode with the codebook, split. Writes cleaned.csv, splits.csv and
    feature_spec.yaml to derived_dir (cleaned.csv is row-level)."""
    out = Out()
    if _alias_line(cfg):
        out(_alias_line(cfg))
    sheet = _load(cfg)
    o = cfg["outcome"]
    excl = o["exclude_if"]
    for col in excl:
        role = sheet.roles.get(col)
        if role not in ("outcome", "excluded"):
            raise ValueError(f"exclude_if column '{col}' must be blue (outcome) or gray (excluded), "
                             f"not {role or 'absent from the workbook'}")
    protected = list(cfg["protected_groups"])
    extra = [c for c in excl if c not in protected]
    c = clean(sheet, cfg["policy"], audit_columns=protected + extra)
    fb = o["fallback_column"]
    for col in (o["column"], fb):
        if col is not None and col not in c.outcome_sources:
            raise ValueError(f"outcome column '{col}' is not a blue column; "
                             f"outcome columns are: {list(c.outcome_sources.columns)}")
    if fb == o["column"]:
        raise ValueError("fallback_column must differ from the outcome column")
    unvax, vax, sens = o["unvaccinated_values"], o["vaccinated_values"], o["sensitivity_unvaccinated_values"]
    if not unvax or not vax:
        raise ValueError("outcome.unvaccinated_values and outcome.vaccinated_values must both name at least one "
                         "answer: run `inspect --levels` to see the answers of the outcome column(s)")
    y = define_outcome(c.outcome_sources, o["column"], unvax, vax, fb)
    y_s = define_outcome(c.outcome_sources, o["column"], list(unvax) + list(sens), vax, fb) if sens else None
    t = norm_series(c.outcome_sources[o["column"]])
    t_fb = norm_series(c.outcome_sources[fb]) if fb else None
    from_fb = t.isna() & y.notna()            # the main column is blank and the fallback gives an answer

    hits = {col: norm_series(c.audit[col]).isin(code_set(codes)) for col, codes in excl.items()}
    conflict = pd.Series(False, index=y.index)
    for h in hits.values():
        conflict |= h
    defined = y_s.notna() if sens else y.notna()
    n_conflict_by = {col: int((h & defined).sum()) for col, h in hits.items()}
    y, y_s = y.mask(conflict), (y_s.mask(conflict) if sens else None)
    analysed = (y_s if sens else y).notna()
    yk = y[analysed & y.notna()].astype(int)
    if set(yk) != {1, -1}:
        raise ValueError(f"outcome rule yields classes {sorted(set(yk))}; need both +1 and -1 "
                         "(check unvaccinated_values / vaccinated_values against `inspect --levels`)")

    cb = _codebook(cfg)
    if cb:
        X, spec, cinfo = apply_codebook(c.predictors, cb, outcome_columns=list(c.outcome_sources.columns) + list(excl))
    else:
        X, spec, cinfo = c.predictors, {}, None
    X = X[analysed]
    parts = [y.rename("y").astype("Int64")[analysed]]
    if sens:
        parts.append(y_s.rename(SENSITIVITY_COLUMN).astype("Int64")[analysed])
    cleaned = pd.concat(parts + [X, c.audit[protected][analysed].add_prefix(AUDIT_PREFIX)], axis=1)
    cleaned.index.name = "row_id"
    ysplit = (y_s if sens else y)[analysed].astype(int)
    strata = (t.where(t.notna(), t_fb) if fb else t)[analysed].values if sens else None
    splits = make_splits(cleaned.index.values, ysplit.values, seed=cfg["seed"],
                         test_frac=cfg["test_frac"], n_folds=cfg["n_folds"], strata=strata)
    d = cfg["derived_dir"]
    d.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(d / "cleaned.csv")
    splits.to_csv(d / "splits.csv", index=False)
    (d / "feature_spec.yaml").write_text(yaml.safe_dump(spec))

    # ---- aggregate report
    r = c.report
    n_fb_kept = int((from_fb & analysed & y.notna()).sum())
    tables = {col: pd.crosstab(_bucket(c.outcome_sources[o["column"]], _listed(cfg, o["column"])),
                               _bucket(c.audit[col], _listed(cfg, col))) for col in excl}
    # Totals are exact only if every count they are built from is publishable; otherwise a hidden
    # count could be got by subtraction, so totals are rounded to the nearest 10 (and shares to 1%).
    # The parts: flag drops and the overlap of several drop flags, answer cells, conflicts per exclude_if
    # column, per outcome answer (the crosstab cells) and the overlap of exclude_if columns.
    hit_cols = list(hits)
    overlaps = [int((hits[x] & hits[z] & defined).sum()) for i, x in enumerate(hit_cols) for z in hit_cols[i + 1:]]
    flag_overlap = max(0, sum(r["rows_dropped_by_flag"].values()) - (r["n_rows_in"] - r["n_rows_out"]))
    parts_n = (list(r["rows_dropped_by_flag"].values()) + [flag_overlap] + list(n_conflict_by.values()) + overlaps
               + [int(t.isna().sum())] + [int(n) for n in t.value_counts()]
               + ([n_fb_kept, int(t_fb.isna().sum())] + [int(n) for n in t_fb.value_counts()] if fb else [])
               + [int(n) for ct in tables.values() for n in ct.values.ravel()])
    exact = not any(0 < n < MIN_CELL for n in parts_n)
    tot = (lambda n: int(n)) if exact else round10
    pct = (lambda x: f"{x:.1%}") if exact else (lambda x: f"{x:.0%}")
    out(f"rows in sheet: {round10(r['n_rows_in'])}   after dropping respondents: {tot(r['n_rows_out'])}"
        + ("" if exact else "   (totals rounded to 10: some counts below are hidden)"))
    out("respondents dropped by flag: " + (", ".join(f"{k}={show_n(v)}" for k, v in r["rows_dropped_by_flag"].items()) or "none"))
    out(f"\noutcome {o['column']} (answers; n < 10 shown as <10; further cells are hidden when a hidden one could be got by subtraction):")
    for line in _level_lines(c.outcome_sources[o["column"]], _entry(cfg, cb, sheet.roles, o["column"]),
                             _listed(cfg, o["column"])):
        out(line)
    if fb:
        out(f"\nfallback outcome {fb} (used only where {o['column']} is blank):")
        for line in _level_lines(c.outcome_sources[fb], _entry(cfg, cb, sheet.roles, fb), _listed(cfg, fb)):
            out(line)
        out(f"analysis rows labelled from {fb} because {o['column']} is blank: {show_n(n_fb_kept)}")
    out("rows removed from the analysis: blank" + (f" in both {o['column']} and {fb}" if fb else "")
        + " or masked by a cell flag, any answer that is neither unvaccinated_values nor vaccinated_values"
        + (", Not sure (primary run only)" if sens else "") + " -- counts are in the answer tables above")
    for col, codes in excl.items():
        out(f"  conflict with {col} in {list(codes)}: {show_n(n_conflict_by[col])}")
    for col, ct in tables.items():
        out(f"\n{o['column']} (rows) x {col} (columns), retained respondents:")
        out(show_table(ct).to_string())
    out(f"\nanalysis rows (primary outcome): {tot(len(yk))}   unvaccinated (+1): {tot((yk == 1).sum())} "
        f"({pct((yk == 1).mean())})   vaccinated (-1): {tot((yk == -1).sum())}")
    if sens:
        ys = y_s[analysed].astype(int)
        out(f"sensitivity outcome rows: {tot(len(ys))}   unvaccinated (+1): {tot((ys == 1).sum())} "
            f"({pct((ys == 1).mean())})   vaccinated (-1): {tot((ys == -1).sum())}")
    sp = splits.groupby("split").size()
    out(f"development: {tot(sp['dev'])}   test: {tot(sp['test'])}   folds: "
        + ", ".join(str(tot(n)) for n in splits[splits.split == 'dev'].groupby("fold").size()))
    if splits.attrs.get("merged_strata"):
        out(f"note: a small {o['column']} answer group was split together with the larger group of the same outcome "
            "(too few rows to spread over the test set and every fold)")

    out(f"\npredictor columns after recoding: {X.shape[1]}   audit columns: {protected or 'none'}")
    if cinfo:
        out(f"codebook: {len(cinfo['dropped'])} predictor column(s) dropped; "
            f"{len(cinfo['dropped_options'])} multi-select option(s) removed: {cinfo['dropped_options']}")
        for col, why in cinfo["dropped"].items():
            out(f"  dropped {col}: {why}")
        out("blanks filled because the question was not displayed (skip logic): "
            + (", ".join(f"{k}={show_n(v)}" for k, v in cinfo["filled"].items()) or "none"))
        out("numeric columns with non-numeric cells (set to missing): "
            + (", ".join(f"{k}={show_n(v)}" for k, v in cinfo["unreadable_numbers"].items()) or "none"))
        out(f"codebook entries matching no column: {cinfo['unused_entries']}")
    else:
        out("no codebook: text answers in predictor columns become feature names (and appear in feature_screen.csv); "
            "set `codebook:` for any survey with free text or private answers")
    out(f"unreviewed columns left out: {len(r['unreviewed_columns'])}")
    out(f"policy: {r['policy']}")

    dev_rows = splits.loc[(splits.split == "dev") & splits.row_id.isin(yk.index), "row_id"].values
    screen, n_feat = _feature_screen(X.loc[dev_rows], yk.loc[dev_rows], spec, cfg["min_count"])
    out(f"\nbinary features RiskSLIM will see (built on development rows): P = {n_feat}")
    flagged = screen[screen.flag != ""]
    out(f"features with |single-feature AUC - 0.5| > {LEAK_AUC} (possible leak; see feature_screen.csv): "
        + (", ".join(flagged.feature) if len(flagged) else "none"))

    kinds = {i["column"]: i for i in cinfo["columns"]} if cinfo else {}
    cols = pd.DataFrame({"column": list(X.columns),
                         "question": [kinds.get(k, {}).get("question", k) for k in X.columns],
                         "name": [kinds.get(k, {}).get("name", "") for k in X.columns],
                         "kind": [kinds[k]["kind"] if k in kinds else infer_kind(X[k]) for k in X.columns],
                         "n_missing": [round10(X[k].isna().sum()) for k in X.columns]})
    o_dir = cfg["output_dir"]
    o_dir.mkdir(parents=True, exist_ok=True)
    cols.to_csv(o_dir / "columns.csv", index=False)
    screen.to_csv(o_dir / "feature_screen.csv", index=False)
    out(f"wrote {d / 'cleaned.csv'}, {d / 'splits.csv'}, {d / 'feature_spec.yaml'} (row-level: keep them inside the data folder)")
    out(f"wrote {o_dir / 'columns.csv'} and {o_dir / 'feature_screen.csv'}")
    out.save(o_dir / "prepare.txt")


def read_derived(derived_dir, outcome="y"):
    """Read cleaned.csv / splits.csv for one outcome coding ("y", or SENSITIVITY_COLUMN). Rows where that
    outcome is blank are dropped from both. Only an empty cell is missing: "None" or "NA" are data."""
    d = Path(derived_dir)
    cleaned = pd.read_csv(d / "cleaned.csv", index_col="row_id", keep_default_na=False, na_values=[""])
    splits = pd.read_csv(d / "splits.csv")
    if set(splits.row_id) != set(cleaned.index):
        raise ValueError("splits.csv and cleaned.csv cover different participants; rerun `prepare`")
    if outcome not in cleaned:
        raise ValueError(f"cleaned.csv has no '{outcome}' column (set outcome.sensitivity_unvaccinated_values and rerun `prepare`)")
    keep = cleaned[outcome].notna()
    audit_cols = [c for c in cleaned if c.startswith(AUDIT_PREFIX)]
    y_cols = [c for c in ("y", SENSITIVITY_COLUMN) if c in cleaned]
    audit = cleaned.loc[keep, audit_cols].rename(columns=lambda c: c[len(AUDIT_PREFIX):])
    splits = splits[splits.row_id.isin(cleaned.index[keep])].reset_index(drop=True)
    return cleaned.loc[keep].drop(columns=y_cols + audit_cols), cleaned.loc[keep, outcome].astype(int), audit, splits


def read_spec(derived_dir):
    """Binarizer spec written by `prepare` (empty without a codebook)."""
    p = Path(derived_dir) / "feature_spec.yaml"
    return (yaml.safe_load(p.read_text()) or {}) if p.exists() else {}


# ---------------------------------------------------------------- fit
def _opts(cfg):
    return dict(max_coef=cfg["max_coef"], max_runtime=cfg["max_runtime"],
                init_max_runtime=cfg["init_max_runtime"], seed=cfg["seed"])


def fit(cfg, sensitivity=False):
    """Fit RiskSLIM (all predictors, and the public-records subset) plus baselines on development
    data only, then evaluate on the test set once at the end. sensitivity=True uses the alternative
    outcome coding (same participants and folds) and writes to outputs/sensitivity_notsure/."""
    out = Out()
    X, y, audit, splits = read_derived(cfg["derived_dir"], SENSITIVITY_COLUMN if sensitivity else "y")
    out_dir = cfg["output_dir"] / SENSITIVITY_DIR if sensitivity else cfg["output_dir"]
    only = cfg["only_columns"]
    if only:                     # restricts every model; the recoding in `prepare` is unaffected
        missing = [c for c in only if c not in X.columns]
        if missing:
            raise ValueError(f"only_columns not among the predictors: {missing}")
        X = X[list(only)]
        out(f"restricted to the {len(only)} predictor columns in only_columns")
    sets = {"all": list(X.columns)}
    pub = cfg["public_records_columns"]
    if pub:
        missing = [c for c in pub if c not in X.columns]
        if missing:
            raise ValueError(f"public_records_columns not among the predictors: {missing}")
        sets["public_records"] = list(pub)
    bk = {"spec": read_spec(cfg["derived_dir"]), "min_count": cfg["min_count"]}
    n_fits = len(sets) * (cfg["n_folds"] * len(cfg["size_grid"]) * len(cfg["multipliers"]) + 1)
    out(f"{n_fits} RiskSLIM fits; worst case about "
        f"{n_fits * (cfg['max_runtime'] + cfg['init_max_runtime']) / 60:.0f} min")

    dev = splits.loc[splits.split == "dev", "row_id"].values
    test = splits.loc[splits.split == "test", "row_id"].values

    # ---- development data only: size selection by inner CV, then the final refit
    fitted, cvs = {}, []
    for label, cols in sets.items():
        chosen, mult, cv = cv_select_size(X[cols], y, splits, cfg["size_grid"], bin_kwargs=bk,
                                          screen_k=cfg["screen_k"], multiplier_grid=cfg["multipliers"],
                                          **_opts(cfg))
        cv.insert(0, "model", f"riskslim_{label}")
        cvs.append(cv)
        fitted[f"riskslim_{label}"] = (fit_score(X.loc[dev, cols], y.loc[dev].values, chosen,
                                                 bin_kwargs=bk, screen_k=cfg["screen_k"], multiplier=mult,
                                                 **_opts(cfg)), cols, chosen)
        out(f"riskslim_{label}: size {chosen}, multiplier {mult:g}, "
            f"MIP gap {fitted[f'riskslim_{label}'][0].info['optimality_gap']:.3g}")
    ceiling = cv_dense_ceiling(X, y, splits, bin_kwargs=bk, screen_k=cfg["screen_k"])

    main, _, R = fitted["riskslim_all"]
    Zdev = main.binarizer.transform(X.loc[dev])
    base = {"rounded_lr_all": rounded_lr(Zdev, y.loc[dev].values, R)[0],
            "fasterrisk_all": fasterrisk(Zdev, y.loc[dev].values, R, cfg["max_coef"])}

    # ---- test set, evaluated once
    ytest = y.loc[test].values
    risks = {k: m.risk(X.loc[test, cols]) for k, (m, cols, _) in fitted.items()}
    Ztest = main.binarizer.transform(X.loc[test])
    risks.update({k: b.risk(Ztest) for k, b in base.items()})
    dev_risks = {k: m.risk(X.loc[dev, cols]) for k, (m, cols, _) in fitted.items()}
    dev_risks.update({k: b.risk(Zdev) for k, b in base.items()})

    cv_all = pd.concat(cvs, ignore_index=True)
    models = []
    for k in risks:
        rho = fitted[k][0].rho if k in fitted else base[k].rho
        row = {"model": k, "size_limit": fitted[k][2] if k in fitted else R,
               "multiplier": fitted[k][0].multiplier if k in fitted else base[k].multiplier,
               "n_features": int(np.count_nonzero(rho[1:])), "intercept": rho[0],
               "train_log_loss": log_loss(y.loc[dev].values, dev_risks[k]),
               "mip_gap": fitted[k][0].info["optimality_gap"] if k in fitted else np.nan}
        models.append(row)

    points = [pd.DataFrame({"model": k, "feature": ["(Intercept)"] + list(m.points_table().feature),
                            "points": [m.intercept] + list(m.points_table().points)})
              for k, (m, _, _) in fitted.items()]
    for k, b in base.items():            # the baselines' cards, on the same binary features as riskslim_all
        used = np.flatnonzero(b.rho[1:])
        used = used[np.argsort(-np.abs(b.rho[1:][used]), kind="stable")]
        points.append(pd.DataFrame({"model": k, "feature": ["(Intercept)"] + [main.binarizer.names_[j] for j in used],
                                    "points": np.r_[b.rho[0], b.rho[1:][used]].astype(int)}))
    tables = {
        "points": pd.concat(points, ignore_index=True),
        "score_to_risk": pd.concat([m.risk_table().assign(model=k) for k, (m, _, _) in fitted.items()])[
            ["model", "score", "risk"]],
        "models": pd.DataFrame(models),
        "test_metrics": metrics_table(ytest, risks, n_boot=cfg["n_boot"], seed=cfg["seed"]),
        "reliability_by_score": pd.concat(
            [score_table(m.score(X.loc[test, cols]), ytest, risks[k]).assign(model=k)
             for k, (m, cols, _) in fitted.items()], ignore_index=True),
        "cv_size_selection": cv_all,
        "cv_dense_ceiling": ceiling,
    }
    if cfg["protected_groups"]:
        a = audit.loc[test]
        tables["fairness"] = pd.concat(
            [fairness_table(a, ytest, risks[k], cfg["outreach_cutoff"], bins=cfg["protected_groups"]).assign(model=k)
             for k in fitted], ignore_index=True)

    notes = [f"development {show_n(len(dev))}, test {show_n(len(test))} participants; seed {cfg['seed']}",
             f"size grid {cfg['size_grid']}, points in [-{cfg['max_coef']}, {cfg['max_coef']}], "
             f"max {cfg['max_runtime']:.0f}s per fit",
             f"multiplier grid {cfg['multipliers']}: risk = sigmoid(score / multiplier), so one point is "
             f"1/multiplier log-odds; riskslim_all chose {main.multiplier:g}. Points stay in [-{cfg['max_coef']}, "
             f"{cfg['max_coef']}], so a feature's weight is capped at {cfg['max_coef']}/multiplier log-odds "
             "(a larger multiplier gives finer steps but a lower cap)",
             "the dense logistic regression ceiling is scored on the same development folds only; "
             "the test set never enters it",
             (f"each fit first keeps the {cfg['screen_k']} strongest features (L1 logistic regression on its own "
              "training rows only)" if cfg["screen_k"] else "no feature screen before RiskSLIM"),
             "baselines (rounded L1-LR, FasterRisk) use RiskSLIM's features and its chosen size",
             "the test set was evaluated by this run; changing the config and re-running means it is no longer untouched"]
    if sensitivity:
        notes.insert(0, "SENSITIVITY RUN: 'Not sure' counted as unvaccinated; same participants and folds as the primary run")
    if only:
        notes.insert(0, f"RESTRICTED RUN: every model (including 'all') uses only these {len(only)} predictor columns: "
                        + "; ".join(only))
    write_report(out_dir, tables, notes)
    (out_dir / "config_used.yaml").write_text(yaml.safe_dump({k: str(v) if isinstance(v, Path) else v
                                                             for k, v in cfg.items()}))
    out(f"wrote {out_dir}/summary.md and {len(tables)} tables")
    bad = tables["models"].query("mip_gap > 0.05")
    if len(bad):
        out(f"WARNING: MIP gap above 5% for {list(bad.model)} (raise max_runtime)")
    out.save(out_dir / "fit.txt")


# ---------------------------------------------------------------- audit
def _audit_cells(Xt, q):
    """Exclusive groups for question q: label -> boolean mask over the test rows, tiling every row once.

    A multi-select question (predictor columns "q: option", 0/1, all blank when it was not answered) gives
    "option only" for each option, "2+ options", "none of the listed options" and "no answer".
    A single categorical column gives one group per answer ("no answer" for blanks); its answers are printed
    as they are in the predictor frame, so use it only for codebook-coded columns.
    Overlapping groups ("includes option") are deliberately not offered: next to the exclusive groups they
    would give away the size of every "chose this option and another one" group by subtraction.
    """
    if q in Xt.columns:
        s = Xt[q].astype(object).where(Xt[q].notna(), "no answer").astype(str)
        return {str(g): (s == g).values for g in sorted(s.unique())}
    cols = [c for c in Xt.columns if c.startswith(f"{q}: ")]
    if not cols:
        raise ValueError(f"audit_question {q!r}: no predictor column named {q!r} or starting with '{q}: '")
    names = [c[len(q) + 2:] for c in cols]
    answered = Xt[cols].notna().any(axis=1).values
    chosen = (Xt[cols].fillna(0).to_numpy() == 1)
    k = chosen.sum(axis=1)
    cells = {f"{n} only": answered & (k == 1) & chosen[:, j] for j, n in enumerate(names)}
    cells.update({"2+ options": answered & (k >= 2), "none of the listed options": answered & (k == 0),
                  "no answer": ~answered})
    return cells


def _age_cells(birth_year, survey_date, cutoff):
    """(label -> boolean mask, age). Age = year of the survey date minus birth year, so a person whose difference is
    cutoff + 1 may still be cutoff years old. A blank or unreadable value, or an age outside 18-100, is "age unknown"."""
    year = pd.to_datetime(survey_date, errors="coerce").dt.year
    age = year.where(year.between(2000, 2100)) - pd.to_numeric(birth_year, errors="coerce")
    age = age.where(age.between(18, 100))
    return {f"{cutoff} and under": (age <= cutoff).values, f"{cutoff + 1} and over": (age > cutoff).values,
            "age unknown": age.isna().values}, age


def _audit_age(cfg, X):
    """Age cells for the rows of X. The birth year comes from X; the survey date is read from the workbook."""
    a = cfg["audit_age"]
    if not a or set(a) != {"birth_year", "survey_date", "cutoff"}:
        raise ValueError("set audit_age in the config, e.g. audit_age: {birth_year: birthyr, survey_date: StartDate, cutoff: 26}")
    raw = _load(cfg).values
    gone = [c for c, frame in ((a["birth_year"], X), (a["birth_year"], raw), (a["survey_date"], raw)) if c not in frame]
    if gone:
        raise ValueError(f"audit_age: no column named {gone[0]!r}")
    raw = raw.reindex(X.index)
    born = pd.to_numeric(X[a["birth_year"]], errors="coerce")
    if not (born.isna() | (pd.to_numeric(raw[a["birth_year"]], errors="coerce") == born)).all():
        raise ValueError("the workbook no longer lines up with cleaned.csv (birth years differ); rerun `prepare` and `fit`")
    cells, age = _age_cells(born, raw[a["survey_date"]], a["cutoff"])
    if age.isna().mean() > 0.5:
        raise ValueError(f"no age for most participants: check that {a['survey_date']!r} holds dates and "
                         f"{a['birth_year']!r} holds four-digit years")
    return cells, age


def audit(cfg, rows="test", by=None):
    """Score the finished riskslim_all card by group of cfg["audit_question"]. Nothing is refit.

    by="age" groups by cfg["audit_age"] (at or under the cutoff, over it) instead; its files are fairness_age*.

    rows="test" (default): the test rows only, the out-of-sample audit. rows="dev+test": every labelled
    participant. The development rows are the data the card was fit on, so that table describes how the card
    treats its training data (more people per group, but not an estimate for new people). It goes to its own
    files, fairness_<q>_dev_test.*, and never replaces the test-only table.

    The card (points.csv, models.csv) is applied to the test rows after refitting only the Binarizer, which
    uses no labels, on the development rows. The result must reproduce the n, AUC, log-loss and Brier score
    that `fit` wrote to test_metrics.csv (AUC alone would not notice a wrong intercept), otherwise it stops: the card and the data have drifted apart, so rerun `fit`.
    Output: aggregates only. The groups tile the scored rows (each participant in exactly one), with small ones
    pooled until each has 10+ vaccinated and 10+ unvaccinated people. audit_table then hides any rate that would
    give a count under 10 away, directly or by subtraction. For dev+test both rules also hold on the development
    rows alone, which a reader can get as that table minus the test table.
    """
    q = by or cfg["audit_question"]
    if not q:
        raise ValueError("set audit_question in the config, e.g. audit_question: Q5")
    if rows not in ("test", "dev+test"):
        raise ValueError(f"rows must be 'test' or 'dev+test', not {rows!r}")
    out, o_dir = Out(), cfg["output_dir"]
    X, y, _, splits = read_derived(cfg["derived_dir"])
    dev = splits.loc[splits.split == "dev", "row_id"].values
    test = splits.loc[splits.split == "test", "row_id"].values
    scored = test if rows == "test" else np.concatenate([dev, test])

    points = pd.read_csv(o_dir / "points.csv")
    card = points[points.model == "riskslim_all"].set_index("feature")["points"].astype(float)
    models = pd.read_csv(o_dir / "models.csv").set_index("model")
    mult = float(models.loc["riskslim_all", "multiplier"]) if "multiplier" in models else 1.0
    intercept = float(card.pop("(Intercept)"))
    b = Binarizer(spec=read_spec(cfg["derived_dir"]), min_count=cfg["min_count"]).fit(X.loc[dev])
    gone = [f for f in card.index if f not in b.names_]
    if gone:
        raise ValueError(f"the card uses features the data no longer gives: {gone}; rerun `fit`")
    Z = pd.DataFrame(b.transform(X.loc[scored]), columns=b.names_)[list(card.index)].to_numpy(float)
    risk_scored = sigmoid((intercept + Z @ card.to_numpy()) / mult)
    risk, ytest = risk_scored[len(scored) - len(test):], y.loc[test].values      # test rows are last in `scored`

    tm = pd.read_csv(o_dir / "test_metrics.csv").set_index("model").loc["riskslim_all"]
    same = {m: abs(f(ytest, risk) - float(tm[m])) <= 1e-4 for m, f in (("auc", auc), ("log_loss", log_loss), ("brier", brier))}
    if len(test) != int(tm["n_test"]) or not all(same.values()):      # AUC alone cannot see a wrong intercept or multiplier
        raise ValueError("this card does not reproduce the n, AUC, log-loss and Brier score in test_metrics.csv "
                         f"(differs: {[m for m, ok in same.items() if not ok]}); the data, splits or config changed "
                         "since `fit`. Rerun `fit`, then `audit`")

    ys = y.loc[scored].values
    if by == "age":
        cells, age = _audit_age(cfg, X.loc[scored])
    else:
        cells = _audit_cells(X.loc[scored], q)
    everyone = np.ones(len(ys), dtype=bool)
    parts = [np.arange(len(ys)) < len(dev)] if rows == "dev+test" else []        # dev rows come first in `scored`
    cells = pool_small(cells, [s & (ys == c) for s in (everyone, *parts) for c in (1, -1)])
    table = audit_table(cells, ys, risk_scored, cfg["outreach_cutoff"], cfg["n_boot"], cfg["seed"], parts=parts)
    stem = f"fairness_{q}" if rows == "test" else f"fairness_{q}_dev_test"
    table.to_csv(o_dir / f"{stem}.csv", index=False, float_format="%.4g")

    who = "test" if rows == "test" else "development + test"
    out(f"Fairness audit of riskslim_all on the {show_n(len(scored))} {who} participants, by {q}.")
    out(f"Card: intercept {intercept:g}, multiplier {mult:g}; flagged as unvaccinated when risk >= {cfg['outreach_cutoff']}.")
    out(f"Check: n, AUC, log-loss and Brier score on the test rows match test_metrics.csv (AUC {auc(ytest, risk):.3f}).")
    if rows == "dev+test":
        out(f"IN-SAMPLE WARNING: the {show_n(len(dev))} development rows are the data the card was fit on (AUC on them "
            f"{auc(ys[:len(dev)], risk_scored[:len(dev)]):.3f}, on the test rows {auc(ytest, risk):.3f}). This table shows how the "
            f"card treats its training data, with more people per group; it is not an estimate for new people. "
            f"The out-of-sample table is fairness_{q}.csv.")
    out("A '-' means the number is hidden because it, alone or by subtracting rows, would give away a count under 10 "
        "(so a large group can be blank too). selection_rate is shown only where fnr and fpr both are.")
    if rows == "dev+test":
        out("The same minimum applies to the development rows alone: this table minus the test table would show them.")
    if by == "age":
        a = cfg["audit_age"]
        edge, over = (age == a["cutoff"] + 1).values, (age > a["cutoff"]).values
        out(f"Age = year of {a['survey_date']} minus {a['birth_year']} (only the birth year is available), so it can be "
            f"one year high. A small or empty 'age unknown' group is pooled with another group.")
        shown = (everyone, *parts, *(~m for m in parts))       # all rows, development rows, test rows: a part under 10 would follow from the total
        if all(min((s & edge).sum(), (s & over & ~edge).sum()) >= MIN_CELL for s in shown):
            out(f"{edge.sum()} participants counted as {a['cutoff'] + 1} may in fact be {a['cutoff']}.")
        else:
            out(f"The number counted as {a['cutoff'] + 1}, who may in fact be {a['cutoff']}, is not shown (small count).")
    out()
    if len(cells) == 1:
        out("NO BREAKDOWN on these rows: the groups are too small to report separately, so they are all pooled.")
    out("Groups (each participant in exactly one; pooled until each has 10+ vaccinated and 10+ unvaccinated):")
    out(table.to_string(index=False, na_rep="-", float_format=lambda v: f"{v:.3f}"))
    out()
    out("gap_fnr = group FNR minus overall FNR (FNR = share of unvaccinated people the card does not flag); "
        "gap_calibration = (mean_risk - prevalence) for the group minus the same for everyone. "
        "Intervals are 95% (Wilson for rates, bootstrap for AUC and xauc0).")
    out("mean_risk, auc and xauc0 are rounded to 2 decimals (finer values can be solved for hidden counts).")
    out("xauc0 = chance that a random unvaccinated participant (any group) gets a higher risk than a random vaccinated "
        "participant of this group, ties counting 1/2 (balanced xAUC_0, Kallus & Zhou 2019). Lower means the group's "
        "vaccinated members are more often ranked like unvaccinated people.")
    out.save(o_dir / f"{stem}.txt")
    out(f"wrote {o_dir / f'{stem}.csv'} and {o_dir / f'{stem}.txt'}")
