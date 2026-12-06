"""Codebook: deterministic recoding of a survey's coded answers into model-ready predictors.

Every green (predictor) column must have an entry. Recoding looks at one respondent's answers at a
time and never at other respondents, so it is leak-free and can run before the train/test split.
Entries are keyed by column name, by question id for multi-select questions (Q5 covers Q5 or
Q5_1, Q5_2, ...), or by a glob such as `Q50_*` or `*_TEXT`; an exact key beats a glob.

  kind        nominal     unordered choice: codes become label text -> `col = label` features
              binary      two choices; `positive` is the code that becomes the feature
              ordinal     ordered choice: codes become ranks -> `col >= label` features
              numeric     a number typed in by the respondent
              multiselect "select all that apply": one 0/1 column per option, `Q5: Asian`
              exclude / text   column is not a predictor (reason is reported)
  labels      {code: short label}, shown in feature names
  order       ordinal only: codes from lowest to highest (default: ascending code)
  n_levels    ordinal without labels: valid codes are 1..n_levels
  nonresponse codes set to missing ("Decline to answer", "I don't know")
  drop_options  multiselect: options removed (e.g. ones that reveal the outcome)
  shown_if    {control column: [codes or ">0"-style conditions]} the question was displayed only
              then; with hidden_value, a blank where it was NOT displayed (and the control holds a
              real answer) becomes that code. Multi-select: all options become 0.
  text        {code: [extra wordings]} other ways the workbook writes an option (a typo in the
              questionnaire, say). Used only with a questionnaire; ignored otherwise.

Codes are the option numbers of the questionnaire. When the workbook stores the chosen option's TEXT
rather than its number (Qualtrics "choice text"), pass the questionnaire to load_codebook: each code
then also gets its option wording, and a cell is read by that wording only, never by its number (a
number in such a workbook is an option such as "1" or "10%", not a code).

Messages name columns and counts, never answers.
"""
import fnmatch
import operator
import re
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .load import code_set, norm_code, norm_series, norm_text
from .metrics import show_n
from .questionnaire import question_of, spellings

KINDS = {"nominal", "binary", "ordinal", "numeric", "multiselect", "exclude", "text"}
CHOICE = {"nominal", "binary", "ordinal", "multiselect"}
DROPPED = {"exclude", "text"}
_KEYS = {"kind", "name", "labels", "order", "n_levels", "nonresponse", "drop_options", "positive",
         "shown_if", "hidden_value", "reason", "text"}
_CODE_LIST = re.compile(r"^\s*-?\d+(\s*,\s*-?\d+)*\s*$")
_COND = re.compile(r"^\s*(>=|<=|>|<)\s*(-?\d+(?:\.\d+)?)\s*$")
_OPS = {">=": operator.ge, "<=": operator.le, ">": operator.gt, "<": operator.lt}
_UNKNOWN = "\0unknown"


def code_sort(c):
    try:
        return (0, float(c), c)
    except ValueError:
        return (1, 0.0, c)


def _as_lists(shown_if):
    if not isinstance(shown_if, dict):
        return shown_if
    return {str(k): list(v) if isinstance(v, (list, tuple)) else [v] for k, v in shown_if.items()}


def _wordings(opts, extra=None):
    """{code: [normalized wordings]} for a question's options. A code's full text always wins a clash; a
    shortened spelling that another option shares or uses as its full text is ambiguous and is dropped for
    every option (name it under `text:` to keep it). `extra` adds wordings per code."""
    extra = {norm_code(c): v if isinstance(v, (list, tuple)) else [v] for c, v in (extra or {}).items()}
    text, taken = {}, {}
    for code in sorted(opts, key=code_sort):
        full = spellings(opts[code])[0]
        if full in taken:
            raise ValueError(f"options {taken[full]} and {code} of the same question read alike; "
                             "the workbook could not tell them apart")
        taken[full] = code
        text[code] = [full]
    short = {code: spellings(opts[code])[1:] for code in opts}
    claims = {}
    for ws in short.values():
        for w in ws:
            claims[w] = claims.get(w, 0) + 1
    for code in sorted(opts, key=code_sort):
        # a shortened spelling that two options share is ambiguous: neither takes it; `text:` can name it
        for w in [w for w in short[code] if claims[w] == 1] + [norm_code(x) for x in extra.get(code, [])]:
            if w and w not in taken:
                taken[w] = code
                text[code].append(w)
    return text


def _from_questionnaire(key, n, extra, questionnaire):
    """(option text per code, wordings per code) of a choice entry, checked against the questionnaire."""
    q = question_of(key)
    opts = questionnaire.get(q) if q else None
    if not opts:
        raise ValueError(f"codebook entry {key!r}: the questionnaire has no numbered options for "
                         f"{q or 'this key'} (a free-entry number is kind numeric)")
    used = set(n["labels"]) | set(n["order"]) | n["nonresponse"]
    absent = sorted((used | n["drop_options"] | {c for c in (n["positive"], n["hidden_value"]) if c}) - set(opts),
                    key=code_sort)
    if absent:
        raise ValueError(f"codebook entry {key!r}: code(s) {absent} are not options of {q} in the questionnaire")
    unused = sorted(set(opts) - used, key=code_sort)
    if unused:
        raise ValueError(f"codebook entry {key!r}: option(s) {unused} of {q} have no label, order or "
                         "nonresponse entry (an answer there would stop `prepare`)")
    stray = sorted({norm_code(c) for c in extra} - set(opts), key=code_sort)
    if stray:
        raise ValueError(f"codebook entry {key!r}: 'text' lists code(s) {stray} that are not options of {q}")
    return dict(opts), _wordings(opts, extra)


def options_entry(opts):
    """A bare entry (options only) for a column the codebook does not recode, such as the outcome."""
    return {"kind": "nominal", "name": "", "labels": {}, "order": sorted(opts, key=code_sort),
            "nonresponse": set(), "drop_options": set(), "positive": None, "shown_if": None, "reason": None,
            "hidden_value": None, "text": _wordings(opts), "option": dict(opts)}


def load_codebook(path, questionnaire=None):
    """Read and validate codebook.yaml -> {key: entry}. Codes are stored as normalized text.

    questionnaire: {question: {code: option text}} from questionnaire.read_options, for a workbook that
    stores option text. Every choice entry then gets `text` (wordings per code) and `option` (the
    questionnaire's text per code), and is checked against the questionnaire's options."""
    raw = yaml.safe_load(Path(path).read_text()) or {}
    cb = {}
    for key, e in raw.items():
        key = str(key)
        if not isinstance(e, dict) or e.get("kind") not in KINDS:
            raise ValueError(f"codebook entry {key!r}: 'kind' must be one of {sorted(KINDS)}")
        if set(e) - _KEYS:
            raise ValueError(f"codebook entry {key!r}: unknown keys {sorted(set(e) - _KEYS)}")
        kind = e["kind"]
        labels = {norm_code(k): str(v) for k, v in (e.get("labels") or {}).items()}
        if any(isinstance(v, bool) for v in (e.get("labels") or {}).values()):
            raise ValueError(f"codebook entry {key!r}: a label was read as a YAML true/false "
                             "(an unquoted No or Yes); put every label in quotes")
        clash = [k for k, v in labels.items() if norm_code(v) in labels and norm_code(v) != k]
        if clash:
            raise ValueError(f"codebook entry {key!r}: the label of code(s) {clash} equals another code "
                             "(ambiguous); reword the label")
        order = [norm_code(c) for c in e.get("order") or []]
        n = {"kind": kind, "name": str(e.get("name", key)), "labels": labels, "order": order,
             "nonresponse": code_set(e.get("nonresponse") or []),
             "drop_options": code_set(e.get("drop_options") or []),
             "positive": norm_code(e["positive"]) if "positive" in e else None,
             "shown_if": _as_lists(e.get("shown_if")), "reason": e.get("reason"),
             "hidden_value": norm_code(e["hidden_value"]) if "hidden_value" in e else None}
        n["text"], n["option"] = {}, {}
        if e.get("text") and kind not in CHOICE:
            raise ValueError(f"codebook entry {key!r}: 'text' needs a nominal, binary, ordinal or multiselect kind")
        if kind in ("nominal", "binary", "multiselect") and not labels:
            raise ValueError(f"codebook entry {key!r}: kind {kind} needs 'labels'")
        if kind == "ordinal":
            valid = order or sorted(labels, key=code_sort) or [str(i) for i in range(1, int(e.get("n_levels", 0)) + 1)]
            if not valid:
                raise ValueError(f"codebook entry {key!r}: ordinal needs 'order', 'labels' or 'n_levels'")
            if order and labels and set(order) - set(labels):
                raise ValueError(f"codebook entry {key!r}: 'order' lists codes that have no label")
            n["order"] = valid
        elif kind in ("nominal", "binary", "multiselect"):
            n["order"] = sorted(labels, key=code_sort)
        if kind == "binary" and (len(labels) != 2 or n["positive"] not in labels):
            raise ValueError(f"codebook entry {key!r}: binary needs exactly 2 labels and a 'positive' code")
        if n["shown_if"] is not None:
            if kind not in ("nominal", "binary", "ordinal", "multiselect") or not (
                    isinstance(n["shown_if"], dict) and len(n["shown_if"]) == 1):
                raise ValueError(f"codebook entry {key!r}: shown_if needs exactly one control column "
                                 "and a nominal, binary, ordinal or multiselect kind")
            if kind != "multiselect" and n["hidden_value"] not in set(n["order"]):
                raise ValueError(f"codebook entry {key!r}: hidden_value must be one of its codes")
        elif n["hidden_value"] is not None:
            raise ValueError(f"codebook entry {key!r}: hidden_value without shown_if")
        if questionnaire is not None and kind in CHOICE:
            n["option"], n["text"] = _from_questionnaire(key, n, e.get("text") or {}, questionnaire)
        cb[key] = n
    return cb


def entry_for(cb, column):
    """(key, entry) that covers a sheet column, or None."""
    if column in cb:
        return column, cb[column]
    for q, e in cb.items():
        if e["kind"] == "multiselect" and re.fullmatch(re.escape(q) + r"_\d+", column):
            return q, e
    for pat, e in cb.items():
        if any(ch in pat for ch in "*?[") and fnmatch.fnmatchcase(column, pat):
            return pat, e
    return None


def _matches(t, series, conds):
    """Rows whose answer `t` (codes) is one of the listed codes, or whose number in `series` satisfies a
    ">0"-style condition."""
    codes = {norm_code(c) for c in conds if not (isinstance(c, str) and _COND.match(c))}
    hit = t.isin(codes - {None})
    num = pd.to_numeric(series, errors="coerce")
    for c in conds:
        m = _COND.match(c) if isinstance(c, str) else None
        if m:
            hit |= _OPS[m.group(1)](num, float(m.group(2))).fillna(False)
    return hit


def _hidden(df, e, res, outcome_columns, who, chain=()):
    """Rows where the question was not displayed although the control column holds a real answer,
    or where the control question itself was not displayed (a chain such as Q89 -> Q90 -> Q91)."""
    (ctrl, conds), = e["shown_if"].items()
    if ctrl in outcome_columns:
        raise ValueError(f"column {who!r}: shown_if refers to outcome column {ctrl!r}; "
                         "that would leak the outcome (exclude the column instead)")
    if ctrl not in df.columns or ctrl in chain or ctrl == who:
        raise ValueError(f"column {who!r}: shown_if control {ctrl!r} is not a predictor column "
                         "(or the controls form a loop)")
    ce = res[ctrl][1] if res.get(ctrl) else None
    if ce and ce["text"] and any(isinstance(c, str) and _COND.match(c) for c in conds):
        raise ValueError(f"column {who!r}: shown_if condition on {ctrl!r} compares a number, but {ctrl!r} is read "
                         "as option text; list the option codes instead")
    t = _answers(df[ctrl], ce) if ce and ce["kind"] in ("nominal", "binary", "ordinal") else norm_series(df[ctrl])
    nonresponse = ce["nonresponse"] if ce else set()
    hidden = t.notna() & ~_matches(t, df[ctrl], conds) & ~t.isin(nonresponse)
    if ce and ce["shown_if"]:
        hidden |= _hidden(df, ce, res, outcome_columns, ctrl, chain + (who,)) & t.isna()
    return hidden


def code_map(e):
    """normalized answer -> code, for every answer the question accepts. With questionnaire wordings only
    those are accepted: in a workbook of option text a number is an option such as "1", not a code."""
    if e["text"]:
        return {w: code for code, ws in e["text"].items() for w in ws}
    m = {c: c for c in list(e["order"]) + list(e["labels"]) + sorted(e["nonresponse"])}
    for code, label in e["labels"].items():
        m.setdefault(norm_code(label), code)
    return m


def _answers(series, e):
    """Each answer as its code: None for a blank, _UNKNOWN for an answer the codebook does not know."""
    cm = code_map(e)
    return norm_series(series).map(lambda v: None if v is None else cm.get(v, _UNKNOWN))


def _recode(series, e, hidden):
    """Series of codes (text) with NaN for blank/nonresponse; also (n unknown answers, n filled)."""
    mapped = _answers(series, e)
    blank = mapped.isna()
    unknown = mapped == _UNKNOWN
    mapped = mapped.mask(unknown, np.nan)
    filled = pd.Series(False, index=series.index)
    if hidden is not None:
        filled = hidden & blank
        mapped = mapped.mask(filled, e["hidden_value"])
    return mapped.mask(mapped.isin(e["nonresponse"]), np.nan), int(unknown.sum()), int(filled.sum())


def _wording_pairs(e):
    """(normalized wording, code) pairs, longest first, for reading a cell of comma-joined options."""
    if e["text"]:
        pairs = [(w, c) for c, ws in e["text"].items() for w in ws]
    else:
        pairs = [(norm_text(lab), c) for c, lab in e["labels"].items()]
    return sorted(pairs, key=lambda x: -len(x[0]))


def _parse_multi(v, e, pairs):
    """Codes chosen in one cell of a single-column multi-select: set, None (blank) or False (unreadable)."""
    t = norm_code(v)
    if t is None:
        return None
    valid = set(e["labels"]) | e["nonresponse"]
    text = str(v)
    if not e["text"] and (not isinstance(v, str) or _CODE_LIST.match(text)):
        codes = {norm_code(x) for x in text.split(",")}
        return codes if codes <= valid else False
    low, codes = norm_text(text), set()
    for wording, code in pairs:
        if wording in low:
            codes.add(code)
            low = low.replace(wording, "\0")
    return codes if codes and not re.sub(r"[\0,;|.\s]+", "", low) else False


def multiselect_format(series, e):
    """Aggregate shape of a single-column multi-select: counts of blank / code-list / label-text /
    unreadable cells. Never returns cell text."""
    pairs = _wording_pairs(e)
    counts = {"blank": 0, "code list": 0, "label text": 0, "unreadable": 0}
    for v in series:
        if norm_code(v) is None:
            counts["blank"] += 1
        elif _parse_multi(v, e, pairs) is False:
            counts["unreadable"] += 1
        elif not e["text"] and (not isinstance(v, str) or _CODE_LIST.match(str(v))):
            counts["code list"] += 1
        else:
            counts["label text"] += 1
    return counts


def multiselect_counts(series, e):
    """Aggregate counts for a single-column multi-select: {option: n selecting it}, plus n answering at
    all and n unreadable. Never returns cell text."""
    pairs = _wording_pairs(e)
    parsed = series.map(lambda v: _parse_multi(v, e, pairs))
    sets = parsed[parsed.map(lambda p: isinstance(p, set))]
    per = {c: int(sets.map(lambda p, c=c: c in p).sum()) for c in list(e["order"]) + sorted(e["nonresponse"])}
    return per, int(len(sets)), int((parsed == False).sum())  # noqa: E712 - False marks an unreadable cell


def _multiselect(df, cols, q, e, hidden):
    idx = df.index
    sel = {c: pd.Series(False, index=idx) for c in set(e["labels"]) | e["nonresponse"]}
    answered, bad, pairs = pd.Series(False, index=idx), 0, _wording_pairs(e)
    for col in cols:
        if col == q:
            parsed = df[col].map(lambda v: _parse_multi(v, e, pairs))
            bad += int((parsed == False).sum())  # noqa: E712 - False marks an unreadable cell
            for c in sel:
                sel[c] |= parsed.map(lambda p: isinstance(p, set) and c in p)
            answered |= parsed.map(lambda p: isinstance(p, set))
        else:
            code = norm_code(col[len(q) + 1:])
            if code not in sel:
                raise ValueError(f"column {col!r} is not an option of codebook multiselect {q!r}")
            t = norm_series(df[col])
            answered |= t.notna()
            sel[code] |= t.notna() & (t != "0")
    declined = pd.Series(False, index=idx)
    for c in e["nonresponse"] & set(sel):
        declined |= sel[c]
    filled = pd.Series(False, index=idx) if hidden is None else hidden & ~answered
    use = (answered | filled) & ~declined
    out = {f"{q}: {e['labels'][c]}": sel[c].astype(float).where(use)
           for c in e["order"] if c not in e["drop_options"] and c not in e["nonresponse"]}
    return pd.DataFrame(out, index=idx), bad, int(filled.sum())


def apply_codebook(predictors, cb, outcome_columns=()):
    """Recode predictor columns. Returns (frame, spec, info).

    spec is the Binarizer spec {column: {kind, positive?, labels?}}; info holds exact aggregate
    counts (dropped columns and reasons, blanks filled by skip logic, unreadable numbers).
    """
    cols = list(predictors.columns)
    res = {c: entry_for(cb, c) for c in cols}
    nokey = [c for c in cols if res[c] is None]
    if nokey:
        raise ValueError(f"codebook has no entry for {len(nokey)} predictor column(s): {nokey[:40]}")
    out, spec, unknown = {}, {}, {}
    info = {"dropped": {}, "dropped_options": [], "filled": {}, "unreadable_numbers": {},
            "unused_entries": sorted(set(cb) - {r[0] for r in res.values()}), "columns": []}

    def add(name, series, entry, question, kind_spec):
        out[name] = series
        spec[name] = kind_spec
        info["columns"].append({"column": name, "question": question, "name": entry["name"],
                                "kind": entry["kind"], "n_missing": int(series.isna().sum())})

    done = set()
    for c in cols:
        q, e = res[c]
        kind = e["kind"]
        if kind in DROPPED:
            info["dropped"][c] = e["reason"] or ("free text" if kind == "text" else "excluded by codebook")
            continue
        hidden = _hidden(predictors, e, res, outcome_columns, c) if e["shown_if"] else None
        if kind == "multiselect":
            if q in done:
                continue
            done.add(q)
            members = [x for x in cols if res[x][0] == q]
            frame, bad, filled = _multiselect(predictors, members, q, e, hidden)
            if bad:
                unknown[q] = bad
            if filled:
                info["filled"][q] = filled
            info["dropped_options"] += [f"{q}: {e['labels'][o]}" for o in sorted(e["drop_options"]) if o in e["labels"]]
            for name in frame:
                add(name, frame[name], e, q, {"kind": "indicator"})
        elif kind == "numeric":
            num = pd.to_numeric(predictors[c], errors="coerce")
            bad = int((predictors[c].notna() & num.isna()).sum())
            if bad:
                info["unreadable_numbers"][c] = bad
            num = num.mask(norm_series(num).isin(e["nonresponse"]), np.nan)
            add(c, num.astype(float), e, c, {"kind": "numeric"})
        else:
            codes, bad, filled = _recode(predictors[c], e, hidden)
            if bad:
                unknown[c] = bad
            if filled:
                info["filled"][c] = filled
            if kind == "ordinal":
                rank = {code: i + 1 for i, code in enumerate(e["order"])}
                add(c, codes.map(rank).astype(float), e, c,
                    {"kind": "numeric", "labels": {rank[k]: v for k, v in e["labels"].items() if k in rank}})
            else:
                s = codes.map(e["labels"])
                add(c, s, e, c, {"kind": "categorical", **({"positive": e["labels"][e["positive"]]}
                                                          if kind == "binary" else {})})
    if unknown:
        lines = [f"  {k}: {show_n(n)} answer(s)" for k, n in unknown.items()]
        raise ValueError("answers that are not in the codebook (values not shown; fix the codebook "
                         "or the data):\n" + "\n".join(lines[:40]))
    return pd.DataFrame(out, index=predictors.index), spec, info
