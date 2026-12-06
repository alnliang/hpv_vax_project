"""Read a color-coded survey workbook.

Header fills give each column a role (blue/gray/green/none); cell fills flag individual
responses (pink/yellow/red/purple/orange). The fill -> color mapping is read from the key
workbook, never hard-coded. Error messages name colors, columns and counts, never cell values.
"""
import math
import re
from collections import Counter
from dataclasses import dataclass

import openpyxl
import pandas as pd

from .metrics import show_n

HEADER_ROLES = {"blue": "outcome", "gray": "excluded", "green": "predictor"}
UNREVIEWED = "unreviewed"
CELL_FLAGS = ("pink", "yellow", "red", "purple", "orange")
_NO_FILL = {"000000", "FFFFFF"}  # unset or white background


_QUOTES = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
                         "\u2013": "-", "\u2014": "-", "\u00a0": " "})


def norm_text(s):
    """Canonical form of answer text: lowercase, curly quotes and dashes made plain, spaces collapsed, and
    a trailing full stop dropped, so the questionnaire's wording and the workbook's compare equal."""
    return " ".join(str(s).translate(_QUOTES).lower().split()).rstrip(". ")


def norm_code(v):
    """Canonical text of an answer, so 1, 1.0, "1" and " 1 " all match. None for a blank.

    Integer-valued numbers (and numeric text) become "1"; any other text goes through norm_text.
    """
    if v is None or v is pd.NA or (isinstance(v, float) and math.isnan(v)):
        return None
    if isinstance(v, bool):                  # an Excel TRUE/FALSE is not the code 1/0
        return str(v).lower()
    if isinstance(v, str):
        t = v.strip()
        if not t:
            return None
        try:
            f = float(t)
        except ValueError:
            return norm_text(t) or None
        if not math.isfinite(f):
            return norm_text(t)
    else:
        try:
            f = float(v)
        except (TypeError, ValueError):
            return str(v).strip().lower() or None
        if math.isnan(f):
            return None
        if not math.isfinite(f):
            return str(v).strip().lower()
    return str(int(f)) if f == int(f) else repr(f)


def norm_series(s):
    return s.map(norm_code)


def code_set(values):
    """Set of normalized codes for a config list such as [1, "2", 3.0]."""
    return {norm_code(v) for v in values} - {None}


def _fill_id(cell):
    """Fill identifier of a cell: None if unfilled, else RRGGBB or a theme/indexed description."""
    fill = cell.fill
    if fill is None or fill.fill_type != "solid":
        return None
    c = fill.fgColor
    if c.type == "rgb" and isinstance(c.rgb, str):
        rgb = c.rgb[-6:].upper()
        return None if rgb in _NO_FILL else rgb
    if c.type == "theme":
        return f"theme{c.theme}/tint{c.tint:.2f}"
    return f"{c.type}:{c.indexed if c.type == 'indexed' else c.auto}"


def load_key(path, aliases=None):
    """Return {fill id: color name} from the key workbook (column A: color name + fill).

    aliases: {RRGGBB: color name} for extra fills that the data uses for a key color (a darker shade of
    yellow, say). Each one must name a key color and must not repeat a fill the key already defines."""
    ws = openpyxl.load_workbook(path).worksheets[0]
    colors = {}
    for row in ws.iter_rows(min_row=2):
        name = row[0].value
        if not name or str(name).strip().lower() == "no color":
            continue
        fid = _fill_id(row[0])
        if fid is None:
            raise ValueError(f"key color {name!r} has no fill")
        colors[fid] = str(name).strip().lower()
    expected = set(HEADER_ROLES) | set(CELL_FLAGS)
    if set(colors.values()) != expected:
        raise ValueError(f"key colors {sorted(colors.values())} != expected {sorted(expected)}")
    for fid, name in (aliases or {}).items():
        fid, name = str(fid).strip().upper(), str(name).strip().lower()
        if not re.fullmatch(r"[0-9A-F]{6}", fid):
            raise ValueError(f"key_aliases: {fid!r} is not a six-digit hex fill (put it in quotes in the YAML)")
        if name not in expected:
            raise ValueError(f"key_aliases: {name!r} is not a key color; use one of {sorted(expected)}")
        if fid in colors:
            raise ValueError(f"key_aliases: fill {fid} is already {colors[fid]!r} in the key")
        colors[fid] = name
    return colors


@dataclass
class Sheet:
    values: pd.DataFrame  # index = Excel row number (the participant id), columns = headers
    roles: dict           # header -> outcome | predictor | excluded | unreviewed
    flags: pd.DataFrame   # columns: row_id, column, flag (one row per flagged data cell)


def _coerce(col):
    if col.map(lambda v: isinstance(v, bool)).any():   # an Excel TRUE/FALSE is not the code 1/0: keep it as text
        return col
    num = pd.to_numeric(col, errors="coerce")
    return num if num.notna().sum() == col.notna().sum() else col


def load_sheet(path, key, sheet=None, header_row=1):
    """Load values, column roles and cell flags. Raises on any color the key does not define."""
    ws = openpyxl.load_workbook(path, data_only=True)
    ws = ws[sheet] if sheet else ws.worksheets[0]
    rows = list(ws.iter_rows(min_row=header_row))
    header = rows[0]

    names, roles, problems = [], {}, Counter()
    keep = []
    for j, cell in enumerate(header):
        name = None if cell.value is None else str(cell.value).strip()
        if not name:
            if any(r[j].value is not None for r in rows[1:]):
                raise ValueError(f"column {j + 1} has data but a blank header")
            continue
        if name in roles:
            raise ValueError(f"duplicate header {name!r}")
        fid = _fill_id(cell)
        color = key.get(fid) if fid else "none"
        if color is None:
            problems[("header", name, fid)] += 1
        elif color in CELL_FLAGS:
            problems[("header has cell-flag color", name, color)] += 1
        else:
            roles[name] = HEADER_ROLES.get(color, UNREVIEWED)
        names.append(name)
        keep.append(j)

    values, flags, row_ids = [], [], []
    for r in rows[1:]:
        row_id = r[0].row
        row_ids.append(row_id)
        values.append([None if r[j].value in (None, "") else r[j].value for j in keep])
        for j, name in zip(keep, names):
            fid = _fill_id(r[j])
            if fid is None:
                continue
            color = key.get(fid)
            if color in CELL_FLAGS:
                flags.append((row_id, name, color))
            else:
                problems[("data cell", name, color or fid)] += 1
    if problems:
        lines = [f"  {kind}: column {name!r}, color {c} x{show_n(n)}" for (kind, name, c), n in problems.items()]
        raise ValueError("unrecognized or misplaced colors:\n" + "\n".join(lines[:30]))

    df = pd.DataFrame(values, columns=names, index=pd.Index(row_ids, name="row_id"))
    df = df.apply(_coerce)
    return Sheet(df, roles, pd.DataFrame(flags, columns=["row_id", "column", "flag"]))
