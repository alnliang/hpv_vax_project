"""Answer options of a Qualtrics questionnaire exported to Word (.docx), read without any response data.

The workbook stores the text of the chosen option ("Yes", "More than 50"), not its number, so the codebook
needs each question's option wording. Qualtrics prints options as `text  (n)` right after the question
line `Qn stem`; a matrix question prints its options once, as `text (n)` with n = 1, 2, ..., ahead of its
rows (`row text (Qn_k)`). Matrix columns Qn_k share the options of Qn.
"""
import re
import xml.etree.ElementTree as ET
import zipfile

from .load import norm_code

_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
_HEAD = re.compile(r"^(Q\d+)\s+\S")
_OPTION = re.compile(r"^(?P<text>.+?)\s*\((?P<n>\d+)\)\s*_*\s*$")
_TRAILING_PAREN = re.compile(r"^(.*?)\s*\([^()]*\)\s*$")
_PERCENT = re.compile(r"^(\d+(?:\.\d+)?)\s*%$")
_RANGE = re.compile(r"^(\d{1,2})\s*-\s*(\d{1,2})$")


def _lines(path):
    with zipfile.ZipFile(path) as z:
        root = ET.fromstring(z.read("word/document.xml"))
    for p in root.iter(_W + "p"):
        text = ""
        for node in p.iter():
            if node.tag == _W + "t":
                text += node.text or ""
            elif node.tag in (_W + "br", _W + "cr"):
                text += "\n"
            elif node.tag == _W + "tab":
                text += " "
        yield from text.split("\n")


def read_options(path):
    """{question id: {code: option text}} for every question, e.g. {"Q27": {"1": "No", "2": "Yes", ...}}.
    A question without a numbered option list (free text) maps to {}. Codes are normalized text."""
    options, cur, collecting = {}, None, False
    for raw in _lines(path):
        line = " ".join(raw.split())
        head = _HEAD.match(line)
        if head:
            cur, collecting = head.group(1), True
            options[cur] = {}
            continue
        if cur is None or not line or not collecting:
            continue
        m = _OPTION.match(line)
        if m and int(m.group("n")) == len(options[cur]) + 1:     # options count up 1, 2, 3, ... from the stem
            options[cur][norm_code(m.group("n"))] = m.group("text").strip()
        elif options[cur]:                                      # the first non-option line ends the list
            collecting = False
    return options


def question_of(column):
    """'Q50_3' -> 'Q50'; None for a column that is not a question (birthyr)."""
    m = re.match(r"Q\d+", str(column))
    return m.group(0) if m else None


def spellings(text):
    """Normalized ways the workbook may write one option: the full text, the text without a trailing
    parenthetical ("Something else (Please state)" -> "something else"), for "30%" the number Excel
    makes of it (0.3), and for a range such as "2-3" the spelling "2 to 3". The full text comes first."""
    out = [norm_code(text)]
    m = _TRAILING_PAREN.match(text)
    if m and m.group(1):
        out.append(norm_code(m.group(1)))
    p = _PERCENT.match(text.strip())
    if p:
        out.append(norm_code(round(float(p.group(1)) / 100, 10)))
    r = _RANGE.match(text.strip())
    if r:
        out.append(norm_code(f"{r.group(1)} to {r.group(2)}"))
    return list(dict.fromkeys(s for s in out if s))
