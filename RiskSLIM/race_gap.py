"""Do Black participants report being offered the HPV vaccine less, or trusting it less, than everyone else?

FOR THE USER TO RUN, after `run.py prepare`: it reads the files in derived_dir. Prints aggregates only; also saved
to <output_dir>/race_gap.txt.

Uses everyone with a known registry status (development and test rows together): this describes the sample, it does
not test the scorecard. "Black" = selected Black on Q5, alone or with other answers. Percentages are out of the
people who answered that question. Group sizes are rounded to the nearest 10, and a percentage is hidden ("-")
when either side of it is under 10 people (or would follow from the other rows).

Usage (from this folder):  python race_gap.py --config config.deck_cohort.yaml
With --white: the same measures, Black against White-only participants (not Black, White the only Q5 answer);
saved to race_gap_white.txt.
"""
import argparse
import os
import pathlib
import traceback
import warnings

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, mannwhitneyu

from riskslim_hpv import pipeline
from riskslim_hpv.evaluate import wilson
from riskslim_hpv.metrics import MIN_CELL, round10, show_table, sigmoid

BLACK, ELSE = "Black (alone or with others)", "Everyone else"
WHITE = "White only"

# (section, label, column, answers counted[, answers of the paired line above]): a list of answers, or
# ("from" | "upto", label) on an ordered scale
MEASURES = [
    ("VACCINATION", "No HPV dose on record (registry)", "y", [1]),
    ("RECOMMENDATION", "A provider ever recommended or offered the HPV vaccine: Yes (Q32)", "Q32", ["Yes"]),
    ("RECOMMENDATION", "A provider ever recommended or offered the HPV vaccine: a clear No (Q32)", "Q32", ["No"], ["Yes"]),
    ("RECOMMENDATION", "Talked with a doctor/provider about HPV vaccination (Q56)", "Q56: Doctor/provider", [1]),
    ("RECOMMENDATION", "Has told a provider about same-sex sex (Q30)", "Q30", ["Yes"]),
    ("TRUST IN VACCINES", "Opinion of the HPV vaccine somewhat or mostly positive (Q60)", "Q60", ("from", "Somewhat positive")),
    ("TRUST IN VACCINES", "Opinion of the HPV vaccine somewhat or mostly negative (Q60)", "Q60", ("upto", "Somewhat negative"),
     ("from", "Somewhat positive")),
    ("TRUST IN VACCINES", "Agrees the HPV vaccine is good for their health (Q63)", "Q63", ("from", "Agree")),
    ("TRUST IN VACCINES", "Agrees (at least slightly) that vaccines are safe (Q50_1)", "Q50_1", ("from", "Slightly agree")),
    ("TRUST IN INSTITUTIONS", "High or very high trust in vaccine information: national government (Q85)", "Q85", ("from", "High")),
    ("TRUST IN INSTITUTIONS", "High or very high trust in vaccine information: state government (Q86)", "Q86", ("from", "High")),
    ("TRUST IN INSTITUTIONS", "High or very high trust in vaccine information: city/county government (Q87)", "Q87", ("from", "High")),
    ("TRUST IN INSTITUTIONS", "Has felt discriminated against by a health care provider, even rarely (Q33)", "Q33", ("from", "Rarely")),
]


def race_groups(X):
    """Groups that hold every participant exactly once: Black, then (not Black) White only, Hispanic/Latino only,
    Asian only, and everybody remaining."""
    cols = [c for c in X.columns if c.startswith("Q5: ")]
    chosen = X[cols].fillna(0) == 1
    black, k = chosen["Q5: Black"].values, chosen.sum(axis=1).values
    cells = {BLACK: black}
    for name in ("White", "Hispanic/Latino", "Asian"):
        cells[f"{name} only"] = ~black & (k == 1) & chosen[f"Q5: {name}"].values
    cells["Other, 2+ (not Black) or no answer"] = ~np.logical_or.reduce(list(cells.values()))
    return cells


def masks(X, y, spec, column, answers):
    """(answered, counted, scale) for one measure; scale = the ranks of an ordered question, else None."""
    s = pd.Series(y.values, index=X.index) if column == "y" else X[column]
    answered = s.notna().values
    if isinstance(answers, tuple):
        rank = {label: float(r) for r, label in spec[column]["labels"].items()}
        v = pd.to_numeric(s, errors="coerce").values
        counted = v >= rank[answers[1]] if answers[0] == "from" else v <= rank[answers[1]]
        return answered, counted & answered, v
    return answered, s.isin(answers).values & answered, None


def share(answered, counted, group):
    """(share, low, high) with a 95% Wilson interval, or None if either side is under MIN_CELL people."""
    n, k = int((answered & group).sum()), int((counted & group).sum())
    if min(k, n - k) < MIN_CELL:
        return None
    return (k / n, *wilson(k, n))


def safe(answered, counted, group, parts):
    """share(), but None unless every part of the group's answers that a reader could work out has MIN_CELL people."""
    if any((group & part).sum() < MIN_CELL for part in parts):
        return None
    return share(answered, counted, group)


def newcombe(a, b):
    """a minus b with Newcombe's 95% interval, from two (share, low, high)."""
    (p1, l1, u1), (p2, l2, u2) = a, b
    d = p1 - p2
    return d, d - np.hypot(p1 - l1, u2 - p2), d + np.hypot(u1 - p1, p2 - l2)


def logistic(A, t):
    b = np.zeros(A.shape[1])
    for _ in range(50):
        p = sigmoid(A @ b)
        step = np.linalg.solve((A * (p * (1 - p))[:, None]).T @ A + 1e-8 * np.eye(len(b)), A.T @ (t - p))
        b += step
        if np.abs(step).max() < 1e-8:
            break
    return b


def age_adjusted(black, year, counted, n_boot=1000, seed=0):
    """Black minus everyone else if both had the whole sample's birth years: logistic regression on Black, birth
    year and birth year squared, averaged over everyone. 95% bootstrap interval."""
    ok = ~np.isnan(year)
    black, year, t = black[ok].astype(float), year[ok], counted[ok].astype(float)
    year = np.clip(year, *np.percentile(year, [1, 99]))
    z = (year - year.mean()) / year.std()
    A = np.column_stack([np.ones(len(t)), black, z, z ** 2])
    one, zero = A.copy(), A.copy()
    one[:, 1], zero[:, 1] = 1, 0

    def stat(i):
        b = logistic(A[i], t[i])
        return np.mean(sigmoid(one @ b) - sigmoid(zero @ b))

    rng = np.random.default_rng(seed)
    boot = [stat(rng.integers(0, len(t), len(t))) for _ in range(n_boot)]
    return (stat(np.arange(len(t))), *np.percentile(boot, [2.5, 97.5]))


def holm(p):
    p = np.asarray(p)
    adj, running = np.empty(len(p)), 0.0
    for rank, i in enumerate(np.argsort(p)):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def pct(r):
    return "-" if r is None else f"{100 * r[0]:3.0f}%  ({100 * r[1]:.0f} to {100 * r[2]:.0f})"


def points(d):
    return f"{100 * d[0]:+.0f} points (95% CI {100 * d[1]:+.0f} to {100 * d[2]:+.0f})"


def pval(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def report(cfg, out, white=False):
    X, y, _, _ = pipeline.read_derived(cfg["derived_dir"])
    spec = pipeline.read_spec(cfg["derived_dir"])
    cells = race_groups(X)
    black = cells[BLACK]
    others = [n for n in cells if n != BLACK]
    versus, word = (WHITE, "White only") if white else (ELSE, "everyone else")
    other = cells[WHITE] if white else ~black
    rest = ~black & ~other                          # in neither compared group (nobody, against everyone else)
    year = pd.to_numeric(X["birthyr"], errors="coerce").values.astype(float)
    out(f"Black participants against {word}, {round10((black | other).sum())} participants with a known registry status.")
    out("Group sizes are rounded to the nearest 10. Percentages are out of those who answered. '-' = hidden (small count).")

    summary, section = [], None
    for sec, label, column, answers, *paired in MEASURES:
        if sec != section:
            section = sec
            out(f"\n{'=' * 20} {sec} {'=' * 20}")
        out(f"\n{label}")
        if column != "y" and column not in X:
            out("  skipped: this column is not in the derived data")
            continue
        answered, counted, scale = masks(X, y, spec, column, answers)
        parts = [counted, answered & ~counted]
        if paired:      # next to the line above, the answers in neither line follow by subtraction
            first = masks(X, y, spec, column, paired[0])[1]
            parts = [counted, first, answered & ~counted & ~first]
        table = pd.DataFrame([[(cells[n] & part).sum() for part in parts] for n in others], index=others)
        hide = (show_table(table) == f"<{MIN_CELL}").any(axis=1)      # the subgroups add up to "everyone else"
        res = {BLACK: safe(answered, counted, black, parts), ELSE: safe(answered, counted, ~black, parts)}
        res.update({n: None if hide[n] else safe(answered, counted, cells[n], parts) for n in others})
        for name in ((BLACK, WHITE) if white else (BLACK, ELSE, *others)):
            group = ~black if name == ELSE else cells[name]
            lead = "      " if name in others and not white else "  "
            out(f"{lead}{name:<{42 - len(lead)}} n {round10((answered & group).sum()):>5}   {pct(res[name])}")
        if res[BLACK] is None or res[versus] is None:
            out(f"  no comparison: too few {'Black or White' if white else 'Black'} participants on one side of this answer")
            continue

        d = newcombe(res[BLACK], res[versus])
        two_by_two = [[(counted & g).sum(), (answered & ~counted & g).sum()] for g in (black, other)]
        p = fisher_exact(two_by_two)[1]
        both = answered & (black | other)
        adj = age_adjusted(black[both], year[both], counted[both])
        out(f"  Black minus {word}: {points(d)}, p = {pval(p)}")
        out(f"    adjusted for birth year: {points(adj)}")
        if scale is not None:
            ps = mannwhitneyu(scale[answered & black], scale[answered & other]).pvalue
            out(f"    using the whole answer scale (Mann-Whitney): p = {pval(ps)}")
        if column != "y":
            for status, value in (("no dose on record", 1), ("1+ dose on record", -1)):
                got = []
                for g in (black, other):
                    # both strata of a group or neither: one stratum next to the total would reveal the other
                    ok = all(safe(answered, counted, g & (y.values == v), parts) is not None for v in (1, -1))
                    if g is other and rest.any():       # beside race_gap.txt, `rest` follows by subtraction
                        ok = ok and all(safe(answered, counted, rest & (y.values == v), parts) is not None for v in (1, -1))
                    got.append(share(answered, counted, g & (y.values == value)) if ok else None)
                if got[0] and got[1]:
                    out(f"    {status}: Black {100 * got[0][0]:.0f}% vs {word} {100 * got[1][0]:.0f}%, "
                        f"{points(newcombe(*got))}")
                else:
                    out(f"    {status}: - (too few people in one cell)")
        summary.append((label, res[BLACK][0], res[versus][0], d, p, adj))

    out(f"\n{'=' * 20} SUMMARY {'=' * 20}")
    out(f"Black % | {word} % | difference (95% CI) | p | p corrected for all comparisons (Holm) | age-adjusted difference")
    for (label, b, e, d, p, adj), q in zip(summary, holm([s[4] for s in summary])):
        out(f"\n{label}")
        out(f"  {100 * b:.0f}% | {100 * e:.0f}% | {points(d)} | {pval(p)} | {pval(q)} | {points(adj)}")

    out("\nHOW TO READ THIS")
    out("- A difference whose 95% CI includes 0 means the survey cannot tell the groups apart. It does not prove they are equal.")
    out("- Offers and attitudes are self-reported at one time. Vaccinated people were likely offered the vaccine and may")
    out("  view it better afterwards; the 'no dose on record' lines are the fairer look at who is being missed.")
    out("- These are comparisons, not causes. Only birth year is adjusted for (not insurance, income or care access).")
    out("- Many questions are compared, so lean on the corrected p-value before calling any single gap real.")


def run(main, out_file, debug_var):
    """Run main(out) and save what it printed. A message from an error can quote data, so only its type and the
    places in the code are shown."""
    warnings.filterwarnings("ignore")
    out = pipeline.Out()
    try:
        main(out)
    except Exception as e:
        if os.environ.get(debug_var):
            raise
        where = ", ".join(f"{pathlib.Path(f.filename).name}:{f.lineno}" for f in traceback.extract_tb(e.__traceback__))
        out(f"STOPPED: {type(e).__name__} at {where}")
    pathlib.Path(out_file).parent.mkdir(parents=True, exist_ok=True)
    out.save(pathlib.Path(out_file))
    print(f"\nwrote {out_file}")


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--config", default="config.deck_cohort.yaml")
    a.add_argument("--white", action="store_true", help="compare Black with White-only participants")
    args = a.parse_args()
    cfg = pipeline.load_config(args.config)
    name = "race_gap_white.txt" if args.white else "race_gap.txt"
    run(lambda out: report(cfg, out, args.white), pathlib.Path(cfg["output_dir"]) / name, "RACE_DEBUG")
