"""Round the team notebook's L1 logistic regression to whole points, and compare it with the RiskSLIM card.

FOR THE USER TO RUN: it reads the survey files. Prints aggregates only; also saved to outputs/logreg_rounded.txt.
Needs scikit-learn 1.8 or later, like the notebook (older versions silently ignore l1_ratio).

  Part A: the notebook's own data and split. Refits its L1 model, rounds it, scores the rounded card on its
          test people.
  Part B: the same recipe on RiskSLIM's people, labels and split (matched by ResponseId), so both cards are
          scored on the same held-out people. The penalty is re-chosen on the development rows only, by the
          notebook's rule (highest 5-fold accuracy).

Rounding: points = round(k * weight), weights pointing toward UNvaccinated; yes/no columns per "yes", number
columns per standard deviation. The whole-number starting score is fit on the training rows only.

Usage (from this folder):  python round_l1.py "PATH/TO/hpvla_survey+vax_deid_2026.10.23.xlsx"
"""
import argparse
import contextlib
import json
import os
import pathlib
import sys
import traceback
import warnings

import numpy as np
import pandas as pd
import sklearn
import yaml
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from riskslim_hpv.features import Binarizer
from riskslim_hpv.load import load_key, load_sheet
from riskslim_hpv.metrics import auc, brier, log_loss, sigmoid

HERE = pathlib.Path(__file__).parent
NAME = "hpvla_survey+vax_deid_2026.10.23.xlsx"
TEAM_C = float(np.logspace(-3, 0, 40)[20])      # the penalty the notebook's CV chose (C = 0.03455)
C_GRID = np.logspace(-3, 0, 40)[:30]            # up to C = 0.17; part B says so if it picks the largest
LINES = []


def out(text=""):
    print(text, flush=True)
    LINES.append(str(text))


def notebook_data(path):
    """Run the notebook's first two cells (loading, features, labels) with everything they print swallowed."""
    cells = json.loads((HERE / "HPV L1 logistic regression.ipynb").read_text())["cells"]
    code = ["".join(c["source"]) for c in cells if c["cell_type"] == "code"]
    assert code[0].count(f'"{NAME}"') == 1, "the first cell no longer loads the file by that name"
    ns = {}
    with open(os.devnull, "w") as null, contextlib.redirect_stdout(null), contextlib.redirect_stderr(null):
        exec(code[0].replace(f'"{NAME}"', repr(str(path))), ns)
        exec(code[1], ns)
    og, X, y_bin = ns["og"], ns["X1"], ns["y_bin"]
    assert y_bin.notna().all() and len(X) == len(og) == len(y_bin), "rows or labels do not line up"
    return og, X.astype(float), y_bin.astype(int)           # y_bin: 1 = vaccinated, as in the notebook


def fit_l1(X, y_bin, C):
    sc = StandardScaler().fit(X)
    lr = LogisticRegression(C=C, l1_ratio=1, solver="saga", max_iter=20000, random_state=42)
    return sc, lr.fit(sc.transform(X), y_bin)


def interval(stat, n):
    rng = np.random.default_rng(0)
    values = [stat(rng.integers(0, n, n)) for _ in range(1000)]
    return np.nanpercentile(values, [2.5, 97.5])


def scores(label, unvax, risk):
    unvax, risk = np.asarray(unvax), np.asarray(risk)
    lo, hi = interval(lambda i: auc(unvax[i], risk[i]), len(unvax))
    out(f"{label}\n      AUC {auc(unvax, risk):.3f} ({lo:.3f} to {hi:.3f}), log-loss {log_loss(unvax, risk):.3f}, "
        f"Brier {brier(unvax, risk):.3f}, accuracy {np.mean((risk > 0.5) == (unvax == 1)):.3f}")


def rounded_card(sc, lr, X_train, bin_train, X_test, k=None, top=None, info=None):
    """Whole-number card from the fitted L1 model. Returns the test rows' risk of being unvaccinated."""
    beta = -lr.coef_[0]
    yes_no = np.array([set(np.unique(X_train[c])) <= {0.0, 1.0} for c in X_train])
    w = np.where(yes_no, beta / sc.scale_, beta)
    k = k or 5 / np.abs(w).max()
    points = np.round(k * w)

    def score(X):
        return np.where(yes_no, X.values, sc.transform(X)) @ points

    s, unvax = score(X_train), 1 - np.asarray(bin_train)
    b0 = minimize_scalar(lambda b: log_loss(unvax, sigmoid(b + s / k)), bounds=(-20, 20), method="bounded").x
    start = int(round(k * b0))
    out(f"\n    rounded card, k = {k:.3g}: risk of being unvaccinated = sigmoid(score / {k:.3g}); "
        f"{int(np.sum(points != 0))} questions with points")
    out(f"      {start:+d}  starting score")
    if info is not None:
        info["n"] = int(np.sum(points != 0))
    for j in [j for j in np.argsort(-np.abs(w), kind="stable") if points[j]][:top]:
        if points[j]:
            col = X_train.columns[j]
            n_yes = int((X_train[col] != 0).sum())
            rare = yes_no[j] and not 10 <= n_yes <= len(X_train) - 10
            name = "(a rare answer; name hidden)" if rare else col + ("" if yes_no[j] else "  (per SD)")
            out(f"      {int(points[j]):+d}  {name}")
    if top and np.sum(points != 0) > top:
        out(f"      ... and {int(np.sum(points != 0)) - top} smaller ones")
    return sigmoid((start + score(X_test)) / k)


def part_a(X, y_bin):
    X_tr, X_te, b_tr, b_te = train_test_split(X, y_bin, test_size=0.2, random_state=42, stratify=y_bin)
    sc, lr = fit_l1(X_tr, b_tr, TEAM_C)
    out(f"A. NOTEBOOK DATA AND SPLIT: {len(X_tr)} train, {len(X_te)} test, {X.shape[1]} features, "
        f"{int(np.sum(lr.coef_ != 0))} non-zero (notebook: 20)")
    scores("  L1 as fitted (notebook: AUC .719, accuracy .659)", 1 - b_te, 1 - lr.predict_proba(sc.transform(X_te))[:, 1])
    for k in (None, 2):
        risk = rounded_card(sc, lr, X_tr, b_tr, X_te, k)
        scores("    test:", 1 - b_te, risk)


def part_b(og, X, y_bin, cfg):
    d, o = HERE / cfg["derived_dir"], HERE / cfg["output_dir"]      # paths are not resolved
    cleaned = pd.read_csv(d / "cleaned.csv", index_col="row_id")
    splits = pd.read_csv(d / "splits.csv")
    sheet = load_sheet(HERE / cfg["data"], load_key(HERE / cfg["key"], cfg["key_aliases"]), sheet=cfg["sheet"],
                       header_row=cfg["header_row"]).values
    rows = splits.row_id.values
    out("\nB. SAME PEOPLE AS RISKSLIM")
    for col in ("ResponseId", "StudyID"):
        if col not in sheet or col not in og:
            continue
        a, b = sheet.loc[rows, col], og[col]
        a_s, b_s = a.astype(str).str.strip(), b.astype(str).str.strip()
        if a.notna().all() and not a_s.duplicated().any() and a_s.isin(b_s[~b_s.duplicated(keep=False)]).all():
            where = pd.Series(np.arange(len(og)), index=b_s.values)
            where = where[~where.index.duplicated(keep=False)].loc[a_s.values].values
            out(f"  every RiskSLIM participant ({len(rows)}) found in the notebook file by {col}")
            break
    else:
        out("  could not match everyone between the two files by ResponseId or StudyID; part B skipped")
        return
    XR, nb_bin = X.iloc[where].set_axis(rows), y_bin.iloc[where].set_axis(rows)
    if "Q24_vax_none" in XR:                        # "no vaccines ever" answers the HPV question itself
        XR = XR.drop(columns="Q24_vax_none")
        out("  dropped Q24_vax_none (ticking it means no HPV vaccine, so it gives the answer away)")
    if "birthyr" in cleaned and "birthyr" in og:
        a = pd.to_numeric(og["birthyr"].iloc[where], errors="coerce").values
        b = pd.to_numeric(cleaned["birthyr"].loc[rows], errors="coerce").values
        seen = ~np.isnan(a) & ~np.isnan(b)
        out(f"  birth year agrees for every matched person who has it: {'yes' if (a[seen] == b[seen]).all() else 'NO'}")
    unvax = (cleaned["y"].loc[rows] == 1).astype(int)
    differ = int((unvax != 1 - nb_bin).sum())
    out(f"  notebook label differs from the registry label for: {'none' if not differ else '<10' if differ < 10 else differ}")
    y_reg = 1 - unvax                                       # 1 = vaccinated, registry

    dev = splits[splits.split == "dev"]
    test = splits.loc[splits.split == "test", "row_id"].values
    acc = []
    for i, C in enumerate(C_GRID):
        fold = []
        for k in sorted(dev.fold.unique()):
            tr, va = dev.row_id[dev.fold != k].values, dev.row_id[dev.fold == k].values
            sc, lr = fit_l1(XR.loc[tr], y_reg.loc[tr], C)
            fold.append(np.mean(lr.predict(sc.transform(XR.loc[va])) == y_reg.loc[va].values))
        acc.append(np.mean(fold))
        if i % 5 == 4:
            print(f"  ... penalty {i + 1} of {len(C_GRID)} tried", flush=True)
    best = int(np.argmax(acc))
    ids = dev.row_id.values
    sc, lr = fit_l1(XR.loc[ids], y_reg.loc[ids], C_GRID[best])
    out(f"  development {len(ids)}, held out {len(test)}; chosen C = {C_GRID[best]:.4g}"
        f"{' (the largest tried)' if best == len(C_GRID) - 1 else ''}, 5-fold accuracy {acc[best]:.3f}, "
        f"{int(np.sum(lr.coef_ != 0))} non-zero features")
    truth = unvax.loc[test].values
    scores("  L1 as fitted", truth, 1 - lr.predict_proba(sc.transform(XR.loc[test]))[:, 1])
    cards = {}
    for k in (None, 2):
        cards[k] = rounded_card(sc, lr, XR.loc[ids], y_reg.loc[ids], XR.loc[test], k)
        scores("    held out:", truth, cards[k])

    # the finished RiskSLIM card on the same people (as `run.py audit` applies it)
    spec = yaml.safe_load((d / "feature_spec.yaml").read_text()) or {}
    Xc = cleaned.drop(columns="y")
    binz = Binarizer(spec=spec, min_count=cfg["min_count"]).fit(Xc.loc[ids])
    card = pd.read_csv(o / "points.csv")
    card = card[card.model == "riskslim_all"].set_index("feature")["points"].astype(float)
    mult = float(pd.read_csv(o / "models.csv").set_index("model").loc["riskslim_all", "multiplier"])
    start = float(card.pop("(Intercept)"))
    Z = pd.DataFrame(binz.transform(Xc.loc[test]), columns=binz.names_)[list(card.index)].to_numpy(float)
    rs = sigmoid((start + Z @ card.to_numpy()) / mult)
    saved = pd.read_csv(o / "test_metrics.csv").set_index("model").loc["riskslim_all"]
    assert abs(auc(truth, rs) - saved["auc"]) <= 1e-4 and abs(log_loss(truth, rs) - saved["log_loss"]) <= 1e-4, \
        "the saved RiskSLIM card does not reproduce its saved test results"
    out("")
    scores("  RiskSLIM card (reproduces its saved results)", truth, rs)
    out("\n  rounded L1 card minus RiskSLIM card, same held-out people (95% CI; a CI that includes 0 = no clear winner)")
    for k, risk in cards.items():
        name = "k = largest point 5" if k is None else f"k = {k}"
        for label, f in (("AUC (higher is better)", auc), ("log-loss (lower is better)", log_loss)):
            lo, hi = interval(lambda i: f(truth[i], risk[i]) - f(truth[i], rs[i]), len(truth))
            out(f"    {name}, {label}: {f(truth, risk) - f(truth, rs):+.3f} ({lo:+.3f} to {hi:+.3f})")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", help="path to " + NAME)
    p.add_argument("--config", default="config.deck_cohort.yaml", help="the finished RiskSLIM run to compare with")
    args = p.parse_args(argv)
    data = pathlib.Path(args.data).expanduser().absolute()
    if not data.is_file():
        sys.exit("No file at that path. Run again with the full path to " + NAME)
    warnings.filterwarnings("ignore")
    assert tuple(int(v) for v in sklearn.__version__.split(".")[:2]) >= (1, 8), "needs scikit-learn 1.8+"
    try:
        og, X, y_bin = notebook_data(data)
        part_a(X, y_bin)
        part_b(og, X, y_bin, yaml.safe_load((HERE / args.config).read_text()))
    except Exception as e:                       # a message can quote data, so only the type and places are shown
        if os.environ.get("ROUND_L1_DEBUG"):
            raise
        where = ", ".join(f"{pathlib.Path(f.filename).name}:{f.lineno}" for f in traceback.extract_tb(e.__traceback__))
        out(f"STOPPED: {type(e).__name__} at {where}")
    finally:
        (HERE / "outputs").mkdir(exist_ok=True)
        (HERE / "outputs" / "logreg_rounded.txt").write_text("\n".join(LINES) + "\n")


if __name__ == "__main__":
    main()
