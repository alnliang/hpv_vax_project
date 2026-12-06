"""One logistic regression for the slides: the one-standard-error L1 model, rounded, next to RiskSLIM.

FOR THE USER TO RUN: it reads the survey files. Prints aggregates only; also saved to outputs/logreg_slide.txt.
Needs scikit-learn 1.8 or later, like the notebook.

Data, features and the penalty search are the cells of ...-Copy1.ipynb (all features). People, labels, training
rows and held-out rows are RiskSLIM's. Penalty rule, fixed before looking at any held-out result: the smallest C
whose mean 5-fold AUC is within one standard error of the best (the rule commented out in the notebook).

Usage (from this folder):  python logreg_slide.py "PATH/TO/hpvla_survey+vax_deid_2026.10.23.xlsx"
"""
import argparse
import os
import pathlib
import sys
import traceback
import warnings

import numpy as np
import pandas as pd
import sklearn
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import round_l1
from round_copy1 import HERE, evaluate, measure, notebook_cells, riskslim_card, run_cell, show
from round_l1 import interval, out
from riskslim_hpv.load import load_key, load_sheet
from riskslim_hpv.metrics import auc, log_loss


def one_se(table):
    """Row of the smallest C whose CV AUC is within one standard error of the best, and that cut-off."""
    best = table.loc[table["CV_AUC"].idxmax()]
    cut = best["CV_AUC"] - best["CV_AUC_SE"]
    return table.loc[table.loc[table["CV_AUC"] >= cut, "C"].idxmin()], cut


def fit(X, y, C):                                       # the notebook's L1 model
    return Pipeline([("scaler", StandardScaler()),
                     ("model", LogisticRegression(C=C, l1_ratio=1, solver="saga", max_iter=20000, random_state=42))]).fit(X, y)


def weights(model, X, y):
    """The fitted model's non-zero features, biggest first; positive = pushes toward UNvaccinated."""
    w = -model.named_steps["model"].coef_[0]
    yes_no = np.array([set(X[c].astype(float).unique()) <= {0.0, 1.0} for c in X])
    per_unit = np.where(yes_no, w / model.named_steps["scaler"].scale_, w)       # as round_l1.rounded_card
    k = 5 / np.abs(per_unit).max()
    unvax = y.values == 0
    for j in sorted(np.flatnonzero(np.abs(w) > 1e-8), key=lambda j: -abs(w[j])):
        v = X.iloc[:, j].astype(float).values
        rare = yes_no[j] and not 10 <= int(v.sum()) <= len(v) - 10
        out(f"  {w[j]:+.3f}  {'(a rare answer; name hidden)' if rare else X.columns[j]}"
            f"   points before rounding {k * per_unit[j]:+.2f}")
        if yes_no[j] and not rare:
            cells = [int(((v == a) & (unvax == b)).sum()) for a in (1, 0) for b in (True, False)]
            out("          unvaccinated (training rows): " +
                (f"{cells[0] / sum(cells[:2]):.0%} of those with it, {cells[2] / sum(cells[2:]):.0%} of those without"
                 if min(cells) >= 10 else "a group is too small to show"))


def run(args):
    data = pathlib.Path(args.data).expanduser().absolute()
    code, _ = notebook_cells()
    ns = {"display": lambda *a, **k: None}
    name = round_l1.NAME
    run_cell(ns, code[0].replace(f"'{name}'", repr(str(data))).replace(f'"{name}"', repr(str(data))))
    run_cell(ns, code[1])
    og, X, y_nb = ns["og"], ns["X1"], ns["y_bin"]
    assert y_nb.notna().all() and X.index.equals(og.index) and y_nb.index.equals(og.index), "rows or labels do not line up"

    cfg = yaml.safe_load((HERE / args.config).read_text())
    assert yaml.safe_load((HERE / args.other).read_text())["derived_dir"] == cfg["derived_dir"], "configs use different data"
    d = HERE / cfg["derived_dir"]                                      # paths are not resolved
    cleaned = pd.read_csv(d / "cleaned.csv", index_col="row_id", keep_default_na=False, na_values=[""])
    splits = pd.read_csv(d / "splits.csv")
    sheet = load_sheet(HERE / cfg["data"], load_key(HERE / cfg["key"], cfg["key_aliases"]), sheet=cfg["sheet"],
                       header_row=cfg["header_row"]).values
    rows = splits.row_id.values
    a, b = sheet.loc[rows, "ResponseId"], og["ResponseId"]
    a_s, b_s = a.astype(str).str.strip(), b.astype(str).str.strip()
    assert a.notna().all() and not a_s.duplicated().any() and a_s.isin(b_s[~b_s.duplicated(keep=False)]).all(), \
        "could not match everyone by ResponseId"
    where = pd.Series(np.arange(len(og)), index=b_s.values)
    where = where[~where.index.duplicated(keep=False)].loc[a_s.values].values
    unvax = (cleaned["y"].loc[rows] == 1).astype(int)
    differ = int((unvax.values != 1 - y_nb.values[where]).sum())
    dev = splits.loc[splits.split == "dev", "row_id"].values
    test = splits.loc[splits.split == "test", "row_id"].values
    XR, y = X.iloc[where].set_axis(rows), 1 - unvax                    # 1 = vaccinated, as in the notebook
    truth = unvax.loc[test].values
    out(f"SAME PEOPLE AS RISKSLIM: {len(dev)} development (training), {len(test)} held out ({int(truth.sum())} unvaccinated)")
    out(f"  notebook label differs from RiskSLIM's label for: {'none' if not differ else '<10' if differ < 10 else differ}")

    if args.features:                                                  # quick look: one fit, no search
        out("\nFEATURES at this penalty (weight per standard deviation)")
        weights(fit(XR.loc[dev], y.loc[dev], args.features), XR.loc[dev], y.loc[dev])
        return

    ns.update({"X1_train": XR.loc[dev], "y_bin_train": y.loc[dev]})
    run_cell(ns, code[6])                                              # the notebook's 5-fold search over 40 penalties
    res = ns["results_df"]
    pick, cut = one_se(res)
    top_auc, top_acc = res.loc[res["CV_AUC"].idxmax()], res.loc[res["CV_Accuracy"].idxmax()]
    out("\nPENALTY SEARCH (development rows only, 5 folds)")
    out(f"  best CV AUC {top_auc.CV_AUC:.4f} (standard error {top_auc.CV_AUC_SE:.4f}); cut-off {cut:.4f}")
    for label, r in (("one-standard-error rule (USE THIS)", pick), ("highest CV AUC", top_auc), ("highest CV accuracy", top_acc)):
        out(f"  {label:<36} C = {r.C:.4g}, {int(r.Selected_Features)} features, CV accuracy {r.CV_Accuracy:.4f}, "
            f"CV AUC {r.CV_AUC:.4f}")

    table, mine = [], {}
    out("\nRISKSLIM CARDS (not refit)")
    for label, cfg_file in (("RiskSLIM, 2 features", args.config), ("RiskSLIM, 3 features (slides)", args.other)):
        n, risk = riskslim_card(cfg_file, rows, dev, test)
        show("    held out:", truth, risk)
        table.append((label, n, measure(truth, risk)))
        mine[label] = risk

    out("\nLOGISTIC REGRESSION, one-standard-error penalty")
    model = fit(XR.loc[dev], y.loc[dev], float(pick.C))
    weights(model, XR.loc[dev], y.loc[dev])
    _, rounded = evaluate("L1 one-SE", model, XR.loc[dev], y.loc[dev], XR.loc[test], truth, table)
    for col, w in zip(XR.columns, model.named_steps["model"].coef_[0]):
        v = XR.loc[dev, col].astype(float)
        if abs(w) > 1e-8 and not set(v.unique()) <= {0.0, 1.0}:    # needed to turn "per SD" points into a score
            out(f"  number column {col}: development average {v.mean():.2f}, 1 SD = {v.std(ddof=0):.2f}")

    out("\n\nCOMPARISON SLIDE: the same held-out people; flagged unvaccinated when risk >= 50%")
    cols = ["AUC", "log-loss", "Brier", "accuracy", "sensitivity", "specificity"]
    out(f"  {'model':<34}{'features':>9}" + "".join(f"{c:>13}" for c in cols))
    for label, n, m in table:
        out(f"  {label:<34}{n:>9}" + "".join(f"{'-' if m[c] is None else format(m[c], '.3f'):>13}" for c in cols))
    out("\nROUNDED CARD (max 5) minus RISKSLIM (95% CI; a CI that includes 0 = no clear winner; log-loss: lower is better)")
    for label, ref in mine.items():
        parts = []
        for what, f in (("AUC", auc), ("log-loss", log_loss)):
            lo, hi = interval(lambda i: f(truth[i], rounded[None][i]) - f(truth[i], ref[i]), len(truth))
            parts.append(f"{what} {f(truth, rounded[None]) - f(truth, ref):+.3f} ({lo:+.3f} to {hi:+.3f})")
        out(f"  minus {label}: " + ", ".join(parts))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", help="path to " + round_l1.NAME)
    p.add_argument("--config", default="config.deck_m1_s2.yaml", help="2-feature RiskSLIM run")
    p.add_argument("--other", default="config.deck_m1.yaml", help="3-feature RiskSLIM run")
    p.add_argument("--features", type=float, metavar="C", help="only list the features of the model with this penalty")
    args = p.parse_args(argv)
    if not pathlib.Path(args.data).expanduser().is_file():
        sys.exit("No file at that path. Run again with the full path to " + round_l1.NAME)
    os.environ["PYTHONWARNINGS"] = "ignore"        # also quiets the notebook's parallel workers
    warnings.filterwarnings("ignore")
    assert tuple(int(v) for v in sklearn.__version__.split(".")[:2]) >= (1, 8), "needs scikit-learn 1.8+"
    try:
        run(args)
    except Exception as e:                       # a message can quote data, so only the type and places are shown
        if os.environ.get("ROUND_L1_DEBUG"):
            raise
        where = ", ".join(f"{pathlib.Path(f.filename).name}:{f.lineno}" for f in traceback.extract_tb(e.__traceback__))
        out(f"STOPPED: {type(e).__name__} at {where}")
    finally:
        (HERE / "outputs").mkdir(exist_ok=True)
        name = "logreg_slide_features.txt" if args.features else "logreg_slide.txt"
        (HERE / "outputs" / name).write_text("\n".join(round_l1.LINES) + "\n")


if __name__ == "__main__":
    main()
