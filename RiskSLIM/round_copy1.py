"""Run the team's current notebook (...-Copy1.ipynb), round its logistic regressions to whole points, compare with RiskSLIM.

FOR THE USER TO RUN: it reads the survey files. Prints aggregates only; also saved to outputs/logreg_copy1.txt.
Needs scikit-learn 1.8 or later, like the notebook.

  Part A: the notebook's own cells, data and split. Everything the cells print is swallowed.
  Part B: the same cells again with RiskSLIM's development rows as training data and its held-out rows as test
          data (people matched by ResponseId, registry labels), so every model is scored on the same people.

Four notebook models: L2 and L1, each on all features (X1) and on medical-record features (Xmed).
Rounding as in round_l1.py. Accuracy, sensitivity and specificity count a risk of 50% or more as "unvaccinated".

Usage (from this folder):  python round_copy1.py "PATH/TO/hpvla_survey+vax_deid_2026.10.23.xlsx"
"""
import argparse
import contextlib
import json
import os
import pathlib
import re
import sys
import traceback
import types
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

import round_l1
from round_l1 import interval, out, rounded_card
from riskslim_hpv.features import Binarizer
from riskslim_hpv.load import load_key, load_sheet
from riskslim_hpv.metrics import MIN_CELL, auc, brier, log_loss, sigmoid

HERE = pathlib.Path(__file__).parent
NOTEBOOK = "HPV L1 logistic regression-Copy1.ipynb"
# code cell number -> text it must contain, so an edited notebook stops the script instead of misleading it
MARKS = {0: "read_excel", 1: "vaxst", 2: "X1_train, X1_test", 4: "Xmed_train, Xmed_test", 6: "C_values", 7: "model_bin_l1",
         8: "Xmed_train", 9: "model_bin_l1"}
MODELS = [("all", "L2"), ("all", "L1"), ("med", "L2"), ("med", "L1")]
TITLE = {"all": "ALL FEATURES", "med": "MEDICAL-RECORD FEATURES"}


def notebook_cells():
    cells = json.loads((HERE / NOTEBOOK).read_text())["cells"]
    cells = [c for c in cells if c["cell_type"] == "code"]
    code = ["".join(c["source"]) for c in cells]
    for i, mark in MARKS.items():
        assert mark in code[i], f"notebook cell {i} has changed"
    saved = {}                                    # only single summary numbers are taken from the saved outputs
    pat = re.compile(r"^(Test Accuracy|Test AUC|Selected Features):\s+([0-9]*\.?[0-9]+)$")
    for key, i in (("all", "L2"), 2), (("med", "L2"), 4), (("all", "L1"), 7), (("med", "L1"), 9):
        text = "".join("".join(o.get("text", [])) for o in cells[i].get("outputs", []) if o.get("output_type") == "stream")
        saved[key] = {m[1]: float(m[2]) for m in (pat.match(line.strip()) for line in text.splitlines()) if m}
    return code, saved


def run_cell(ns, code):
    with open(os.devnull, "w") as null, contextlib.redirect_stdout(null), contextlib.redirect_stderr(null):
        exec(code, ns)
    plt.close("all")


def as_scaled(model, X_train):
    """(scaler, coefficients on the standardized scale) for either kind of notebook model."""
    if hasattr(model, "named_steps"):
        return model.named_steps["scaler"], model.named_steps["model"]
    sc = StandardScaler().fit(X_train)
    return sc, types.SimpleNamespace(coef_=model.coef_ * sc.scale_)


def accuracy(unvax, risk):
    return np.mean((risk >= 0.5 - 1e-9) == (unvax == 1))


def measure(unvax, risk):
    unvax, risk = np.asarray(unvax), np.asarray(risk)
    flag = risk >= 0.5 - 1e-9
    cells = [np.sum(flag & (unvax == 1)), np.sum(~flag & (unvax == 1)), np.sum(flag & (unvax == 0)), np.sum(~flag & (unvax == 0))]
    tp, fn, fp, tn = cells
    safe = min(cells) >= MIN_CELL                 # otherwise the rates would give away a count under 10
    return {"AUC": auc(unvax, risk), "log-loss": log_loss(unvax, risk), "Brier": brier(unvax, risk),
            "accuracy": accuracy(unvax, risk) if safe else None,
            "sensitivity": tp / (tp + fn) if safe else None, "specificity": tn / (tn + fp) if safe else None}


def show(label, unvax, risk):
    unvax, risk = np.asarray(unvax), np.asarray(risk)
    m = measure(unvax, risk)
    lo, hi = interval(lambda i: auc(unvax[i], risk[i]), len(unvax))
    rest = ", ".join(f"{k} {'-' if v is None else format(v, '.3f')}" for k, v in m.items() if k != "AUC")
    out(f"{label}\n      AUC {m['AUC']:.3f} ({lo:.3f} to {hi:.3f}), {rest}")


def evaluate(name, model, X_train, bin_train, X_test, truth, table):
    """The fitted model and its two rounded cards, scored on the test rows."""
    X_train, X_test = X_train.astype(float), X_test.astype(float)
    sc, lr = as_scaled(model, X_train)
    used = int(np.sum(np.abs(lr.coef_) > 1e-8))
    fitted = model.predict_proba(X_test)[:, list(model.classes_).index(0)]
    out(f"\n  {name}: {X_train.shape[1]} features available, {used} non-zero")
    show("    as fitted", truth, fitted)
    table.append((f"{name}, as fitted", used, measure(truth, fitted)))
    risks = {}
    for k in (None, 2):
        info = {}
        risks[k] = rounded_card(sc, lr, X_train, bin_train, X_test, k, top=10 if name.startswith("L2") else None, info=info)
        show("    test:", truth, risks[k])
        label = f"{name}, rounded ({'max 5' if k is None else 'k = 2'})"
        table.append((label, info["n"], measure(truth, risks[k])))
    return fitted, risks


def run_notebook(ns, code, which):
    """Run the notebook's cells for one feature set; returns its L2 and L1 models."""
    run_cell(ns, code[2 if which == "all" else 4])
    l2 = ns["model_bin"]
    for i in ((6, 7) if which == "all" else (8, 9)):
        run_cell(ns, code[i])
    print(f"  ... {TITLE[which].lower()} fitted", flush=True)
    return {"L2": l2, "L1": ns["model_bin_l1"]}


def part_a(data):
    code, saved = notebook_cells()
    assert code[0].count(round_l1.NAME) == 1, "the first cell no longer loads the file by that name"
    ns = {"display": lambda *a, **k: None}
    run_cell(ns, code[0].replace(f"'{round_l1.NAME}'", repr(str(data))).replace(f'"{round_l1.NAME}"', repr(str(data))))
    run_cell(ns, code[1])
    assert ns["y_bin"].notna().all() and all(ns[k].index.equals(ns["og"].index) for k in ("X1", "Xmed", "y_bin")), \
        "rows or labels do not line up"
    out("A. THE NOTEBOOK'S OWN DATA AND SPLIT (its own random 80/20 split)")
    table = []
    for which in ("all", "med"):
        X = "X1" if which == "all" else "Xmed"
        models = run_notebook(ns, code, which)
        tr, te, b_tr, b_te = ns[f"{X}_train"], ns[f"{X}_test"], ns["y_bin_train"], ns["y_bin_test"]
        out(f"\n {TITLE[which]}: {len(tr)} train, {len(te)} test")
        for kind in ("L2", "L1"):
            m = models[kind]
            was = saved[which, kind]
            now = {"Test Accuracy": m.score(te, b_te), "Test AUC": auc(1 - b_te.values, m.predict_proba(te)[:, 0])}
            for k in now:
                if k in was:
                    out(f"  check {kind} {k.lower()}: notebook saved {was[k]:.3f}, this run {now[k]:.3f}"
                        f"{'' if abs(was[k] - now[k]) < 0.0015 else '   <-- DIFFERS'}")
            evaluate(f"{kind} {which}", m, tr, b_tr, te, 1 - b_te.values, table)
    return ns, code


def riskslim_card(cfg_file, rows, dev, test):
    """A finished RiskSLIM card on the held-out rows; stops unless it reproduces its saved results."""
    cfg = yaml.safe_load((HERE / cfg_file).read_text())
    d, o = HERE / cfg["derived_dir"], HERE / cfg["output_dir"]
    cleaned = pd.read_csv(d / "cleaned.csv", index_col="row_id", keep_default_na=False, na_values=[""])    # as read_derived
    spec = yaml.safe_load((d / "feature_spec.yaml").read_text()) or {}
    Xc = cleaned.drop(columns="y")
    binz = Binarizer(spec=spec, min_count=cfg["min_count"]).fit(Xc.loc[dev])
    card = pd.read_csv(o / "points.csv")
    card = card[card.model == "riskslim_all"].set_index("feature")["points"].astype(float)
    mult = float(pd.read_csv(o / "models.csv").set_index("model").loc["riskslim_all", "multiplier"])
    start = float(card.pop("(Intercept)"))
    Z = pd.DataFrame(binz.transform(Xc.loc[test]), columns=binz.names_)[list(card.index)].to_numpy(float)
    risk = sigmoid((start + Z @ card.to_numpy()) / mult)
    truth = (cleaned["y"].loc[test] == 1).astype(int).values
    saved = pd.read_csv(o / "test_metrics.csv").set_index("model").loc["riskslim_all"]
    assert abs(auc(truth, risk) - saved["auc"]) <= 1e-4 and abs(log_loss(truth, risk) - saved["log_loss"]) <= 1e-4, \
        "a saved RiskSLIM card does not reproduce its saved test results"
    out(f"\n  card from {cfg_file}: risk of being unvaccinated = sigmoid(score / {mult:g})")
    out(f"      {start:+g}  starting score")
    for f, p in card.items():
        out(f"      {p:+g}  {f}")
    return len(card), risk


def part_b(ns, code, args):
    cfg = yaml.safe_load((HERE / args.config).read_text())
    for f in (args.m1, args.records):                                  # one split, one set of row ids
        assert yaml.safe_load((HERE / f).read_text())["derived_dir"] == cfg["derived_dir"], "configs use different data"
    d = HERE / cfg["derived_dir"]                                      # paths are not resolved
    cleaned = pd.read_csv(d / "cleaned.csv", index_col="row_id", keep_default_na=False, na_values=[""])    # as read_derived
    splits = pd.read_csv(d / "splits.csv")
    sheet = load_sheet(HERE / cfg["data"], load_key(HERE / cfg["key"], cfg["key_aliases"]), sheet=cfg["sheet"],
                       header_row=cfg["header_row"]).values
    rows = splits.row_id.values
    og = ns["og"]
    out("\n\nB. SAME PEOPLE AS RISKSLIM (its development rows to train, its held-out rows to test)")
    a, b = sheet.loc[rows, "ResponseId"], og["ResponseId"]
    a_s, b_s = a.astype(str).str.strip(), b.astype(str).str.strip()
    assert a.notna().all() and not a_s.duplicated().any() and a_s.isin(b_s[~b_s.duplicated(keep=False)]).all(), \
        "could not match everyone by ResponseId"
    where = pd.Series(np.arange(len(og)), index=b_s.values)
    where = where[~where.index.duplicated(keep=False)].loc[a_s.values].values
    out(f"  every RiskSLIM participant ({len(rows)}) found in the notebook data; the notebook has {len(og)} people")
    unvax = (cleaned["y"].loc[rows] == 1).astype(int)
    differ = int((unvax.values != 1 - ns["y_bin"].values[where]).sum())
    out(f"  notebook label differs from RiskSLIM's label for: {'none' if not differ else '<10' if differ < 10 else differ}")
    y_reg = 1 - unvax                                                  # 1 = vaccinated
    dev = splits.loc[splits.split == "dev", "row_id"].values
    test = splits.loc[splits.split == "test", "row_id"].values
    truth = unvax.loc[test].values

    out("\n RISKSLIM CARDS (not refit)")
    table, ref = [], {}
    for key, label, cfg_file in (("x2", "RiskSLIM x2 (main)", args.config), ("x1", "RiskSLIM x1", args.m1),
                                 ("rec", "RiskSLIM record items", args.records)):
        n, ref[key] = riskslim_card(cfg_file, rows, dev, test)
        show("    held out:", truth, ref[key])
        table.append((label, n, measure(truth, ref[key])))

    results = {}
    for which in ("all", "med"):
        X = "X1" if which == "all" else "Xmed"
        XR = ns[X].iloc[where].set_axis(rows)
        ns.update({f"{X}_train": XR.loc[dev], f"{X}_test": XR.loc[test], "y_bin_train": y_reg.loc[dev], "y_bin_test": y_reg.loc[test]})
        l2 = LogisticRegression(max_iter=10000).fit(XR.loc[dev], y_reg.loc[dev])      # as in the notebook's L2 cells
        for i in ((6, 7) if which == "all" else (8, 9)):                             # the notebook's own penalty choice
            run_cell(ns, code[i])
        print(f"  ... {TITLE[which].lower()} refitted on RiskSLIM's development rows", flush=True)
        out(f"\n {TITLE[which]}: {len(dev)} train, {len(test)} held out; L1 chosen C = {float(ns['best_C']):.4g}")
        for kind, m in (("L2", l2), ("L1", ns["model_bin_l1"])):
            results[kind, which] = evaluate(f"{kind} {which}", m, XR.loc[dev], y_reg.loc[dev], XR.loc[test], truth, table)

    out(f"\n\nSUMMARY: the same {len(test)} held-out people ({int(truth.sum())} unvaccinated); 'features' = non-zero weights")
    cols = ["AUC", "log-loss", "Brier", "accuracy", "sensitivity", "specificity"]
    out(f"  {'model':<30}{'features':>9}" + "".join(f"{c:>13}" for c in cols))
    for label, n, m in table:
        out(f"  {label:<30}{n:>9}" + "".join(f"{'-' if m[c] is None else format(m[c], '.3f'):>13}" for c in cols))

    out("\nROUNDED CARD minus RISKSLIM, same people (95% CI; a CI that includes 0 = no clear winner; log-loss: lower is better)")
    for (kind, which), (_, risks) in results.items():
        for key, name in ((("x2", "RiskSLIM x2"), ("x1", "RiskSLIM x1")) if which == "all" else (("rec", "RiskSLIM record items"),)):
            for k, risk in risks.items():
                parts = []
                for label, f in (("AUC", auc), ("log-loss", log_loss), ("accuracy", accuracy)):
                    if label == "accuracy" and None in (measure(truth, risk)[label], measure(truth, ref[key])[label]):
                        continue
                    lo, hi = interval(lambda i: f(truth[i], risk[i]) - f(truth[i], ref[key][i]), len(truth))
                    parts.append(f"{label} {f(truth, risk) - f(truth, ref[key]):+.3f} ({lo:+.3f} to {hi:+.3f})")
                out(f"  {kind} {which} {'max 5' if k is None else 'k = 2'} minus {name}:\n      " + ", ".join(parts))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", help="path to " + round_l1.NAME)
    p.add_argument("--config", default="config.deck_cohort.yaml")
    p.add_argument("--m1", default="config.deck_m1.yaml")
    p.add_argument("--records", default="config.deck_records.yaml")
    args = p.parse_args(argv)
    data = pathlib.Path(args.data).expanduser().absolute()
    if not data.is_file():
        sys.exit("No file at that path. Run again with the full path to " + round_l1.NAME)
    os.environ["PYTHONWARNINGS"] = "ignore"        # also quiets the notebook's parallel workers
    warnings.filterwarnings("ignore")
    assert tuple(int(v) for v in sklearn.__version__.split(".")[:2]) >= (1, 8), "needs scikit-learn 1.8+"
    try:
        ns, code = part_a(data)
        part_b(ns, code, args)
    except Exception as e:                       # a message can quote data, so only the type and places are shown
        if os.environ.get("ROUND_L1_DEBUG"):
            raise
        where = ", ".join(f"{pathlib.Path(f.filename).name}:{f.lineno}" for f in traceback.extract_tb(e.__traceback__))
        out(f"STOPPED: {type(e).__name__} at {where}")
    finally:
        (HERE / "outputs").mkdir(exist_ok=True)
        (HERE / "outputs" / "logreg_copy1.txt").write_text("\n".join(round_l1.LINES) + "\n")


if __name__ == "__main__":
    main()
