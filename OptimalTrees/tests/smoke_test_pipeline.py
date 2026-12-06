"""Synthetic pipeline smoke test. Does not contain or execute HPV study data."""

import importlib.util
import json
import pathlib
import tempfile
import types
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

from test_tree_helpers import NOTEBOOK, load_helpers

# Setup intentionally validates the pinned ODTLearn runtime, even though this
# smoke test fits only fixed baselines and does not require a solver license.
if importlib.util.find_spec("odtlearn") is None:
    print("SKIP: pipeline smoke requires the pinned ODTLearn runtime dependencies.")
    raise SystemExit(0)

M = load_helpers()
M.display = lambda *a, **k: None
M.clean_text = lambda s: s.astype("string").fillna("").str.strip().str.lower()
M.q5_options = M.TR_GROUPS
rng = np.random.default_rng(625)
M.dev_index = pd.Index(range(705))
yy = np.r_[np.ones(344, int), np.zeros(361, int)]
rng.shuffle(yy)
M.y_dev = pd.Series(yy, index=M.dev_index)
M.fold_dev = pd.Series(np.arange(705) % 5 + 1, index=M.dev_index)
M.data = pd.DataFrame(
    {
        "trackid": [f"synthetic-{i}" for i in range(1068)],
        "Q32": np.where(rng.integers(0, 2, 1068), "Yes", "No"),
        "Q5": [M.TR_GROUPS[i % 4] for i in range(1068)],
        "Q1": np.where(rng.integers(0, 2, 1068), "Yes", "No"),
        "hpvvxdr": "",
        "hpvvxdr_sp": "",
    }
)
M.data.loc[M.dev_index, "hpvvxdr"] = np.where(yy, "unvaccinated", "fully vaccinated")
M.split = pd.Series(["development"] * 705 + ["test"] * 177 + ["unlabeled"] * 186)
M.dev_ids = M.data.loc[M.dev_index, "trackid"]
X = pd.DataFrame(
    {
        "Q32_yes": M.data.loc[M.dev_index, "Q32"].eq("Yes").astype(int),
        "Q1_yes": M.data.loc[M.dev_index, "Q1"].eq("Yes").astype(int),
    }
)
M.oct_fold_inputs = {k: (X.loc[M.fold_dev.ne(k)], X.loc[M.fold_dev.eq(k)]) for k in range(1, 6)}
M.categorical_cols = ["Q32", "Q1"]
M.integer_cols = []
M.ordinal_rules = {}
for name in [
    "text_dev",
    "follow_dev",
    "zip5_dev",
    "checks_dev",
    "state_dev",
    "num_dev",
    "categorical_pair",
    "ordered_pair",
    "remaining",
]:
    setattr(M, name, None)
with tempfile.TemporaryDirectory() as td:
    M.split_path = pathlib.Path(td) / "split.csv"
    pd.DataFrame({"trackid": M.data.trackid, "split": M.split}).to_csv(M.split_path, index=False)
    M.tr_setup(td, mount_drive=False)
    specs = [{"family": "Q32_only"}, {"family": "constant"}]
    M.tr_run_cv(specs, selected_folds=(1,))
    assert all(len(f) == 141 for f in M.TR_RESULTS.values())
    try:
        M.tr_complete_results()
    except RuntimeError:
        pass
    else:
        raise AssertionError("Partial folds must not enter full-cohort reports")
    M.TR_RESULTS = {}
    M.TR_FITS = {}
    frames = M.tr_run_cv(specs, selected_folds=(2, 3, 4, 5))
    assert all(len(f) == 705 for f in frames.values())
    saved = {k: v.copy() for k, v in frames.items()}
    M.tr_run_cv(specs, selected_folds=())
    for name, f in saved.items():
        pd.testing.assert_frame_equal(f, M.TR_RESULTS[name])
    s, g, gap = M.tr_report(plot=True)
    assert len(s) == 2 and len(g) == 16 and len(gap) == 8
    M.tr_complexity_report()
    M.tr_outreach_report(prefix="integration_outreach")
    M.tr_probability_smoothing()
    M.tr_fair_tradeoff_report(list(frames))
    M.tr_data_audit()
    M.meeting_pooled_trees = {}
    for k, (x, v) in M.oct_fold_inputs.items():
        a = M.tr_baseline(x, M.y_dev.loc[x.index], "Q32_only")
        M.meeting_pooled_trees[k] = (
            a["branches"],
            {n: i["p"] for n, i in a["leaf_info"].items()},
            {n: i["n"] for n, i in a["leaf_info"].items()},
        )
    M.tr_import_section8_probability_tree()
    assert len(M.TR_RESULTS["Probability tree D2 (Section 8a)"]) == 705
    expected = [
        "protocol.json",
        "development_metrics.csv",
        "integration_outreach.csv",
        "question_burden_vs_AUC.png",
        "section8_probability_tree_group_metrics.csv",
    ]
    assert all((pathlib.Path(td) / p).exists() for p in expected)
if importlib.util.find_spec("nbformat"):
    import nbformat

    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    nbformat.validate(nbformat.from_dict(nb))
    print("nbformat schema validation passed.")
print(
    "PASS: synthetic split checks, partial-run rejection, checkpoint reload, metrics/plots, data audit, existing-tree import."
)
