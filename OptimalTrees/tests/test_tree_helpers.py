import ast
import importlib.util
import os
import json
import pathlib
import tempfile
import types
import unittest
from functools import lru_cache
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, brier_score_loss

# Tests execute only the notebook's six report-helper definition cells.
# No workbook is loaded and no HPV participant data is required.
ROOT = pathlib.Path(__file__).resolve().parents[1]
NOTEBOOK = pathlib.Path(
    os.environ.get("HPV_NOTEBOOK_PATH", ROOT / "notebooks" / "optimal_classification_trees.ipynb")
)
HELPER_IDS = (
    "hpv-report-def-metrics",
    "hpv-report-def-fitting",
    "hpv-report-def-fair",
    "hpv-report-def-inputs",
    "hpv-report-def-runners",
    "hpv-report-def-extensions",
)


def notebook_source(cell):
    source = cell.get("source", "")
    return source if isinstance(source, str) else "".join(source)


def load_helpers(path=NOTEBOOK):
    notebook = json.loads(path.read_text(encoding="utf-8"))
    by_id = {
        cell.get("metadata", {}).get("id"): cell
        for cell in notebook["cells"]
        if cell["cell_type"] == "code"
    }
    missing = set(HELPER_IDS) - set(by_id)
    if missing:
        raise ValueError(f"Missing report helper cells: {sorted(missing)}")
    module = types.ModuleType("tree_report")
    for cell_id in HELPER_IDS:
        source = notebook_source(by_id[cell_id])
        exec(compile(source, f"{path.name}:{cell_id}", "exec"), module.__dict__)
    return module


def solver_available():
    if not (importlib.util.find_spec("odtlearn") and importlib.util.find_spec("gurobipy")):
        return False
    import gurobipy as gp

    try:
        env = gp.Env(empty=True)
        env.setParam("OutputFlag", 0)
        env.start()
        env.dispose()
        return True
    except gp.GurobiError:
        return False


SOLVER_AVAILABLE = solver_available()
ODTLEARN_AVAILABLE = importlib.util.find_spec("odtlearn") is not None
M = load_helpers()


def frame(y, p, fold=None, pred=None):
    y = np.asarray(y, int)
    p = np.asarray(p, float)
    return pd.DataFrame(
        {
            "row": np.arange(len(y)),
            "actual": y,
            "p": p,
            "fold": np.zeros(len(y), int) if fold is None else fold,
            "prediction": (p > 0.5).astype(int) if pred is None else pred,
        }
    )


class MetricTests(unittest.TestCase):
    def test_original_counts(self):
        y = np.r_[np.ones(86), np.zeros(91)]
        p = np.r_[np.ones(64), np.zeros(22), np.ones(36), np.zeros(55)]
        r = M.tr_metrics(frame(y, p))
        self.assertAlmostEqual(r["AUC_within_fit"], 0.6742908254536162)
        self.assertAlmostEqual(r["accuracy"], 119 / 177)
        self.assertAlmostEqual(r["AUC_within_fit"], roc_auc_score(y, p))

    def test_fair_counts(self):
        y = np.r_[np.ones(86), np.zeros(91)]
        p = np.r_[np.ones(44), np.zeros(42), np.ones(36), np.zeros(55)]
        self.assertAlmostEqual(M.tr_metrics(frame(y, p))["AUC_within_fit"], 0.5580117556861743)

    def test_ties_and_missing_classes(self):
        self.assertEqual(M.tr_rank_counts([0.4, 0.4], [0.4, 0.4]), (2.0, 4, 4))
        self.assertEqual(M.tr_rank([0, 1], [0.4, 0.4], [0, 0])["value"], 0.5)
        self.assertTrue(np.isnan(M.tr_rank([1, 1], [0.2, 0.8], [0, 0])["value"]))

    def test_random_auc_matches_sklearn(self):
        rng = np.random.default_rng(3)
        for _ in range(20):
            y = np.r_[np.zeros(15), np.ones(12)]
            p = rng.integers(0, 5, len(y)) / 4
            self.assertAlmostEqual(M.tr_rank(y, p, np.zeros(len(y)))["value"], roc_auc_score(y, p))

    def test_do_not_compare_different_fit_scales(self):
        f = frame([0, 1, 0, 1], [0, 0.1, 0.9, 1], [1, 1, 2, 2])
        r = M.tr_metrics(f)
        self.assertEqual(r["AUC_within_fit"], 1)
        self.assertEqual(r["AUC_pooled_OOF_secondary"], 0.75)

    def test_calibration_hand_computation(self):
        f = frame([0, 1, 1, 1], [0.2, 0.2, 0.8, 0.8])
        r = M.tr_metrics(f)
        self.assertAlmostEqual(r["CAL_score_levels"], 0.25)
        self.assertAlmostEqual(r["Brier"], brier_score_loss(f.actual, f.p))
        self.assertEqual(
            M.tr_metrics(frame([0, 0, 1, 1], [0.5] * 4, [1, 1, 2, 2]))["CAL_score_levels"], 0.5
        )

    def test_capacity_ties(self):
        np.testing.assert_allclose(M.tr_capacity_weights([0.9, 0.9, 0.1], 1), [0.5, 0.5, 0])
        np.testing.assert_allclose(M.tr_capacity_weights([0.5] * 4, 2), [0.5] * 4)
        with self.assertRaises(ValueError):
            M.tr_capacity_weights([0.3, 0.4], 1.5)

    def test_xauc_denominators_and_unknown_group(self):
        f = frame([1, 1, 0, 0, 1, 0], [0.9, 0.7, 0.2, 0.8, 0.95, 0.1])
        m = pd.DataFrame({g: [1, 0, 1, 0, np.nan, np.nan] for g in M.TR_GROUPS})
        t = M.tr_group_metrics(f, m)
        a = t.iloc[0]
        self.assertEqual(a["n"], 2)
        self.assertEqual(a["xAUC0_pairs"], 3)  # all THREE positives vs one group negative
        self.assertEqual(a["xAUC0_known_Q5_only_pairs"], 2)
        self.assertEqual(a["xAUC0"], 1)
        self.assertEqual(a["xAUC_group_vs_rest"], 1)
        self.assertEqual(t.iloc[1]["xAUC_group_vs_rest"], 1)

    def test_zero_group_denominator_is_nan(self):
        f = frame([1, 1, 0, 0], [0.9, 0.7, 0.2, 0.8])
        m = pd.DataFrame({g: [1, 1, 0, 0] for g in M.TR_GROUPS})
        a = M.tr_group_metrics(f, m).iloc[0]
        self.assertTrue(np.isnan(a["xAUC0"]))
        self.assertEqual(a["xAUC0_pairs"], 0)

    def test_paired_bootstrap_identical_models(self):
        f = frame([1, 1, 0, 0, 1, 1, 0, 0], [0.8, 0.5, 0.3, 0.5] * 2, [1] * 4 + [2] * 4)
        m = pd.DataFrame({g: [1, 0, 1, 0] * 2 for g in M.TR_GROUPS})
        intervals, diffs = M.tr_bootstrap(
            {"reference": f.copy(), "identical": f.copy()}, "reference", m, 100
        )
        for col in ["estimate", "CI_2.5%", "CI_97.5%"]:
            self.assertTrue(np.allclose(diffs[col].dropna(), 0))
        self.assertTrue(intervals.defined_replicates.le(100).all())


class TreeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        M.TR_DIR = pathlib.Path(self.temp.name)
        M.TR_QUESTIONS = {"Q1", "Q2", "Q3", "Q32", "Q63", "Q9", "Q13", "Q5", "Q4"}

    def tearDown(self):
        self.temp.cleanup()

    @staticmethod
    def brute(X, y, depth, price):
        x = np.asarray(X)
        y = np.asarray(y)

        @lru_cache(None)
        def best(rows, d):
            ix = np.array(rows, int)
            leaf = max(int(y[ix].sum()), len(ix) - int(y[ix].sum()))
            if not d:
                return leaf
            answer = leaf
            for j in range(x.shape[1]):
                a = tuple(ix[x[ix, j] == 0])
                b = tuple(ix[x[ix, j] == 1])
                if a and b:
                    answer = max(answer, best(a, d - 1) + best(b, d - 1) - price)
            return answer

        return best(tuple(range(len(y))), depth)

    def test_exact_search_against_independent_recursion(self):
        rng = np.random.default_rng(20)
        for trial in range(12):
            X = pd.DataFrame(rng.integers(0, 2, (10, 3)), columns=["Q1", "Q2", "Q3"])
            y = pd.Series(rng.integers(0, 2, 10))
            for depth in [1, 2, 3]:
                results = M.tr_exact_priced(X, y, depth)
                for price, (hits, b, l, correct) in results.items():
                    self.assertEqual(hits - price * len(b), self.brute(X, y, depth, price))
                    self.assertEqual(int((M.tr_route(X, b, l)[1] == y).sum()), hits)

    def test_leaf_scores_use_training_counts(self):
        X = pd.DataFrame({"Q1": [0, 0, 1, 1]})
        y = pd.Series([0, 1, 1, 1])
        a = M.tr_artifact(X, y, {1: "Q1"}, {2: 0, 3: 1}, {}, {"optimality_proved": True})
        f = M.tr_score_rules(pd.DataFrame({"Q1": [0, 1]}, index=[8, 9]), a)
        np.testing.assert_allclose(f.p, [0.5, 1])
        np.testing.assert_allclose(
            M.tr_score_rules(pd.DataFrame({"Q1": [0, 1]}), a, 1).p, [0.5, 0.75]
        )

    def test_empty_leaf_falls_back_to_training_ancestor(self):
        X = pd.DataFrame({"Q1": [0, 0], "Q2": [0, 0]})
        a = M.tr_artifact(X, pd.Series([0, 1]), {1: "Q1"}, {2: 0, 3: 1}, {}, {})
        f = M.tr_score_rules(pd.DataFrame({"Q1": [1], "Q2": [1]}), a)
        self.assertEqual(f.p.iloc[0], 0.5)
        self.assertEqual(f.leaf_train_n.iloc[0], 0)

    def test_question_mapping_and_routing(self):
        M.TR_QUESTIONS |= {"Q52_1", "Q3_6", "Q91"}
        self.assertEqual(M.tr_question("Q52_1_3.0"), "Q52_1")
        self.assertEqual(M.tr_question("state__Q3_6__unavailable"), "Q3_6")
        self.assertEqual(M.tr_required_questions(["Q91"]), {"Q91", "Q90", "Q89"})

    @unittest.skipUnless(SOLVER_AVAILABLE, "Requires ODTLearn and a working Gurobi license")
    def test_native_oct_all_depths_and_prices(self):
        rng = np.random.default_rng(42)
        X = pd.DataFrame(rng.integers(0, 2, (16, 3)), columns=["Q1", "Q2", "Q3"])
        y = pd.Series((X.Q1 ^ X.Q2).to_numpy())
        for d in [1, 2, 3]:
            for p in [0, 1, 4, 9]:
                a = M.tr_fit_regular(X, y, d, p, 10)
                self.assertTrue(a["optimality_proved"])
                objective = a["train_correct"] - p * a["splits"]
                self.assertEqual(objective, self.brute(X, y, d, p))
                again = M.tr_fit_regular(X, y, d, p, 20)
                self.assertEqual(again["branches"], json.loads(json.dumps(a["branches"])))
        a = M.tr_fit_regular(X, y, 4, 0, 2)
        self.assertGreaterEqual(
            a["train_correct"], M.tr_fit_regular(X, y, 3, 0, 10)["train_correct"]
        )
        self.assertGreaterEqual(a["objective_upper_bound"], a["train_correct"])

    @unittest.skipUnless(SOLVER_AVAILABLE, "Requires ODTLearn and a working Gurobi license")
    def test_native_fair_certificate(self):
        X = pd.DataFrame({"Q1": [0, 0, 1, 1] * 4, "Q2": [0, 1, 0, 1] * 4, "Q3": [0] * 8 + [1] * 8})
        y = pd.Series([1, 0, 1, 0, 0, 1, 1, 0, 1, 0, 0, 1, 0, 1, 1, 0])
        m = pd.DataFrame(
            {
                g: np.roll(np.array([0, 1, 0, 1, 1, 0, 1, 0] * 2), i)
                for i, g in enumerate(M.TR_GROUPS)
            }
        )
        for bound in [0.2, 0.1, 0.05]:
            goal, _, _, _ = M.tr_fair_certificate(X, y, m, bound)
            a = M.tr_fit_fair(X, y, m, bound, 10)
            self.assertEqual(a["train_correct"], goal)
            self.assertTrue(all(v <= bound + 1e-8 for v in a["training_group_miss_gaps"].values()))

    def test_fingerprints_depend_on_training_labels_and_config(self):
        X = pd.DataFrame({"Q1": [0, 1]})
        y = pd.Series([0, 1])
        a = M.tr_fingerprint(X, y, {"price": 0})
        self.assertNotEqual(a, M.tr_fingerprint(X, 1 - y, {"price": 0}))
        self.assertNotEqual(a, M.tr_fingerprint(X, y, {"price": 1}))

    @unittest.skipUnless(SOLVER_AVAILABLE, "Requires ODTLearn and a working Gurobi license")
    def test_interrupted_fit_is_not_treated_as_completed_budget(self):
        X = pd.DataFrame({"Q1": [0, 0, 1, 1] * 3, "Q2": [0, 1, 0, 1] * 3})
        y = pd.Series((X.Q1 ^ X.Q2).to_numpy())
        config = {"family": "OCT", "depth": 4, "price": 0}
        path = M.TR_DIR / "fits" / (M.tr_fingerprint(X, y, config) + ".json")
        fake = M.tr_artifact(
            X,
            y,
            {},
            {1: 0},
            config,
            {
                "method": "synthetic interrupted checkpoint",
                "optimality_proved": False,
                "solver_status": "Interrupted",
                "solver_seconds": 0.01,
                "time_limit_seconds": 2,
            },
        )
        M.tr_write_json(path, fake)
        out = M.tr_fit_regular(X, y, 4, 0, 2)
        self.assertNotEqual(out["method"], "synthetic interrupted checkpoint")
        self.assertEqual(out["train_correct"], 12)

    @unittest.skipUnless(ODTLEARN_AVAILABLE, "Requires ODTLearn Binarizer")
    def test_nested_encoder_ignores_outer_validation_categories(self):
        from odtlearn.utils.binarize import Binarizer

        M.Binarizer = Binarizer
        notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
        for cell in notebook["cells"]:
            if cell["cell_type"] != "code":
                continue
            source = notebook_source(cell)
            # Notebook setup contains IPython magics; only parse cells that
            # actually define these two preprocessing helpers.
            if not any(f"def {name}(" in source for name in ("categorical_pair", "ordered_pair")):
                continue
            for f in ast.parse(source).body:
                if isinstance(f, ast.FunctionDef) and f.name in (
                    "categorical_pair",
                    "ordered_pair",
                ):
                    exec(ast.get_source_segment(source, f), M.__dict__)
        idx = pd.Index(range(10))
        M.dev_index = idx
        M.text_dev = pd.DataFrame(
            {"Q1": ["A", "A", "B", "B", "A", "B", "UNSEEN", "UNSEEN", "OUTER", "OUTER"]}
        )
        M.follow_dev = pd.DataFrame({"Q13": ["x", "y"] * 5})
        M.zip5_dev = pd.Series(["90001"] * 6 + ["99999"] * 4, dtype="string")
        M.checks_dev = pd.DataFrame({"Q5__test": [0, 1] * 5})
        M.state_dev = pd.DataFrame({"state__Q9__declined": [0] * 10})
        M.num_dev = pd.DataFrame({"Q9": [1, 2, 3, 1, 2, 3, 999, 999, 10000, 10000]})
        M.remaining = ["Q9"]
        x, v, _, _ = M.tr_build_inputs(pd.Index(range(6)), pd.Index([6, 7]))
        self.assertFalse(any("UNSEEN" in c or "OUTER" in c or "999" in c for c in x.columns))
        self.assertEqual(list(v.index), [6, 7])


if __name__ == "__main__":
    unittest.main(verbosity=2)
