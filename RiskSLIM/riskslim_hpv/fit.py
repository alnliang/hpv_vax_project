"""RiskSLIM fitting: binarize, solve for integer points, choose model size by inner CV.

Model: P(unvaccinated) = sigmoid((intercept + sum_j points_j * feature_j) / multiplier), points are integers.
With multiplier 1 one point is one log-odds unit; a multiplier m > 1 makes one point 1/m log-odds, a finer scale
for weak signals (FasterRisk has the same free scale).
"""
import contextlib
import io
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
import riskslim
from riskslim.defaults import INTERCEPT_NAME
from sklearn.linear_model import LogisticRegression

from .baselines import dense_lr
from .features import Binarizer
from .metrics import auc, log_loss, sigmoid
from .split import fold_indices


def solve(Z, y, names, max_size, max_coef=5, max_offset=50, max_runtime=60.0,
          init_max_runtime=30.0, seed=0, verbose=False, multiplier=1.0):
    """Run lattice cutting-plane RiskSLIM. Returns (rho with intercept first, info dict).

    The model is risk = sigmoid((rho[0] + Z @ rho[1:]) / multiplier) with integer rho: the solver is given
    the features divided by the multiplier, so its lattice steps are 1/multiplier log-odds units.
    The point bounds (max_coef, max_offset) stay in points, so the largest weight is max_coef / multiplier.
    """
    N, P = Z.shape
    if P == 0:
        raise ValueError("no binary features to fit (min_count too strict, or too few columns)")
    if not multiplier > 0:
        raise ValueError(f"multiplier must be positive, got {multiplier}")
    max_size = min(max_size, P)  # risk-slim fails with an IndexError when L0_max > number of features
    X1 = np.column_stack([np.ones(N), Z.astype(float)])
    data = {"X": X1 / multiplier,
            "Y": np.asarray(y, dtype=float).reshape(-1, 1),
            "variable_names": [INTERCEPT_NAME] + list(names),
            "outcome_name": "unvaccinated", "sample_weights": np.ones(N)}
    settings = {
        "c0_value": 1e-6,  # tiny L0 penalty: model size is set by L0_max, not by the penalty
        "max_runtime": max_runtime, "max_tolerance": np.finfo("float").eps,
        "display_cplex_progress": False, "loss_computation": "fast",
        "round_flag": True, "polish_flag": True, "chained_updates_flag": True,
        "add_cuts_at_heuristic_solutions": True,
        "initialization_flag": True, "init_max_runtime": init_max_runtime,
        "init_max_coefficient_gap": 0.49,
        "cplex_randomseed": seed, "cplex_mipemphasis": 0,
    }
    out = io.StringIO()  # risk-slim prints a lot, including from CoefficientSet
    with contextlib.redirect_stdout(out):
        coef_set = riskslim.CoefficientSet(variable_names=data["variable_names"],
                                           lb=-max_coef, ub=max_coef, sign=0)
        coef_set.update_intercept_bounds(X=X1, y=data["Y"], max_offset=max_offset,   # bounds are in points
                                         max_L0_value=max_size)
        constraints = {"L0_min": 0, "L0_max": max_size, "coef_set": coef_set}
        model_info, _, _ = riskslim.run_lattice_cpa(data, constraints, settings)
    if verbose:
        print(out.getvalue())
    rho = np.asarray(model_info["solution"], dtype=float)
    rho = np.round(rho)    # CPLEX returns integers to within its tolerance (e.g. 1.9999999); int() would truncate to 1
    info = {k: model_info[k] for k in ("loss_value", "objective_value", "optimality_gap", "run_time")}
    return rho, info


def screen_features(Z, y, k):
    """Positions (sorted) of the at most k columns of Z that an L1 logistic regression keeps, fit on these rows only.

    C is raised from strong to weak shrinkage until k coefficients are nonzero; the k largest are kept.
    If fewer than k are ever nonzero, those are kept. k=None or k >= number of columns keeps everything.
    RiskSLIM solves to near-optimality only on a modest feature pool; this narrows the pool, not the model size.
    """
    P = Z.shape[1]
    if not k or P <= k:
        return np.arange(P)
    w = np.zeros(P)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for C in np.logspace(-3, 1, 40):
            w = LogisticRegression(penalty="l1", solver="liblinear", C=C, random_state=0).fit(Z, y).coef_.ravel()
            if np.count_nonzero(w) >= k:
                break
    return np.sort(np.argsort(-np.abs(w), kind="stable")[:min(k, np.count_nonzero(w))])


def binarize_and_screen(X, y, bin_kwargs, screen_k):
    """Fit the Binarizer on these rows, then keep the screen_k strongest features. Returns (binarizer, Z)."""
    b = Binarizer(**(bin_kwargs or {}))
    Z = b.fit_transform(X)
    keep = screen_features(Z, np.asarray(y), screen_k)
    return b.restrict(keep), Z[:, keep]


@dataclass
class RiskScore:
    binarizer: Binarizer
    rho: np.ndarray       # intercept first, then one integer per binarizer feature
    max_size: int
    info: dict
    multiplier: float = 1.0

    def score(self, X):
        return self.rho[0] + self.binarizer.transform(X) @ self.rho[1:]

    def risk(self, X):
        return sigmoid(self.score(X) / self.multiplier)

    def points_table(self):
        t = pd.DataFrame({"feature": self.binarizer.names_, "points": self.rho[1:].astype(int)})
        return t[t.points != 0].sort_values("points", key=abs, ascending=False).reset_index(drop=True)

    def risk_table(self):
        """Every total score this model can produce and its predicted risk (depends on the model only)."""
        pts = self.rho[1:]
        s = np.arange(self.rho[0] + pts[pts < 0].sum(), self.rho[0] + pts[pts > 0].sum() + 1)
        return pd.DataFrame({"score": s.astype(int), "risk": sigmoid(s / self.multiplier)})

    @property
    def intercept(self):
        return int(self.rho[0])


def fit_score(X, y, max_size, bin_kwargs=None, screen_k=None, multiplier=1.0, **solver_opts):
    """Binarize X (fit on these rows only), keep the screen_k strongest features, and fit a RiskSLIM score
    of at most max_size features with risk = sigmoid(score / multiplier)."""
    b, Z = binarize_and_screen(X, y, bin_kwargs, screen_k)
    rho, info = solve(Z, np.asarray(y), b.names_, max_size, multiplier=multiplier, **solver_opts)
    return RiskScore(b, rho, max_size, info, float(multiplier))


def cv_select_size(X, y, splits, size_grid, bin_kwargs=None, screen_k=None, multiplier_grid=(1.0,), **solver_opts):
    """Inner CV on the development folds. Binarizer, feature screen and score are fit on each training fold only.

    Returns (chosen size, chosen multiplier, per-(multiplier, size, fold) results). Chosen = the smallest size,
    then the smallest multiplier, whose mean validation log-loss is within one standard error of the best
    (multiplier, size) pair.
    """
    rows = []
    for k in sorted(set(splits.loc[splits.split == "dev", "fold"])):
        tr, va = fold_indices(splits, k)
        b, Ztr = binarize_and_screen(X.loc[tr], y.loc[tr].values, bin_kwargs, screen_k)
        Xva = X.loc[va]
        for m in multiplier_grid:
            for R in size_grid:
                rho, info = solve(Ztr, y.loc[tr].values, b.names_, R, multiplier=m, **solver_opts)
                model = RiskScore(b, rho, R, info, float(m))
                p = model.risk(Xva)
                rows.append({"multiplier": float(m), "size": R, "fold": k,
                             "val_log_loss": log_loss(y.loc[va].values, p),
                             "val_auc": auc(y.loc[va].values, p), "n_features": int(np.sum(rho[1:] != 0)),
                             "gap": info["optimality_gap"], "run_time": info["run_time"]})
    res = pd.DataFrame(rows)
    g = res.groupby(["multiplier", "size"])["val_log_loss"].agg(["mean", "std", "count"])
    g["se"] = g["std"] / np.sqrt(g["count"])
    best = g["mean"].idxmin()
    ok = g[g["mean"] <= g.loc[best, "mean"] + g.loc[best, "se"]].reset_index().sort_values(["size", "multiplier"])
    return int(ok["size"].iloc[0]), float(ok["multiplier"].iloc[0]), res


def cv_dense_ceiling(X, y, splits, bin_kwargs=None, screen_k=None):
    """How well an ordinary (dense, real-valued) logistic regression does on the same development folds.

    Per fold, on the training rows only: fit the Binarizer, then a dense L2 logistic regression on all binary
    features ("dense_lr_all") and on the screen_k features RiskSLIM sees ("dense_lr_screened"). Scores the
    validation rows of that fold. Test rows are never used. Differences between these rows and RiskSLIM's
    validation scores show what the feature screen and the integer-points constraint cost.
    """
    rows = []
    for k in sorted(set(splits.loc[splits.split == "dev", "fold"])):
        tr, va = fold_indices(splits, k)
        ytr, yva = y.loc[tr].values, y.loc[va].values
        b = Binarizer(**(bin_kwargs or {}))
        Ztr = b.fit_transform(X.loc[tr])
        Zva = b.transform(X.loc[va])
        pools = {"dense_lr_all": np.arange(Ztr.shape[1])}
        if screen_k:
            pools["dense_lr_screened"] = screen_features(Ztr, ytr, screen_k)
        for name, cols in pools.items():
            m = dense_lr(Ztr[:, cols], ytr)
            p = m.risk(Zva[:, cols])
            rows.append({"model": name, "fold": k, "val_log_loss": log_loss(yva, p), "val_auc": auc(yva, p),
                         "n_features": len(cols), "C": m.C})
    return pd.DataFrame(rows)
