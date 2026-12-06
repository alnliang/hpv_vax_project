"""Risk-score baselines fit on the same rows and splits as RiskSLIM (same binarized features)."""
import warnings
from dataclasses import dataclass

import numpy as np
from fasterrisk.fasterrisk import RiskScoreOptimizer
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.model_selection import StratifiedKFold

from .metrics import log_loss, sigmoid


@dataclass
class IntegerScore:
    """risk = sigmoid((rho[0] + Z @ rho[1:]) / multiplier); rho are integer points."""
    rho: np.ndarray
    multiplier: float = 1.0

    def risk(self, Z):
        return sigmoid((self.rho[0] + Z @ self.rho[1:]) / self.multiplier)


def rounded_lr(Z, y, max_size, max_coef=5, max_offset=50):
    """L1 logistic regression with at most max_size features, rounded to integer points.

    Uses RiskSLIM's box constraints and the multiplier-1 link (risk = sigmoid(integer score), points in
    [-max_coef, max_coef]), so its training loss is directly comparable to RiskSLIM at multiplier 1 only. The integer intercept is
    chosen by exact search on the training log-loss. Returns (IntegerScore, training loss).
    """
    best = None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for C in np.logspace(1, -3, 40):  # largest C (least shrinkage) that meets the size limit
            lr = LogisticRegression(penalty="l1", solver="liblinear", C=C, max_iter=1000).fit(Z, y)
            w = lr.coef_.ravel()
            if np.count_nonzero(np.round(w)) <= max_size:
                best = w
                break
    w = np.clip(np.round(best if best is not None else np.zeros(Z.shape[1])), -max_coef, max_coef)
    s = Z @ w
    offsets = np.arange(-max_offset, max_offset + 1)
    losses = [log_loss(y, sigmoid(b + s)) for b in offsets]  # offsets/losses: exact 1-D search
    i = int(np.argmin(losses))
    return IntegerScore(np.concatenate([[offsets[i]], w])), float(losses[i])


def fasterrisk(Z, y, max_size, max_coef=5):
    """FasterRisk (Liu et al., NeurIPS 2022): best model of its pool with at most max_size features."""
    opt = RiskScoreOptimizer(X=Z.astype(float), y=np.asarray(y), k=max_size, lb=-max_coef, ub=max_coef)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        opt.optimize()
    mult, b0, betas = opt.get_models(model_index=0)  # pool is sorted by training log-loss
    return IntegerScore(np.concatenate([[b0], betas]), float(mult))


@dataclass
class DenseLR:
    """Ordinary logistic regression with real-valued weights: risk = P(y = +1)."""
    model: LogisticRegression
    C: float

    def risk(self, Z):
        return self.model.predict_proba(Z)[:, list(self.model.classes_).index(1)]


def dense_lr(Z, y, n_inner=5, seed=0):
    """L2 logistic regression on every column of Z, with C chosen by inner CV on log-loss.

    This is the 'no integer constraint, no size limit' reference: how much predictive signal the binary
    features hold at all. y is +1 / -1. Deterministic for a given seed.
    """
    cv = StratifiedKFold(n_splits=n_inner, shuffle=True, random_state=seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = LogisticRegressionCV(Cs=np.logspace(-3, 1, 15), cv=cv, scoring="neg_log_loss", penalty="l2",
                                 solver="lbfgs", max_iter=2000, refit=True).fit(Z, np.asarray(y))
    return DenseLR(m, float(m.C_[0]))
