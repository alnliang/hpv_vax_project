"""Write the aggregate outputs of `run.py fit` (CSV tables plus a readable summary.md)."""
import numpy as np
import pandas as pd


def _md(df, floats=3):
    """A small markdown table (no extra dependencies)."""
    def cell(v):
        if isinstance(v, (float, np.floating)):
            return "" if np.isnan(v) else f"{v:.{floats}f}"
        return str(v)
    head = "| " + " | ".join(map(str, df.columns)) + " |\n|" + "---|" * len(df.columns) + "\n"
    return head + "".join("| " + " | ".join(cell(v) for v in r) + " |\n" for r in df.itertuples(index=False))


def _ci(t, m):
    return t.apply(lambda r: f"{r[m]:.3f} ({r[m + '_lo']:.3f} to {r[m + '_hi']:.3f})", axis=1)


def _mean_se(v):
    v = np.asarray(v, dtype=float)
    return v.mean(), (v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else np.nan)


def ceiling_table(tables, model="riskslim_all"):
    """The chosen RiskSLIM score vs dense logistic regression on the same validation folds.

    The last two columns are paired per-fold differences (dense minus RiskSLIM for AUC, RiskSLIM minus
    dense for log-loss), so a positive number always means 'dense logistic regression does better'.
    Returns None when the inputs are missing.
    """
    dense, cv, mod = tables.get("cv_dense_ceiling"), tables.get("cv_size_selection"), tables.get("models")
    if dense is None or cv is None or mod is None or model not in set(mod["model"]):
        return None
    r = mod[mod.model == model].iloc[0]
    rs = cv[(cv.model == model) & (cv["size"] == r.size_limit) & (cv.multiplier == r.multiplier)].set_index("fold")
    groups = {f"{model} (size {int(r.size_limit)}, multiplier {r.multiplier:g})": rs,
              **{n: g.set_index("fold") for n, g in dense.groupby("model")}}
    rows = []
    for name, g in groups.items():
        auc_m, auc_se = _mean_se(g.val_auc)
        ll_m, ll_se = _mean_se(g.val_log_loss)
        row = {"model": name, "n_features": g.n_features.mean(), "val_auc": auc_m, "auc_se": auc_se,
               "val_log_loss": ll_m, "ll_se": ll_se, "auc_gain_vs_riskslim": np.nan, "ll_gain_vs_riskslim": np.nan}
        if g is not rs:
            row["auc_gain_vs_riskslim"], _ = _mean_se(g.val_auc - rs.val_auc.reindex(g.index))
            row["ll_gain_vs_riskslim"], _ = _mean_se(rs.val_log_loss.reindex(g.index) - g.val_log_loss)
        rows.append(row)
    return pd.DataFrame(rows)


def summary(tables, notes):
    out = ["# RiskSLIM results\n", *[f"- {n}" for n in notes], ""]
    pts, risk = tables["points"], tables["score_to_risk"]
    for model in pts["model"].unique():
        if not model.startswith("riskslim"):
            continue
        out += [f"## {model}: points", _md(pts[pts.model == model].drop(columns="model")),
                f"Score to predicted risk of being unvaccinated ({model}):",
                _md(risk[risk.model == model].drop(columns="model")), ""]
    m = tables["test_metrics"]
    show = pd.DataFrame({"model": m["model"], "AUC (95% CI)": _ci(m, "auc"), "Brier": _ci(m, "brier"),
                         "log-loss": _ci(m, "log_loss"), "calibration error": _ci(m, "calibration_error")})
    out += ["## Held-out test set (bootstrap 95% CIs)", _md(show), "## Models", _md(tables["models"], 4)]
    if "fairness" in tables:
        out += ["## Subgroup audit at the outreach cutoff", _md(tables["fairness"])]
    out += ["## Size and multiplier chosen by inner CV (mean validation log-loss)",
            _md(tables["cv_size_selection"].groupby(["model", "multiplier", "size"], as_index=False)
                .agg(val_log_loss=("val_log_loss", "mean"), val_auc=("val_auc", "mean"),
                     worst_gap=("gap", "max")), 4)]
    ceil = ceiling_table(tables)
    if ceil is not None:
        out += ["## Ceiling: dense logistic regression on the same development folds (validation rows only)",
                "A positive gain means the dense model does better. `dense_lr_screened` has real-valued weights on all "
                "the features RiskSLIM chooses from, so its gain is the cost of the size limit plus integer points; "
                "`dense_lr_all` also skips the feature screen. The RiskSLIM row was picked (size, multiplier) on these same "
                "folds while the dense models were not tuned on them, so the gains slightly understate the cost.",
                _md(ceil, 4)]
    return "\n".join(out)


def write_report(out_dir, tables, notes):
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_csv(out_dir / f"{name}.csv", index=False, float_format="%.5g")
    (out_dir / "summary.md").write_text(summary(tables, notes))
