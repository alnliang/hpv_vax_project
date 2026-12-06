# RiskSLIM code

RiskSLIM risk-score code for the HPV vaccination project: a point-score model of the risk of being unvaccinated,
with whole-number points in [-5, 5] and a cap on the number of features. The survey data, the column-role key,
the questionnaire file and everything derived from them are private and are **not** included.

## Contents
- `run.py`: command line (`inspect`, `prepare`, `fit`, `audit`)
- `riskslim_hpv/`: the pipeline (cleaning, binarizing, development/test split, 5-fold size selection, RiskSLIM fit, test metrics, fairness audit)
- `codebook.yaml`: how each survey question is coded (written from the questionnaire only)
- `config.deck_cohort.yaml`: prepares the data and searches over card sizes 3-8 and multipliers 1-3
- `config.deck_m1.yaml`: the reported card: 3 features, multiplier 1, points in [-5, 5]

## Run
Place the private files at the paths in the config, then, from this folder:

```
python run.py prepare --config config.deck_cohort.yaml
python run.py fit     --config config.deck_m1.yaml
python run.py audit   --config config.deck_m1.yaml
```

## Environment (versions used)
Python with numpy 1.26, pandas 1.5, scipy 1.11, scikit-learn 1.2, openpyxl 3.1, PyYAML 6, fasterrisk 0.1.10, cplex 22.2,
and RiskSLIM built from <https://github.com/ustunb/risk-slim> (commit `b767a5e`).
