# HPV vaccination prediction

ISE 625 project code for predicting documented HPV vaccination status among men who have sex with men in Los Angeles County.

| Directory | Contribution |
| --- | --- |
| [L1LogisticRegression](L1LogisticRegression/) | L1 logistic regression on medical features, all features, and people in the age group 27-45. |
| [RiskSLIM](RiskSLIM/) | Integer scorecard pipeline, rounded logistic-regression comparison, and race/attitude analysis scripts. |
| [OptimalTrees](OptimalTrees/) | Development-validation experiments, runtime setup, and synthetic checks. |
| [XGboost](XGboost/) | Non-interpretable model used for comparison against interpretable models. |

Start with the README in the relevant model directory. Each pipeline has its own dependencies and evaluation configuration. Study inputs and generated participant-level artifacts are obtained and retained separately from this code.

Model comparisons require matching participant assignments, predictor availability, label direction, and metric definitions; equal sample counts alone do not establish a matched comparison.
