# HPV vaccination prediction

ISE 625 project code for predicting documented HPV vaccination status among men who have sex with men in Los Angeles County.

| Directory | Contribution |
| --- | --- |
| [RiskSLIM](RiskSLIM/) | Integer scorecard pipeline, rounded logistic-regression comparison, and race/attitude analysis scripts. |
| [OptimalTrees](OptimalTrees/) | Katie Hancock's ordinary OCT/FairOCT notebook, development-validation experiments, runtime setup, and synthetic checks. |

Start with the README in the relevant model directory. Each pipeline has its own dependencies and evaluation configuration. Study inputs and generated participant-level artifacts are obtained and retained separately from this code.

Model comparisons require matching participant assignments, predictor availability, label direction, and metric definitions; equal sample counts alone do not establish a matched comparison.
