# Tree experiment guide

## Choose a route

| Notebook section | Purpose | Prerequisite |
| --- | --- | --- |
| 1–4 | Load the workbook/manifest; prepare five training-only encodings | Input files and Gurobi setup |
| 5–8 | Earlier model, threshold, fairness, age, and probability investigations | Preparation; follow each subsection's checks |
| 9 | Earlier test-set evaluations | Preparation and any specifically required definitions |
| 10a–10c | Checkpoints, ordinary depths 1–3, constant/Q32 references, metrics | Preparation and all six Section 10 helper cells |
| 10d | Expected coverage at fixed contact budgets | Core development predictions |
| 10e–10f | Q32 removal and joint depth–penalty grid | Section 10 setup |
| 10g | FairOCT training-bound sensitivity | Section 10 setup |
| 10h | Depth-four validation with an explicit per-fold time budget | Section 10 setup; choose folds deliberately |
| 10i–10k | Repeated splits, nested tuning, smoothing, and bootstrap uncertainty | Setup and the predictions named by each cell |
| 10l | Response, record-source, and inclusion audit | Preparation and setup |
| 10m | Follow-up audit of the already-examined test set | Section 10 setup; keep separate from selection |

Sections **11–13** contain the income audit, confirmed-PrEP refinement, and saved test-xAUC intervals. Each identifies its required predictions or files.

## Read the comparisons

Classification metrics use native decisions, including for FairOCT. Probability metrics use training-leaf outcome frequencies. A FairOCT class assignment can differ from thresholding its probability.

Validation AUC compares same-fit pairs, combines folds by pair counts, and gives ties half credit. CAL is participant-weighted absolute error at each score within each fit; the five-bin plot uses different grouping.

Q5 groups overlap. FairOCT bounds training FNR gaps for each group versus valid non-selection; declines remain in overall metrics. Validation gaps are measured separately. xAUC₀ compares all positives against a group's negatives; it does not measure that group's miss rate.

Capacity tables report expected selections under uniform tie breaking, not observed vaccination outcomes. Bootstrap intervals condition on fitted predictions. Equal sample counts do not establish matching participants or folds across model families.

## Checkpoints and runtime

The report directory stores fits, predictions, tables, and plots. Fingerprints check inputs/settings before cache reuse. After restart, rerun preparation, helpers, and setup. Partial folds cannot enter complete-comparison summaries. A saved incumbent warm-starts a new solver search; read status and proof fields before calling a tree optimal. Section 6e's 600-second depth-four budget differs from Section 10h's 1,800-second default.
