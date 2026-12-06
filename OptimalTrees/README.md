# HPV vaccination prediction

ISE 625 project code for predicting **documented HPV vaccination status** among men who have sex with men in Los Angeles County.

This contribution contains Katie Hancock's optimized classification-tree analyses. Teammates' other model families are not included.

## Start here

Open [`notebooks/optimal_classification_trees.ipynb`](notebooks/optimal_classification_trees.ipynb). This self-contained notebook includes preprocessing, ordinary OCT, FairOCT, and the report experiments.

For the main report comparison, run:

1. **Sections 1–4**, through the table of training/validation fold inputs. This prepares data and encodings; skip the optional diagnostic cells if their headings say they are optional.
2. The **six helper-definition cells at the start of Section 10**, then **10a** to configure checkpoints.
3. **10b** for the core development models, **10c** for metrics, **10d** for contact-budget comparisons, and **10g** for the FairOCT bound comparison.

Sections 5–9 are earlier investigations, not prerequisites for this route. **Run all** also launches expensive fits and test audits. See the [experiment guide](docs/experiment_guide.md) for optional analyses.

## Environment and inputs

Use the notebook's installation cell in Colab. For local execution, change into `OptimalTrees/` and install `requirements.txt` into a Python environment with Jupyter. The study-sized fits require a suitable Gurobi license. In Colab, enable access to the Secrets named `WLSACCESSID`, `WLSSECRET`, and `LICENSEID`. For local execution, use a configured Gurobi license or the supported credential environment variables. Credentials are read at runtime rather than stored in the notebook.

Obtain the study inputs separately; they are not distributed here:

| File | Required contents |
| --- | --- |
| `hpv_working.xlsx` | The cleaned survey workbook, with a `Cleaned` sheet. |
| `participant_splits.csv` | Unique `trackid` values and their saved `split` assignments. |

Configure paths in setup or through `HPV_DATA_DIR`, `HPV_WORKBOOK_PATH`, and `HPV_SPLIT_PATH`. The default input directory is `/content` in Colab and `data/` locally. The expected manifest contains **705 development**, **177 test**, and **186 unlabeled** participants. Checks stop when identifiers, labels, or assignments do not match.

## Outcome and evaluation

- **1:** recorded as unvaccinated.
- **0:** at least one recorded dose, including partial vaccination.
- Unknown record-based status is excluded from supervised fitting and evaluation; self-report does not fill unknown labels.

Development comparisons reuse the saved participants and five folds. The test set has already been examined during the project, so follow-up test audits are labeled separately. Predictions concern documented status, not the effect of outreach on vaccine uptake.

## Files and generated results

`notebooks/` holds runnable analyses; `docs/` explains the protocol. Study inputs, solver credentials, notebook outputs, and generated checkpoints are excluded from Git. Generated prediction tables can contain participant identifiers and belong alongside the study files.

`HPV_REPORT_DIR` overrides the output directory. Local outputs default to `outputs/HPV_tree_report`; Colab can save to `MyDrive/HPV_tree_report` using its Drive toggle. Completed matching fits are reusable after restart.

## Checks and contributions

From the `OptimalTrees/` directory, install `requirements-dev.txt`, then run the synthetic checks:

```bash
python -m unittest discover -s tests -v
python tests/smoke_test_pipeline.py
python scripts/clean_notebook.py notebooks/optimal_classification_trees.ipynb --check
```

The tests cover metrics, ties, training-only leaf probabilities/encodings, exact-search certificates, and checkpoint/report behavior using synthetic inputs. Native solver checks skip when the required packages or license are unavailable. The smoke test requires ODTLearn but uses fixed baselines rather than study fits.

After running the study notebook, clear execution output before committing:

```bash
python scripts/clean_notebook.py notebooks/optimal_classification_trees.ipynb
```

Keep model-family notebooks separate so their participant assignments, predictors, and tuning decisions remain explicit. Formatting and documentation cleanup does not establish a matched comparison with another model.
