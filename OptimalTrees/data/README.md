# Study inputs

Obtain the authorized study files separately. This directory's contents are ignored by Git except for this README.

- `hpv_working.xlsx`: the workbook's `Cleaned` sheet, with one row per participant. The notebook checks the expected 1,068 rows and unique, nonblank `trackid` identifiers.
- `participant_splits.csv`: columns `trackid` and `split`, with assignments `development`, `test`, or `unlabeled`. The manifest must match workbook IDs exactly and contain 705/177/186 participants, respectively.

The outcome uses `hpvvxdr`, falling back to `hpvvxdr_sp` only when the primary field is blank. `unvaccinated` maps to 1; `partially vaccinated` and `fully vaccinated` map to 0. The notebook rejects unrecognized labels and does not replace unknown record outcomes with self-report.

Keep the supplied participant assignments for matched tree comparisons. Do not regenerate a split merely to match its sizes. Row-level predictions and cache files should stay in the configured output directory with the study inputs.
