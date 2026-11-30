# Group 61936 submission and evidence

Upload `report.pdf` and `code.zip` to the report assignment. Upload the single-file
`pred.py` to the separate prediction assignment. Its embedded weights and predictor
source were not changed during the report correction. It needs only Python 3.10+,
NumPy and pandas. The older two-file bundle remains an alternative, not an extra
requirement for the single-file submission.

The report distinguishes baseline/improved softmax and all documented forest
variants. The MLP is retained as the submitted model, not described as the unique
validation winner. As clarified by the team, the MLP choice was finalized before
any local-test evaluation. The local test was not used at any stage of model
selection; later tests of softmax and forest were exploratory only and did not
change the submitted MLP. CV protocols differ and their selected scores are not an
independent ranking. The 91% forecast is a judgment, not a guarantee.

## Evidence for reported numbers

| Claim | Repository source (also included in code.zip) |
|---|---|
| 60 complete Optuna trials; selected trial 19 | `MLP_training/out/optuna/trials.csv`, `best_params.json` |
| MLP validation and confusion | `MLP_training/out/final_train/metrics.json`, `validation_confusion.csv` |
| Frozen refit configuration | `MLP_training/out/final_trainval/metrics.json` |
| MLP local-test metrics and confusion | `MLP_training/out/test_eval/test_metrics.json`, `test_confusion.csv` |
| Proposal model comparison | `analysis/out/models/comparison.csv`, `selected_configs.json` |
| Improved softmax tuning/nested CV | `train/softmax/results/metrics.json`, `nested_cv.json`, `search_summary.csv` |
| Improved softmax refit/test | `train/softmax/results/local_test/test_metrics.json` |
| Forest v1 selection | `random_forest_deliverables/forest_search_v1/selection_rationale.json` |
| Forest v1 validation/test | `random_forest_deliverables/forest_validation_v1/validation_metrics.json`, `forest_final_v1/test_metrics.json` |
| Forest v2/v3 validation | `random_forest_deliverables/v2_forest/validation_metrics.json`, `v3_forest/validation_metrics.json` |
| Proposal forest validation | `random_forest_deliverables/report_forest/reproduction.json` |

No supporting records were supplied for MLP boundary extensions, ten-seed
validation stability or detailed repeated-fold error overlap. Those numerical
claims are removed. `ensemble/compare_oof.py` is preserved as historical
development code with an explicit warning: its stacking evaluation leaks outer
held-out respondents through base-model training. Its scores are not used in the
report. The script requires nested grouped cross-fitting before use for evaluation.

## Building the development archive

From the repository root, run `python report/build_code_zip.py`. It packages current
development Python/notebook sources, configuration/requirements, the single-file
predictor and selected aggregate evidence. It excludes `data/`, external model
binaries, caches and compiled reports. Every archived file is checked against its
current source bytes. The archive is development evidence; the course does not
require it to run without the excluded dataset or training dependencies.

LaTeX source: `report/report.tex`, with `references.bib` and `figures/`. Compile
with latexmk from the report directory. The current report is seven PDF pages:
title; summary and exploration on two pages; methodology on two pages; results
on one page; contributions and references on one page.
