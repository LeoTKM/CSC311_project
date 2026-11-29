# Historical ensemble exploration

The original script is preserved as development evidence. Its stacking evaluation
leaks outer held-out respondents through base models used to construct the
stacker training features. The report excludes its stacking results and does not
claim an ensemble comparison establishes the best single model.

The script is not a validated evaluation pipeline. A replacement requires nested
respondent-grouped cross-fitting, fitting every preprocessing step and base model
without the outer held-out respondents. No replacement experiment was run here.
No archived OOF results, boundary-extension experiments or ten-seed MLP stability
results are supplied, so their numerical claims have been removed from the report.
