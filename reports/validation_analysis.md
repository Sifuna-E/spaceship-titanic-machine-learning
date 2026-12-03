# Validation Analysis

## Primary comparison

All models use the same stratified 80/20 holdout split with `random_state=42` and accuracy scoring. Each estimator is wrapped in a scikit-learn pipeline, so imputers, missingness indicators, scaling and one-hot encoding are fitted on the corresponding training partition and applied to validation data. The RandomizedSearchCV pipeline refits its preprocessing within each of its three stratified folds.

The following holdout values were reproduced by `python src/train_and_submit.py` using Python 3.13.9 and the pinned dependency versions in `requirements.txt`.

| Model | Holdout accuracy |
|---|---:|
| Random Forest | **0.8056** |
| Tuned Random Forest | **0.8056** |
| Gradient Boosting | 0.7890 |
| Logistic Regression | 0.7878 |
| Majority baseline | 0.5037 |

The tuned Random Forest selected the same settings as the comparison Random Forest (`n_estimators=400`, `max_depth=22`, `min_samples_leaf=2`, `max_features="sqrt"`), so the holdout scores tie. See the [README](../README.md) for the full search space.

The primary analysis notebook also contains one shuffled five-fold stratified check. It is not a repeated-CV experiment and is not included in the holdout table above.

## Planned Next Steps

- Run repeated stratified cross-validation and report the fold mean and standard deviation.
- Run group-aware validation with passenger groups kept intact to assess generalization to unseen groups.
- Compare these robustness results with the random passenger-level holdout; do not describe the planned checks as completed until results are recorded.

These are planned analyses. No group-aware validation results are claimed in this report.
