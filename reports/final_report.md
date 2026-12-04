<img width="703" height="214" alt="image" src="https://github.com/user-attachments/assets/40096bad-e954-4162-a0f6-2b2cda0db9c9" /># Spaceship Titanic: Final Project Report

**Updated:** 04 December 2026
**Competition:** Kaggle Spaceship Titanic
**Target:** `Transported`
**Primary metric:** Accuracy

## 1. Problem and evaluation metric

The task is to predict whether each passenger was transported to another dimension. `Transported` is a binary target (`True` or `False`). Accuracy is the share of predictions that are correct; it rewards correct predictions in either class equally. The training target is nearly balanced (4,378 `True`, 4,315 `False`), so accuracy is an appropriate competition metric, although it does not distinguish false positives from false negatives.

## 2. Data and exploratory analysis

The training data contains 8,693 passengers and 14 columns, including the target. The test data contains 4,277 passengers and 13 predictors.

The target distribution is approximately balanced: 50.36% transported and 49.64% not transported. The EDA includes target, numeric, categorical, missingness and categorical-target plots. Numeric spend fields are strongly right-skewed and zero-inflated. `CryoSleep=True` passengers were transported at 81.7583% (2,483/3,037), compared with 32.8921% (1,789/5,439) for `CryoSleep=False`; none of the `CryoSleep=True` passengers had a positive value in the five spending fields.

Age-band rates, using intervals `(-inf,12]`, `(12,18]`, `(18,30]`, `(30,50]`, and `(50,inf)`, were 69.9752% (564/806), 53.7299% (569/1,059), 46.8190% (1,516/3,238), 47.9432% (1,282/2,674), and 48.4396% (357/737), respectively. Age was missing for 179 passengers. HomePlanet, cabin deck and cabin side rates are tabulated in [eda_findings.md](./eda_findings.md). Cabin Deck T has only five passengers (1 transported); its observed 20% rate is too uncertain for strong conclusions.

Missingness is modest, with 179–217 missing values per affected training field (2.06–2.50%). Integrity checks found no duplicate rows or passenger IDs, malformed IDs/cabins, negative ages or negative spending. IQR extremes were retained because the spending distributions are zero-inflated and high values are not by themselves evidence of data error. Full counts and decisions are in [data_dictionary.md](./data_dictionary.md).

## 3. Preprocessing and features

Numeric values are median-imputed with missingness indicators and standardized. Categorical values are most-frequent-imputed and one-hot encoded. Transformations and engineered count features are inside scikit-learn pipelines and fit on each training partition only.

Engineered predictors include passenger sequence and group size, cabin deck/number/side, spending aggregates, age bands and `SurnameCount`. `SurnameCount` uses the last token in `Name`. `GroupSize` and `SurnameCount` are computed only from the current training partition; unseen validation/test groups or surnames map to 1. Train and test are never concatenated before feature creation. `PassengerGroup` is used only as the grouping key for validation.

The leave-one-feature-group-out ablation removes Cabin parts, Group features, AgeBand, SurnameCount and Spending aggregates separately. It uses the same group holdout and true-default Random Forest as the default-model comparison. Full results and exact deltas are in [feature_ablation.csv](./feature_ablation.csv).

## 4. Validation and model comparison

The holdout is the first fold from shuffled five-fold `StratifiedGroupKFold` (`random_state=42`), grouped by `PassengerGroup`. It contains 6,996 training rows and 1,697 validation rows (19.521%), with no overlapping groups. Five-fold grouped CV is run on the training partition. The following values were produced by `python src/train_and_submit.py` using the pinned dependencies in `requirements.txt`.

| Model | Group-CV mean ± SD | Holdout accuracy |
|---|---:|---:|
| Majority baseline | 0.5058 ± 0.0146 | 0.4944 |
| Logistic Regression | 0.7943 ± 0.0119 | 0.7637 |
| Default Random Forest | 0.8008 ± 0.0123 | 0.7808 |
| Tuned Random Forest | 0.8095 ± 0.0119 | 0.7814 |
| Default Gradient Boosting | 0.8037 ± 0.0140 | 0.7725 |
| Tuned Gradient Boosting | **0.8112 ± 0.0127** | 0.7720 |

The tuned Gradient Boosting model is selected for test prediction using the highest grouped-CV mean. Holdout results are reported for comparison and do not select the model.

## 5. Hyperparameter tuning

Both Random Forest and Gradient Boosting were tuned on the 6,996-row training partition using `RandomizedSearchCV`, 25 candidates, accuracy scoring and five-fold `StratifiedGroupKFold` (`random_state=42`), grouped by `PassengerGroup`. The holdout was not used for tuning.

The Random Forest search space was `n_estimators` [100, 200, 300, 400], `max_depth` [None, 10, 20, 30], `min_samples_leaf` [1, 2, 4], `max_features` ["sqrt", "log2", 0.75], and `class_weight` [None, "balanced"]. It selected 200 trees, unlimited depth, leaf size 2, square-root features and no class weights; best grouped-CV accuracy was 0.8095 ± 0.0119 and holdout accuracy was 0.7814.

The Gradient Boosting search space was `n_estimators` [100, 150, 200, 300], `learning_rate` [0.02, 0.05, 0.1, 0.2], `max_depth` [1, 2, 3], `min_samples_leaf` [1, 2, 4], `subsample` [0.7, 0.85, 1.0], and `max_features` [None, "sqrt", 0.75]. It selected 200 estimators, learning rate 0.2, depth 2, leaf size 1, subsample 0.7 and max features 0.75; best grouped-CV accuracy was 0.8112 ± 0.0127 and holdout accuracy was 0.7720. The public leaderboard score (`0.80149`) sits between our group-disjoint holdout (`0.7720`) and 5-fold grouped CV mean (`0.8112 ± 0.0127`). This spread is expected because the CV score carries mild selection optimism from evaluating 25 randomized search candidates, while the single 1,697-row holdout reflects group-level split variance.

The baseline Random Forest is the true scikit-learn default estimator, `RandomForestClassifier(random_state=42)`: 100 trees, `max_depth=None`, and `min_samples_leaf=1`.

## 6. Kaggle result and model choice

Tuned Gradient Boosting is the selected final model because it achieved the highest five-fold group-CV mean (**0.8112 ± 0.0127**). The committed `submission.csv` file (4,277 predictions) generated deterministically by `src/train_and_submit.py` is the exact artifact uploaded to Kaggle, achieving a public leaderboard accuracy of **0.80149** as recorded in `reports/kaggle_submission_log.csv`. This improves by **+0.00538** over our earlier Random Forest baseline checkpoint (**0.79611**) and sits between our single group-disjoint holdout accuracy (**0.7720**) and five-fold grouped-CV mean (**0.8112**).

## 7. Limitations and planned next steps

- The holdout is one fold of a group-stratified split; repeated runs with different seeds remain useful for stability estimates.
- Grouped CV and the holdout prevent the same PassengerGroup from crossing training/validation boundaries.
- Count features are fold-fitted and unseen values map to 1.
- The feature ablation uses one holdout; its deltas are not causal estimates.
- Deck T has only five observations; its rate is unstable.
- **Group-size covariate shift:** Because passenger group IDs do not overlap between training and test sets, fitting group counts strictly on the training split assigns a value of `1` to all unseen test groups. Computing batch-local group sizes across test groups is a key post-defense improvement.



**Planned next step:** repeat the grouped holdout/CV procedure with additional random seeds and report between-run variability.

## 8. Presentation plan and team contributions

The planned talk is 18 minutes, followed by questions.

| Presenter | Slides | Time | Focus |
|---|---:|---:|---|
| Eugine | 1–5 | 8 minutes | Problem, data/EDA, data quality and feature ablation |
| Adedamola | 6–10 | 10 minutes | Model evaluation, Kaggle submission, limitations, sources and conclusion |

Eugine coordinated the project, data audit, EDA and feature engineering integration, documentation and presentation preparation. Adedamola contributed independent EDA, additional model experiments, validation/tuning, error analysis and reproducibility review.

## 9. Reproducibility

Run `python src/train_and_submit.py` from the repository root with the pinned versions in `requirements.txt`; the script reads `data/train.csv` and `data/test.csv` by default. The primary analysis and ablation notebooks are stored in `notebooks/`. Detailed EDA and intermediate project status are documented in [eda_findings.md](./eda_findings.md) and [intermediate_status_report.md](./intermediate_status_report.md).
