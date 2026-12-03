# Intermediate Status Report — Spaceship Titanic

**Updated:** 3 December 2026
**Checkpoint target:** Friday, 13 November 2026  
**Project status:** Group-disjoint holdout, five-fold grouped CV, dual-model tuning and leave-one-group-out ablation completed.
**Competition:** Kaggle Spaceship Titanic  
**Target / metric:** `Transported` / accuracy

## 1. Objective and approval

This project is about building a binary classifier that predicts if a passenger was transported to another dimension. Kaggle metric is accuracy. The team says the instructor allowed use of this competition, although it is in the “Getting Started” category. The written approval should be kept on file and verified against the course restriction before final assessment.

## 2. Data overview and audit

The labelled training data has 8,693 rows and 14 columns; the unlabelled test data has 4,277 rows and 13 columns. The target is almost balanced with 4,315 `False` (49.64%) and 4,378 `True` (50.36%) No duplicate training rows. No duplicate passenger IDs.

Missingness exists in 12 training predictors (179 to 217 missing values per field; maximum 2.50%) and in the corresponding test predictors (80 to 106 missing values; maximum 2.48%). No target values missing. Complete train/test missingness audit and variable definitions in `reports/data_dictionary.md`.

## 3. EDA and anomaly decisions

The EDA includes the target distribution, missing values, numeric distributions, categorical distributions, and selected target relationships. All five figures are committed under `reports/figures/`.

Training-data integrity checks: 0 duplicate rows, 0 duplicate passenger IDs, 0 malformed passenger IDs, 0 malformed non-missing cabin strings, 0 negative ages, 0 ages above 100, and 0 negative spending cells. There are 3,653 rows with no total spending recorded and 0 rows with all five of the spending fields missing. Zero spending is still a valid behaviour and is not treated as an error.

Tukey’s 1.5×IQR rule identifies 77 age values above the upper fence and 1,788–1,861 values for each spending variable. These are flags about the distribution, not confirmed bugs. The spending variables are zero-inflated and right-skewed and we retain the observed maxima. No values were deleted or winsorised on the basis of IQR alone . The full counts, fences and decisions can be found in the data dictionary.

## 4. Preprocessing and modelling

The shared pipeline uses median imputation plus numeric missingness indicators, most-frequent categorical imputation, one-hot encoding and numeric standardisation. All transformers and count features are fitted inside each training fold. One fold of shuffled five-fold `StratifiedGroupKFold` is the approximately 80/20 holdout: 6,996 training rows and 1,697 validation rows (19.521%). `PassengerGroup` values do not overlap across the holdout. Grouped CV and both searches also use five-fold `StratifiedGroupKFold`, grouped by `PassengerGroup`.

`GroupSize` and last-token `SurnameCount` are computed only from the current `X_train` in each pipeline fit. Unseen validation/test groups or surnames map to 1. Train and test are never concatenated before feature creation.

Exact EDA findings:

- `CryoSleep=True`: 2,483 transported of 3,037, **81.7583%**; `CryoSleep=False`: 1,789 transported of 5,439, **32.8921%**.
- All 3,037 `CryoSleep=True` passengers had no positive spending across `RoomService`, `FoodCourt`, `ShoppingMall`, `Spa`, and `VRDeck`; 4,921 of 5,439 `CryoSleep=False` passengers had at least one positive spend.
- Top missing counts: `CryoSleep` 217 (2.4963%), `ShoppingMall` 208 (2.3927%), `VIP` 203 (2.3352%), `HomePlanet` 201 (2.3122%), `Name` 200 (2.3007%), `Cabin` 199 (2.2892%), `VRDeck` 188 (2.1627%), `FoodCourt` 183 (2.1051%), `Spa` 183 (2.1051%), `Destination` 182 (2.0936%), `RoomService` 181 (2.0821%), `Age` 179 (2.0591%).
- Spending skewness (non-missing / zero-filled): `RoomService` 6.333014 / 6.397766, `FoodCourt` 7.102228 / 7.177515, `ShoppingMall` 12.627562 / 12.763842, `Spa` 7.636020 / 7.716450, `VRDeck` 7.819732 / 7.904554. Zero proportions: 66.2372%, 64.8683%, 66.6628%, 63.3498%, 65.3744%.
- HomePlanet rates: Earth 42.3946%, Europa 65.8846%, Mars 52.3024%, missing 51.2438%.
- Cabin deck rates: A 49.6094%, B 73.4275%, C 68.0054%, D 43.3054%, E 35.7306%, F 43.9871%, G 51.6217%, T 20.0000%, missing 50.2513%.
- Cabin side rates: P 45.1260%, S 55.5037%, missing 50.2513%.
- Age-band rates (intervals `(-inf,12]`, `(12,18]`, `(18,30]`, `(30,50]`, `(50,inf)`): age ≤12, 564/806 (**69.9752%**); 13–18, 569/1,059 (**53.7299%**); 19–30, 1,516/3,238 (**46.8190%**); 31–50, 1,282/2,674 (**47.9432%**); >50, 357/737 (**48.4396%**); missing age, 90/179 (**50.2793%**).
- Cabin Deck T has **n=5** passengers (1 transported, **20.0000%**); this small denominator makes the rate highly uncertain.

### Hyperparameter tuning

Random Forest and Gradient Boosting were each tuned with `RandomizedSearchCV`, **25 candidates**, accuracy scoring, and **5-fold `StratifiedGroupKFold`** on the 6,996-row training partition. The holdout was not used for tuning. The search spaces were:

- Random Forest: `n_estimators` [100, 200, 300, 400]; `max_depth` [None, 10, 20, 30]; `min_samples_leaf` [1, 2, 4]; `max_features` ["sqrt", "log2", 0.75]; `class_weight` [None, "balanced"].
- Gradient Boosting: `n_estimators` [100, 150, 200, 300]; `learning_rate` [0.02, 0.05, 0.1, 0.2]; `max_depth` [1, 2, 3]; `min_samples_leaf` [1, 2, 4]; `subsample` [0.7, 0.85, 1.0]; `max_features` [None, "sqrt", 0.75].

| Model | Group-CV mean ± SD | Holdout accuracy | Best parameters |
|---|---:|---:|---|
| Default Random Forest | 0.8008 ± 0.0123 | 0.7808 | scikit-learn defaults (`n_estimators=100`, `max_depth=None`, `min_samples_leaf=1`) |
| Tuned Random Forest | 0.8095 ± 0.0119 | 0.7814 | `n_estimators=200`, `max_depth=None`, `min_samples_leaf=2`, `max_features="sqrt"`, `class_weight=None` |
| Default Gradient Boosting | 0.8037 ± 0.0140 | 0.7725 | scikit-learn defaults |
| Tuned Gradient Boosting | **0.8112 ± 0.0127** | 0.7720 | `n_estimators=200`, `learning_rate=0.2`, `max_depth=2`, `min_samples_leaf=1`, `subsample=0.7`, `max_features=0.75` |

| Model | Group-CV accuracy (mean ± SD) | Holdout accuracy |
|---|---:|---:|
| Majority baseline | 0.5058 ± 0.0146 | 0.4944 |
| Logistic Regression | 0.7943 ± 0.0119 | 0.7637 |
| Default Random Forest | 0.8008 ± 0.0123 | 0.7808 |
| Tuned Random Forest | 0.8095 ± 0.0119 | 0.7814 |
| Default Gradient Boosting | 0.8037 ± 0.0140 | 0.7725 |
| Tuned Gradient Boosting | **0.8112 ± 0.0127** | 0.7720 |

Tuned Gradient Boosting is selected for test prediction by its highest grouped-CV mean, not by the holdout score. These values are local validation scores, not Kaggle leaderboard scores. The historical 4,277-prediction upload is separate from the current regenerated `submission.csv`.

The tuned Random Forest's group holdout accuracy (0.7814) is one correct prediction higher than the default (0.7808); tuned Gradient Boosting (0.7720) is one correct prediction lower than its default (0.7725). This small variation is expected: the search selects parameters using grouped CV on the training partition, not the single holdout, so its score need not improve on that split.

## 5. Leave-one-feature-group-out ablation

The ablation uses the same group-disjoint holdout and true-default `RandomForestClassifier(random_state=42)` configuration as the Default Random Forest comparison row. Each variant removes one feature group from the full set, with all transformers and count features fitted on the training partition only.

| Variant | Holdout accuracy | Delta vs. full | Group-CV mean ± SD |
|---|---:|---:|---:|
| Full feature set | 0.780790 | 0.000000 | 0.800768 ± 0.012282 |
| Without Cabin parts | 0.756040 | **-0.024750** | 0.784144 ± 0.007940 |
| Without Group features | 0.780200 | -0.000589 | 0.801623 ± 0.005394 |
| Without AgeBand | 0.779022 | -0.001768 | 0.805019 ± 0.008530 |
| Without SurnameCount | 0.779611 | -0.001179 | 0.800065 ± 0.010519 |
| Without Spending aggregates | 0.779022 | -0.001768 | 0.802562 ± 0.008726 |

The CSV stores full precision. Removing Cabin parts reduced holdout accuracy by 42/1,697 rows (-0.024750); the other deltas were also computed directly from the same holdout. Fold-level group-CV results are included as a secondary robustness view.

## 6. Progress against checkpoint expectations

### Kaggle Submission Status

A valid submission containing 4,277 passenger predictions was successfully uploaded to the Kaggle Spaceship Titanic competition.

- Submission file: `submission.csv`
- Number of predictions: 4,277
- Kaggle public leaderboard score: **0.79611**
- Submission status: Successfully submitted

The historical public leaderboard score is separate from the current group-disjoint holdout and grouped-CV results. The regenerated local `submission.csv` uses the model selected by grouped-CV mean and is not asserted to be the uploaded artifact.

| Requirement | Status at report date | Evidence / next action |
|---|---|---|
| Competition objective, target and metric | Complete | README and notebook |
| Data loading, dimensions, types and target distribution | Complete | Notebook and data dictionary |
| EDA and figures | Complete | Four figures committed; exact rates and descriptive interpretations are documented in the README and EDA findings |
| Missing-value counts and treatment | Complete for train and test | Data dictionary |
| Anomaly counts and decisions | Complete for specified integrity/IQR checks | Data dictionary |
| Encoding, imputation and scaling | Complete | Script and primary notebook were rerun; preprocessing is fitted within training partitions |
| Feature engineering and impact | Leave-one-feature-group-out ablation complete | `feature_ablation.csv`; each requested group removed separately |
| Baseline and three model families | Complete | Latest model comparison |
| Hyperparameter tuning | Complete | 25-candidate RandomizedSearchCV for RF and GB; five-fold grouped CV |
| Validation and leakage controls | Complete | Group-disjoint holdout; fold-fitted preprocessing/count features |
| Same-protocol comparison table | Complete for latest reported comparison | `model_comparison.csv` |
| Final model / leaderboard comparison | Completed | Kaggle successful submission |
| GitHub README and notebook | Complete at current stage | Repository links and committed notebook |
| Both members' contribution evidence | Complete | Adedamola invited; acceptance and substantive commits verified |
| Intermediate report and short progress slides | Prepared | This report and `Spaceship_Titanic_Space_Theme.pptx` |

### Presentation plan

The planned talk is 18 minutes, followed by questions. Each member presents their assigned section.

| Presenter | Slides | Time | Focus |
|---|---:|---:|---|
| Eugine | 1–5 | 8 minutes | Problem, data/EDA, data quality and feature ablation |
| Adedamola | 6–10 | 10 minutes | Model evaluation, Kaggle submission, limitations, sources and conclusion |
| **Total** | **1–10** | **18 minutes** | |

## 7. Team contributions

**Team Member 1 – Eugine**

- Coordinated the project workflow and competition requirements.
- Led the main data analysis and model development.
- Implemented preprocessing and feature engineering.
- Conducted model comparison, tuning and Kaggle submission.
- Coordinated documentation, reporting and final presentation preparation.

**Team Member 2 – Adedamola**

- Conducted independent exploratory data analysis and documented additional findings.
- Contributed additional model experimentation and evaluation.
- Conducted validation error analysis and documented model limitations.
- Reviewed project reproducibility, notebook execution and repository organization.
- Contributed to the intermediate report and presentation preparation.

Both members contributed to the development and documentation of the project. Individual contributions are also reflected in the GitHub commit history.


## 8. Limitations and risks

- The holdout is one fold of a group-stratified split; repeated runs with different seeds remain useful for stability estimates.
- Grouped CV and the holdout prevent the same PassengerGroup from crossing training/validation boundaries.
- GroupSize and SurnameCount are fold-fitted; unseen groups and surnames map to 1.
- The script and notebooks use the same search, holdout and ablation workflows; package versions are pinned.

## 9. Conclusion

The project includes a data audit, interpreted EDA, missingness treatment, a true-default baseline, three model families, dual-model RandomizedSearchCV, five-fold grouped CV, a group-disjoint holdout, leave-one-feature-group-out ablation and a valid prediction file. Repeated seeds remain a planned robustness check.
