# Intermediate Status Report — Spaceship Titanic

**Updated:** 3 December 2026
**Checkpoint target:** Friday, 13 November 2026  
**Project status:** Main holdout workflow and documentation reconciled; repeated and group-aware robustness checks remain planned.
**Competition:** Kaggle Spaceship Titanic  
**Target / metric:** `Transported` / accuracy

## 1. Objective and approval

This project is about building a binary classifier that predicts if a passenger was transported to another dimension. Kaggle metric is accuracy. The team says the instructor allowed use of this competition, although it is in the “Getting Started” category. The written approval should be kept on file and verified against the course restriction before final assessment.

## 2. Data overview and audit

The labelled training data has 8,693 rows and 14 columns; the unlabelled test data has 4,277 rows and 13 columns. The target is almost balanced with 4,315 `False` (49.64%) and 4,378 `True` (50.36%) No duplicate training rows. No duplicate passenger IDs.

Missingness exists in 12 training predictors (179 to 217 missing values per field; maximum 2.50%) and in the corresponding test predictors (80 to 106 missing values; maximum 2.48%). No target values missing. Complete train/test missingness audit and variable definitions in `reports/data_dictionary.md`.

## 3. EDA and anomaly decisions

The EDA includes the target distribution, numeric distributions, categorical distributions, and selected target relationships. The four figures are committed under `reports/figures/`.

Training-data integrity checks: 0 duplicate rows, 0 duplicate passenger IDs, 0 malformed passenger IDs, 0 malformed non-missing cabin strings, 0 negative ages, 0 ages above 100, and 0 negative spending cells. There are 3,653 rows with no total spending recorded and 0 rows with all five of the spending fields missing. Zero spending is still a valid behaviour and is not treated as an error.

Tukey’s 1.5×IQR rule identifies 77 age values above the upper fence and 1,788–1,861 values for each spending variable. These are flags about the distribution, not confirmed bugs. The spending variables are zero-inflated and right-skewed and we retain the observed maxima. No values were deleted or winsorised on the basis of IQR alone . The full counts, fences and decisions can be found in the data dictionary.

## 4. Preprocessing and modelling

The current multi-model notebook pipeline uses median imputation plus numeric missingness indicators, most-frequent categorical imputation, one-hot encoding, and numeric standardisation. Preprocessing is fitted on the training partition and applied to the holdout partition. The latest reported comparison used a stratified 80/20 split with `random_state=42`.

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

The tuned Random Forest used `RandomizedSearchCV`, **3 shuffled stratified CV folds**, and accuracy scoring, with 6 randomly sampled candidates and `random_state=42`. The search space was `n_estimators` [200, 300, 400], `max_depth` [None, 10, 16, 22], `min_samples_leaf` [1, 2, 3, 4], and `max_features` ["sqrt", 0.8]. It selected `n_estimators=400`, `max_depth=22`, `min_samples_leaf=2`, and `max_features="sqrt"`; best CV accuracy was **0.8037** and tuned holdout accuracy was **0.8056**.

The tuned and default Random Forests tie at **0.8056** on the holdout because the search selected the same hyperparameters as the default. The CV estimate and holdout score are from different partitions.

| Model | Holdout validation accuracy |
|---|---:|
| Random Forest | **0.8056** |
| Tuned Random Forest | **0.8056** |
| Gradient Boosting | 0.7890 |
| Logistic Regression | 0.7878 |
| Majority baseline | 0.5037 |

Random Forest is the current working candidate; the tuned search selected the same parameters and ties on the holdout. These values are local validation scores, not Kaggle leaderboard scores. A historical 4,277-prediction submission is logged as uploaded; the current local `submission.csv` was regenerated later and is not asserted to be the exact uploaded artifact.

## 5. Controlled feature ablation — completed 12 November 2026

A controlled experiment was run using one fixed stratified 80/20 split (`random_state=42`), the same preprocessing, and the same Random Forest settings (250 trees, `min_samples_leaf=2`, `max_features='sqrt'`, `random_state=42`) for both feature sets. The ablation uses the last token of `Name` for surname frequency.

| Feature set | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Core predictors | 0.7872 | 0.7868 | 0.7922 | 0.7895 |
| Core + engineered predictors | **0.8051** | 0.8163 | 0.7911 | 0.8035 |

The expanded feature block improved accuracy by **0.0178 (1.78 percentage points)** on this holdout. The core set comprises the non-identifier original predictors (HomePlanet, CryoSleep, Destination, Age, VIP and the five spend variables). The expanded set adds cabin deck/number/side, passenger sequence and group size, age band, surname frequency, total/log spending, observed spend-field count and any/no-spend indicators. Raw `PassengerId`, `Name` and raw high-cardinality `Cabin` are not directly used.

Interpretation is deliberately limited: the experiment supports the combined engineered block on this split and model; it does not isolate the contribution of each individual feature and does not establish robustness across folds. Group size and surname frequency are calculated from train+test passenger metadata without target labels (target-free transductive construction). This choice is disclosed and must be checked using group-aware validation.

## 6. Progress against checkpoint expectations

### Kaggle Submission Status

A valid submission containing 4,277 passenger predictions was successfully uploaded to the Kaggle Spaceship Titanic competition.

- Submission file: `submission.csv`
- Number of predictions: 4,277
- Kaggle public leaderboard score: **0.79611**
- Submission status: Successfully submitted

The public leaderboard score is reported separately from the local validation accuracy. The latter was calculated using a stratified 80/20 holdout validation split.

| Requirement | Status at report date | Evidence / next action |
|---|---|---|
| Competition objective, target and metric | Complete | README and notebook |
| Data loading, dimensions, types and target distribution | Complete | Notebook and data dictionary |
| EDA and figures | Complete | Four figures committed; exact rates and descriptive interpretations are documented in the README and EDA findings |
| Missing-value counts and treatment | Complete for train and test | Data dictionary |
| Anomaly counts and decisions | Complete for specified integrity/IQR checks | Data dictionary |
| Encoding, imputation and scaling | Complete | Script and primary notebook were rerun; preprocessing is fitted within training partitions |
| Feature engineering and impact | Combined-block ablation complete | `feature_ablation.csv`; feature-by-feature ablation remains |
| Baseline and three model families | Complete | Latest model comparison |
| Hyperparameter tuning | Complete | RandomizedSearchCV selected the default RF settings; tuned and default models tie on holdout |
| Validation and leakage controls | Partially complete | Stratified holdout; group-aware robustness still required |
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

- The headline model comparison is based on one holdout split; cross-validation and group-aware validation are outstanding.
- The controlled ablation uses a fixed model/split and tests the engineered block jointly, not individual feature contributions.
- Group/surname counts use unlabeled train+test metadata; their value and robustness need group-aware evaluation.
- The standalone script and primary notebook were rerun with the same engineered features and their holdout model scores match; package versions are pinned for reproducibility.

## 9. Conclusion

The project includes a data audit, interpreted EDA, missingness treatment, a baseline, three model families, RandomizedSearchCV tuning, a controlled feature ablation, a valid prediction file, and documented validation and presentation plans. Repeated and group-aware validation remain future robustness checks rather than completed experiments.
