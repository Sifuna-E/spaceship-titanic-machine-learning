# Spaceship Titanic — Data Analytics and Machine Learning

**Course project | Kaggle binary-classification competition**  
**Audit/update date:** 3 December 2026

## Project overview

This project predicts whether a passenger was transported to another dimension (`Transported`, Boolean). The competition evaluation metric is **accuracy**.

- Competition: [Kaggle — Spaceship Titanic](https://www.kaggle.com/competitions/spaceship-titanic)
- Training data: 8,693 rows × 14 columns
- Test data: 4,277 rows × 13 columns
- Group-disjoint holdout: **1,697 validation passengers** (19.52%); no `PassengerGroup` appears in both partitions.
- Highest grouped-CV mean: tuned Gradient Boosting, **0.8112** (5-fold mean; holdout accuracy 0.7720).
- Kaggle: a historical 4,277-row submission is recorded in `reports/kaggle_submission_log.csv`. The current `submission.csv` was regenerated later and is not asserted to be the exact historical upload.

The competition is listed as a “Getting Started” category; confirm and retain instructor approval under the course rules.

## Team and contributions

| Member | Role  |
|---|---|
| Eugine | Coordination, data audit, EDA integration, feature engineering, documentation and presentation coordination. |
| Adedamola | Independent EDA review, additional feature/model experiments, validation and tuning, error analysis, reproducibility review. |

### Problem Statement and Evaluation Metric

The Spaceship Titanic competition is a binary classification problem. The objective is to predict whether a passenger was transported to an alternate dimension following the Spaceship Titanic incident.

The target variable is `Transported`, which contains two possible outcomes: `True` (transported) and `False` (not transported).

The competition evaluates submissions using **accuracy**, calculated as the proportion of passengers whose outcomes are correctly predicted. Accuracy rewards correct predictions of both transported and non-transported passengers equally. It is appropriate for this project because the training target is approximately balanced between the two classes, although accuracy does not distinguish between the different types of classification errors.

## Repository structure

```text
.
spaceship-titanic-machine-learning/
│
├── README.md
├── requirements.txt
├── .gitignore
├── submission.csv
├── reproducibility_review.md
│
├── data/
│   ├── train.csv
│   ├── test.csv
│   └── sample_submission.csv
│
├── notebooks/
│   ├── spaceship_titanic_analysis.ipynb
│   └── spaceship_titanic_feature_ablation-2.ipynb
│
├── src/
│   ├── train_and_submit.py
│   └── feature_ablation.py
│
└── reports/
    ├── intermediate_status_report.md
    ├── data_dictionary.md
    ├── model_comparison.csv
    ├── feature_ablation.csv
    ├── kaggle_submission_log.csv
    ├── eda_findings.md
    ├── final_report.md
    ├── validation_analysis.md
    ├── Spaceship_Titanic_Space_Theme.pptx
    │
    └── figures/
        ├── target_distribution.png
        ├── missing_values.png
        ├── numeric_distributions.png
        ├── categorical_distributions.png
        └── target_relationships.png
```

## How to run the committed notebook

The **Google Colab notebook is the primary, supported execution route**. It uses the shared source modules from this repository, so clone the repository before uploading the competition CSVs.

1. Open the committed notebook in Colab using this link: [Open notebook in Google Colab](https://colab.research.google.com/github/Sifuna-E/spaceship-titanic-machine-learning/blob/main/notebooks/spaceship_titanic_analysis.ipynb). The first setup cell clones the repository if needed.
2. Download `train.csv`, `test.csv`, and `sample_submission.csv` from the [Kaggle competition data page](https://www.kaggle.com/competitions/spaceship-titanic/data). Do not commit private credentials or Kaggle API tokens.
3. Upload the three CSV files into the cloned repository's `data/` directory. The notebooks load them from `data/`.
4. Choose **Runtime → Run all**. Install packages from `requirements.txt` if the runtime lacks them.
5. Review the audit, EDA, group-aware model comparison, ablation and generated `submission.csv`. Colab runtime files are temporary; download outputs you need to retain.

### Dependencies

The notebook uses Python 3, pandas, NumPy, Matplotlib and scikit-learn. Install the listed packages in a fresh environment with:

```bash
pip install -r requirements.txt
```

The reported script scores were reproduced with Python 3.13.9 and the exact package versions in `requirements.txt`. Run the standalone workflow from the repository root with:

```bash
python src/train_and_submit.py
```

Regenerate the leave-one-feature-group-out results with:

```bash
python src/feature_ablation.py
```

By default, the script reads `data/train.csv` and `data/test.csv`. The script and notebooks use the same pipeline. `GroupSize` and last-token `SurnameCount` are fitted from each training partition only; unseen validation/test groups or surnames map to 1. The raw `PassengerGroup` (`gggg` from `PassengerId`) is used for splitting, not as a predictor. Imputation, one-hot encoding and numeric scaling are fit inside each training fold.

## Data and methods

The training target is nearly balanced: `False` = 4,315 (49.64%) and `True` = 4,378 (50.36%). The data include categorical passenger attributes, age, cabin, five spending variables, and passenger/group identifiers. See [`reports/data_dictionary.md`](reports/data_dictionary.md) for field definitions, train/test missingness, anomaly counts and treatment decisions.

The comparison uses the first fold of shuffled five-fold `StratifiedGroupKFold` as an approximately 80/20 group-disjoint holdout (`random_state=42`). All validation groups are absent from its training partition. Grouped cross-validation and hyperparameter searches use five folds of `StratifiedGroupKFold`, grouped by `PassengerGroup`. Preprocessing and count features are refitted within each fold.

### Data Preprocessing

Missing numerical values were handled using median imputation. The median was selected because it is less sensitive to extreme observations and skewed distributions than the mean, particularly for the spending variables.

Categorical missing values were replaced using the most frequent category to retain compatibility with the categorical encoding pipeline.

Missingness indicators were included for numerical variables to preserve information about whether a value was originally missing. This is useful because missingness may itself contain predictive information.

Categorical variables were transformed using one-hot encoding. This allows the models to process categorical information without imposing an artificial numerical order.

Numeric features are scaled within the shared preprocessing pipeline. Scaling is especially important for Logistic Regression because numeric predictors have substantially different magnitudes; tree-based models generally do not require it.

## Grouped model comparison

| Model | 5-fold group-CV accuracy (mean ± SD) | Group holdout accuracy |
|---|---:|---:|
| Majority baseline | 0.5058 ± 0.0146 | 0.4944 |
| Logistic Regression | 0.7943 ± 0.0119 | 0.7637 |
| Default Random Forest | 0.8008 ± 0.0123 | 0.7808 |
| Tuned Random Forest | 0.8095 ± 0.0119 | 0.7814 |
| Default Gradient Boosting | 0.8037 ± 0.0140 | 0.7725 |
| Tuned Gradient Boosting | **0.8112 ± 0.0127** | 0.7720 |

The holdout contains 1,697 passengers (19.52% of the 8,693 training rows); the remaining 6,996 rows are used for grouped CV and tuning. The selected model for test prediction is tuned Gradient Boosting, chosen by its highest grouped-CV mean, not by holdout performance. These are local validation results, **not Kaggle leaderboard scores**. Full fold scores and parameters are in [`reports/model_comparison.csv`](reports/model_comparison.csv).

Tuned-model CV means are the best scores selected from each randomized search, so they can be optimistic after candidate selection. The group-disjoint holdout is reported separately and was not used for tuning or model selection.

### Random Forest and Gradient Boosting hyperparameter tuning

Both tuned estimators used `RandomizedSearchCV`, **25 candidates**, accuracy scoring, and **5-fold `StratifiedGroupKFold`**, grouped by `PassengerGroup`, on the 6,996-row training partition. The holdout was not used for tuning.

| Estimator | Search space | Best parameters | Best group-CV accuracy | Holdout accuracy |
|---|---|---|---:|---:|
| Random Forest | `n_estimators` [100, 200, 300, 400]; `max_depth` [None, 10, 20, 30]; `min_samples_leaf` [1, 2, 4]; `max_features` ["sqrt", "log2", 0.75]; `class_weight` [None, "balanced"] | `n_estimators=200`, `max_depth=None`, `min_samples_leaf=2`, `max_features="sqrt"`, `class_weight=None` | 0.8095 ± 0.0119 | 0.7814 |
| Gradient Boosting | `n_estimators` [100, 150, 200, 300]; `learning_rate` [0.02, 0.05, 0.1, 0.2]; `max_depth` [1, 2, 3]; `min_samples_leaf` [1, 2, 4]; `subsample` [0.7, 0.85, 1.0]; `max_features` [None, "sqrt", 0.75] | `n_estimators=200`, `learning_rate=0.2`, `max_depth=2`, `min_samples_leaf=1`, `subsample=0.7`, `max_features=0.75` | **0.8112 ± 0.0127** | 0.7720 |

The default Random Forest comparison is `RandomForestClassifier(random_state=42)` with scikit-learn defaults (`n_estimators=100`, `max_depth=None`, `min_samples_leaf=1`). Its tuning search selected a distinct configuration; the holdout scores are similar but not interchangeable with grouped-CV scores.

On this group-disjoint holdout, tuned Random Forest scored 0.7814 versus 0.7808 for the default (one additional correct prediction), while tuned Gradient Boosting scored 0.7720 versus 0.7725 for its default (one fewer). This small difference is expected because search selects parameters using grouped CV on the training partition, not this single holdout; it does not establish that tuning consistently improves or reduces holdout performance.

## Leave-one-feature-group-out ablation

A leave-one-feature-group-out ablation used the same group-disjoint holdout and true-default `RandomForestClassifier(random_state=42)` configuration as the Default Random Forest row. Each variant removes one group from the full feature set; preprocessing and count features are refitted on the training partition.

| Variant | Holdout accuracy | Delta vs. full | Group-CV mean ± SD |
|---|---:|---:|---:|
| Full feature set | 0.7807896287566294 | 0.0 | 0.800768 ± 0.012282 |
| Without Cabin parts | 0.7560400707130229 | **-0.024749558043606457** | 0.784144 ± 0.007940 |
| Without Group features | 0.7802003535651149 | -0.0005892751915145267 | 0.801623 ± 0.005394 |
| Without AgeBand | 0.779021803182086 | -0.001767825574543358 | 0.805019 ± 0.008530 |
| Without SurnameCount | 0.7796110783736004 | -0.0011785503830289423 | 0.800065 ± 0.010519 |
| Without Spending aggregates | 0.779021803182086 | -0.001767825574543358 | 0.802562 ± 0.008726 |

Deltas are the accuracy without the named group minus full-model accuracy; negative values mean removing that group reduced accuracy. Cabin parts had the largest holdout effect in this split (-42/1,697, or -2.4750 percentage points). These results describe one group-disjoint holdout; grouped-CV variability is provided as a robustness view. Full precision is retained in [`reports/feature_ablation.csv`](reports/feature_ablation.csv).

### Exploratory Data Analysis Findings

The exploratory data analysis was conducted to understand the distribution of passenger characteristics and identify relationships between the available features and the target variable.

**1. Target distribution**

The target variable `Transported` is approximately balanced, with 49.64% of passengers classified as not transported and 50.36% classified as transported. This supports using accuracy as the primary evaluation metric.

**2. CryoSleep**

Passengers with `CryoSleep=True` had a transportation rate of **81.7583%** (2,483 of 3,037); passengers with `CryoSleep=False` had a rate of **32.8921%** (1,789 of 5,439). No passenger marked `CryoSleep=True` had a positive value in any of the five spending columns; 4,921 of 5,439 passengers marked `CryoSleep=False` had at least one positive spend.

**3. Age**

Transported rates by age band were: age ≤12, **69.9752%** (564/806); 13–18, **53.7299%** (569/1,059); 19–30, **46.8190%** (1,516/3,238); 31–50, **47.9432%** (1,282/2,674); and >50, **48.4396%** (357/737). Age was missing for 179 passengers, of whom 90 were transported (**50.2793%**). The youngest band had the highest observed rate; these are associations, not causal effects.

**4. Spending variables**

The spending variables were examined for zero observations, skewness and extreme values. Skewness on non-missing / zero-filled values was: `RoomService` 6.333014 / 6.397766, `FoodCourt` 7.102228 / 7.177515, `ShoppingMall` 12.627562 / 12.763842, `Spa` 7.636020 / 7.716450, and `VRDeck` 7.819732 / 7.904554. Zero rates were 66.2372%, 64.8683%, 66.6628%, 63.3498%, and 65.3744%, respectively.

**5. Cabin and passenger characteristics**

Cabin deck, cabin side, HomePlanet and Destination were explored to identify differences in transportation outcomes across passenger categories.

HomePlanet transportation rates were Earth **42.3946%** (1,951/4,602), Europa **65.8846%** (1,404/2,131), Mars **52.3024%** (920/1,759), and missing **51.2438%** (103/201). Cabin deck rates were A 49.6094%, B 73.4275%, C 68.0054%, D 43.3054%, E 35.7306%, F 43.9871%, G 51.6217%, T 20.0000%, and missing 50.2513%. **Deck T has only 5 passengers (1/5 transported), so its rate is highly uncertain and should not be over-interpreted.** Cabin side rates were P 45.1260%, S 55.5037%, and missing 50.2513%.

The largest missing-value counts were `CryoSleep` 217 (2.4963%), `ShoppingMall` 208 (2.3927%), `VIP` 203 (2.3352%), `HomePlanet` 201 (2.3122%), `Name` 200 (2.3007%), `Cabin` 199 (2.2892%), `VRDeck` 188 (2.1627%), `FoodCourt` 183 (2.1051%), `Spa` 183 (2.1051%), `Destination` 182 (2.0936%), `RoomService` 181 (2.0821%), and `Age` 179 (2.0591%).

The findings informed the subsequent preprocessing and feature engineering decisions.

## EDA figures

The committed figures are stored in [`reports/figures/`](reports/figures/): target distribution, missing values, numeric distributions, categorical distributions, and selected feature/target relationships. They are descriptive; associations should not be interpreted as causal effects.
## Results and Kaggle Submission

### Model Evaluation

Models were evaluated using one group-disjoint holdout fold and five-fold grouped CV. The same split and true-default Random Forest configuration were used for the ablation.

| Model | Validation Accuracy |
|---|---:|
| Majority baseline | 0.4944 |
| Logistic Regression | 0.7637 |
| Default Random Forest | 0.7808 |
| Tuned Random Forest | 0.7814 |
| Default Gradient Boosting | 0.7725 |
| Tuned Gradient Boosting | 0.7720 |

Tuned Gradient Boosting was selected for test prediction because it had the highest five-fold grouped-CV mean, despite a lower holdout accuracy than tuned Random Forest.

### Feature Ablation

The leave-one-feature-group-out accuracy deltas are reported in the [ablation table](reports/feature_ablation.csv); the largest observed holdout decrease followed removal of cabin parts.

## Project Files and Documentation

### Analysis Notebooks

- [Main Spaceship Titanic Analysis](notebooks/spaceship_titanic_analysis.ipynb) – Dataset exploration, preprocessing, feature engineering, model training and evaluation.
- [Feature Ablation Analysis](notebooks/spaceship_titanic_feature_ablation-2.ipynb) – Leave-one-feature-group-out comparison on the shared group-disjoint holdout.

### Source Code

- [`src/train_and_submit.py`](src/train_and_submit.py) – Model training and submission workflow.
- [`src/feature_ablation.py`](src/feature_ablation.py) – Reproducible feature-ablation experiment.

### Reports and Results

- [`reports/intermediate_status_report.md`](reports/intermediate_status_report.md) – Project progress, results and team contributions.
- [`reports/final_report.md`](reports/final_report.md) – Final project methods, results and limitations.
- [`reports/validation_analysis.md`](reports/validation_analysis.md) – Grouped holdout, grouped CV and ablation results.
- [`reports/data_dictionary.md`](reports/data_dictionary.md) – Dataset variables and missing-value documentation.
- [`reports/model_comparison.csv`](reports/model_comparison.csv) – Model evaluation results.
- [`reports/feature_ablation.csv`](reports/feature_ablation.csv) – Feature-ablation results.
- [`reports/kaggle_submission_log.csv`](reports/kaggle_submission_log.csv) – Kaggle submission record.
- [`reports/Spaceship_Titanic_Space_Theme.pptx`](reports/Spaceship_Titanic_Space_Theme.pptx) – Project presentation.
- [`reproducibility_review.md`](reproducibility_review.md) – Reproducibility audit.

### Kaggle Submission

A historical submission containing 4,277 predictions was recorded as submitted to the Kaggle Spaceship Titanic competition. The current local `submission.csv` was regenerated after that upload; the repository does not establish that it is byte-for-byte the uploaded artifact.

- Kaggle public leaderboard score: **0.79611**
- Submission file: `submission.csv`

The Kaggle public score is separate from the local holdout validation accuracy.

See `reports/` for the detailed experiment results, submission record, and project status.

### Validation and Kaggle Leaderboard Comparison

The local grouped holdout scores and historical Kaggle public leaderboard score of 0.79611 are separate evaluations. The historical score belongs to the earlier uploaded artifact and should not be directly compared with predictions from the current grouped-CV-selected model.

The local holdout is one group-disjoint fold; grouped CV provides a broader estimate. Repeating the grouped procedure across additional random seeds remains useful future work.

## Presentation plan

The planned talk is 18 minutes, followed by questions. Each member presents their assigned section.

| Presenter | Slides | Time | Focus |
|---|---:|---:|---|
| Eugine | 1–5 | 8 minutes | Problem, data/EDA, data quality and feature ablation |
| Adedamola | 6–10 | 10 minutes | Model evaluation, Kaggle submission, limitations, sources and conclusion |
| **Total** | **1–10** | **18 minutes** | |

## Academic Integrity, External Resources and Limitations

The project was developed for the Kaggle Spaceship Titanic machine-learning competition. The team conducted its own data exploration, preprocessing, feature engineering, model experimentation, validation and evaluation.

Official resources consulted, including:

- [Kaggle Spaceship Titanic Competition](https://www.kaggle.com/competitions/spaceship-titanic)
- [Scikit-learn Documentation](https://scikit-learn.org/stable/)
- [Pandas Documentation](https://pandas.pydata.org/docs/)
- WikiHow
- LLMs- Google AI Mode, ChatGPT, Claude

These are references to the competition and software documentation.

### Limitations

- The public leaderboard score reflects only the evaluated Kaggle public test subset and may not represent final private leaderboard performance.
- The validation results depend on the selected holdout split.
- Engineered passenger-group and surname-count features use passenger metadata and require careful interpretation.
- Feature-ablation results do not establish the independent contribution of every engineered feature.
- Model performance may vary with alternative validation strategies and unseen passenger groups.

