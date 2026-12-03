# Spaceship Titanic — Data Analytics and Machine Learning

**Course project | Kaggle binary-classification competition**  
**Audit/update date:** 3 December 2026

## Project overview

This project predicts whether a passenger was transported to another dimension (`Transported`, Boolean). The competition evaluation metric is **accuracy**.

- Competition: [Kaggle — Spaceship Titanic](https://www.kaggle.com/competitions/spaceship-titanic)
- Training data: 8,693 rows × 14 columns
- Test data: 4,277 rows × 13 columns
- Reproduced Random Forest validation accuracy: **0.8056** (Python 3.13.9, scikit-learn 1.7.2)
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

The **Google Colab notebook is the primary, supported execution route**. You do not need to run `src/train_and_submit.py` to reproduce the notebook workflow.

1. Open the committed notebook in Colab using this link: [Open notebook in Google Colab](https://colab.research.google.com/github/Sifuna-E/spaceship-titanic-machine-learning/blob/main/notebooks/spaceship_titanic_analysis.ipynb).
2. Download `train.csv`, `test.csv`, and `sample_submission.csv` from the [Kaggle competition data page](https://www.kaggle.com/competitions/spaceship-titanic/data). Do not commit private credentials or Kaggle API tokens.
3. In Colab, click the folder icon on the left, then Upload, and upload the three CSV files into the runtime's working directory. The notebook expects these exact filenames in its current working directory.
4. Choose **Runtime → Run all**. If Colab asks to install missing packages, run `!pip install -r` only after uploading `requirements.txt`, or install the packages listed below.
5. Review the printed dataset audit, EDA, validation model comparison, and generated `submission.csv`. Colab runtime files are temporary; download outputs you need to retain.

### Dependencies

The notebook uses Python 3, pandas, NumPy, Matplotlib and scikit-learn. Install the listed packages in a fresh environment with:

```bash
pip install -r requirements.txt
```

The reported script scores were reproduced with Python 3.13.9 and the exact package versions in `requirements.txt`. Run the standalone workflow from the repository root with:

```bash
python src/train_and_submit.py
```

By default, the script reads `data/train.csv` and `data/test.csv`. `src/train_and_submit.py` mirrors the final notebook preprocessing and engineered-feature workflow. It uses training-split-only preprocessing, including median imputation and missing-value indicators, most-frequent categorical imputation, one-hot encoding, and `StandardScaler` for numeric features. `SurnameCount` uses the last name token. Transductive train+test metadata is used only to construct `GroupSize` and `SurnameCount`, without passenger targets.

## Data and methods

The training target is nearly balanced: `False` = 4,315 (49.64%) and `True` = 4,378 (50.36%). The data include categorical passenger attributes, age, cabin, five spending variables, and passenger/group identifiers. See [`reports/data_dictionary.md`](reports/data_dictionary.md) for field definitions, train/test missingness, anomaly counts and treatment decisions.

The current multi-model comparison used a stratified 80/20 holdout split (`random_state=42`) and accuracy. The preprocessing workflow uses median imputation and missingness indicators for numeric variables, most-frequent imputation for categorical variables, and one-hot encoding. Preprocessing is fitted on the training partition and applied to the validation partition.

### Data Preprocessing

Missing numerical values were handled using median imputation. The median was selected because it is less sensitive to extreme observations and skewed distributions than the mean, particularly for the spending variables.

Categorical missing values were replaced using the most frequent category to retain compatibility with the categorical encoding pipeline.

Missingness indicators were included for numerical variables to preserve information about whether a value was originally missing. This is useful because missingness may itself contain predictive information.

Categorical variables were transformed using one-hot encoding. This allows the models to process categorical information without imposing an artificial numerical order.

For Logistic Regression, numerical variables were scaled within the preprocessing pipeline. Scaling is important because numerical features can have substantially different magnitudes, which can affect regularisation and model convergence. Tree-based models do not generally require feature scaling.

## Latest reported holdout comparison

| Model | Validation accuracy |
|---|---:|
| Random Forest | **0.8056** |
| Tuned Random Forest | **0.8056** |
| Gradient Boosting | 0.7890 |
| Logistic Regression | 0.7878 |
| Majority baseline | 0.5037 |

These are local holdout validation results, **not Kaggle leaderboard scores**. The untuned Random Forest is the current working candidate because tuning did not improve the reported holdout score. See [`reports/model_comparison.csv`](reports/model_comparison.csv).

### Random Forest hyperparameter tuning

The tuning workflow used `RandomizedSearchCV`, **3 shuffled stratified folds** (`cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=42)`), accuracy scoring, 6 sampled candidates, and `random_state=42`. The search space was `n_estimators` [200, 300, 400], `max_depth` [None, 10, 16, 22], `min_samples_leaf` [1, 2, 3, 4], and `max_features` ["sqrt", 0.8]. The best parameters found were `n_estimators=400`, `max_depth=22`, `min_samples_leaf=2`, and `max_features="sqrt"`; best 3-fold CV accuracy was **0.8037**. The tuned holdout accuracy was **0.8056**, equal to the default Random Forest because the search selected the same parameters.

The tuned model ties the default RF on the fixed holdout: the selected parameters are identical to the default model. The CV estimate (0.8037) and holdout result (0.8056) differ because they evaluate different partitions.

## Controlled feature ablation 

A separate controlled ablation compared a fixed Random Forest (250 trees, `min_samples_leaf=2`, `max_features='sqrt'`, `random_state=42`) on the same stratified 80/20 split (`random_state=42`). The core predictor set excludes raw identifiers, passenger name and high-cardinality raw cabin text. The expanded set adds parsed cabin components, passenger group/sequence features, age band, surname count and spending aggregates/indicators. Both feature sets use the same preprocessing and model settings.

| Feature set | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Core predictors | 0.7872 | 0.7868 | 0.7922 | 0.7895 |
| Core + engineered predictors | **0.8051** | 0.8163 | 0.7911 | 0.8035 |

The engineered set improved holdout accuracy by **1.78 percentage points** in this controlled experiment. This is evidence of incremental value for the combined engineered feature block under this split/model, not proof that every engineered feature helps individually. Group-aware validation and feature-by-feature ablations remain planned. Full results are in [`reports/feature_ablation.csv`](reports/feature_ablation.csv).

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

The committed figures are stored in [`reports/figures/`](reports/figures/): target distribution, numeric distributions, categorical distributions, and selected feature/target relationships. They are descriptive; associations should not be interpreted as causal effects.
## Results and Kaggle Submission

### Model Evaluation

Models were evaluated using a stratified 80/20 holdout split with `random_state=42`. The same validation split was used for model comparison.

| Model | Validation Accuracy |
|---|---:|
| Majority Class Baseline | 0.5037 |
| Logistic Regression | 0.7878 |
| Random Forest | 0.8056 |
| Tuned Random Forest | 0.8056 |
| Gradient Boosting | 0.7890 |

The untuned Random Forest achieved the strongest result among these reported holdout experiments.

### Feature Ablation

The feature-ablation experiment compared the core feature set with an expanded feature set containing engineered predictors.

- Core features accuracy: 0.7872
- Expanded features accuracy: 0.8051
- Improvement: approximately 1.78 percentage points

## Project Files and Documentation

### Analysis Notebooks

- [Main Spaceship Titanic Analysis](notebooks/spaceship_titanic_analysis.ipynb) – Dataset exploration, preprocessing, feature engineering, model training and evaluation.
- [Feature Ablation Analysis](notebooks/spaceship_titanic_feature_ablation-2.ipynb) – Comparison of core and engineered feature sets using a consistent validation approach.

### Source Code

- [`src/train_and_submit.py`](src/train_and_submit.py) – Model training and submission workflow.
- [`src/feature_ablation.py`](src/feature_ablation.py) – Reproducible feature-ablation experiment.

### Reports and Results

- [`reports/intermediate_status_report.md`](reports/intermediate_status_report.md) – Project progress, results and team contributions.
- [`reports/final_report.md`](reports/final_report.md) – Final project methods, results and limitations.
- [`reports/validation_analysis.md`](reports/validation_analysis.md) – Holdout evaluation and planned robustness checks.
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

The selected Random Forest model achieved a local validation accuracy of 0.8056, while the Kaggle public leaderboard score was 0.79611.

The difference was approximately 0.00949, or 0.95 percentage points.

Several factors may explain this difference. First, the local validation result was obtained from a single holdout partition and may be affected by sampling variation. Second, the public leaderboard evaluates predictions on a subset of the competition test data, which may differ in composition from the local validation sample. Third, passenger-group and family-related features may behave differently across data partitions.

The difference highlights the importance of evaluating model stability through repeated and group-aware validation rather than relying exclusively on one holdout accuracy score.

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

