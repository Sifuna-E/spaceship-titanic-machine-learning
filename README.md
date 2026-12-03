# Spaceship Titanic — Data Analytics and Machine Learning

**Course project | Kaggle binary-classification competition**  
**Audit/update date:** 3 December 2026

## Project overview

This project predicts whether a passenger was transported to another dimension (`Transported`, Boolean). The competition evaluation metric is **accuracy**.

- Competition: [Kaggle — Spaceship Titanic](https://www.kaggle.com/competitions/spaceship-titanic)
- Training data: 8,693 rows × 14 columns
- Test data: 4,277 rows × 13 columns
- Current best result in the latest reported Colab model comparison: Random Forest validation accuracy **0.8045**
- Kaggle submission: a valid-format 4,277-row `submission.csv` has been generated and submitted.

The competition was approved being a “Getting Started” category. 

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
│
├── Data/
│   └── (local competition datasets, if retained)
│
├── notebooks/
│   ├── spaceship_titanic_analysis.ipynb
│   └── spaceship_titanic_feature_ablation.ipynb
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
    ├── error_analysis.md
    ├── reproducibility_review.md
    ├── progress_presentation.pptx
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

The earlier `src/train_and_submit.py` is retained as a standalone prototype. Its parameter settings and feature implementation are not guaranteed to reproduce the latest Colab notebook scores. Do not cite that script as the source of the current reported model comparison until it has been reconciled and rerun.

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
| Random Forest | **0.8045** |
| Tuned Random Forest | 0.8028 |
| Gradient Boosting | 0.7907 |
| Logistic Regression | 0.7901 |
| Majority baseline | 0.5037 |

These are local holdout validation results, **not Kaggle leaderboard scores**. The untuned Random Forest is the current working candidate because tuning did not improve the reported holdout score. See [`reports/model_comparison.csv`](reports/model_comparison.csv).

## Controlled feature ablation 

A separate controlled ablation compared a fixed Random Forest (250 trees, `min_samples_leaf=2`, `max_features='sqrt'`, `random_state=42`) on the same stratified 80/20 split (`random_state=42`). The core predictor set excludes raw identifiers, passenger name and high-cardinality raw cabin text. The expanded set adds parsed cabin components, passenger group/sequence features, age band, surname count and spending aggregates/indicators. Both feature sets use the same preprocessing and model settings.

| Feature set | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Core predictors | 0.7872 | 0.7875 | 0.7911 | 0.7893 |
| Core + engineered predictors | **0.8056** | 0.8172 | 0.7911 | 0.8039 |

The engineered set improved holdout accuracy by **1.84 percentage points** in this controlled experiment. This is evidence of incremental value for the combined engineered feature block under this split/model, not proof that every engineered feature helps individually. Group-aware validation and feature-by-feature ablations remain planned. Full results are in [`reports/feature_ablation.csv`](reports/feature_ablation.csv).

### Exploratory Data Analysis Findings

The exploratory data analysis was conducted to understand the distribution of passenger characteristics and identify relationships between the available features and the target variable.

**1. Target distribution**

The target variable `Transported` is approximately balanced, with 49.64% of passengers classified as not transported and 50.36% classified as transported. This supports using accuracy as the primary evaluation metric.

**2. CryoSleep**

The relationship between CryoSleep status and transportation was examined. The transportation rates for passengers in and outside CryoSleep should be compared to determine whether this feature contains useful predictive information.

**3. Age**

The age distribution was examined for concentration, skewness and possible outliers. Age was also compared across transportation outcomes to assess whether passenger age provides predictive information.

**4. Spending variables**

The spending variables were examined for zero observations, skewness and extreme values. Their distributions are important for selecting appropriate imputation and preprocessing strategies.

**5. Cabin and passenger characteristics**

Cabin deck, cabin side, HomePlanet and Destination were explored to identify differences in transportation outcomes across passenger categories.

The findings informed the subsequent preprocessing and feature engineering decisions.

## EDA figures

The committed figures are stored in [`reports/figures/`](reports/figures/): target distribution, numeric distributions, categorical distributions, and selected feature/target relationships. They are descriptive; associations should not be interpreted as causal effects.
## Results and Kaggle Submission

### Model Evaluation

Models were evaluated using a stratified 80/20 holdout split with `random_state=42`. The same validation split was used for model comparison.

| Model | Validation Accuracy |
|---|---:|
| Majority Class Baseline | 0.5037 |
| Logistic Regression | 0.7901 |
| Random Forest | 0.8045 |
| Tuned Random Forest | 0.8028 |
| Gradient Boosting | 0.7907 |

The untuned Random Forest achieved the strongest result among these reported holdout experiments.

### Feature Ablation

The feature-ablation experiment compared the core feature set with an expanded feature set containing engineered predictors.

- Core features accuracy: 0.7872
- Expanded features accuracy: 0.8056
- Improvement: approximately 1.84 percentage points

## Project Files and Documentation

### Analysis Notebooks

- [Main Spaceship Titanic Analysis](notebooks/spaceship_titanic_analysis.ipynb) – Dataset exploration, preprocessing, feature engineering, model training and evaluation.
- [Feature Ablation Analysis](notebooks/spaceship_titanic_feature_ablation.ipynb) – Comparison of core and engineered feature sets using a consistent validation approach.

### Source Code

- [`src/train_and_submit.py`](src/train_and_submit.py) – Model training and submission workflow.
- [`src/feature_ablation.py`](src/feature_ablation.py) – Reproducible feature-ablation experiment.

### Reports and Results

- [`reports/intermediate_status_report.md`](reports/intermediate_status_report.md) – Project progress, results and team contributions.
- [`reports/data_dictionary.md`](reports/data_dictionary.md) – Dataset variables and missing-value documentation.
- [`reports/model_comparison.csv`](reports/model_comparison.csv) – Model evaluation results.
- [`reports/feature_ablation.csv`](reports/feature_ablation.csv) – Feature-ablation results.
- [`reports/kaggle_submission_log.csv`](reports/kaggle_submission_log.csv) – Kaggle submission record.
- [`reports/progress_presentation.pptx`](reports/progress_presentation.pptx) – Project presentation.

### Kaggle Submission

A valid submission containing 4,277 predictions was successfully uploaded to the Kaggle Spaceship Titanic competition.

- Kaggle public leaderboard score: **0.79611**
- Submission file: `submission.csv`

The Kaggle public score is separate from the local holdout validation accuracy.

See `reports/` for the detailed experiment results, submission record, and project status.

### Validation and Kaggle Leaderboard Comparison

The selected Random Forest model achieved a local validation accuracy of 0.8045, while the Kaggle public leaderboard score was 0.79611.

The difference was approximately 0.00839, or 0.84 percentage points.

Several factors may explain this difference. First, the local validation result was obtained from a single holdout partition and may be affected by sampling variation. Second, the public leaderboard evaluates predictions on a subset of the competition test data, which may differ in composition from the local validation sample. Third, passenger-group and family-related features may behave differently across data partitions.

The difference highlights the importance of evaluating model stability through repeated and group-aware validation rather than relying exclusively on one holdout accuracy score.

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

