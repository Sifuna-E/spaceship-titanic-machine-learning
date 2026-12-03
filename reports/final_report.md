# Spaceship Titanic: Final Project Report

**Updated:** 3 December 2026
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

Numeric values are median-imputed with missingness indicators. Categorical values are most-frequent-imputed and one-hot encoded. Numeric values are standardized; this is important for Logistic Regression, while tree models do not require scaling. Transformations are inside scikit-learn pipelines and fit on each training partition only.

Engineered predictors include passenger group size, cabin deck/number/side, total and log spending, spend indicators, age bands and `SurnameCount`. `SurnameCount` is based on the last token in `Name`. Group and surname counts use unlabeled train+test metadata, so this is disclosed target-free transductive feature construction.

A separate fixed-split ablation compared core original predictors with the combined engineered feature block, using the same Random Forest settings in both runs. Accuracy increased from 0.7872 to 0.8051 (1.78 percentage points). The experiment supports the combined block on this split; it does not establish the contribution of every individual engineered feature. Results are in [feature_ablation.csv](./feature_ablation.csv).

## 4. Validation and model comparison

The primary comparison uses a stratified 80/20 holdout (`random_state=42`) and accuracy. The model accuracies below were reproduced by `python src/train_and_submit.py` using Python 3.13.9 and the pinned dependencies in `requirements.txt`.

| Model | Holdout accuracy |
|---|---:|
| Random Forest | **0.8056** |
| Tuned Random Forest | **0.8056** |
| Gradient Boosting | 0.7890 |
| Logistic Regression | 0.7878 |
| Majority baseline | 0.5037 |

Preprocessing is fitted within each pipeline on its training data. The tuning pipeline fits preprocessing separately inside each cross-validation fold; the holdout partition is used only to report final validation scores.

## 5. Hyperparameter tuning

The Random Forest was tuned with `RandomizedSearchCV`, accuracy scoring and 3 shuffled stratified folds (`random_state=42`), sampling 6 candidates from:

- `n_estimators`: [200, 300, 400]
- `max_depth`: [None, 10, 16, 22]
- `min_samples_leaf`: [1, 2, 3, 4]
- `max_features`: ["sqrt", 0.8]

The best parameters were `n_estimators=400`, `max_depth=22`, `min_samples_leaf=2`, and `max_features="sqrt"`. The best CV accuracy was 0.8037. These parameters equal the default comparison Random Forest settings, so both models tie at 0.8056 on the holdout; tuning did not improve the selected holdout score.

## 6. Kaggle result and model choice

The Random Forest is retained as the working candidate because it achieved the strongest holdout score, tied by the tuned search, while outperforming the other compared model families. The Kaggle submission log records a historical public leaderboard score of 0.79611. This is separate from local validation: the difference from the reproduced 0.8056 holdout accuracy is 0.00949 (0.95 percentage points). The public score is based on the competition's public test subset and is not a second local validation result.

The current local `submission.csv` was regenerated by the script; the repository does not establish that it is byte-for-byte identical to the historical uploaded file.

## 7. Limitations and planned next steps

- The headline comparison uses one holdout split and may vary with the split.
- A single five-fold stratified check is present in the analysis notebook; repeated stratified CV and group-aware validation have not been completed.
- Group-aware validation is particularly relevant because passenger groups and surnames are used as target-free transductive features.
- The feature ablation evaluates an engineered block jointly, not individual features.
- Deck T has only five observations; its rate is unstable.

**Planned next steps:** run repeated stratified evaluation and group-aware validation, test engineered feature groups separately, and document fold means and variability before making stronger generalization claims.

## 8. Presentation plan and team contributions

The planned talk is 18 minutes, followed by questions.

| Presenter | Slides | Time | Focus |
|---|---:|---:|---|
| Eugine | 1–5 | 8 minutes | Problem, data/EDA, data quality and feature ablation |
| Adedamola | 6–10 | 10 minutes | Model evaluation, Kaggle submission, limitations, sources and conclusion |

Eugine coordinated the project, data audit, EDA and feature engineering integration, documentation and presentation preparation. Adedamola contributed independent EDA, additional model experiments, validation/tuning, error analysis and reproducibility review.

## 9. Reproducibility

Run `python src/train_and_submit.py` from the repository root with the pinned versions in `requirements.txt`; the script reads `data/train.csv` and `data/test.csv` by default. The primary analysis and ablation notebooks are stored in `notebooks/`. Detailed EDA and intermediate project status are documented in [eda_findings.md](./eda_findings.md) and [intermediate_status_report.md](./intermediate_status_report.md).
