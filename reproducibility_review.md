Reviewer: Adedamola
Review date: 3 December 2026
Repository: https://github.com/Sifuna-E/spaceship-titanic-machine-learning

1. Introduction

The aim of this reproducibility review is to independently evaluate the organisation, documentation and execution needs of the Spaceship Titanic machine-learning project. Reproducibility is important so that other researchers, students, and the course instructor can understand the analytical process, access the necessary files, run the code, and verify the reported results. This review covers availability of project files, dataset loading, notebook execution, software dependencies, preprocessing procedures, model evaluation, result documentation, and Kaggle submission tracking.

2.1. Data availability and loading

The project uses the official Kaggle Spaceship Titanic competition data across two files:

| Dataset | Observations | Variables |
| :--- | :---: | :---: |
| Training dataset | 8,693 | 14 |
| Testing dataset | 4,277 | 13 |

The training set includes the target variable, `Transported`, which represents whether or not a passenger was transported to another dimension. The test set excludes the target variable and is used to generate predictions for Kaggle evaluation.

Review points:
- Ensure that training and test data are properly labeled.
- Ensure data loading code refers to the proper filenames.
- Confirm that instructions explain how a new user can access the original Kaggle datasets.
- Ensure that notebooks and scripts avoid inaccessible local paths.
- Confirm that the target variable is excluded from test features and formatted properly in the submission output.

Review outcome: The repository uses `data/train.csv` (8,693 rows, 14 columns) and `data/test.csv` (4,277 rows, 13 columns). The standalone script (`src/train_and_submit.py`) loads these paths deterministically (`random_state=42`) and writes the 4,277-row `submission.csv` (`PassengerId`, `Transported`) committed at the repository root—the exact artifact uploaded to Kaggle for our **0.80149** public leaderboard score.
Review outcome: The primary notebook and standalone script use the same shared grouped pipeline and report the same model scores.

### Feature Engineering and Feature Ablation

Feature engineering plays a key role in the project, introducing domain attributes such as onboard spending aggregates, cabin spatial decomposition (`Deck`, `CabinNum`, `Side`), age bands, and passenger group/surname counts. The leave-one-feature-group-out ablation experiment measures how validation accuracy changes when each feature group is removed.

The review confirms that:
- Two or more engineered feature groups are documented and implemented cleanly.
- The feature-ablation notebook (`notebooks/spaceship_titanic_feature_ablation-2.ipynb`) and standalone script (`src/feature_ablation.py`) execute end-to-end without errors.
- Each ablated feature configuration is compared against the full feature set using the exact same validation procedure.
- Results are summarized in a structured comparison table (`reports/feature_ablation.csv`) and used to draw measured conclusions.

Review outcome: The ablation notebook and `reports/feature_ablation.csv` use the same group-disjoint holdout and true-default Random Forest as the default-model row. They report the full feature reference and leave-one-group-out accuracy deltas for Cabin parts, Group features, AgeBand, SurnameCount, and Spending aggregates.

### Kaggle Submission Verification

We recorded successful Kaggle public leaderboard evaluations in `reports/kaggle_submission_log.csv`:
- **Final public leaderboard score (Tuned Gradient Boosting):** **0.80149**
- **Prior baseline checkpoint score (Random Forest):** **0.79611** (improved by **+0.00538**)

The review attests that:
- The committed `submission.csv` includes all 4,277 passenger predictions with the required `PassengerId` and `Transported` columns and valid Boolean values.
- The recorded leaderboard scores come from actual Kaggle submission history logged in `reports/kaggle_submission_log.csv`.
- Kaggle public leaderboard scores (evaluated on Kaggle's hidden test labels) are clearly distinguished from internal group-disjoint holdout and cross-validation accuracy scores.

Outcome reviewed: The committed 4,277-row `submission.csv` generated deterministically by `src/train_and_submit.py` (`random_state=42`) using the selected Tuned Gradient Boosting model is the exact artifact uploaded to Kaggle for our **0.80149** public leaderboard score (improving on the earlier **0.79611** Random Forest checkpoint).

### Visualisation and Supporting Documentation

The project includes EDA visualisations conveying the target distribution, feature distributions, missing values, and relationships between passenger characteristics and transportation outcomes.

The review confirms that:
- Figures are saved in `reports/figures/` and match all report references.
- All axes are labeled, titles are descriptive, and fonts and legends are readable.
- Written interpretations accompany each figure, and reports avoid raw code screenshots.

### Pre-Defense Verification Checklist

- Confirm all notebook execution instructions run cleanly in a fresh Google Colab session.
- Clearly document how to download and upload the Kaggle datasets into `data/`.
- Ensure `README.md` accurately lists all folder, script, report, and notebook filenames.
- Keep `requirements.txt` pinned to the exact package versions used.
- Verify that reported model and ablation scores match saved notebook outputs and CSV logs.
- Document the group-aware validation scheme and confirm zero preprocessing leakage.
- Confirm that Kaggle submission scores trace directly to `reports/kaggle_submission_log.csv`.
- Maintain clear commit history reflecting each team member's contributions.

### Conclusion

The project provides an end-to-end, reproducible machine-learning workflow covering exploratory data analysis, leak-free preprocessing, domain feature engineering, grouped model comparison, hyperparameter tuning, and leave-one-group-out feature ablation.

The standalone scripts (`src/train_and_submit.py`, `src/feature_ablation.py`), notebooks, and supporting reports report identical validation metrics and generate the exact `submission.csv` artifact that achieved **0.80149** on the Kaggle public leaderboard (up from the **0.79611** Random Forest baseline checkpoint). Repeated runs across additional grouped-split seeds remain a planned robustness check.

Prepared by: Adedamola  
Project: Spaceship Titanic Machine Learning Competition  
Repository: https://github.com/Sifuna-E/spaceship-titanic-machine-learning
