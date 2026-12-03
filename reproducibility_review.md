Explain the concepts behind the Spaceship Titanic Machine Learning Project.Describe what the Spaceship Titanic Machine Learning Project is about.

**Reviewer: Adedamola**

Create a space travel model to predict how many passengers will be transported at any given time.
Review date: 13 November 2026
Repository: https://github.com/Sifuna-E/spaceship-titanic-machine-learning

**1. Introduction**

The aim of this reproducibility review is to independently evaluate the organisation, documentation and execution needs of the Spaceship Titanic machine-learning project.
The reproducibility is important because other researchers, students, and the course instructor should understand the analytical process, have access to the necessary files, can run the code and check the results reported.
This review is specifically about availability of project files, loading of dataset, execution of the notebook, software dependencies, preprocessing procedure, model evaluation, documenting results and recording submission history on Kaggle.
During the review, it was also determined which aspects need to be improved so that the project can be reproduced independently.

**2.1. Data availability and loading**

The project uses the official Kaggle Spaceship Titanic competition data. The data will be available in two files:

Dataset  | Observations | Variables
------------------------------------
Training dataset | 8693 | 14
------------------------------------
Testing dataset | 4277 | 13
------------------------------------

The training set includes the target variable, Transported, which represents whether or not a passenger was transported to another dimension.

The test set is a set of data without the label variable and is used to make predictions to submit to the kaggle website.

**Review points**
- Ensure that training and test data is properly labeled.
- Ensure data loading code is referring to the proper names.
- Confirm that the instructions provide information on how a new user can access the original Kaggle datasets.
- Ensure that the notebook doesn't use local paths that are not accessible.
- Make sure that the target variable is not included in the predictions of the competition test.

**Review outcome:** The repository uses `data/train.csv` (8,693 rows, 14 columns) and `data/test.csv` (4,277 rows, 13 columns). The standalone script loads these paths by default and writes predictions with `PassengerId` and `Transported`; its current output is not claimed to be the historical Kaggle-uploaded artifact.

**3. Repository Organisation**

Notebooks, source code and supporting documentation are separated in the repository.

The key parts that were explored are:

- notebooks/ – Jupyter notebooks with data analysis, modelling and feature-ablation experiments.

- src/ – Python scripts to train models and perform feature-ablation procedures.

- reports/ – Supporting documents, project reports, analytical results and model comparisons.

- requirements.txt – Python packagelist deps.

- README.md – Principal description of the project and execution instructions.

**Review points**

The following will be checked:

1. All referenced files are located in the documented locations.

2. The Notebook filenames are the same as listed in the README.

3. Source scripts exist and include the appropriate code.

4. Report links refer to other documents that are already in place.

5. Figures are housed in the correct reports folder.

6. No unnecessary duplicate reports stored in the repository.

**Documented outcome of review:** The README and reports refer to the current source, notebook, data and presentation filenames. The project keeps the primary analysis and ablation workflows in the notebooks directory.

The notebook should be capable of being executed and reproduced.

**4. The Jupyter notebooks are mainly executed in Google Colab.**

The principal analytical notebooks are:

1. `notebooks/spaceship_titanic_analysis.ipynb`

2. `notebooks/spaceship_titanic_feature_ablation-2.ipynb`

Both notebooks were executed successfully; the primary notebook's holdout scores match `src/train_and_submit.py`, and the ablation notebook's results match `reports/feature_ablation.csv`.

**Review procedure**

Every notebook must be run from top to bottom in Google Colab.

The following should be checked:

- Successful library imports.

- Successful dataset loading.

- Proper data cleaning and pre-processing.

- Successful creation of EDA figures.

- Successful training of a model.

- Accurate calculation of the validation metrics.

- Acceptable generation of experiment outputs.

- No unhandled execution errors.

The notebook should also provide details on how to get these datasets and load them in a new Colab session.

**Review outcome:** Both committed notebooks have saved, successful execution outputs. Their local dataset-loading instructions and dependencies are documented in the README and `requirements.txt`.

**5. Software Dependencies**

Python is used for the project, along with the scikit-learn machine-learning ecosystem. The primary dependencies that are likely to be needed are:
- Pandas – Data manipulation and analysis.
- NumPy – numerical computation.
- Matplotlib – data visualisation.
- The use of Seaborn – statistical visualisation.
- scikit-learn – pre-processing, model training, model evaluation.
- Jupyter/Google Colab – an environment for running notebooks.

**Review procedure**

The requirements.txt file should be checked to ensure that the packages are included that are used by the notebooks and scripts. The dependency list should be checked with the list of actual imports in the project. It is also important to check that the notebook is compatible with the versions of the packages mentioned, including the arguments given to the libraries that may vary between different library versions.

**Review outcome:** The pinned `requirements.txt` environment was used for the successful script and notebook runs.

**6. Data Pre-processing and Missing Value Treatment**

The data set is incomplete with some missing data for passengers, both categorical and numeric. The project employs preprocessing techniques to preprocess the data prior to feeding it to the machine-learning models.

The review should establish:
- Appropriate imputation strategy is used for missing numerical values.
- Where categorical values are missing, these are dealt with in an adequate manner.
- Categorical variables are encoded prior to training the model.
- Where necessary, the model is scaled numerically.
- Only the training data is used for pre-processing.
- The validation data is preprocessed with the preprocessing fitted in the training data.

The data leakage can be mitigated by using a scikit-learn Pipeline or similar controlled procedure.

Review outcome: The script and notebooks use train-only fitted preprocessing pipelines; the validation rows are transformed using the transformers fitted on the training partition.

The preprocessing fitted on the training data is applied to the validation data.

A scikit-learn Pipeline or other controlled procedure helps to prevent data leakage.

Review outcome: Numeric and categorical imputers, one-hot encoding, and the Logistic Regression scaler are included in the model pipelines, preventing validation data from fitting preprocessing transformers.

The performance of the model is validated and evaluated.

A hold-out validation procedure is adopted for the evaluation of the model performance of the project.

The model comparison uses accuracy, a group-disjoint holdout, and five-fold `StratifiedGroupKFold` grouped by `PassengerGroup`. `src/train_and_submit.py` reproduces the following results:

| Model | Group-CV mean ± SD | Holdout accuracy |
|---|---:|---:|
| Majority baseline | 0.5058 ± 0.0146 | 0.4944 |
| Logistic Regression | 0.7943 ± 0.0119 | 0.7637 |
| Default Random Forest | 0.8008 ± 0.0123 | 0.7808 |
| Tuned Random Forest | 0.8095 ± 0.0119 | 0.7814 |
| Default Gradient Boosting | 0.8037 ± 0.0140 | 0.7725 |
| Tuned Gradient Boosting | **0.8112 ± 0.0127** | 0.7720 |

The holdout contains 6,996 training and 1,697 validation rows, with no overlapping passenger groups. Both tuned estimators use 25-candidate `RandomizedSearchCV` with five grouped folds on the training partition. The true-default Random Forest is `RandomForestClassifier(random_state=42)` (100 trees, unlimited depth, leaf size 1).

The same group-disjoint holdout observations are used for all models.

The holdout and every CV fold are stratified by target and grouped by PassengerGroup.

Preprocessing is fitted for the training part only.

The competition “evaluation metric” is employed.

The results reported match the ones in the notebook.

Model tuning is not a license to uncontrolably repeat experiments using validation results.

Gradient Boosting is the third model family in the comparison; no separate HistGradientBoosting experiment is claimed.

Review outcome: The primary notebook and standalone script use the same shared grouped pipeline and report the same model scores.

To use Feature Engineering and Feature Ablation techniques.To apply feature engineering and feature ablation techniques.

Feature engineering plays a key role in the project.

The analysis includes engineered passenger characteristics, such as total onboard spending and passenger group information.

The feature-ablation experiment aims to determine if the performance of the model improves or deteriorates with the addition or subtraction of certain features.

The review should confirm that:

There are 2 or more engineered features documented.

The feature-ablation notebook runs successfully.

The feature configuration of a feature and the post-change feature configuration are compared.

The same validation procedure is followed for all configurations.

The results are shown in a comparison table.

Measured validation results are used to make conclusions.

Review outcome: The ablation notebook and `reports/feature_ablation.csv` use the same group-disjoint holdout and true-default Random Forest as the default-model row. They report the full feature reference and leave-one-group-out accuracy deltas for Cabin parts, Group features, AgeBand, SurnameCount and Spending aggregates.

10. Additional Resources

We have had a successful Kaggle entry for the project.

The previous public leaderboard score was:

0.79611

The review should attest that:

The CSV that has been submitted includes 4277 passenger predictions.

The necessary Transported/PassengerId columns are present in the CSV.

The prediction values are valid Boolean classifications.

Recorded leaderboard score is the actual Kaggle submission score.

There are separate submission scores and model validation accuracy.

The Kaggle public leaderboard score is based on the hidden evaluation labels of the competition. It is not to be confused with the hold-out validation score that is generated internally.

Outcome reviewed: The historical public leaderboard score is 0.79611. It is separate from the current local holdout result; the regenerated local `submission.csv` is not asserted to be the exact uploaded artifact.

The ability to visualize and provide supporting documentation.

The project also contains EDA visualisations that have been created to convey the target distribution, feature distributions, missing values and connections between the passenger characteristics and transportation outcomes.

The review shall be based on the following:

Figures are saved in the repository.

For figures, the names of the files are consistent with the report references.

All axes are marked with labels.

Titles are descriptive.

The reader can easily understand fonts and legends.

There are interpretations given for each figure.

The report does not include screenshots of Python code.

Check figures which should be checked against notebook outputs committed in class, and against intermediate report.

Based on identified risks, recommendations for improvements were made.

The following areas should be given special emphasis prior to the final project defence:

Make sure that all instructions for running notebooks are working in a new Google Colab session.

Clearly explain how to download and upload datasets.

Make sure that the Readme file mentions the folder and notebook names.

Ensure that requirements.txt is up-to-date with the packages used.

Make sure that reported model scores are the same as the scores in the notebooks.

Make sure the results of the feature-ablation are backed up by repeatable experiments.

Record how validation has been done and show that no validation information is leaked during the preprocessing.

Verify that all figures in the EDA are recorded in the repository.

Make sure that the Kaggle submission score comes from a real submission history.

Have clear record of what each team member did on GitHub in commits.

12. Conclusion

The project has an end-to-end machine-learning workflow covering exploratory data analysis, preprocessing, model comparison, holdout validation, and feature ablation.

The current standalone script reproduces the grouped model comparison and leave-one-group-out ablation described above. The historical Kaggle public leaderboard score of 0.79611 is a separate evaluation of an earlier uploaded artifact.

The script, notebooks and supporting documentation now report consistent model results and use the repository's lowercase dataset paths. Repeated runs with additional grouped-split seeds remain a planned robustness check.

The documented limitations distinguish the local holdout, cross-validation estimate, feature-ablation experiment, and historical Kaggle score.

The README provides the execution instructions, dependency versions, data access guidance and presentation plan needed to reproduce and explain the project.

Prepared by: Adedamola
Project: Spaceship Titanic Machine Learning Competition
Repository: https://github.com/Sifuna-E/spaceship-titanic-machine-learning
