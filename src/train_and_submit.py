import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import RandomizedSearchCV, cross_validate

if __package__:
    from .modeling import (
        N_SPLITS,
        RANDOM_STATE,
        make_group_cv,
        make_group_holdout,
        make_model_pipeline,
        passenger_groups,
    )
else:
    from modeling import (
        N_SPLITS,
        RANDOM_STATE,
        make_group_cv,
        make_group_holdout,
        make_model_pipeline,
        passenger_groups,
    )

SEARCH_ITERATIONS = 25
RF_SEARCH_SPACE = {
    "model__n_estimators": [100, 200, 300, 400],
    "model__max_depth": [None, 10, 20, 30],
    "model__min_samples_leaf": [1, 2, 4],
    "model__max_features": ["sqrt", "log2", 0.75],
    "model__class_weight": [None, "balanced"],
}
GB_SEARCH_SPACE = {
    "model__n_estimators": [100, 150, 200, 300],
    "model__learning_rate": [0.02, 0.05, 0.1, 0.2],
    "model__max_depth": [1, 2, 3],
    "model__min_samples_leaf": [1, 2, 4],
    "model__subsample": [0.7, 0.85, 1.0],
    "model__max_features": [None, "sqrt", 0.75],
}


def _fold_metrics(scores):
    fold_scores = [float(score) for score in scores]
    return {
        "fold_scores": fold_scores,
        "mean": float(np.mean(fold_scores)),
        "std": float(np.std(fold_scores)),
    }


def _comparison_row(name, holdout_accuracy, cv_metrics, parameters=None):
    return {
        "Model": name,
        "Holdout_Accuracy": float(holdout_accuracy),
        **{
            f"GroupCV_Fold_{index + 1}": score
            for index, score in enumerate(cv_metrics["fold_scores"])
        },
        "GroupCV_Mean": cv_metrics["mean"],
        "GroupCV_Std": cv_metrics["std"],
        "Parameters": json.dumps(parameters or {}, sort_keys=True),
    }


def _cross_validate_model(estimator, X_train, y_train, groups_train):
    result = cross_validate(
        make_model_pipeline(estimator),
        X_train,
        y_train,
        groups=groups_train,
        cv=make_group_cv(),
        scoring="accuracy",
        n_jobs=1,
        error_score="raise",
    )
    return _fold_metrics(result["test_score"])


def _search_model(estimator, parameter_space, X_train, y_train, groups_train):
    search = RandomizedSearchCV(
        estimator=make_model_pipeline(estimator),
        param_distributions=parameter_space,
        n_iter=SEARCH_ITERATIONS,
        scoring="accuracy",
        cv=make_group_cv(),
        random_state=RANDOM_STATE,
        n_jobs=2,
        error_score="raise",
        refit=True,
    )
    search.fit(X_train, y_train, groups=groups_train)
    best_index = search.best_index_
    fold_scores = [
        float(search.cv_results_[f"split{fold}_test_score"][best_index])
        for fold in range(N_SPLITS)
    ]
    return search, _fold_metrics(fold_scores)


def run_experiment(
    train,
    test,
    output_path="submission.csv",
    comparison_path="reports/model_comparison.csv",
):
    """Run group-disjoint holdout, grouped CV/tuning, and create test predictions."""
    y = train["Transported"].astype(int)
    train_indices, validation_indices = make_group_holdout(train, y)
    X_train = train.iloc[train_indices].drop(columns="Transported")
    X_validation = train.iloc[validation_indices].drop(columns="Transported")
    y_train = y.iloc[train_indices]
    y_validation = y.iloc[validation_indices]
    groups_train = passenger_groups(X_train)
    groups_all = passenger_groups(train)
    train_group_set = set(groups_all.iloc[train_indices])
    validation_group_set = set(groups_all.iloc[validation_indices])
    if train_group_set & validation_group_set:
        raise RuntimeError("PassengerGroup leakage detected in holdout split.")

    holdout_fraction = len(validation_indices) / len(train)
    print(
        f"Group holdout: {len(train_indices)} train / {len(validation_indices)} "
        f"validation ({holdout_fraction:.3%}); "
        f"{len(train_group_set & validation_group_set)} overlapping groups"
    )
    print(f"Grouped CV: {N_SPLITS}-fold StratifiedGroupKFold on the training split.")

    default_models = [
        ("Majority baseline", DummyClassifier(strategy="most_frequent")),
        ("Logistic Regression", LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)),
        ("Default Random Forest", RandomForestClassifier(random_state=RANDOM_STATE)),
        ("Default Gradient Boosting", GradientBoostingClassifier(random_state=RANDOM_STATE)),
    ]
    rows = []
    selection_scores = {}
    candidate_pipelines = {}

    for name, estimator in default_models:
        pipeline = make_model_pipeline(estimator)
        cv_metrics = _cross_validate_model(
            estimator, X_train, y_train, groups_train
        )
        pipeline.fit(X_train, y_train)
        holdout_accuracy = accuracy_score(
            y_validation, pipeline.predict(X_validation)
        )
        if name == "Default Random Forest":
            parameters = {
                key: estimator.get_params()[key]
                for key in (
                    "n_estimators",
                    "max_depth",
                    "min_samples_leaf",
                    "max_features",
                    "random_state",
                )
            }
        elif name == "Default Gradient Boosting":
            parameters = {
                key: estimator.get_params()[key]
                for key in (
                    "n_estimators",
                    "learning_rate",
                    "max_depth",
                    "min_samples_leaf",
                    "subsample",
                    "random_state",
                )
            }
        else:
            parameters = {}
        rows.append(
            _comparison_row(name, holdout_accuracy, cv_metrics, parameters)
        )
        if name != "Majority baseline":
            selection_scores[name] = cv_metrics["mean"]
            candidate_pipelines[name] = pipeline
        print(
            f"{name}: holdout={holdout_accuracy:.4f}; "
            f"group-CV={cv_metrics['mean']:.4f} +/- {cv_metrics['std']:.4f}"
        )

    tuned_models = [
        (
            "Tuned Random Forest",
            RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=1),
            RF_SEARCH_SPACE,
        ),
        (
            "Tuned Gradient Boosting",
            GradientBoostingClassifier(random_state=RANDOM_STATE),
            GB_SEARCH_SPACE,
        ),
    ]
    for name, estimator, parameter_space in tuned_models:
        search, cv_metrics = _search_model(
            estimator, parameter_space, X_train, y_train, groups_train
        )
        holdout_accuracy = accuracy_score(
            y_validation, search.best_estimator_.predict(X_validation)
        )
        best_params = {
            key.removeprefix("model__"): value
            for key, value in search.best_params_.items()
        }
        rows.append(
            _comparison_row(name, holdout_accuracy, cv_metrics, best_params)
        )
        selection_scores[name] = cv_metrics["mean"]
        candidate_pipelines[name] = search.best_estimator_
        print(
            f"{name}: holdout={holdout_accuracy:.4f}; "
            f"best group-CV={cv_metrics['mean']:.4f} +/- {cv_metrics['std']:.4f}"
        )
        print(f"{name} best parameters: {best_params}")

    comparison = pd.DataFrame(rows)
    comparison_path = Path(comparison_path)
    comparison_path.parent.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(comparison_path, index=False)
    print(f"Saved grouped model comparison to {comparison_path}")

    selected_name = max(selection_scores, key=selection_scores.get)
    print(
        f"Selected for test prediction by group-CV mean: {selected_name} "
        f"({selection_scores[selected_name]:.4f})"
    )
    final_model = clone(candidate_pipelines[selected_name])
    final_model.fit(train.drop(columns="Transported"), y)
    predictions = final_model.predict(test).astype(bool)
    submission = pd.DataFrame(
        {"PassengerId": test["PassengerId"], "Transported": predictions}
    )
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(output_path, index=False)
    print(f"Wrote {output_path} with {len(submission)} predictions")

    summary = {
        "holdout_train_rows": len(train_indices),
        "holdout_validation_rows": len(validation_indices),
        "holdout_validation_fraction": holdout_fraction,
        "selected_model": selected_name,
        "selected_group_cv_mean": selection_scores[selected_name],
    }
    return comparison, summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", default="data/train.csv")
    parser.add_argument("--test", default="data/test.csv")
    parser.add_argument("--output", default="submission.csv")
    parser.add_argument("--model-comparison", default="reports/model_comparison.csv")
    args = parser.parse_args()

    train = pd.read_csv(args.train)
    test = pd.read_csv(args.test)
    run_experiment(
        train,
        test,
        output_path=args.output,
        comparison_path=args.model_comparison,
    )


if __name__ == "__main__":
    main()
