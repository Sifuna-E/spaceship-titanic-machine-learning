"""Leave-one-feature-group-out ablation on the shared group-aware split."""

import argparse
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import cross_validate

if __package__:
    from .modeling import (
        FEATURE_GROUPS,
        RANDOM_STATE,
        make_group_cv,
        make_group_holdout,
        make_model_pipeline,
        passenger_groups,
    )
else:
    from modeling import (
        FEATURE_GROUPS,
        RANDOM_STATE,
        make_group_cv,
        make_group_holdout,
        make_model_pipeline,
        passenger_groups,
    )


def _evaluate_variant(X_train, X_validation, y_train, y_validation, groups_train, drop_groups):
    pipeline = make_model_pipeline(
        RandomForestClassifier(random_state=RANDOM_STATE),
        drop_groups=drop_groups,
    )
    cv_result = cross_validate(
        pipeline,
        X_train,
        y_train,
        groups=groups_train,
        cv=make_group_cv(),
        scoring="accuracy",
        n_jobs=1,
        error_score="raise",
    )
    pipeline.fit(X_train, y_train)
    holdout_accuracy = accuracy_score(
        y_validation, pipeline.predict(X_validation)
    )
    return {
        "holdout_accuracy": float(holdout_accuracy),
        "group_cv_mean": float(cv_result["test_score"].mean()),
        "group_cv_std": float(cv_result["test_score"].std()),
    }


def run_ablation(train, output_path="reports/feature_ablation.csv"):
    """Evaluate the full feature set and each one-group-removed variant."""
    y = train["Transported"].astype(int)
    train_indices, validation_indices = make_group_holdout(train, y)
    X = train.drop(columns="Transported")
    X_train = X.iloc[train_indices]
    X_validation = X.iloc[validation_indices]
    y_train = y.iloc[train_indices]
    y_validation = y.iloc[validation_indices]
    groups_train = passenger_groups(X_train)

    variants = [("Full feature set", ())]
    variants.extend(
        (f"Without {group_name}", (group_name,))
        for group_name in FEATURE_GROUPS
    )
    rows = []
    for label, drop_groups in variants:
        metrics = _evaluate_variant(
            X_train,
            X_validation,
            y_train,
            y_validation,
            groups_train,
            drop_groups,
        )
        rows.append(
            {
                "Feature_Group_Removed": label,
                "Holdout_Accuracy": metrics["holdout_accuracy"],
                "GroupCV_Mean": metrics["group_cv_mean"],
                "GroupCV_Std": metrics["group_cv_std"],
            }
        )

    results = pd.DataFrame(rows)
    full_accuracy = results.loc[0, "Holdout_Accuracy"]
    results["Accuracy_Delta_vs_Full"] = (
        results["Holdout_Accuracy"] - full_accuracy
    )
    results = results[
        [
            "Feature_Group_Removed",
            "Holdout_Accuracy",
            "Accuracy_Delta_vs_Full",
            "GroupCV_Mean",
            "GroupCV_Std",
        ]
    ]

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_path, index=False)
    print(results.to_string(index=False))
    print(f"Saved leave-one-group-out results to {output_path}")
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", default="data/train.csv")
    parser.add_argument("--output", default="reports/feature_ablation.csv")
    args = parser.parse_args()
    run_ablation(pd.read_csv(args.train), output_path=args.output)


if __name__ == "__main__":
    main()
