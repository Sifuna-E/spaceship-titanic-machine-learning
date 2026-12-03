"""Shared leakage-safe feature and evaluation helpers."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 42
N_SPLITS = 5
SPENDING_COLUMNS = ["RoomService", "FoodCourt", "ShoppingMall", "Spa", "VRDeck"]

FEATURE_GROUPS = {
    "Cabin parts": ("CabinDeck", "CabinNumber", "CabinSide"),
    "Group features": ("PassengerNumber", "GroupSize"),
    "AgeBand": ("AgeBand",),
    "SurnameCount": ("SurnameCount",),
    "Spending aggregates": (
        "TotalSpend",
        "LogTotalSpend",
        "SpendObservedCount",
        "AnySpend",
        "NoSpend",
    ),
}

NUMERIC_FEATURES = [
    "Age",
    *SPENDING_COLUMNS,
    "PassengerNumber",
    "GroupSize",
    "CabinNumber",
    "TotalSpend",
    "LogTotalSpend",
    "SpendObservedCount",
    "AnySpend",
    "NoSpend",
    "SurnameCount",
]
CATEGORICAL_FEATURES = [
    "HomePlanet",
    "CryoSleep",
    "Destination",
    "VIP",
    "CabinDeck",
    "CabinSide",
    "AgeBand",
]


def passenger_groups(frame):
    """Return PassengerGroup (`gggg`) labels used only for grouped splitting."""
    groups = frame["PassengerId"].astype("string").str.split("_").str[0]
    if groups.isna().any():
        raise ValueError("PassengerId contains rows without a PassengerGroup.")
    groups.name = "PassengerGroup"
    return groups


def make_group_holdout(frame, target):
    """Use one five-fold stratified-group fold as an approximately 80/20 holdout."""
    groups = passenger_groups(frame)
    splitter = StratifiedGroupKFold(
        n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE
    )
    train_indices, validation_indices = next(
        splitter.split(frame, target, groups=groups)
    )
    overlap = set(groups.iloc[train_indices]) & set(groups.iloc[validation_indices])
    if overlap:
        raise RuntimeError("PassengerGroup leakage detected in holdout split.")
    return train_indices, validation_indices


def make_group_cv():
    return StratifiedGroupKFold(
        n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE
    )


def _last_name_tokens(frame):
    surnames = frame["Name"].fillna("").astype(str).str.split().str[-1]
    return surnames.replace("", np.nan)


class PassengerFeatureEngineer(BaseEstimator, TransformerMixin):
    """Create predictors using counts fitted only from the current training fold."""

    def fit(self, X, y=None):
        groups = passenger_groups(X)
        self.group_size_counts_ = groups.value_counts()
        self.surname_counts_ = _last_name_tokens(X).value_counts()
        return self

    def transform(self, X):
        if not hasattr(self, "group_size_counts_"):
            raise RuntimeError("PassengerFeatureEngineer must be fitted first.")

        features = X.copy()
        passenger_parts = features["PassengerId"].astype("string").str.split(
            "_", expand=True
        ).reindex(columns=[0, 1])
        group_ids = passenger_parts[0]
        features["PassengerNumber"] = pd.to_numeric(
            passenger_parts[1], errors="coerce"
        )
        features["GroupSize"] = (
            group_ids.map(self.group_size_counts_).fillna(1).astype("int64")
        )

        cabin_parts = (
            features["Cabin"].astype("string").str.split("/", expand=True)
            .reindex(columns=[0, 1, 2])
        )
        features["CabinDeck"] = cabin_parts[0].astype(object).where(
            cabin_parts[0].notna(), np.nan
        )
        features["CabinSide"] = cabin_parts[2].astype(object).where(
            cabin_parts[2].notna(), np.nan
        )
        features["CabinNumber"] = pd.to_numeric(cabin_parts[1], errors="coerce")

        total_spend = features[SPENDING_COLUMNS].sum(axis=1, min_count=1)
        features["TotalSpend"] = total_spend
        features["LogTotalSpend"] = np.log1p(total_spend)
        features["SpendObservedCount"] = features[SPENDING_COLUMNS].notna().sum(axis=1)
        features["AnySpend"] = np.where(
            total_spend.notna(), total_spend.gt(0).astype(float), np.nan
        )
        features["NoSpend"] = np.where(
            total_spend.notna(), total_spend.eq(0).astype(float), np.nan
        )

        features["AgeBand"] = pd.cut(
            features["Age"],
            bins=[-np.inf, 12, 18, 30, 50, np.inf],
            labels=["Child", "Teen", "YoungAdult", "Adult", "Senior"],
        ).astype(object)
        features["SurnameCount"] = (
            _last_name_tokens(features)
            .map(self.surname_counts_)
            .fillna(1)
            .astype("int64")
        )

        return features.drop(
            columns=["PassengerId", "Name", "Cabin", "Transported"],
            errors="ignore",
        )


def make_preprocessor(drop_groups=()):
    dropped_columns = {
        column
        for group_name in drop_groups
        for column in FEATURE_GROUPS[group_name]
    }
    numeric_features = [
        column for column in NUMERIC_FEATURES if column not in dropped_columns
    ]
    categorical_features = [
        column for column in CATEGORICAL_FEATURES if column not in dropped_columns
    ]

    numeric_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        [
            ("numeric", numeric_pipeline, numeric_features),
            ("categorical", categorical_pipeline, categorical_features),
        ],
        remainder="drop",
    )


def make_model_pipeline(estimator, drop_groups=()):
    return Pipeline(
        [
            ("features", PassengerFeatureEngineer()),
            ("preprocessor", make_preprocessor(drop_groups)),
            ("model", estimator),
        ]
    )
