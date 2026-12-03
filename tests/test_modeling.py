import unittest

import pandas as pd

from src.modeling import PassengerFeatureEngineer, make_group_holdout, passenger_groups


def passenger_rows(passenger_ids, names):
    return pd.DataFrame(
        {
            "PassengerId": passenger_ids,
            "Name": names,
            "Cabin": [None] * len(passenger_ids),
            "Age": [20.0] * len(passenger_ids),
            "RoomService": [0.0] * len(passenger_ids),
            "FoodCourt": [0.0] * len(passenger_ids),
            "ShoppingMall": [0.0] * len(passenger_ids),
            "Spa": [0.0] * len(passenger_ids),
            "VRDeck": [0.0] * len(passenger_ids),
        }
    )


class GroupLeakageTests(unittest.TestCase):
    def test_unseen_group_and_surname_counts_default_to_one(self):
        training = passenger_rows(
            ["0001_01", "0001_02"],
            ["Ada Lovelace", "Mary Lovelace"],
        )
        validation = passenger_rows(["9999_01"], ["Grace Hopper"])

        transformer = PassengerFeatureEngineer().fit(training)
        fitted_rows = transformer.transform(training)
        unseen_rows = transformer.transform(validation)

        self.assertEqual(fitted_rows["GroupSize"].tolist(), [2, 2])
        self.assertEqual(fitted_rows["SurnameCount"].tolist(), [2, 2])
        self.assertEqual(unseen_rows["GroupSize"].tolist(), [1])
        self.assertEqual(unseen_rows["SurnameCount"].tolist(), [1])

    def test_holdout_never_splits_a_passenger_group(self):
        rows = []
        targets = []
        for group_number in range(20):
            rows.extend([f"{group_number:04d}_01", f"{group_number:04d}_02"])
            targets.extend([False, True])
        frame = pd.DataFrame({"PassengerId": rows})
        target = pd.Series(targets, dtype=bool)

        train_indices, validation_indices = make_group_holdout(frame, target)

        train_groups = set(passenger_groups(frame.iloc[train_indices]))
        validation_groups = set(passenger_groups(frame.iloc[validation_indices]))
        self.assertFalse(train_groups & validation_groups)


if __name__ == "__main__":
    unittest.main()
