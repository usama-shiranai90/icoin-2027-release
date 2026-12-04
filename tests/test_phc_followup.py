import numpy as np
import pandas as pd

from rx_xai.phc_followup_data import clean_unicode, temporal_partitions, training_lines
from rx_xai.phc_followup_explain import GROUPS, faithfulness


def test_temporal_partitions_keep_only_same_patients_latest_period():
    rows = pd.DataFrame({
        "patient_id": [1, 2, 1, 3, 2, 4],
        "checkup_date": pd.to_datetime([
            "2015-01-01", "2015-01-02", "2016-02-01", "2016-02-02", "2017-03-01", "2017-03-02",
        ]),
    })
    period, include = temporal_partitions(rows)
    assert period.tolist() == ["train", "train", "valid", "valid", "test", "test"]
    assert include.tolist() == [False, False, True, True, True, True]


def test_redaction_uses_retained_training_days_only():
    rows = pd.DataFrame({"patient_id": [1], "checkup_date": pd.to_datetime(["2015-01-01 01:00"])})
    metadata = pd.DataFrame({
        "patient_id": [1, 1, 2], "prescription_id": [10, 11, 12],
        "checkup_date": pd.to_datetime(["2015-01-01", "2015-01-02", "2015-01-01"]),
    })
    lines = pd.DataFrame({"prescription_id": [10, 11, 12]})
    assert training_lines(lines, metadata, rows)["prescription_id"].tolist() == [10]
    assert clean_unicode("No fever. Amlodipine 5 mg.", {"amlodipine"}) == "No fever. drugname 5 mg."


def test_faithfulness_compares_available_groups_and_known_labels():
    from itertools import combinations

    weights = np.array([[[3., 1., 0., 0., 0.], [3., 1., 0., 0., 0.]]])
    values = {
        group_set: weights[:, :, group_set].sum(axis=2)
        for size in range(len(GROUPS) + 1)
        for group_set in combinations(range(len(GROUPS)), size)
    }
    rows = faithfulness(values, weights, np.array([[1., np.nan]]), np.array([[1, 1, 0, 0, 0]], dtype=bool))
    outcomes = {(row["diagnostic"], row["stratum"]): row for row in rows}
    assert outcomes[("withhold_one_group", "known")]["difference"] == 1.0
    assert outcomes[("keep_one_group", "positive")]["difference"] == -1.0
    assert outcomes[("keep_one_group", "known")]["visit_class_cells"] == 1
