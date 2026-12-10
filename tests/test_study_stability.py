"""Tests for the subsample-stability check of FP-Max study partitions."""

import numpy as np
import pandas as pd
import pytest

from pipeline.study_config import DEFAULT_STUDY_CONFIG_PATH, load_study_config
from pipeline.study_data import StudyData
from pipeline.study_stability import pick_settings, subsample_stability

STUDY = load_study_config(DEFAULT_STUDY_CONFIG_PATH)


def _results(n_itemsets, signatures=None, status="ok") -> pd.DataFrame:
    count = len(n_itemsets)
    return pd.DataFrame(
        {
            "arm": ["fpmax"] * count,
            "status": [status] * count,
            "seed": [0] * count,
            "strategy": ["uniform"] * count,
            "n_bins": [3] * count,
            "min_support": np.linspace(0.9, 0.1, count),
            "n_itemsets": n_itemsets,
            "itemset_signature": signatures or [f"s{i}" for i in range(count)],
        }
    )


def test_pick_settings_spreads_over_the_itemset_counts():
    results = _results([5, 1, 9, 3, 7, 2, 8, 4, 6, 10])

    picked = pick_settings(results, 3)

    assert picked["n_itemsets"].tolist() == [1, 5, 10]


def test_pick_settings_skips_failed_and_repeated_itemsets():
    ok = _results([1, 2, 3, 4], ["a", "a", "b", "c"])
    failed = _results([50], status="no_itemsets")

    picked = pick_settings(pd.concat([ok, failed], ignore_index=True), 10)

    assert picked["itemset_signature"].tolist() == ["a", "b", "c"]


def _blobs(n: int = 60) -> tuple[StudyData, pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(0)
    group = np.repeat([0, 1], n // 2)
    numeric = pd.DataFrame(
        rng.normal(0.0, 0.05, size=(n, 2)) + group[:, None] * 2.0, columns=["x", "y"]
    )
    data = StudyData(
        name="blobs",
        backbone="raw",
        numeric=numeric,
        categorical=pd.DataFrame(index=numeric.index),
        labels=None,
        n_clusters=2,
        reference_df=numeric,
        reference_metric="euclidean",
    )
    itemsets = pd.DataFrame({"fp|a": group, "fp|b": 1 - group})
    return data, itemsets, group


def test_clear_clusters_are_stable_under_subsampling():
    data, itemsets, group = _blobs()

    scores = subsample_stability(
        data, itemsets, group, 0, STUDY, repeats=3, fraction=0.8
    )

    assert len(scores) == 3
    assert min(scores) > 0.95


def test_a_partition_unrelated_to_the_data_is_unstable():
    data, itemsets, _ = _blobs()
    shuffled = np.random.default_rng(1).permutation(np.repeat([0, 1], 30))

    scores = subsample_stability(
        data, itemsets, shuffled, 0, STUDY, repeats=3, fraction=0.8
    )

    assert max(scores) < 0.5


def test_fraction_must_leave_rows_out():
    data, itemsets, group = _blobs()

    with pytest.raises(ValueError, match="fraction"):
        subsample_stability(data, itemsets, group, 0, STUDY, repeats=1, fraction=1.0)
