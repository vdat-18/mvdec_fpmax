"""Tests for merging study shard output directories."""

import numpy as np
import pandas as pd
import pytest

from pipeline.study_merge import merge_result_dirs
from pipeline.study_runner import STUDY_COLUMNS, done_marker_path

NAME = "d__kprototypes__seeds-0"


def _row(arm, strategy=None, support=None, labels_hash="h0", seed=0):
    row = dict.fromkeys(STUDY_COLUMNS, np.nan)
    row.update(arm=arm, seed=seed, status="ok", labels_hash=labels_hash)
    if strategy is not None:
        row.update(strategy=strategy, n_bins=3, min_support=support)
    return row


def _write(folder, rows, labels, done=True):
    folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=list(STUDY_COLUMNS)).to_csv(folder / f"{NAME}.csv")
    np.savez_compressed(folder / f"{NAME}.labels.npz", **labels)
    if done:
        done_marker_path(folder / f"{NAME}.csv").write_text("done", encoding="utf-8")


BASE = np.array([0, 0, 1, 1])


def test_shards_merge_once_per_row_with_all_labels(tmp_path):
    _write(
        tmp_path / "a",
        [_row("none"), _row("fpmax", "uniform", 0.5, "h1")],
        {"none__0": BASE, "fpmax__uniform-3-0.5__0": BASE[::-1]},
    )
    _write(
        tmp_path / "b",
        [_row("none"), _row("fpmax", "quantile", 0.5, "h2")],
        {"none__0": BASE, "fpmax__quantile-3-0.5__0": BASE},
    )

    (path,) = merge_result_dirs([tmp_path / "a", tmp_path / "b"], tmp_path / "m")

    merged = pd.read_csv(path)
    assert sorted(merged["arm"]) == ["fpmax", "fpmax", "none"]
    assert set(merged["strategy"].dropna()) == {"uniform", "quantile"}
    with np.load(path.with_suffix(".labels.npz")) as archive:
        assert set(archive.files) == {
            "none__0",
            "fpmax__uniform-3-0.5__0",
            "fpmax__quantile-3-0.5__0",
        }
    assert done_marker_path(path).exists()


def test_rows_that_disagree_are_refused(tmp_path):
    _write(tmp_path / "a", [_row("none", labels_hash="h0")], {"none__0": BASE})
    _write(tmp_path / "b", [_row("none", labels_hash="hX")], {"none__0": BASE[::-1]})

    with pytest.raises(ValueError, match="disagree"):
        merge_result_dirs([tmp_path / "a", tmp_path / "b"], tmp_path / "m")


def test_labels_that_disagree_are_refused(tmp_path):
    _write(tmp_path / "a", [_row("none")], {"none__0": BASE})
    _write(tmp_path / "b", [_row("none")], {"none__0": BASE[::-1]})

    with pytest.raises(ValueError, match="disagree"):
        merge_result_dirs([tmp_path / "a", tmp_path / "b"], tmp_path / "m")


def test_unfinished_shard_leaves_no_completion_marker(tmp_path):
    _write(tmp_path / "a", [_row("none")], {"none__0": BASE})
    _write(tmp_path / "b", [_row("none")], {"none__0": BASE}, done=False)

    (path,) = merge_result_dirs([tmp_path / "a", tmp_path / "b"], tmp_path / "m")

    assert not done_marker_path(path).exists()


def test_output_must_not_be_an_input(tmp_path):
    _write(tmp_path / "a", [_row("none")], {"none__0": BASE})

    with pytest.raises(ValueError, match="output"):
        merge_result_dirs([tmp_path / "a"], tmp_path / "a")
