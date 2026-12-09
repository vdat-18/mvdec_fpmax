import pandas as pd
import pytest

from pipeline.mvdec_seed_pool import (
    METRICS,
    PAPER_REUTERS,
    PAPER_TABLE2,
    closest_to_paper,
    load_per_seed,
    load_trajectory,
    summarize_arms,
    summarize_trajectory,
)

PAPER = {"view1": (0.76, 0.60), "view2": (0.65, 0.51), "fused": (0.78, 0.61)}


def _row(seed, fused, view1=None, view2=(0.4, 0.1)):
    view1 = view1 or fused
    return {
        "seed": seed,
        "fused_acc": fused[0],
        "fused_nmi": fused[1],
        "view1_acc": view1[0],
        "view1_nmi": view1[1],
        "view2_acc": view2[0],
        "view2_nmi": view2[1],
    }


def test_load_per_seed_labels_arms_and_drops_reruns(tmp_path):
    no_arm = tmp_path / "a.csv"
    pd.DataFrame([_row(42, (0.75, 0.58)), _row(43, (0.79, 0.62))]).to_csv(
        no_arm, index=False
    )
    with_arm = tmp_path / "b.csv"
    pd.DataFrame(
        [
            {"arm": "run_a", **_row(43, (0.10, 0.10))},
            {"arm": "full_batch", **_row(43, (0.77, 0.60))},
        ]
    ).to_csv(with_arm, index=False)

    pooled, repeated = load_per_seed([("run_a", no_arm), ("ignored", with_arm)])

    assert repeated == 1
    assert list(zip(pooled["arm"], pooled["seed"], strict=True)) == [
        ("full_batch", 43),
        ("run_a", 42),
        ("run_a", 43),
    ]
    rerun = pooled[(pooled["arm"] == "run_a") & (pooled["seed"] == 43)]
    assert rerun["fused_acc"].item() == 0.79  # first occurrence kept


def test_load_per_seed_rejects_missing_metric_columns(tmp_path):
    path = tmp_path / "bad.csv"
    pd.DataFrame([{"seed": 1, "fused_acc": 0.5}]).to_csv(path, index=False)

    with pytest.raises(ValueError, match="lacks columns"):
        load_per_seed([("x", path)])


def test_summarize_arms_counts_seeds_reaching_paper_rows():
    pooled = pd.DataFrame(
        [
            {"arm": "a", **_row(1, (0.79, 0.62))},  # reaches both
            {"arm": "a", **_row(2, (0.80, 0.55))},  # ACC only
            {"arm": "a", **_row(3, (0.70, 0.62), view1=(0.70, 0.50))},  # NMI only
        ]
    )

    summary = summarize_arms(pooled, PAPER).set_index("row")

    fused = summary.loc["fused"]
    assert (fused["seeds"], fused["seeds_reaching_acc"]) == (3, 2)
    assert (fused["seeds_reaching_nmi"], fused["seeds_reaching_both"]) == (2, 1)
    assert fused["fused_equals_view1"] == 2
    assert fused["acc_max"] == 0.80
    assert summary.loc["view2", "seeds_reaching_both"] == 0
    assert set(METRICS) <= set(pooled.columns)


def test_closest_to_paper_ranks_by_worst_metric_shortfall():
    pooled = pd.DataFrame(
        [
            {"arm": "a", **_row(1, (0.80, 0.55))},  # shortfall 0.06 (NMI)
            {"arm": "a", **_row(2, (0.77, 0.615))},  # shortfall 0.01 (ACC)
            {"arm": "a", **_row(3, (0.79, 0.62))},  # reaches both: 0
        ]
    )

    closest = closest_to_paper(pooled, paper=PAPER, top=2)

    assert closest["seed"].tolist() == [3, 2]
    assert closest["shortfall"].tolist() == pytest.approx([0.0, 0.01])


def test_trajectory_summary_finds_checkpoints_reaching_both(tmp_path):
    path = tmp_path / "trajectory_checkpoints.csv"
    pd.DataFrame(
        [
            {"arm": "a", "seed": 1, "step": 0, "fused_acc": 0.75, "fused_nmi": 0.60},
            {"arm": "a", "seed": 1, "step": 10, "fused_acc": 0.79, "fused_nmi": 0.62},
            {"arm": "a", "seed": 2, "step": 0, "fused_acc": 0.80, "fused_nmi": 0.50},
        ]
    ).to_csv(path, index=False)

    summary = summarize_trajectory(load_trajectory([path]), PAPER).set_index("seed")

    assert summary.loc[1, "checkpoints"] == 2
    assert summary.loc[1, "checkpoints_reaching_both"] == 1
    assert summary.loc[2, "checkpoints_reaching_both"] == 0
    assert summary.loc[2, "best_fused_acc"] == 0.80
    assert load_trajectory([]).empty


def test_paper_table2_holds_every_dataset_with_all_three_rows():
    assert set(PAPER_TABLE2) == {"REUTERS", "RCV1", "20NEWS"}
    for rows in PAPER_TABLE2.values():
        assert set(rows) == {"view1", "view2", "fused"}
    assert PAPER_TABLE2["REUTERS"] == PAPER_REUTERS
