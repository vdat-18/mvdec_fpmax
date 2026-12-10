"""Tests for the image MvDEC (convolutional View1 + U-Net View2)."""

import importlib
from pathlib import Path

import numpy as np
import pytest

from pipeline.study_data import load_dekm_study_bundle


@pytest.fixture
def mvdec_image(monkeypatch):
    pytest.importorskip("tensorflow")
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "src" / "representation_learning")
    )
    return importlib.import_module("MVDEC")


@pytest.mark.parametrize("name", ["MNIST", "USPS", "COIL20", "FRGC"])
def test_both_views_share_the_output_layout_on_every_dataset(mvdec_image, name):
    shape, n_clusters = mvdec_image.IMAGE_DATASETS[name]
    x = np.zeros((2, *shape), dtype=np.float32)
    expected = (2, n_clusters + int(np.prod(shape)))

    assert mvdec_image.view1_conv(shape, n_clusters)(x).shape == expected
    assert mvdec_image.view2_unet(shape, n_clusters)(x).shape == expected


def test_view2_rejects_non_square_images(mvdec_image):
    with pytest.raises(ValueError, match="square"):
        mvdec_image.view2_unet((8, 12, 1), 3)


def test_count_assignment_changes_matches_labelings_up_to_renaming(mvdec_image):
    previous = np.array([0, 0, 1, 1, 2, 2])
    renamed = np.array([2, 2, 0, 0, 1, 1])
    moved = np.array([2, 2, 0, 1, 1, 1])

    assert mvdec_image.count_assignment_changes(previous, renamed, 3) == 0
    assert mvdec_image.count_assignment_changes(previous, moved, 3) == 1
    assert mvdec_image.count_assignment_changes(np.full(6, -1), renamed, 3) == 6


def test_run_mvdec_returns_latents_and_metrics_for_each_view(mvdec_image):
    rng = np.random.default_rng(0)
    centers = rng.uniform(0, 1, size=(3, 8, 8, 1))
    labels = np.repeat(np.arange(3), 20)
    x = (centers[labels] + rng.normal(0, 0.05, size=(60, 8, 8, 1))).astype(np.float32)

    result = mvdec_image.run_mvdec(
        x,
        labels,
        3,
        seed=0,
        pretrain_epochs=1,
        max_steps=6,
        update_interval=3,
        batch_size=16,
    )

    assert result["h_fused"].shape == (60, 3)
    np.testing.assert_allclose(
        result["h_fused"], (result["h_view1"] + result["h_view2"]) / 2, atol=1e-6
    )
    assert set(result["metrics"]) == {
        f"{view}_{score}"
        for view in ("view1", "view2", "fused")
        for score in ("acc", "nmi")
    }
    assert all(np.isfinite(value) for value in result["metrics"].values())
    assert result["stop_reason"] in {"converged_assignment", "max_steps_reached"}


def test_exported_bundle_loads_in_the_fpmax_study(mvdec_image, tmp_path):
    from utils import save_study_bundle

    x = np.random.default_rng(1).uniform(size=(6, 8, 8, 1)).astype(np.float32)
    labels = np.array([0, 0, 1, 1, 2, 2])
    path = tmp_path / "dekm_coil20__seed-42.npz"

    save_study_bundle(np.zeros((6, 3), np.float32), x, labels, "COIL20", 3, 42, path)

    data = load_dekm_study_bundle(path, n_rows=6)
    assert data.name == "dekm_coil20"
    assert data.n_clusters == 3
