"""Tests for the image MvDEC (convolutional View1 + U-Net View2)."""

import importlib
import sys
from pathlib import Path

import numpy as np
import pytest

from pipeline.study_data import load_dekm_study_bundle

tf = pytest.importorskip("tensorflow")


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


@pytest.mark.parametrize("name", ["MNIST", "USPS", "COIL20", "FRGC"])
def test_dense_views_share_the_output_layout_on_every_dataset(mvdec_image, name):
    shape, n_clusters = mvdec_image.IMAGE_DATASETS[name]
    x = np.zeros((2, *shape), dtype=np.float32)
    expected = (2, n_clusters + int(np.prod(shape)))
    build_view1, build_view2 = mvdec_image.ARCHITECTURES["dense"]

    assert build_view1(shape, n_clusters)(x).shape == expected
    assert build_view2(shape, n_clusters)(x).shape == expected


def test_view2_dense_has_a_skip_from_each_encoder_layer(mvdec_image):
    model = mvdec_image.view2_dense_unet((8, 8, 1), 3)

    concatenations = [
        layer for layer in model.layers if layer.__class__.__name__ == "Concatenate"
    ]

    assert len(concatenations) == len(mvdec_image.DENSE_WIDTHS) + 1  # + output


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


def _blobs(n_classes=3, per_class=20, size=8):
    rng = np.random.default_rng(0)
    centers = rng.uniform(0, 1, size=(n_classes, size, size, 1))
    labels = np.repeat(np.arange(n_classes), per_class)
    noise = rng.normal(0, 0.05, size=(len(labels), size, size, 1))
    return (centers[labels] + noise).astype(np.float32), labels


def test_reconstruction_loss_is_the_per_sample_mean_squared_error(mvdec_image):
    x_true = np.arange(8, dtype=np.float32).reshape(2, 2, 2, 1)
    view_output = np.concatenate(
        [np.full((2, 3), 9.0, np.float32), x_true.reshape(2, 4) + 1.0], axis=1
    )

    loss = mvdec_image.reconstruction_loss(x_true, view_output, 3).numpy()

    np.testing.assert_allclose(loss, [1.0, 1.0])


def test_within_scatter_sums_the_scatter_of_every_cluster(mvdec_image):
    h = np.array([[0, 0], [2, 0], [10, 0], [10, 2]], dtype=float)
    centers = np.array([[1, 0], [10, 1]], dtype=float)

    scatter = mvdec_image.within_scatter(h, centers, np.array([0, 0, 1, 1]))

    np.testing.assert_allclose(scatter, [[2, 0], [0, 2]])


def _refine(mvdec_image, tolerance, max_steps=4):
    x, labels = _blobs()
    model1 = mvdec_image.view1_conv(x.shape[1:], 3)
    model2 = mvdec_image.view2_unet(x.shape[1:], 3)
    before = [w.copy() for w in model1.get_weights() + model2.get_weights()]
    result = mvdec_image.refine(
        model1, model2, x, labels, 3, 3, 0, max_steps, 2, 16, tolerance=tolerance
    )
    after = model1.get_weights() + model2.get_weights()
    changed = [not np.array_equal(a, b) for a, b in zip(before, after, strict=True)]
    return result, changed, len(model1.get_weights())


def test_refine_trains_both_views_until_the_step_budget_ends(mvdec_image):
    result, changed, n_view1 = _refine(mvdec_image, tolerance=-1.0)

    assert result == ("max_steps_reached", 4)
    assert any(changed[:n_view1])
    assert any(changed[n_view1:])


def test_refine_stops_before_training_once_assignments_are_stable(mvdec_image):
    result, changed, _ = _refine(mvdec_image, tolerance=1.0)

    assert result == ("converged_assignment", 0)
    assert not any(changed)


def test_run_mvdec_returns_latents_and_metrics_for_each_view(mvdec_image):
    x, labels = _blobs()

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


@pytest.mark.parametrize("arch", ["dense", "dense_fig2", "conv_fig2"])
def test_run_mvdec_supports_every_architecture(mvdec_image, arch):
    x, labels = _blobs()

    result = mvdec_image.run_mvdec(
        x,
        labels,
        3,
        seed=0,
        pretrain_epochs=1,
        max_steps=2,
        update_interval=2,
        batch_size=16,
        arch=arch,
    )

    assert result["h_fused"].shape == (60, 3)
    assert all(np.isfinite(value) for value in result["metrics"].values())


def _run_main(mvdec_image, monkeypatch, *args):
    argv = ["MVDEC.py", "COIL20", "--dataset-root", "unused", *args]
    monkeypatch.setattr(sys, "argv", argv)
    mvdec_image.main()


def test_main_exports_a_bundle_on_the_rows_the_seeded_shuffle_gives(
    mvdec_image, monkeypatch, tmp_path
):

    base_x, base_y = _blobs(n_classes=20, per_class=2, size=28)

    def seeded_get_xy(ds_name, dir_path, shuffle_seed):
        # Like utils.get_xy: the permutation depends on the global seed too.
        order = tf.random.shuffle(np.arange(len(base_x)), seed=shuffle_seed).numpy()
        return base_x[order], base_y[order]

    monkeypatch.setattr(mvdec_image, "get_xy", seeded_get_xy)
    _run_main(
        mvdec_image, monkeypatch, "--seed", "42", "--runs", "1",
        "--export-dir", str(tmp_path), "--pretrain-epochs", "1", "--max-windows", "1",
    )  # fmt: skip

    tf.keras.utils.set_random_seed(42)
    expected = tf.random.shuffle(np.arange(len(base_x)), seed=42).numpy()
    data = load_dekm_study_bundle(tmp_path / "dekm_coil20__seed-42.npz", n_rows=40)
    assert data.labels.tolist() == base_y[expected].tolist()
    assert data.name == "dekm_coil20"
    assert data.n_clusters == 20
    assert data.numeric.shape == (40, 20)
    with np.load(tmp_path / "mvdec_coil20__seed-42__views.npz") as views:
        assert set(views.files) == {"h_view1", "h_view2", "h_fused"}


@pytest.mark.parametrize(
    ("extra", "max_steps"), [([], 60 * 40), (["--max-windows", "5"], 5 * 40)]
)
def test_main_caps_refinement_at_the_requested_windows(
    mvdec_image, monkeypatch, tmp_path, extra, max_steps
):
    x, labels = _blobs(n_classes=20, per_class=2, size=28)
    seen = {}

    def fake_run(x, y, n_clusters, seed, pretrain_epochs, max_steps, arch):
        seen["max_steps"] = max_steps
        embedding = np.zeros((len(x), n_clusters), np.float32)
        return {
            "h_view1": embedding, "h_view2": embedding, "h_fused": embedding,
            "metrics": {"fused_acc": 0.0}, "stop_reason": "max_steps_reached",
            "steps": max_steps,
        }  # fmt: skip

    monkeypatch.setattr(mvdec_image, "get_xy", lambda *a, **k: (x, labels))
    monkeypatch.setattr(mvdec_image, "run_mvdec", fake_run)
    _run_main(
        mvdec_image, monkeypatch, "--seed", "42", "--runs", "1",
        "--export-dir", str(tmp_path), *extra,
    )  # fmt: skip

    assert seen["max_steps"] == max_steps


def test_main_adds_the_channel_axis_to_usps_images(mvdec_image, monkeypatch, tmp_path):
    rng = np.random.default_rng(0)
    x = rng.uniform(size=(20, 16, 16)).astype(np.float32)  # as utils.get_xy gives
    labels = np.arange(20) % 10
    monkeypatch.setattr(mvdec_image, "get_xy", lambda *a, **k: (x, labels))
    monkeypatch.setattr(
        sys,
        "argv",
        ["MVDEC.py", "USPS", "--seed", "1", "--runs", "1", "--export-dir",
         str(tmp_path), "--pretrain-epochs", "1", "--max-windows", "1"],
    )  # fmt: skip

    mvdec_image.main()

    data = load_dekm_study_bundle(tmp_path / "dekm_usps__seed-1.npz", n_rows=20)
    assert data.numeric.shape == (20, 10)


@pytest.mark.parametrize("name", ["MNIST", "USPS", "COIL20", "FRGC"])
def test_fig2_view2_is_one_joint_head_over_four_skips(mvdec_image, name):
    shape, n_clusters = mvdec_image.IMAGE_DATASETS[name]
    model = mvdec_image.view2_dense_fig2(shape, n_clusters)
    x = np.zeros((2, *shape), dtype=np.float32)

    skips = [
        layer for layer in model.layers if layer.__class__.__name__ == "Concatenate"
    ]
    assert model(x).shape == (2, n_clusters + int(np.prod(shape)))
    assert len(skips) == 4
    assert model.layers[-1].name == "view2_joint_head"
    widths = [
        layer.units for layer in model.layers if layer.__class__.__name__ == "Dense"
    ]
    assert max(widths[:-1]) == 1024  # 16 * 64 at the bottleneck
    assert widths[:8] == [64, 64, 128, 128, 256, 256, 512, 512]


@pytest.mark.parametrize("name", ["MNIST", "USPS", "COIL20", "FRGC"])
def test_conv_fig2_view2_uses_fig2_widths_and_four_skips(mvdec_image, name):
    shape, n_clusters = mvdec_image.IMAGE_DATASETS[name]
    model = mvdec_image.view2_conv_fig2(shape, n_clusters)
    x = np.zeros((2, *shape), dtype=np.float32)

    skips = [
        layer
        for layer in model.layers
        if layer.__class__.__name__ == "Concatenate" and len(layer.input) == 2
    ]
    conv_widths = [
        layer.filters for layer in model.layers if layer.__class__.__name__ == "Conv2D"
    ]
    assert model(x).shape == (2, n_clusters + int(np.prod(shape)))
    assert len(skips) == 4 + 1  # four U-Net skips and the output layout
    assert conv_widths[:8] == [64, 64, 128, 128, 256, 256, 512, 512]
    assert 1024 in conv_widths


def test_conv_fig2_rejects_non_square_images(mvdec_image):
    with pytest.raises(ValueError, match="square"):
        mvdec_image.view2_conv_fig2((8, 12, 1), 3)
