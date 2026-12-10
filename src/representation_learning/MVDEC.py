"""MvDEC on the image datasets: DEKM conv View1 plus a conv U-Net View2.

The text datasets use MVDEC_dense.py. For images the MvDEC paper defines no
architecture, so this is an extension, not a reproduction. Two architectures:
``conv`` (View1 is the DEKM image autoencoder of ``DEKM.py``, View2 a conv U-Net
with skip connections) and ``dense`` (the text MvDEC networks on flattened
pixels: View1 a 500-500-2000 autoencoder, View2 its skip-connected U-Net). In both
the two latents are averaged (Eq. 4). Training follows the Run A recipe of
MVDEC_dense.py: both views are pretrained as autoencoders, then refined jointly
with L1 (reconstruction of both views) plus L4 (DEKM's greedy loss on the fused
latent). Refinement stops once under 0.1% of the samples change cluster, or after
MAX_REFINE_WINDOWS K-Means windows: without that cap the two-view model can fail to
converge and the latents shrink for thousands of steps (seen on 20NEWS). The
reported scores come from a fresh 100-restart K-Means on each view's latent.

Rows are shuffled per seed exactly as ``DEKM.py`` does, so each exported bundle
holds the same objects as the DEKM bundle of the same dataset and seed.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import tensorflow as tf
from MVDEC_dense import build_greedy_target, sorted_eig
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from tensorflow.keras import layers
from tensorflow.keras.models import Model
from utils import get_ACC_NMI, get_xy, save_study_bundle

# (image shape, number of clusters); the latent width equals the cluster count.
IMAGE_DATASETS = {
    "MNIST": ((28, 28, 1), 10),
    "USPS": ((16, 16, 1), 10),
    "COIL20": ((28, 28, 1), 20),
    "FRGC": ((32, 32, 3), 20),
}
GREEDY_INDEX = -1  # eigenvalues are sorted ascending: the last one is the largest
UPDATE_INTERVAL = 40  # steps per K-Means window, as DEKM.py on images
MAX_REFINE_WINDOWS = 60  # the cap used for 20NEWS, where DEKM alone stops near 60
KMEANS_N_INIT = 100
INIT = "glorot_uniform"


def view1_conv(image_shape, hidden_units):
    """DEKM's convolutional autoencoder; the output is [latent, flattened image]."""

    height = image_shape[0]
    filters = [32, 64, 128]
    pad3 = "same" if height % 8 == 0 else "valid"
    side = height // 8
    inputs = layers.Input(shape=image_shape)
    x = layers.Conv2D(
        filters[0],
        5,
        strides=2,
        padding="same",
        activation="relu",
        kernel_initializer=INIT,
    )(inputs)
    x = layers.Conv2D(
        filters[1],
        5,
        strides=2,
        padding="same",
        activation="relu",
        kernel_initializer=INIT,
    )(x)
    x = layers.Conv2D(
        filters[2],
        3,
        strides=2,
        padding=pad3,
        activation="relu",
        kernel_initializer=INIT,
    )(x)
    h = layers.Dense(hidden_units, kernel_initializer=INIT, name="view1_latent")(
        layers.Flatten()(x)
    )
    x = layers.Dense(
        filters[2] * side * side, activation="relu", kernel_initializer=INIT
    )(h)
    x = layers.Reshape((side, side, filters[2]))(x)
    x = layers.Conv2DTranspose(
        filters[1],
        3,
        strides=2,
        padding=pad3,
        activation="relu",
        kernel_initializer=INIT,
    )(x)
    x = layers.Conv2DTranspose(
        filters[0],
        5,
        strides=2,
        padding="same",
        activation="relu",
        kernel_initializer=INIT,
    )(x)
    x = layers.Conv2DTranspose(
        image_shape[2], 5, strides=2, padding="same", kernel_initializer=INIT
    )(x)
    return Model(inputs, layers.Concatenate()([h, layers.Flatten()(x)]))


def view2_unet(image_shape, hidden_units, base_filters=16):
    """U-Net with three skips and a dense latent at the bottleneck; same output layout.

    The image is zero-padded to a multiple of 8 so every skip lines up, and the
    reconstruction is cropped back.
    """

    height, width, channels = image_shape
    if height != width:
        raise ValueError("view2_unet needs square images.")
    padded = -(-height // 8) * 8
    before = (padded - height) // 2
    padding = ((before, padded - height - before),) * 2
    b = base_filters

    def conv(units, strides=1):
        return layers.Conv2D(
            units,
            3,
            strides=strides,
            padding="same",
            activation="relu",
            kernel_initializer=INIT,
        )

    def up(units):
        return layers.Conv2DTranspose(
            units,
            3,
            strides=2,
            padding="same",
            activation="relu",
            kernel_initializer=INIT,
        )

    inputs = layers.Input(shape=image_shape)
    x = layers.ZeroPadding2D(padding)(inputs) if padded != height else inputs
    e1 = conv(b)(x)
    e2 = conv(2 * b, 2)(e1)
    e3 = conv(4 * b, 2)(e2)
    e4 = conv(8 * b, 2)(e3)
    h = layers.Dense(hidden_units, kernel_initializer=INIT, name="view2_latent")(
        layers.Flatten()(e4)
    )
    side = padded // 8
    x = layers.Dense(side * side * 8 * b, activation="relu", kernel_initializer=INIT)(h)
    x = layers.Reshape((side, side, 8 * b))(x)
    x = layers.Concatenate()([up(4 * b)(x), e3])
    x = layers.Concatenate()([up(2 * b)(x), e2])
    x = layers.Concatenate()([up(b)(x), e1])
    y = layers.Conv2D(channels, 3, padding="same", kernel_initializer=INIT)(conv(b)(x))
    if padded != height:
        y = layers.Cropping2D(padding)(y)
    return Model(inputs, layers.Concatenate()([h, layers.Flatten()(y)]))


DENSE_WIDTHS = (500, 500, 2000)  # DEKM_dense / MvDEC text widths


def view1_dense(image_shape, hidden_units):
    """DEKM_dense autoencoder on flattened pixels; output is [latent, pixels]."""

    n_pixels = int(np.prod(image_shape))
    inputs = layers.Input(shape=image_shape)
    x = layers.Flatten()(inputs)
    for width in DENSE_WIDTHS:
        x = layers.Dense(width, activation="relu", kernel_initializer=INIT)(x)
    h = layers.Dense(hidden_units, kernel_initializer=INIT, name="view1_latent")(x)
    x = h
    for width in reversed(DENSE_WIDTHS):
        x = layers.Dense(width, activation="relu", kernel_initializer=INIT)(x)
    y = layers.Dense(n_pixels, kernel_initializer=INIT)(x)
    return Model(inputs, layers.Concatenate()([h, y]))


def view2_dense_unet(image_shape, hidden_units):
    """The text View2: the same widths with a skip from each encoder layer."""

    n_pixels = int(np.prod(image_shape))
    inputs = layers.Input(shape=image_shape)
    x = layers.Flatten()(inputs)
    skips = []
    for width in DENSE_WIDTHS:
        x = layers.Dense(width, activation="relu", kernel_initializer=INIT)(x)
        skips.append(x)
    h = layers.Dense(hidden_units, kernel_initializer=INIT, name="view2_latent")(x)
    x = h
    for width, skip in zip(reversed(DENSE_WIDTHS), reversed(skips), strict=True):
        x = layers.Dense(width, activation="relu", kernel_initializer=INIT)(x)
        x = layers.Concatenate()([x, skip])
    y = layers.Dense(n_pixels, kernel_initializer=INIT)(x)
    return Model(inputs, layers.Concatenate()([h, y]))


def view2_dense_fig2(image_shape, hidden_units, base_units=64):
    """MvDEC Fig. 2 View2 on flattened pixels, as MVDEC_dense.py builds it.

    A dense U-Net 64-128-256-512-1024 with four skips that ends in one linear
    head of ``hidden_units + n_pixels`` outputs ([latent, pixels]).
    """

    n_pixels = int(np.prod(image_shape))
    b = base_units

    def dense(units):
        return layers.Dense(units, activation="relu", kernel_initializer=INIT)

    inputs = layers.Input(shape=image_shape)
    x = layers.Flatten()(inputs)
    skips = []
    for units in (b, 2 * b, 4 * b, 8 * b):
        x = dense(units)(dense(units)(x))
        skips.append(x)
    x = dense(8 * b)(dense(16 * b)(x))  # bottleneck, then the first decoder layer
    x = dense(4 * b)(x)
    x = layers.Concatenate()([x, skips[3]])
    x = dense(8 * b)(x)
    x = dense(4 * b)(x)
    x = dense(2 * b)(x)
    x = layers.Concatenate()([x, skips[2]])
    x = dense(4 * b)(x)
    x = dense(2 * b)(x)
    x = dense(b)(x)
    x = layers.Concatenate()([x, skips[1]])
    x = dense(2 * b)(x)
    x = dense(b)(x)
    x = dense(b // 2)(x)
    x = layers.Concatenate()([x, skips[0]])
    x = dense(b)(x)
    head = layers.Dense(
        hidden_units + n_pixels, kernel_initializer=INIT, name="view2_joint_head"
    )(x)
    return Model(inputs, head)


def view2_conv_fig2(image_shape, hidden_units, base_filters=64):
    """Fig. 2's widths as a conv U-Net: 64-128-256-512 with a 1024 bottleneck.

    Four levels of two convolutions each, four skips, and a joint head at full
    resolution: a dense latent and a 1x1-conv reconstruction, both read from the
    last feature map. The image is zero-padded to a multiple of 16 and cropped
    back. Fig. 2 itself is dense; this is its conv analogue for images.
    """

    height, width, channels = image_shape
    if height != width:
        raise ValueError("view2_conv_fig2 needs square images.")
    padded = -(-height // 16) * 16
    before = (padded - height) // 2
    padding = ((before, padded - height - before),) * 2
    b = base_filters

    def conv(units):
        return layers.Conv2D(
            units, 3, padding="same", activation="relu", kernel_initializer=INIT
        )

    inputs = layers.Input(shape=image_shape)
    x = layers.ZeroPadding2D(padding)(inputs) if padded != height else inputs
    skips = []
    for units in (b, 2 * b, 4 * b, 8 * b):
        x = conv(units)(conv(units)(x))
        skips.append(x)
        x = layers.MaxPooling2D(2)(x)
    x = conv(16 * b)(conv(16 * b)(x))
    for units, skip in zip((8 * b, 4 * b, 2 * b, b), reversed(skips), strict=True):
        x = layers.Conv2DTranspose(
            units, 2, strides=2, activation="relu", kernel_initializer=INIT
        )(x)
        x = conv(units)(conv(units)(layers.Concatenate()([x, skip])))
    h = layers.Dense(hidden_units, kernel_initializer=INIT, name="view2_latent")(
        layers.Flatten()(x)
    )
    y = layers.Conv2D(channels, 1, kernel_initializer=INIT)(x)
    if padded != height:
        y = layers.Cropping2D(padding)(y)
    return Model(inputs, layers.Concatenate()([h, layers.Flatten()(y)]))


ARCHITECTURES = {
    "conv": (view1_conv, view2_unet),
    "dense": (view1_dense, view2_dense_unet),
    "dense_fig2": (view1_dense, view2_dense_fig2),
    "conv_fig2": (view1_conv, view2_conv_fig2),
}


def reconstruction_loss(x_true, view_output, hidden_units):
    """Mean squared error per sample between the image and a view's reconstruction."""

    flat = tf.reshape(x_true, (tf.shape(x_true)[0], -1))
    return tf.keras.losses.mse(flat, view_output[:, hidden_units:])


def pretrain(model, x, hidden_units, epochs, batch_size, seed):
    """Fit one view as a plain autoencoder (DEKM's pretraining)."""

    model.compile(
        optimizer="adam", loss=lambda t, p: reconstruction_loss(t, p, hidden_units)
    )
    data = (
        tf.data.Dataset.from_tensor_slices((x, x))
        .shuffle(8000, seed=seed)
        .batch(batch_size)
    )
    model.fit(data, epochs=epochs, verbose=0)


def latent(model, x, hidden_units):
    return model.predict(x, batch_size=1024, verbose=0)[:, :hidden_units]


def count_assignment_changes(previous, current, n_clusters):
    """Samples whose cluster differs after matching the two labelings optimally."""

    if np.any(previous < 0):
        return len(current)
    overlap = np.zeros((n_clusters, n_clusters), dtype=np.int64)
    np.add.at(overlap, (current, previous), 1)
    rows, cols = linear_sum_assignment(-overlap)
    return int(len(current) - overlap[rows, cols].sum())


def within_scatter(h, centers, assignment):
    return sum(
        (h[assignment == i] - centers[i]).T @ (h[assignment == i] - centers[i])
        for i in range(len(centers))
    )


def refine(
    model1,
    model2,
    x,
    y,
    n_clusters,
    hidden_units,
    seed,
    max_steps,
    update_interval,
    batch_size,
    tolerance=0.001,
):
    """Jointly refine both views; returns the stop reason and the steps taken."""

    optimizer = tf.keras.optimizers.Adam()
    variables = model1.trainable_variables + model2.trainable_variables
    n_batches = -(-len(x) // batch_size)
    assignment = np.full(len(x), -1)
    n_init = KMEANS_N_INIT
    started = time.time()
    for step in range(max_steps):
        if step % update_interval == 0:
            h = (latent(model1, x, hidden_units) + latent(model2, x, hidden_units)) / 2
            kmeans = KMeans(n_clusters, n_init=n_init, random_state=seed).fit(h)
            n_init = max(1, int(kmeans.n_iter_ * 2))
            changed = count_assignment_changes(assignment, kmeans.labels_, n_clusters)
            assignment = kmeans.labels_
            _, basis = sorted_eig(
                within_scatter(h, kmeans.cluster_centers_, assignment)
            )
            h_vt, centers_vt = h @ basis, kmeans.cluster_centers_ @ basis
            acc, nmi = get_ACC_NMI(np.asarray(y), assignment)
            print(
                f"refine {step // update_interval}; acc:{acc:.4f}; nmi:{nmi:.4f}; "
                f"changed:{changed}/{len(x)}; elapsed:{time.time() - started:.0f}s",
                flush=True,
            )
        if changed <= len(x) * tolerance:
            return "converged_assignment", step
        start = (step % n_batches) * batch_size
        idx = np.arange(start, min(start + batch_size, len(x)))
        target = build_greedy_target(
            h_vt[idx], centers_vt, assignment[idx], GREEDY_INDEX
        )
        x_batch = tf.convert_to_tensor(x[idx])
        with tf.GradientTape() as tape:
            out1, out2 = model1(x_batch), model2(x_batch)
            h_pred = (out1[:, :hidden_units] + out2[:, :hidden_units]) / 2
            greedy = tf.keras.losses.mse(
                target, tf.matmul(h_pred, tf.convert_to_tensor(basis, tf.float32))
            )
            loss = (
                reconstruction_loss(x_batch, out1, hidden_units)
                + reconstruction_loss(x_batch, out2, hidden_units)
                + greedy
            )
        optimizer.apply_gradients(
            zip(tape.gradient(loss, variables), variables, strict=True)
        )
    return "max_steps_reached", max_steps


def evaluate(embedding, y, n_clusters, seed, n_init=KMEANS_N_INIT):
    labels = KMeans(n_clusters, n_init=n_init, random_state=seed).fit_predict(embedding)
    return get_ACC_NMI(np.asarray(y), labels)


def run_mvdec(
    x,
    y,
    n_clusters,
    seed,
    pretrain_epochs=200,
    max_steps=MAX_REFINE_WINDOWS * UPDATE_INTERVAL,
    update_interval=UPDATE_INTERVAL,
    batch_size=256,
    arch="conv",
):
    """Pretrain and refine both views on ``x``; returns latents, metrics, stop."""

    hidden_units = n_clusters
    tf.keras.utils.set_random_seed(seed)
    build_view1, build_view2 = ARCHITECTURES[arch]
    model1 = build_view1(x.shape[1:], hidden_units)
    model2 = build_view2(x.shape[1:], hidden_units)
    for model in (model1, model2):
        pretrain(model, x, hidden_units, pretrain_epochs, batch_size, seed)
    stop_reason, steps = refine(
        model1,
        model2,
        x,
        y,
        n_clusters,
        hidden_units,
        seed,
        max_steps,
        update_interval,
        batch_size,
    )
    h1, h2 = latent(model1, x, hidden_units), latent(model2, x, hidden_units)
    fused = (h1 + h2) / 2
    metrics = {}
    for name, embedding in (("view1", h1), ("view2", h2), ("fused", fused)):
        metrics[f"{name}_acc"], metrics[f"{name}_nmi"] = evaluate(
            embedding, y, n_clusters, seed
        )
    return {
        "h_view1": h1,
        "h_view2": h2,
        "h_fused": fused,
        "metrics": metrics,
        "stop_reason": stop_reason,
        "steps": steps,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ds_name", choices=tuple(IMAGE_DATASETS))
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--export-dir", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, default=Path("datasets"))
    parser.add_argument("--arch", choices=tuple(ARCHITECTURES), default="conv")
    parser.add_argument("--max-windows", type=int, default=MAX_REFINE_WINDOWS)
    parser.add_argument("--pretrain-epochs", type=int, default=200)
    args = parser.parse_args()
    shape, n_clusters = IMAGE_DATASETS[args.ds_name]
    args.export_dir.mkdir(parents=True, exist_ok=True)
    for run in range(args.runs):
        seed = args.seed + run
        started = time.time()
        # Seed before loading, as DEKM.py does: the row shuffle depends on the
        # global seed, and the bundle must hold the DEKM bundle's rows.
        tf.keras.utils.set_random_seed(seed)
        x, y = get_xy(args.ds_name, f"{args.dataset_root}/", shuffle_seed=seed)
        x = x.reshape(len(x), *shape)  # USPS comes without a channel axis
        result = run_mvdec(
            x,
            y,
            n_clusters,
            seed,
            args.pretrain_epochs,
            max_steps=args.max_windows * UPDATE_INTERVAL,
            arch=args.arch,
        )
        stem = f"mvdec_{args.ds_name.lower()}__seed-{seed}"
        save_study_bundle(
            result["h_fused"],
            x,
            y,
            args.ds_name,
            n_clusters,
            seed,
            args.export_dir / f"dekm_{args.ds_name.lower()}__seed-{seed}.npz",
        )
        np.savez_compressed(
            args.export_dir / f"{stem}__views.npz",
            h_view1=result["h_view1"],
            h_view2=result["h_view2"],
            h_fused=result["h_fused"],
        )
        line = "; ".join(
            f"{key}:{value:.4f}" for key, value in result["metrics"].items()
        )
        line = (
            f"run {run + 1}/{args.runs}; dataset:{args.ds_name}; arch:{args.arch}; "
            f"seed:{seed}; {line}; "
            f"stop:{result['stop_reason']}@{result['steps']}; "
            f"time:{time.time() - started:.0f}s"
        )
        print(line, flush=True)


if __name__ == "__main__":
    main()
