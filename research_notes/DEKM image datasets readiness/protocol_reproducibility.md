# DEKM image datasets (MNIST, USPS, COIL20, FRGC): protocol and reproducibility

Note: WebFetch returns small-model summaries of pages, not raw text. Code details marked "quoted" came from verbatim-quote requests; others are paraphrase and should be treated as lightly verified. Nothing was executed.

## Does the paper state pretrain epochs, batch size, update interval, stopping rule, learning rate, number of runs, and averaging?

### Takeaway
The paper states optimizer/lr, stopping rule (0.1%), embedding dim, and "3 runs averaged". It does NOT state pretrain epochs, batch size or update interval; those come only from the repo (200 / 256 / 40).

### Cited Findings
- Image pixels scaled to [0,1]; COIL-20 = 1,440 images resized to 28x28; FRGC = 2,462 images, 20 subjects, cropped and resized to 28x28 in the text — [arXiv HTML](https://arxiv.org/html/2109.15149v1)
- Conv encoder 32/64/128 channels, kernels 5,5,3, stride 2, then dense embedding layer; decoder mirrored; ReLU; embedding size = number of clusters for image data (10 for text) — [arXiv HTML](https://arxiv.org/html/2109.15149v1)
- Xavier init, Adam lr 0.001, beta1 0.9, beta2 0.999 — [arXiv HTML](https://arxiv.org/html/2109.15149v1)
- Stop when fewer than 0.1% of samples change assignment between consecutive iterations; Algorithm 1 has a max iteration count whose value is not given — [arXiv HTML](https://arxiv.org/html/2109.15149v1)
- "DEKM was run three times per dataset, and the average is reported" (P100 GPU) — [arXiv HTML](https://arxiv.org/html/2109.15149v1)
- Pretraining epochs, minibatch size, update interval: not specified on the fetched page — [arXiv HTML](https://arxiv.org/html/2109.15149v1)
- Paper table (ACC/NMI %): MNIST 95.75/91.06, USPS 79.75/82.23, COIL-20 69.03/80.06, FRGC 38.59/50.78; DEKM_F (full-batch) 94.23/90.54, 78.87/80.51, 72.62/81.97, 37.29/49.32 — [arXiv HTML](https://arxiv.org/html/2109.15149v1)
- Paper internal inconsistency: Table II lists FRGC as 32x32x3 while text says 28x28 — [arXiv HTML](https://arxiv.org/html/2109.15149v1)
- Repo values (quoted): pretrain_epochs=200, pretrain_batch_size=256, batch_size=256, update_interval=40, kmeans_n_init=100 initially, loop `range(int(140*100))`; optimizer `'adam'` (defaults) for pretrain, `tf.keras.optimizers.Adam()` for clustering — [DEKM.py raw](https://raw.githubusercontent.com/spdj2271/DEKM/main/DEKM.py)
- Pretraining uses `tf.data.Dataset.from_tensor_slices((x, x)).shuffle(8000).batch(256)` — [DEKM.py raw](https://raw.githubusercontent.com/spdj2271/DEKM/main/DEKM.py)
- KMeans n_init adaptive: starts 100, then set to int(n_iter_*2) (from non-verbatim rewrite; moderately verified) — [DEKM.py raw](https://raw.githubusercontent.com/spdj2271/DEKM/main/DEKM.py)

### Inferences
- The local settings (200 epochs, batch 256, interval 40, Adam default, adaptive n_init) match the repo exactly. Adam default lr in Keras is 0.001, which matches the paper.

### Gaps
- Paper PDF not read; the HTML summary could have missed an appendix sentence about epochs/batch.

## What does the official DEKM.py do differently from the paper?

### Takeaway
Three material differences: stop threshold 0.5% (paper 0.1%), embedding dim fixed to 10 for ALL datasets (paper says = number of clusters, so 20 for COIL20/FRGC), and a random per-run data shuffle without seed. Our local copy using dim = n_clusters follows the paper text, not the code.

### Cited Findings
- Stop condition (quoted): `if n_change_assignment <= len(x) * 0.005:` i.e. 0.5% — [DEKM.py raw](https://raw.githubusercontent.com/spdj2271/DEKM/main/DEKM.py)
- Owner confirms code uses a different threshold, says "Both 0.5% and 0.1% result in comparable clustering performance", used one threshold for all datasets, and that the 14,000 iteration cap is a DEC-style default; experiments halt via the stop rule — [Issue #5](https://github.com/spdj2271/DEKM/issues/5)
- `hidden_units = 10` set in main block for every dataset (quoted); n_clusters = 20 for COIL20 and FRGC; encoder filters `[32,64,128,hidden_units]` — [DEKM.py raw](https://raw.githubusercontent.com/spdj2271/DEKM/main/DEKM.py). This contradicts paper's "embedding size equals number of clusters" for image data — [arXiv HTML](https://arxiv.org/html/2109.15149v1)
- Input shapes in code: MNIST 28x28x1, USPS 16x16x1, COIL20 28x28x1, FRGC 32x32x3 (quoted) — [DEKM.py raw](https://raw.githubusercontent.com/spdj2271/DEKM/main/DEKM.py)
- `tf.divide` L2 normalisation line is commented out (quoted) — [DEKM.py raw](https://raw.githubusercontent.com/spdj2271/DEKM/main/DEKM.py)
- No seed lines in DEKM.py (quoted answer: no np.random.seed or tf.random.set_seed) — [DEKM.py raw](https://raw.githubusercontent.com/spdj2271/DEKM/main/DEKM.py)
- utils.py get_xy (partly quoted, summarized): MNIST train+test concatenated, /255, channel axis; USPS h5 train+test concatenated, reshaped 16x16, NO /255 reported; COIL20: swapaxes(1,2), expand dims, `tf.image.resize(x,[28,28])`, /255, label 20 -> 0; FRGC: `np.swapaxes(data,1,3)`, /255, labels remapped via np.unique — [utils.py raw](https://raw.githubusercontent.com/spdj2271/DEKM/main/utils.py)
- Shuffling: get_xy shuffles all data with `shuffle_seed = int(np.random.randint(100))` when none given (seed 0 also triggers random draw), via `tf.random.shuffle(idx, seed=shuffle_seed)`; applied to x and y — [utils.py raw](https://raw.githubusercontent.com/spdj2271/DEKM/main/utils.py)
- Clustering phase minibatches are taken sequentially (`index_array[index*batch ...]`) from the already shuffled x, with no per-epoch reshuffle (from rewrite; lower confidence) — [DEKM.py raw](https://raw.githubusercontent.com/spdj2271/DEKM/main/DEKM.py)
- Kernel initializer in code appears as 'uniform' for conv layers rather than Xavier (from non-verbatim rewrite; UNVERIFIED) — [DEKM.py raw](https://raw.githubusercontent.com/spdj2271/DEKM/main/DEKM.py)

### Inferences
- Because the author did not fix the seed and the shuffle seed is random in 0-99, run-to-run variance includes data order, init, and KMeans randomness.
- For USPS, missing /255 (if correct) means pixel range as stored in USPS.h5 (commonly already [0,1]); check our local data range. UNVERIFIED.
- Embedding dim 10 vs 20 for COIL20/FRGC: the numbers in the repo README may have been produced with dim 10; if we use dim 20 we follow the paper but not the code.

### Gaps
- Did not read the exact kernel initializer or the full utils.py verbatim; recheck raw files before relying on these.

## Are reported numbers averages or best of N? Known reproducibility issues?

### Takeaway
Averages of three runs, per both paper and README. No seeds provided; the two open issues do not report failed reproduction of numbers.

### Cited Findings
- README states results are "average of three runs": MNIST 95.75/91.06, USPS 79.75/82.23, COIL-20 69.03/80.06, FRGC 38.59/50.78 — [GitHub README](https://github.com/spdj2271/DEKM)
- Paper says the same (three runs, average) — [arXiv HTML](https://arxiv.org/html/2109.15149v1)
- Only 2 open issues were visible (#5, #9), no closed issues shown; neither reports a seed or number-mismatch problem — [Issues list](https://github.com/spdj2271/DEKM/issues)
- Issue #9 (USPS): user hit an error and fixed it by deleting `tape.watch(model.trainable_variables)`; owner replied "Yes, you can remove that line." Error text was only in a screenshot, not read — [Issue #9](https://github.com/spdj2271/DEKM/issues/9)
- Issue #5: user's own 30k-text dataset did not converge below the 0.1% threshold, taking ~3 hours — [Issue #5](https://github.com/spdj2271/DEKM/issues/5)

### Inferences
- A faithful comparison should report mean over >=3 runs (not best), ideally with stds; the paper gives no std.

### Gaps
- No std/variance in paper; no independent reproduction found (not searched beyond the repo; a PyTorch port by shyhyawJou is mentioned in the README but was not examined).

## TensorFlow/Keras version and modern TF 2.16+/Keras 3 problems

### Takeaway
Repo targets TF 2.4.1 (tf.keras 2). Under Keras 3 the `.h5` weight filenames used by the repo will fail on `save_weights`; rename to `.weights.h5`.

### Cited Findings
- README requirements: TensorFlow 2.4.1, scikit-learn 0.23.2, NumPy 1.19.5, SciPy 1.2.1; no Keras version listed — [GitHub README](https://github.com/spdj2271/DEKM)
- Repo saves/loads `weight_base_{ds}.h5` and `weight_final_l2_{ds}.h5` (quoted) — [DEKM.py raw](https://raw.githubusercontent.com/spdj2271/DEKM/main/DEKM.py)
- Keras 3 `save_weights` requires the path to end with `.weights.h5`; `load_weights` accepts `.weights.h5` or legacy `.h5` — [Keras docs](https://keras.io/api/models/model_saving_apis/weights_saving_and_loading); [keras issue 18467](https://www.github.com/keras-team/keras/issues/18467)
- `tf.divide` line is commented out in the repo, so it is not a runtime concern — [DEKM.py raw](https://raw.githubusercontent.com/spdj2271/DEKM/main/DEKM.py)
- `tape.watch(model.trainable_variables)` removal needed in at least one user's environment — [Issue #9](https://github.com/spdj2271/DEKM/issues/9)

### Inferences
- The model outputs a concatenated tensor `[embed, recon]`, which is fine in Keras 3. Custom loss `loss_train_base` slicing is likely fine, but is UNVERIFIED on TF 2.16+.
- The `optimizer.apply_gradients(zip(grads, model.trainable_variables))` pattern works in Keras 3 optimizers; UNVERIFIED.

### Gaps
- No search found a specific report of DEKM on TF 2.16+/Keras 3; nothing was run.

## Overall judgement for the local DEKM.py

- Matches repo: 200 pretrain epochs, batch 256, interval 40, Adam default, adaptive KMeans n_init.
- Differs from repo: stop threshold (we use 0.1% = paper; repo 0.5%, owner says comparable), embedding dim = n_clusters (paper; repo uses 10 always). Dim for COIL20/FRGC is the main ambiguity to flag; consider running both or documenting.
- To be fair to the paper: report mean over 3 runs; do not seed-select. Check preprocessing parity (USPS /255, COIL20 swapaxes+resize 28, FRGC swapaxes(1,3) at 32x32x3 per code).
