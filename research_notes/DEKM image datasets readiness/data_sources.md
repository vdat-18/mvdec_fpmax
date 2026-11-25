# DEKM image datasets: sources and h5 format

## What folder layout and h5 keys does DEKM expect?

### Takeaway
DEKM reads `datasets/<NAME>/<NAME>.h5` relative to the working directory. USPS uses `train/{data,target}` + `test/{data,target}`; COIL20 and FRGC use flat `data` + `labels`. MNIST comes from keras and needs no file. The README itself does not document h5 keys; they come from utils.py.

### Cited Findings
- README gives ONE link for all datasets, a shared Google Drive folder; no per-dataset links. Required tree under `datasets/` (next to DEKM.py, DEKM_dense.py, utils.py): `20NEWS/{train_data,train_label,test_data,test_label}.npz`, `COIL20/COIL20.h5`, `FRGC/FRGC.h5`, `RCV1/{test,validation}`, `REUTERS/{10k_feature,10k_target}.npy`, `USPS/USPS.h5`. MNIST is run as `python DEKM.py MNIST` and is not in the tree. — [DEKM README](https://github.com/spdj2271/DEKM)
- Drive folder: https://drive.google.com/drive/folders/1raiYP1joy8gtsHXYcW5EuNtECSPRu37v . Contains 6 subfolders (20NEWS, COIL20, FRGC, RCV1, REUTERS, USPS), all dated 1 Oct 2021. Sizes NOT shown by the page. — [Drive folder](https://drive.google.com/drive/folders/1raiYP1joy8gtsHXYcW5EuNtECSPRu37v)
- utils.py `get_xy`: path `'datasets/' + ds_name + '/'`; shuffled with a seed afterwards. — [utils.py](https://raw.githubusercontent.com/spdj2271/DEKM/main/utils.py)
  - MNIST: `keras mnist.load_data()`, train+test concatenated = 70,000, /255, shape (N,28,28,1). FASHION same with fashion_mnist.
  - USPS: `USPS.h5`, keys `train/data`, `train/target`, `test/data`, `test/target`, concatenated; reshaped (N,16,16), float32, no scaling.
  - COIL20: `COIL20.h5`, keys `data`, `labels`; squeeze, swap axes 1,2, float32 + channel axis, tf.image.resize to 28x28, /255; labels float32 with 20 -> 0.
  - FRGC: `FRGC.h5`, keys `data`, `labels`; swapaxes 1,3, /255; labels remapped to consecutive 0..K-1.

### Inferences
- The USPS layout (train/test groups, 16x16, unscaled; values presumably already in a scaled range) differs from the other two, so a USPS.h5 from a generic source must be re-packed into this exact schema.
- FRGC `swapaxes(1,3)` implies the stored array is N x C x H x W (NCHW), consistent with the JULE.torch NxCxHxW convention below; COIL20's `swap(1,2)` after squeeze implies N x W x H (or similar) layout. Exact dtype/range of stored arrays is not verified.

### Gaps
- Exact file names/sizes inside the Drive folder (page shows "—"); h5 internal shapes/dtypes not checked (would require downloading).

## Where do the files come from originally?

### Takeaway
The only confirmed home of the exact files is the DEKM authors' Drive folder. Upstream raw sources: USPS from RWTH Aachen (Keysers) .jf files; COIL-20 and FRGC subset from JULE (Yang et al. 2016), whose repo ships ready-made h5 files in a different schema. No other repo (DCEC, DEPICT, IDEC, DAC) was found distributing `COIL20.h5` / `FRGC.h5` in DEKM's schema.

### Cited Findings
- DCEC README: USPS obtained via `cd data/usps; bash ./download_usps.sh`; script downloads `usps_train.jf.gz` and `usps_test.jf.gz` from `http://www-i6.informatik.rwth-aachen.de/~keysers/` (raw text format, not h5). DCEC `data/` contains only `usps`; COIL20 acquisition is not described. — [DCEC](https://github.com/XifengGuo/DCEC), [download_usps.sh](https://raw.githubusercontent.com/XifengGuo/DCEC/master/data/usps/download_usps.sh), [contents](https://api.github.com/repos/XifengGuo/DCEC/contents/data)
- JULE.torch repo includes datasets COIL-20, USPS, MNIST-test, CMU-PIE, FRGC, UMist in its `datasets/` folder as `datasets/<name>/data4torch.h5`, NxCxHxW layout. FRGC/data4torch.h5 = 30,270,328 bytes (about 28.9 MiB). Other sizes not retrieved. — [JULE.torch](https://github.com/jwyang/JULE.torch), [API listing](https://api.github.com/repos/jwyang/JULE.torch/contents/datasets/FRGC)
- JULE paper's FRGC link (footnote): http://www3.nd.edu/~cvrl/CVRL/Data_Sets.html ; authors randomly chose 20 subjects, cropped faces, resized to 32x32. — [JULE ar5iv](https://ar5iv.labs.arxiv.org/html/1604.03628)
- DEPICT repo: loader reads `<dataset_path>/data.h5` with keys `data` and `labels`, scaled (X-127.5)/127.5; no download links in README/functions.py. — [DEPICT functions.py](https://raw.githubusercontent.com/herandy/DEPICT/master/functions.py), [DEPICT](https://github.com/herandy/DEPICT)
- Elie Jalbout's Clustering-with-Deep-learning: only MNIST and COIL20 (128x128, 1,440), no download links. — [repo](https://github.com/elieJalbout/Clustering-with-Deep-learning)

### Inferences
- DEKM's `data`/`labels` flat schema resembles DEPICT's `data.h5` schema (and JULE's data4torch.h5 probably has the same keys, unverified), so DEKM's FRGC.h5 / COIL20.h5 were likely derived from the JULE/DEPICT data. This lineage is a guess.
- Fallback path if Drive is unavailable: take FRGC (and COIL-20) `data4torch.h5` from JULE.torch (small, in-repo, git raw download) and inspect keys, then re-save to `FRGC.h5` with keys `data`,`labels` matching what utils.py expects (needs verification of layout: DEKM expects NCHW before swapaxes(1,3)).
- USPS fallback: build USPS.h5 from the Keysers .jf files (or the ~9,298-image official USPS set) into `train/` and `test/` groups.

### Gaps
- No Hugging Face / Kaggle copy of these exact h5 files found (searches returned nothing relevant). Searches for "FRGC.h5" found nothing. Original DAC (Chang et al.) and IDEC data sources not checked.
- Raw HDF5 keys of JULE.torch files not verified.

## Do sample counts match (FRGC 2,462 / COIL-20 1,440 / USPS 9,298)?

### Takeaway
DEKM paper states USPS 9,298, COIL-20 1,440, FRGC 2,462 (20 subjects), MNIST 70,000. JULE uses a different USPS count (11,000), so a JULE-derived USPS file would NOT match.

### Cited Findings
- DEKM paper Table II: MNIST 70,000 (28x28x1); USPS 9,298 (16x16x1); COIL-20 1,440 (28x28x1); FRGC 2,462 (32x32x3), 20 randomly selected subjects following Yang et al. 2016. Paper text has inconsistencies (says COIL-20 color; says FRGC resized to 28x28 vs table 32x32x3). — [DEKM arXiv HTML](https://arxiv.org/html/2109.15149)
- JULE Table: MNIST 70,000; USPS 11,000 (16x16); COIL-20 1,440 (128x128); FRGC-v2.0 2,462 (32x32). — [JULE ar5iv](https://ar5iv.labs.arxiv.org/html/1604.03628)
- Another source says COIL20 has 1,440 images / 20 objects. — [IEEE DataPort search hit](https://ieee-dataport.org/documents/image-0)

### Inferences
- USPS: 9,298 = train 7,291 + test 2,007 (standard USPS split, from my background knowledge, not verified in a fetched source here); the 11,000 version (JULE) is a different packaging and should be avoided for DEKM.
- COIL20 1,440 is consistent across sources (20 objects x 72 poses).

### Gaps
- Could not confirm counts from the actual h5 files (not downloaded). A web search found no independent source for the FRGC 2,462/20 subset beyond the JULE paper.

## Licensing / access restrictions

### Takeaway
FRGC original data is distributed by Univ. of Notre Dame (CVRL) and typically requires a license/agreement; the 2,462-image cropped subset is redistributed in third-party repos and on the DEKM Drive. Exact license terms were not verified.

### Cited Findings
- FRGC database was collected at Notre Dame; JULE points to the CVRL data sets page for it. — [JULE ar5iv](https://ar5iv.labs.arxiv.org/html/1604.03628), [FRGC study page](https://www.cs.colostate.edu/~ross/research/frgcstudy/frgcstudy.php)

### Inferences
- Using the author-provided preprocessed FRGC.h5 for research reproduction is the practical route; redistribution is a separate question.

### Gaps
- FRGC license text not read; USPS/COIL-20 licence terms not checked. DEKM repo licence not checked.
