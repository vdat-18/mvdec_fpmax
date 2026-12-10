"""Run MVDEC_dense.py seeds on a Modal GPU, one container per seed, and download the outputs.

The remote side mirrors the Kaggle notebooks: clone the repository at a pinned commit, install
it, fetch the DEKM release data, fill the scikit-learn cache, then train one seed.

Usage:
    modal run scripts/modal_run_mvdec.py --dataset 20NEWS \
        --protocol mvdec_2025_view2_direct_23_split_cap60_windows_v1 \
        --commit <sha> --seeds 42,43,44 --out artifacts/modal_out/<name>
"""

import io
import subprocess
import sys
import tarfile
from pathlib import Path

import modal

REPO_URL = "https://github.com/vdat-18/mvdec_fpmax.git"
DATASETS = ("REUTERS", "RCV1", "20NEWS")
SKLEARN_FETCH = {
    "RCV1": "from sklearn.datasets import fetch_rcv1; fetch_rcv1(download_if_missing=True)",
    "20NEWS": (
        "from sklearn.datasets import fetch_20newsgroups; "
        "fetch_20newsgroups(subset='all', download_if_missing=True)"
    ),
}

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")
    .pip_install("tensorflow[and-cuda]==2.18.*", "gdown")
)
app = modal.App("mvdec-run", image=image)


@app.function(gpu="T4", timeout=4 * 60 * 60)
def train_seed(dataset: str, protocol: str, commit: str, seed: int) -> bytes:
    """Train one seed and return its output directory and log as a tar.gz archive."""
    repo, out = Path("/tmp/mvdec_fpmax"), Path("/tmp/out")
    subprocess.run(["git", "clone", "-q", REPO_URL, str(repo)], check=True)
    subprocess.run(["git", "checkout", "-q", commit], cwd=repo, check=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", str(repo)], check=True)
    subprocess.run(
        [sys.executable, "scripts/fetch_dekm_release.py", "--datasets", dataset],
        cwd=repo,
        check=True,
    )
    if dataset in SKLEARN_FETCH:
        subprocess.run([sys.executable, "-c", SKLEARN_FETCH[dataset]], check=True)

    out.mkdir(parents=True)
    log_path = out / f"{dataset}_seed_{seed}.log"
    command = [
        sys.executable, "-u", "src/representation_learning/MVDEC_dense.py", dataset,
        "--runs", "1", "--seed", str(seed),
        "--protocol", protocol,
        "--progress-interval", "10",
        "--dataset-root", "external_repos/DEKM/datasets",
        "--public-output-dir", str(out / f"seed_{seed}"),
    ]
    with log_path.open("w", encoding="utf-8") as log:
        log.write(f"commit: {commit}\n")
        log.flush()
        code = subprocess.run(command, cwd=repo, stdout=log, stderr=subprocess.STDOUT).returncode
        log.write(f"exit: {code}\n")

    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        tar.add(out, arcname=f"{dataset}_seed_{seed}")
    return buffer.getvalue()


@app.local_entrypoint()
def main(dataset: str, protocol: str, commit: str, seeds: str, out: str):
    if dataset not in DATASETS:
        raise ValueError(f"dataset must be one of {DATASETS}")
    seed_list = [int(seed) for seed in seeds.split(",")]
    target = Path(out)
    target.mkdir(parents=True, exist_ok=True)
    jobs = [(dataset, protocol, commit, seed) for seed in seed_list]
    for seed, archive in zip(seed_list, train_seed.starmap(jobs), strict=True):
        with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as tar:
            tar.extractall(target, filter="data")
        print(f"saved seed {seed} to {target}", flush=True)
