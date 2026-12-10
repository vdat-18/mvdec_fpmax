"""Run MvDEC seeds on a Modal GPU, one container per seed, and download the outputs.

Text datasets run ``MVDEC_dense.py`` under a protocol; image datasets run
``MVDEC.py`` (the image extension, no protocol) on the h5 files under
``output/dekm_image_runs/datasets``. The remote side mirrors the Kaggle
notebooks: clone the repository at a pinned commit, install it, fetch the data,
then train one seed.

Usage (image datasets take --arch conv|dense):
    modal run scripts/modal_run_mvdec.py --dataset 20NEWS \
        --protocol mvdec_2025_view2_direct_23_split_cap60_windows_v1 \
        --commit <sha> --seeds 42,43,44 --out artifacts/modal_out/<name>
    modal run scripts/modal_run_mvdec.py --dataset COIL20 \
        --commit <sha> --seeds 42 --out artifacts/modal_out/<name>
"""

import io
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

import modal

REPO_URL = "https://github.com/vdat-18/mvdec_fpmax.git"
TEXT_DATASETS = ("REUTERS", "RCV1", "20NEWS")
IMAGE_DATASETS = ("MNIST", "USPS", "COIL20", "FRGC")
LOCAL_IMAGE_DATA = (
    Path(__file__).resolve().parents[1] / "output/dekm_image_runs/datasets"
)
REMOTE_IMAGE_DATA = "/datasets"
SKLEARN_FETCH = {
    "RCV1": (
        "from sklearn.datasets import fetch_rcv1; fetch_rcv1(download_if_missing=True)"
    ),
    "20NEWS": (
        "from sklearn.datasets import fetch_20newsgroups; "
        "fetch_20newsgroups(subset='all', download_if_missing=True)"
    ),
}

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")
    .pip_install("tensorflow[and-cuda]==2.18.*", "gdown", "h5py")
)
if LOCAL_IMAGE_DATA.exists():
    image = image.add_local_dir(str(LOCAL_IMAGE_DATA), remote_path=REMOTE_IMAGE_DATA)
app = modal.App("mvdec-run", image=image)


def checkout(commit: str, work: Path) -> Path:
    """Clone the repository at ``commit`` under ``work`` and install it."""
    repo = work / "repo"
    subprocess.run(["git", "clone", "-q", REPO_URL, str(repo)], check=True)
    subprocess.run(["git", "checkout", "-q", commit], cwd=repo, check=True)
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "-e", str(repo)], check=True
    )
    return repo


def run_logged(
    command: list[str], repo: Path, out: Path, name: str, commit: str
) -> bytes:
    """Run ``command`` in ``repo`` logging to ``name``; tar the output directory."""
    out.mkdir(parents=True, exist_ok=True)
    with (out / f"{name}.log").open("w", encoding="utf-8") as log:
        log.write(f"commit: {commit}\n")
        log.flush()
        code = subprocess.run(
            command, cwd=repo, stdout=log, stderr=subprocess.STDOUT
        ).returncode
        log.write(f"exit: {code}\n")
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        tar.add(out, arcname=name)
    return buffer.getvalue()


@app.function(gpu="T4", timeout=4 * 60 * 60)
def train_text_seed(dataset: str, protocol: str, commit: str, seed: int) -> bytes:
    """Train one text-dataset seed under ``protocol``."""
    work = Path(tempfile.mkdtemp())  # a warm container may serve several seeds
    repo = checkout(commit, work)
    subprocess.run(
        [sys.executable, "scripts/fetch_dekm_release.py", "--datasets", dataset],
        cwd=repo,
        check=True,
    )
    if dataset in SKLEARN_FETCH:
        subprocess.run([sys.executable, "-c", SKLEARN_FETCH[dataset]], check=True)
    command = [
        sys.executable,
        "-u",
        "src/representation_learning/MVDEC_dense.py",
        dataset,
        "--runs",
        "1",
        "--seed",
        str(seed),
        "--protocol",
        protocol,
        "--progress-interval",
        "10",
        "--dataset-root",
        "external_repos/DEKM/datasets",
        "--public-output-dir",
        str(work / "out" / f"seed_{seed}"),
    ]
    return run_logged(command, repo, work / "out", f"{dataset}_seed_{seed}", commit)


@app.function(gpu="T4", timeout=8 * 60 * 60)
def train_image_seed(dataset: str, commit: str, seed: int, arch: str) -> bytes:
    """Train one image-dataset seed with the image MvDEC (``arch``: conv|dense)."""
    work = Path(tempfile.mkdtemp())  # a warm container may serve several seeds
    repo = checkout(commit, work)
    command = [
        sys.executable,
        "-u",
        "src/representation_learning/MVDEC.py",
        dataset,
        "--runs",
        "1",
        "--seed",
        str(seed),
        "--arch",
        arch,
        "--dataset-root",
        REMOTE_IMAGE_DATA,
        "--export-dir",
        str(work / "out" / f"seed_{seed}"),
    ]
    return run_logged(command, repo, work / "out", f"{dataset}_seed_{seed}", commit)


@app.local_entrypoint()
def main(
    dataset: str,
    commit: str,
    seeds: str,
    out: str,
    protocol: str = "",
    arch: str = "conv",
):
    seed_list = [int(seed) for seed in seeds.split(",")]
    if dataset in TEXT_DATASETS:
        if not protocol:
            raise ValueError(f"{dataset} needs --protocol.")
        jobs = [(dataset, protocol, commit, seed) for seed in seed_list]
        results = train_text_seed.starmap(jobs)
    elif dataset in IMAGE_DATASETS:
        if not LOCAL_IMAGE_DATA.exists():
            raise FileNotFoundError(f"Image data not found: {LOCAL_IMAGE_DATA}")
        jobs = [(dataset, commit, seed, arch) for seed in seed_list]
        results = train_image_seed.starmap(jobs)
    else:
        raise ValueError(f"dataset must be one of {TEXT_DATASETS + IMAGE_DATASETS}")
    target = Path(out)
    target.mkdir(parents=True, exist_ok=True)
    for seed, archive in zip(seed_list, results, strict=True):
        with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as tar:
            tar.extractall(target, filter="data")
        print(f"saved seed {seed} to {target}", flush=True)
