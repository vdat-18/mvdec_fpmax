"""Run MvDEC seeds on a Modal GPU, one container per seed, saving to a Modal Volume.

Text datasets run ``MVDEC_dense.py`` under a protocol; image datasets run
``MVDEC.py`` (the image extension, no protocol) on the h5 files under
``output/dekm_image_runs/datasets``. The remote side mirrors the Kaggle
notebooks: clone the repository at a pinned commit, install it, fetch the data,
then train one seed.

Every seed is a spawned call that writes its log and outputs to the
``mvdec-runs`` Volume, so with ``--detach`` the runs keep going after this
machine shuts down. If the local
client is still connected at the end it downloads the outputs to ``--out``;
otherwise fetch them later with ``modal volume get`` (the run prints the
command). Training progress streams to ``modal app logs <app id>``.

Usage (image datasets take --arch conv|dense|dense_fig2|conv_fig2):
    modal run --detach scripts/modal_run_mvdec.py --dataset 20NEWS \
        --protocol mvdec_2025_view2_direct_23_split_cap60_windows_v1 \
        --commit <sha> --seeds 42,43,44 --out artifacts/modal_out/<name>
    modal run --detach scripts/modal_run_mvdec.py --dataset COIL20 \
        --commit <sha> --seeds 42 --out artifacts/modal_out/<name>
"""

import subprocess
import sys
import tempfile
from pathlib import Path, PurePosixPath

import modal

REPO_URL = "https://github.com/vdat-18/mvdec_fpmax.git"
TEXT_DATASETS = ("REUTERS", "RCV1", "20NEWS")
IMAGE_DATASETS = ("MNIST", "USPS", "COIL20", "FRGC")
LOCAL_IMAGE_DATA = (
    Path(__file__).resolve().parents[1] / "output/dekm_image_runs/datasets"
)
REMOTE_IMAGE_DATA = "/datasets"
LOCAL_OUT_ROOT = PurePosixPath("artifacts/modal_out")
VOLUME_NAME = "mvdec-runs"
VOLUME_MOUNT = Path("/vol")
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
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)


def checkout(commit: str, work: Path) -> Path:
    """Clone the repository at ``commit`` under ``work`` and install it."""
    repo = work / "repo"
    subprocess.run(["git", "clone", "-q", REPO_URL, str(repo)], check=True)
    subprocess.run(["git", "checkout", "-q", commit], cwd=repo, check=True)
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "-e", str(repo)], check=True
    )
    return repo


def seed_dir(run_dir: str, name: str) -> Path:
    """Where one seed's log and outputs go inside the mounted Volume."""
    return VOLUME_MOUNT / run_dir / name


def run_logged(command: list[str], repo: Path, out: Path, commit: str) -> int:
    """Run ``command`` in ``repo``, teeing its output to ``out``'s log and stdout.

    The log lands in the Volume and is committed when the run ends; stdout makes
    the progress visible in ``modal app logs``.
    """
    out.mkdir(parents=True, exist_ok=True)
    with (out / f"{out.name}.log").open("w", encoding="utf-8") as log:
        log.write(f"commit: {commit}\n")
        process = subprocess.Popen(
            command,
            cwd=repo,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        for line in process.stdout:
            log.write(line)
            print(f"[{out.name}] {line}", end="", flush=True)
        code = process.wait()
        log.write(f"exit: {code}\n")
    volume.commit()
    return code


@app.function(gpu="T4", timeout=4 * 60 * 60, volumes={VOLUME_MOUNT: volume})
def train_text_seed(
    dataset: str, protocol: str, commit: str, seed: int, run_dir: str
) -> int:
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
    out = seed_dir(run_dir, f"{dataset}_seed_{seed}")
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
        str(out / f"seed_{seed}"),
    ]
    return run_logged(command, repo, out, commit)


@app.function(gpu="T4", timeout=8 * 60 * 60, volumes={VOLUME_MOUNT: volume})
def train_image_seed(
    dataset: str, commit: str, seed: int, arch: str, run_dir: str
) -> int:
    """Train one image-dataset seed with the image MvDEC."""
    work = Path(tempfile.mkdtemp())  # a warm container may serve several seeds
    repo = checkout(commit, work)
    out = seed_dir(run_dir, f"{dataset}_seed_{seed}")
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
        str(out / f"seed_{seed}"),
    ]
    return run_logged(command, repo, out, commit)


def volume_dir_for(out: str) -> str:
    """The Volume folder mirroring ``out`` (relative to artifacts/modal_out)."""
    path = PurePosixPath(Path(out).as_posix())
    try:
        return str(path.relative_to(LOCAL_OUT_ROOT))
    except ValueError:
        return str(path).lstrip("./")


def download(run_dir: str, target: Path) -> None:
    """Copy every file under ``run_dir`` in the Volume to ``target``."""
    for entry in volume.listdir(run_dir, recursive=True):
        if entry.type != modal.volume.FileEntryType.FILE:
            continue
        local = target / PurePosixPath(entry.path).relative_to(run_dir)
        local.parent.mkdir(parents=True, exist_ok=True)
        with local.open("wb") as handle:
            for chunk in volume.read_file(entry.path):
                handle.write(chunk)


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
    run_dir = volume_dir_for(out)
    # `modal volume get` puts the remote folder inside the local one: give it the
    # parent of --out so the files land in --out itself.
    print(
        f"outputs go to Volume {VOLUME_NAME}:/{run_dir}; if this client stops, fetch"
        f" them later with: modal volume get {VOLUME_NAME} {run_dir}"
        f" {Path(out).parent.as_posix()}",
        flush=True,
    )
    if dataset in TEXT_DATASETS:
        if not protocol:
            raise ValueError(f"{dataset} needs --protocol.")
        calls = [
            train_text_seed.spawn(dataset, protocol, commit, seed, run_dir)
            for seed in seed_list
        ]
    elif dataset in IMAGE_DATASETS:
        if not LOCAL_IMAGE_DATA.exists():
            raise FileNotFoundError(f"Image data not found: {LOCAL_IMAGE_DATA}")
        calls = [
            train_image_seed.spawn(dataset, commit, seed, arch, run_dir)
            for seed in seed_list
        ]
    else:
        raise ValueError(f"dataset must be one of {TEXT_DATASETS + IMAGE_DATASETS}")
    # Spawned calls do not depend on this client, so under --detach they finish
    # even if it dies here; the waits below only serve a client that stays up.
    codes = [call.get() for call in calls]
    download(run_dir, Path(out))
    for seed, code in zip(seed_list, codes, strict=True):
        print(f"seed {seed}: exit {code}; saved under {out}", flush=True)
