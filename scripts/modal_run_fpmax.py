"""Run the FP-Max study on Modal CPUs, one container per grid shard.

A shard is one (backbone, dataset, report seed, binning strategy, bin count) and
runs ``run_fpmax_study.py`` on the repository cloned at a pinned commit, with the
backbone's DEKM-format bundles baked into the image. Each shard writes its result
files and log to the ``fpmax-runs`` Volume under
``<run_dir>/<backbone>/<strategy>-<n_bins>/``, so with ``--detach`` the run keeps
going after this machine shuts down.

Afterwards fetch the Volume folder and merge each backbone's shards:
    modal volume get fpmax-runs <run_dir> output/modal_fpmax
    python scripts/merge_fpmax_study.py \
        --inputs output/modal_fpmax/<run_dir>/<backbone>/* \
        --out-dir output/<merged dir>

Usage:
    modal run --detach scripts/modal_run_fpmax.py --commit <sha> \
        --run-dir fpmax_none_v4 --backbones dekm,mvdec \
        --datasets dekm_reuters,dekm_rcv1,dekm_20news --no-ffs
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path, PurePosixPath

import modal

REPO_URL = "https://github.com/vdat-18/mvdec_fpmax.git"
LOCAL_REPO = Path(__file__).resolve().parents[1]
BACKBONE_CONFIGS = {
    "dekm": "configs/fpmax_study.json",
    "mvdec": "configs/fpmax_study_mvdec.json",
}
REMOTE_BUNDLES = PurePosixPath("/bundles")
VOLUME_NAME = "fpmax-runs"
VOLUME_MOUNT = Path("/vol")
THREAD_VARIABLES = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")


def bundle_dir(backbone: str, repo: Path = LOCAL_REPO) -> str:
    """The bundle folder (relative to ``repo``) a backbone's config reads."""
    config = json.loads((repo / BACKBONE_CONFIGS[backbone]).read_text())
    return config["data"]["dekm"]["bundle_dir"]


image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .pip_install(  # the versions of the local environment that ran the DEKM study
        "numpy==2.4.6",
        "pandas==3.0.3",
        "scipy==1.17.1",
        "scikit-learn==1.6.1",
        "kmodes==0.12.2",
        "mlxtend==0.23.4",
        "gower==0.1.2",
        "loguru==0.7.3",
        "matplotlib",
        "seaborn",
        "openpyxl",
    )
)
for name in BACKBONE_CONFIGS if modal.is_local() else ():  # baked in at build
    folder = bundle_dir(name)
    if (LOCAL_REPO / folder).exists():
        image = image.add_local_dir(
            str(LOCAL_REPO / folder), remote_path=str(REMOTE_BUNDLES / folder)
        )
app = modal.App("fpmax-run", image=image)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)


@app.function(
    cpu=1.0, memory=8192, timeout=12 * 60 * 60, volumes={VOLUME_MOUNT: volume}
)
def run_shard(
    backbone: str,
    dataset: str,
    seed: int,
    strategy: str,
    n_bins: int,
    commit: str,
    run_dir: str,
    ffs: bool,
) -> int:
    """Run one grid shard and copy its outputs and log into the Volume."""
    work = Path(tempfile.mkdtemp())  # a warm container may serve several shards
    repo = work / "repo"
    subprocess.run(["git", "clone", "-q", REPO_URL, str(repo)], check=True)
    subprocess.run(["git", "checkout", "-q", commit], cwd=repo, check=True)
    folder = bundle_dir(backbone, repo)
    (repo / folder).parent.mkdir(parents=True, exist_ok=True)
    (repo / folder).symlink_to(REMOTE_BUNDLES / folder)
    out = work / "out"
    command = [
        sys.executable,
        "-u",
        "scripts/run_fpmax_study.py",
        "--config",
        BACKBONE_CONFIGS[backbone],
        "--dataset",
        dataset,
        "--algorithm",
        "kprototypes",
        "--out-dir",
        str(out),
        "--seeds",
        str(seed),
        "--strategies",
        strategy,
        "--n-bins",
        str(n_bins),
    ]
    if not ffs:
        command.append("--no-ffs")
    environment = {**os.environ, "PYTHONPATH": str(repo / "src")}
    environment.update(dict.fromkeys(THREAD_VARIABLES, "1"))
    shard = f"{dataset}__seeds-{seed}"
    target = VOLUME_MOUNT / run_dir / backbone / f"{strategy}-{n_bins}"
    log_path = work / f"{shard}.log"
    prefix = f"[{backbone}/{strategy}-{n_bins}/{shard}]"
    with log_path.open("w", encoding="utf-8") as log:
        log.write(f"commit: {commit}\n")
        process = subprocess.Popen(
            command,
            cwd=repo,
            env=environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        for line in process.stdout:
            log.write(line)
            print(f"{prefix} {line}", end="", flush=True)
        code = process.wait()
        log.write(f"exit: {code}\n")
    (target / "logs").mkdir(parents=True, exist_ok=True)
    shutil.copy2(log_path, target / "logs" / log_path.name)
    if out.exists():
        for path in out.iterdir():
            if path.is_file():
                shutil.copy2(path, target / path.name)
    volume.commit()
    return code


@app.local_entrypoint()
def main(
    commit: str,
    run_dir: str,
    backbones: str = "dekm,mvdec",
    datasets: str = "dekm_reuters,dekm_rcv1,dekm_20news",
    no_ffs: bool = False,
):
    names = backbones.split(",")
    unknown = sorted(set(names) - set(BACKBONE_CONFIGS))
    if unknown:
        raise ValueError(f"Unknown backbones {unknown}; use {list(BACKBONE_CONFIGS)}")
    config = json.loads((LOCAL_REPO / BACKBONE_CONFIGS[names[0]]).read_text())
    seeds = config["seeds"]["report"]
    grid = [
        (strategy, n_bins)
        for strategy in config["fpmax"]["strategies"]
        for n_bins in config["fpmax"]["n_bins"]
    ]
    shards = [
        (backbone, dataset, seed, strategy, n_bins)
        for backbone in names
        for dataset in datasets.split(",")
        for seed in seeds
        for strategy, n_bins in grid
    ]
    print(
        f"{len(shards)} shards -> Volume {VOLUME_NAME}:/{run_dir}; fetch with: "
        f"modal volume get {VOLUME_NAME} {run_dir} output/modal_fpmax",
        flush=True,
    )
    # Spawned calls do not depend on this client, so under --detach they finish
    # even if it dies; the waits below only report exit codes to a client that
    # stays up.
    calls = [run_shard.spawn(*shard, commit, run_dir, not no_ffs) for shard in shards]
    failed = [
        shard for shard, call in zip(shards, calls, strict=True) if call.get() != 0
    ]
    print(f"done: {len(shards)} shards, {len(failed)} failed", flush=True)
    for shard in failed:
        print(f"FAILED {shard}", flush=True)
