"""Run the FP-Max study as independent subprocesses, one per (dataset, algorithm, seed).

``multiprocessing`` pools are unreliable on this machine, so jobs are plain
subprocesses kept at a fixed worker count. Jobs with a completion marker are
skipped, so rerunning the same command resumes an interrupted run.
"""

import argparse
import dataclasses
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from pipeline.study_config import (
    DEFAULT_STUDY_CONFIG_PATH,
    PROJECT_DIR,
    StudyConfig,
    load_study_config,
)
from pipeline.study_runner import done_marker_path, shard_suffix

RUN_SCRIPT = PROJECT_DIR / "scripts" / "run_fpmax_study.py"
ALGORITHM_CHOICES = ("kmeans", "kprototypes", "intuitive")
# Attribute-less numeric blocks make K-Means inapplicable (see the loaders).
NO_NUMERIC_DATASETS = frozenset({"bcw", "soybean_small_no_constants"})
THREAD_VARIABLES = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")


@dataclass(frozen=True)
class Job:
    """One (dataset, algorithm, seed) unit of work."""

    dataset: str
    algorithm: str
    seed: int


def build_jobs(
    study: StudyConfig,
    datasets: list[str],
    algorithms: list[str],
) -> list[Job]:
    """Every dataset x algorithm x report seed; K-Means only with numeric data."""

    jobs = []
    for dataset in datasets:
        for algorithm in algorithms:
            if algorithm == "kmeans" and dataset in NO_NUMERIC_DATASETS:
                continue
            jobs.extend(Job(dataset, algorithm, seed) for seed in study.report_seeds)
    return jobs


def job_output_path(out_dir: Path, job: Job) -> Path:
    """CSV the job writes; completion is the marker next to it, see ``job_is_done``."""

    suffix = shard_suffix((job.seed,))
    return Path(out_dir) / f"{job.dataset}__{job.algorithm}{suffix}.csv"


def job_is_done(out_dir: Path, job: Job) -> bool:
    """A job is done only when its completion marker exists (a CSV may be partial)."""

    return done_marker_path(job_output_path(out_dir, job)).exists()


def missing_inputs(study: StudyConfig, jobs: list[Job]) -> list[Path]:
    """DEKM bundles that pending jobs need but that do not exist yet."""

    paths = {
        PROJECT_DIR
        / study.dekm.bundle_dir
        / study.dekm.bundle_name(job.dataset, job.seed)
        for job in jobs
        if job.dataset in study.dekm.study_names
    }
    return sorted(path for path in paths if not path.exists())


def job_command(
    config: Path,
    out_dir: Path,
    job: Job,
    ffs: bool = True,
    none_only: bool = False,
    strategies: list[str] | None = None,
    n_bins: list[int] | None = None,
    min_supports: list[float] | None = None,
) -> list[str]:
    """Command line that runs one job (``strategies``, ``n_bins``, ``min_supports``:
    a grid shard)."""

    command = [
        sys.executable,
        str(RUN_SCRIPT),
        "--config",
        str(config),
        "--dataset",
        job.dataset,
        "--algorithm",
        job.algorithm,
        "--out-dir",
        str(out_dir),
        "--seeds",
        str(job.seed),
    ]
    if strategies:
        command += ["--strategies", *strategies]
    if n_bins:
        command += ["--n-bins", *map(str, n_bins)]
    if min_supports:
        command += ["--min-supports", *map(str, min_supports)]
    if none_only:
        return [*command, "--none-only"]
    return command if ffs else [*command, "--no-ffs"]


def _worker_environment() -> dict[str, str]:
    environment = dict(os.environ)
    environment.update(dict.fromkeys(THREAD_VARIABLES, "1"))
    return environment


def run_jobs(
    jobs: list[Job],
    config: Path,
    out_dir: Path,
    workers: int,
    ffs: bool = True,
    none_only: bool = False,
    strategies: list[str] | None = None,
    n_bins: list[int] | None = None,
    min_supports: list[float] | None = None,
) -> list[Job]:
    """Run pending jobs with at most ``workers`` subprocesses; return failures."""

    log_dir = Path(out_dir) / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    pending = [job for job in jobs if not job_is_done(out_dir, job)]
    print(f"{len(jobs)} jobs, {len(jobs) - len(pending)} done, {len(pending)} to run")
    running: list[tuple[Job, subprocess.Popen, object, Path, int]] = []
    failed: list[Job] = []
    finished = 0
    while pending or running:
        while pending and len(running) < workers:
            job = pending.pop(0)
            log_path = log_dir / f"{job_output_path(out_dir, job).stem}.log"
            log = log_path.open("w", encoding="utf-8")
            process = subprocess.Popen(
                job_command(
                    config,
                    out_dir,
                    job,
                    ffs,
                    none_only,
                    strategies,
                    n_bins,
                    min_supports,
                ),
                stdout=log,
                stderr=subprocess.STDOUT,
                env=_worker_environment(),
                cwd=PROJECT_DIR,
            )
            running.append((job, process, log, log_path, 0))
        time.sleep(2)
        still_running = []
        for job, process, log, log_path, last_pos in running:
            code = process.poll()
            try:
                log.flush()
                if log_path.exists():
                    with log_path.open(
                        "r", encoding="utf-8", errors="replace"
                    ) as reader:
                        reader.seek(last_pos)
                        new_content = reader.read()
                        if new_content:
                            last_pos = reader.tell()
                            for line in new_content.splitlines():
                                line = line.strip()
                                if line:
                                    print(
                                        f"[{job.dataset}:s{job.seed}] {line}",
                                        flush=True,
                                    )
            except Exception:
                pass

            if code is None:
                still_running.append((job, process, log, log_path, last_pos))
                continue
            log.close()
            finished += 1
            if code != 0:
                failed.append(job)
            print(f"[{finished}/{len(jobs)}] {job} exit={code}", flush=True)
        running = still_running
    return failed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_STUDY_CONFIG_PATH)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--datasets", nargs="*", default=None)
    parser.add_argument("--algorithms", nargs="*", default=list(ALGORITHM_CHOICES))
    parser.add_argument(
        "--seeds",
        nargs="*",
        type=int,
        default=None,
        help="Run only these report seeds (default: all configured).",
    )
    parser.add_argument(
        "--strategies",
        nargs="*",
        default=None,
        help="Run only these FP-Max binning strategies; merge the shards' output "
        "directories afterwards with merge_fpmax_study.py.",
    )
    parser.add_argument(
        "--n-bins",
        nargs="*",
        type=int,
        default=None,
        help="Run only these FP-Max bin counts; merge the shards' output "
        "directories afterwards with merge_fpmax_study.py.",
    )
    parser.add_argument(
        "--min-supports",
        nargs="*",
        type=float,
        default=None,
        help="Run only these FP-Max minimum supports; write each shard to its own "
        "--out-dir, because a finished shard marks the whole job done.",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--no-ffs",
        action="store_true",
        help="Skip the fpmax_ffs arm; use a separate --out-dir from FFS runs.",
    )
    parser.add_argument(
        "--none-only",
        action="store_true",
        help="Fit only the none baseline; writes no completion marker, so a later "
        "full run in the same --out-dir still runs the FP-Max arms.",
    )
    args = parser.parse_args()

    study = load_study_config(args.config)
    configured = [*study.uci_datasets, *study.applications, *study.dekm.study_names]
    datasets = args.datasets or configured
    unknown = sorted(set(datasets) - set(configured))
    if unknown:
        parser.error(f"Unknown datasets: {unknown}")
    bad = sorted(set(args.algorithms) - set(ALGORITHM_CHOICES))
    if bad:
        parser.error(f"Unknown algorithms: {bad}")
    if args.workers < 1:
        parser.error("--workers must be at least 1.")
    if args.seeds is not None:
        bad_seeds = sorted(set(args.seeds) - set(study.report_seeds))
        if bad_seeds or not args.seeds:
            parser.error(f"--seeds must be report seeds {study.report_seeds}.")
        study = dataclasses.replace(study, report_seeds=tuple(sorted(set(args.seeds))))
    if args.strategies is not None:
        bad_strategies = sorted(set(args.strategies) - set(study.fpmax_strategies))
        if bad_strategies or not args.strategies:
            parser.error(f"--strategies must be among {study.fpmax_strategies}.")
    if args.n_bins is not None:
        bad_bins = sorted(set(args.n_bins) - set(study.fpmax_n_bins))
        if bad_bins or not args.n_bins:
            parser.error(f"--n-bins must be among {study.fpmax_n_bins}.")
    if args.min_supports is not None:
        bad_supports = sorted(set(args.min_supports) - set(study.fpmax_min_supports))
        if bad_supports or not args.min_supports:
            parser.error(f"--min-supports must be among {study.fpmax_min_supports}.")

    jobs = build_jobs(study, datasets, args.algorithms)
    if args.dry_run:
        for job in jobs:
            print(job_output_path(args.out_dir, job).name)
        print(f"{len(jobs)} jobs")
        return 0
    pending = [job for job in jobs if not job_is_done(args.out_dir, job)]
    missing = missing_inputs(study, pending)
    if missing:
        names = ", ".join(path.name for path in missing[:5])
        parser.error(
            f"{len(missing)} DEKM bundles are missing ({names}, ...); export them "
            "from the Kaggle run or pass --datasets without the DEKM datasets."
        )
    failed = run_jobs(
        jobs,
        args.config,
        args.out_dir,
        args.workers,
        ffs=not args.no_ffs,
        none_only=args.none_only,
        strategies=args.strategies,
        n_bins=args.n_bins,
        min_supports=args.min_supports,
    )
    print(f"done: {len(jobs)} jobs, {len(failed)} failed")
    for job in failed:
        print(f"FAILED {job}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
