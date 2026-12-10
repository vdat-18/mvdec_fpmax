"""Zip what a Kaggle CPU notebook needs to run shards of the FP-Max study.

The zip holds the study code, the study config, the DEKM bundles of the chosen
datasets and report seeds, the package versions of this environment (so Kaggle
installs the same ones) and a manifest with the git revision. Upload it as a private
Kaggle dataset and attach it to ``notebooks/fpmax_ffs_shard_kaggle.ipynb``.
"""

import argparse
import hashlib
import importlib.metadata
import json
import subprocess
import zipfile
from pathlib import Path

from pipeline.study_config import (
    DEFAULT_STUDY_CONFIG_PATH,
    PROJECT_DIR,
    load_study_config,
)

CODE_DIRS = ("src/pipeline", "src/intuitive_kprototypes")
CODE_FILES = (
    "src/config.py",
    "scripts/run_fpmax_study.py",
    "scripts/launch_fpmax_study.py",
    "scripts/merge_fpmax_study.py",
    "scripts/summarize_fpmax_study.py",
)
PINNED_PACKAGES = (
    "numpy",
    "pandas",
    "scipy",
    "scikit-learn",
    "joblib",
    "kmodes",
    "gower",
    "mlxtend",
    "loguru",
)


def _git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=PROJECT_DIR, text=True).strip()


def package_files(config: Path, datasets: list[str]) -> list[Path]:
    """Repository-relative paths that go into the zip."""

    study = load_study_config(config)
    unknown = sorted(set(datasets) - set(study.dekm.study_names))
    if unknown:
        msg = f"Not DEKM study datasets: {unknown}."
        raise ValueError(msg)
    paths = [Path(name) for name in CODE_FILES]
    for folder in CODE_DIRS:
        paths += sorted(
            path.relative_to(PROJECT_DIR)
            for path in (PROJECT_DIR / folder).rglob("*.py")
            if "__pycache__" not in path.parts
        )
    paths.append(Path(config).resolve().relative_to(PROJECT_DIR))
    for dataset in datasets:
        for seed in study.report_seeds:
            paths.append(
                Path(study.dekm.bundle_dir) / study.dekm.bundle_name(dataset, seed)
            )
    missing = [path for path in paths if not (PROJECT_DIR / path).exists()]
    if missing:
        msg = f"Missing files: {missing[:5]}"
        raise FileNotFoundError(msg)
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_STUDY_CONFIG_PATH)
    parser.add_argument("--datasets", nargs="+", default=["dekm_reuters"])
    parser.add_argument(
        "--out",
        type=Path,
        default=PROJECT_DIR / "output" / "kaggle" / "fpmax_study.zip",
    )
    args = parser.parse_args()

    paths = package_files(args.config, args.datasets)
    requirements = "".join(
        f"{name}=={importlib.metadata.version(name)}\n" for name in PINNED_PACKAGES
    )
    manifest = {
        "git_revision": _git("rev-parse", "HEAD"),
        "uncommitted_changes": bool(
            _git("status", "--porcelain", "--", *map(str, paths))
        ),
        "config": Path(args.config).resolve().relative_to(PROJECT_DIR).as_posix(),
        "datasets": args.datasets,
        "files": {
            path.as_posix(): hashlib.sha256(
                (PROJECT_DIR / path).read_bytes()
            ).hexdigest()
            for path in paths
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.out, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in paths:
            archive.write(PROJECT_DIR / path, path.as_posix())
        archive.writestr("requirements-kaggle.txt", requirements)
        archive.writestr("kaggle_manifest.json", json.dumps(manifest, indent=2))
    print(f"{args.out}: {len(paths)} files, {args.out.stat().st_size / 1e6:.1f} MB")
    print(requirements, end="")


if __name__ == "__main__":
    main()
