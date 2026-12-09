"""Export MvDEC fused embeddings as FP-Max study bundles.

Each MvDEC run artifact becomes a bundle in the DEKM bundle format, named for the
run's seed, so the FP-Max study (``configs/fpmax_study_mvdec.json``) clusters the
MvDEC fused embedding exactly as it clusters the DEKM embedding.
"""

import argparse
from pathlib import Path

import numpy as np

from config import DEKM_DATASET_DIR
from pipeline.study_config import PROJECT_DIR, load_study_config
from pipeline.study_data import write_dekm_study_bundle

DEFAULT_CONFIG = PROJECT_DIR / "configs" / "fpmax_study_mvdec.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--dataset", default="REUTERS")
    parser.add_argument("--dataset-root", type=Path, default=DEKM_DATASET_DIR)
    parser.add_argument("artifacts", nargs="+", type=Path)
    args = parser.parse_args()

    study = load_study_config(args.config)
    study_name = f"dekm_{args.dataset.lower()}"
    out_dir = PROJECT_DIR / study.dekm.bundle_dir
    for artifact in args.artifacts:
        staging = out_dir / f"{artifact.stem}.staging.npz"
        write_dekm_study_bundle(
            artifact,
            args.dataset,
            args.dataset_root,
            staging,
            n_rows=study.dekm.n_rows[study_name],
        )
        seed = int(np.load(staging)["embedding_seed"])
        report_seed = seed - study.dekm.embedding_seed_offset
        target = out_dir / study.dekm.bundle_name(study_name, report_seed)
        staging.replace(target)
        print(f"{artifact} -> {target}")


if __name__ == "__main__":
    main()
