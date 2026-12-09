"""Export MvDEC fused embeddings as FP-Max study bundles.

Each MvDEC run artifact becomes a bundle named for the run's seed in the MvDEC
config's bundle folder. It reuses the rows, tf-idf scoring space and labels of
the DEKM bundle of the same dataset and seed (``configs/fpmax_study.json``), so
the FP-Max study scores both backbones on identical objects.
"""

import argparse
from pathlib import Path

from pipeline.public_artifacts import load_public_artifact
from pipeline.study_config import (
    DEFAULT_STUDY_CONFIG_PATH,
    PROJECT_DIR,
    dekm_study_name,
    load_study_config,
)
from pipeline.study_data import artifact_embedding, write_study_bundle_like

DEFAULT_CONFIG = PROJECT_DIR / "configs" / "fpmax_study_mvdec.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--dekm-config", type=Path, default=DEFAULT_STUDY_CONFIG_PATH)
    parser.add_argument("--dataset", default="REUTERS")
    parser.add_argument("artifacts", nargs="+", type=Path)
    args = parser.parse_args()

    study = load_study_config(args.config)
    dekm = load_study_config(args.dekm_config)
    study_name = dekm_study_name(args.dataset)
    for artifact in args.artifacts:
        _, seed = artifact_embedding(load_public_artifact(artifact), artifact)
        report_seed = seed - study.dekm.embedding_seed_offset
        name = study.dekm.bundle_name(study_name, report_seed)
        reference = PROJECT_DIR / dekm.dekm.bundle_dir / name
        target = PROJECT_DIR / study.dekm.bundle_dir / name
        write_study_bundle_like(artifact, reference, target)
        print(f"{artifact} -> {target}")


if __name__ == "__main__":
    main()
