"""Merge the output directories of FP-Max study shards (e.g. laptop + Kaggle).

Example:
    python scripts/merge_fpmax_study.py --inputs output/ffs_uniform \
        output/ffs_quantile output/ffs_kmeans --out-dir output/ffs_merged
"""

import argparse
from pathlib import Path

from pipeline.study_merge import merge_result_dirs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, nargs="+", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    for path in merge_result_dirs(args.inputs, args.out_dir):
        print(path)


if __name__ == "__main__":
    main()
