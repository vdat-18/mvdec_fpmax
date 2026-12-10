"""Subsample stability of finished K-Prototypes partitions of one (dataset, seed).

Takes the baseline and a label-free, evenly spread pick of the FP-Max settings of a
finished study group, refits each on random subsets of its rows, and writes how well
the refits reproduce the stored partition. One process per (dataset, seed), so the
pairs can run side by side; a rerun resumes after the last saved setting.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from run_fpmax_study import load_named_dataset

from pipeline.study_config import DEFAULT_STUDY_CONFIG_PATH, load_study_config
from pipeline.study_itemsets import build_itemset_block
from pipeline.study_runner import done_marker_path, label_key, row_setting
from pipeline.study_stability import pick_settings, subsample_stability

ALGORITHM = "kprototypes"
COLUMNS = (
    "dataset",
    "seed",
    "key",
    "n_itemsets",
    "repeats_ok",
    "stability_mean",
    "stability_std",
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_STUDY_CONFIG_PATH)
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument(
        "--n-settings", type=int, default=8, help="FP-Max settings to test."
    )
    parser.add_argument("--repeats", type=int, default=10, help="Refits per setting.")
    parser.add_argument(
        "--fraction", type=float, default=0.8, help="Rows kept per refit."
    )
    args = parser.parse_args()

    study = load_study_config(args.config)
    data = load_named_dataset(args.dataset, study, args.seed)
    stem = f"{data.name}__{ALGORITHM}__seeds-{args.seed}"
    results_csv = args.results_dir / f"{stem}.csv"
    if not done_marker_path(results_csv).exists():
        parser.error(f"{results_csv} is not a finished group (no .done marker).")
    results = pd.read_csv(results_csv)
    labels = np.load(args.results_dir / f"{stem}.labels.npz")

    baseline = results[results["arm"] == "none"].iloc[0]
    candidates = [
        baseline,
        *(row for _, row in pick_settings(results, args.n_settings).iterrows()),
    ]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = args.out_dir / f"{data.name}__stability__seed-{args.seed}.csv"
    rows = pd.read_csv(out_csv).to_dict("records") if out_csv.exists() else []
    done = {row["key"] for row in rows}
    for candidate in candidates:
        row = candidate.to_dict()
        key = label_key(row)
        if key in done:
            continue
        setting = row_setting(row)
        block = (
            None
            if setting is None
            else build_itemset_block(data, setting, None).columns
        )
        scores = subsample_stability(
            data, block, labels[key], args.seed, study, args.repeats, args.fraction
        )
        rows.append(
            {
                "dataset": data.name,
                "seed": args.seed,
                "key": key,
                "n_itemsets": 0 if block is None else block.shape[1],
                "repeats_ok": len(scores),
                "stability_mean": float(np.mean(scores)) if scores else float("nan"),
                "stability_std": float(np.std(scores)) if scores else float("nan"),
            }
        )
        pd.DataFrame(rows, columns=list(COLUMNS)).to_csv(out_csv, index=False)
        mean = rows[-1]["stability_mean"]
        print(f"{key}: stability {mean:.4f} over {len(scores)} refits", flush=True)
    print(out_csv)


if __name__ == "__main__":
    main()
