"""Collect the follow-up BH estimates into one compact result table."""

import argparse
import json
from pathlib import Path

import pandas as pd


def main():
    """Read the follow-up metadata and summaries, then save power and MC intervals."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("tmp/followup"))
    parser.add_argument("--output", type=Path, default=Path("results/followup_power.csv"))
    args = parser.parse_args()
    config = json.loads((args.input / "raw/metadata.json").read_text())["config"]
    summary = pd.read_csv(args.input / "summary.csv")
    estimates = summary[(summary.method == "bh_estimated") & (summary.metric == "power")]
    result = estimates[["mode", "pi0", "gamma", "n", "mean", "mcse", "lower", "upper"]].copy()
    result = result.rename(columns={"mean": "power", "n": "replicates"})
    result["seed"] = config["seed"]
    result["m"] = config["m"]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)
    print(f"Saved {len(result)} follow-up estimates in {args.output}")


if __name__ == "__main__":
    main()
