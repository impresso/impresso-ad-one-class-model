#!/usr/bin/env python3
"""Bar plot of articles per year for an ads file and a non-ads file (JSONL).

The year is read from the impresso id (<newspaper>-<YYYY>-<MM>-<DD>-<edition>-i<NNNN>).

python plot_year_distribution.py --ads training-data/v2/ads_8623_finetuning.jsonl \
    --non_ads training-data/v2/non_ads_8623_finetuning.jsonl --out years.png
"""
import argparse
import collections
import json
import re

import matplotlib.pyplot as plt

YEAR = re.compile(r"-(\d{4})-\d{2}-\d{2}-[a-z]-i\d+$")


def years(path):
    counts = collections.Counter()
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip() and not line.startswith("#"):
                counts[int(YEAR.search(json.loads(line)["id"]).group(1))] += 1
    return counts


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--ads", required=True, help="JSONL file with ads")
    p.add_argument("--non_ads", required=True, help="JSONL file with non-ads")
    p.add_argument("--out", help="Save the plot to this file instead of opening a window")
    args = p.parse_args()

    ads, non_ads = years(args.ads), years(args.non_ads)
    all_years = range(min(ads | non_ads), max(ads | non_ads) + 1)

    fig, ax = plt.subplots(figsize=(18, 6))
    ax.bar([y - 0.2 for y in all_years], [non_ads[y] for y in all_years], width=0.4,
           color="tab:blue", label=f"non-ads ({sum(non_ads.values())})")
    ax.bar([y + 0.2 for y in all_years], [ads[y] for y in all_years], width=0.4,
           color="#ffc58a", label=f"ads ({sum(ads.values())})")
    ax.set_xlabel("year")
    ax.set_ylabel("articles")
    ax.set_title("Articles per year")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()

    if args.out:
        fig.savefig(args.out, dpi=150)
        print(f"Saved {args.out}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
