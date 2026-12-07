"""Rewrite the candidate directory without stale illustrative financial metrics."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import csv

import stage4_recommendation


def main() -> None:
    rows = stage4_recommendation.load_instruments()
    keys = sorted({k for r in rows for k in r.keys()})
    path = stage4_recommendation.DATA_FILE
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, "") for k in keys})
    print("wrote instrument identifiers to", path, "rows:", len(rows))


if __name__ == "__main__":
    main()