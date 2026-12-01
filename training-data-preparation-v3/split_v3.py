#!/usr/bin/env python3
"""Split the v3 pool into test / tuning / training files in training-data/v3/.

Run from the repo root after build_v3_pool.py:
    python training-data-preparation-v3/split_v3.py

Test: a random sample of the ground truth of each class (human labels, and impresso's own ad
labels); it may never use more than half of a class's ground truth. Tuning: random rows from
the rest. Training: everything else.
"""
import json
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = Path("training-data/v3")
TEST_PER_CLASS = 230
TUNE_PER_CLASS = 300
HUMAN = {"sheet-4", "sheet-CV", "sheet-SC", "v2-human", "v1v2-test", "v1-orig-tune"}


def main():
    rng = random.Random(42)
    OUT.mkdir(parents=True, exist_ok=True)
    relabelled = {json.loads(l)["id"] for l in open(HERE / "relabel_changes.jsonl", encoding="utf-8")}
    for c, label in (("ads", "ad"), ("non_ads", "non-ad")):
        rows = sorted((json.loads(l) for l in open(HERE / f"v3_pool_{c}.jsonl", encoding="utf-8")), key=lambda r: r["id"])
        # ground truth: human labels, or impresso's own ad label (cleaned-v1 / v2 impresso ads that
        # the relabelling did not change); relabelled rows are not ground truth
        gt = [r for r in rows if r["source"] in HUMAN or
              (r["source"] in {"v1-clean", "v2-impresso-ads"} and label == "ad" and r["id"] not in relabelled)]

        assert TEST_PER_CLASS <= len(gt) / 2, f"{c}: test would take {TEST_PER_CLASS} of {len(gt)} ground-truth rows (> half)"
        test = rng.sample(gt, TEST_PER_CLASS)

        test_ids = {r["id"] for r in test}
        rest = [r for r in rows if r["id"] not in test_ids]
        tune = rng.sample(rest, TUNE_PER_CLASS)
        tune_ids = {r["id"] for r in tune}
        train = [r for r in rest if r["id"] not in tune_ids]

        for name, part in ((f"{c}_{len(test)}_for_testing", test), (f"{c}_{len(tune)}_for_hyperparameters", tune),
                           (f"{c}_{len(train)}_finetuning", train)):
            with open(OUT / f"{name}.jsonl", "w", encoding="utf-8") as f:
                for r in sorted(part, key=lambda r: r["id"]):
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"{c}: ground truth {len(gt)}, test {len(test)} ({len(test)/len(gt):.0%} of ground truth), "
              f"tuning {len(tune)}, training {len(train)}")


if __name__ == "__main__":
    main()
