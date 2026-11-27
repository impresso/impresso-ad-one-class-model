#!/usr/bin/env python3
"""Build the v3 candidate pool: v2 data with the original v1 3800+3800 swapped for the
cleaned v1 set, plus the human annotations v2 did not use (sheets 4, CV, SC).

Run from the repo root:
    python training-data-preparation-v3/build_v3_pool.py

Writes training-data-preparation-v3/v3_pool_{ads,non_ads}.jsonl (each row has a "source"
field) and prints a summary plus every duplicate / label conflict found.
The v1/v2 test set (100 + 100, the same files in both versions) is included in the pool.
"""
import collections
import csv
import json
import random
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
V1 = Path("training-data/v1")
V2 = Path("training-data/v2")
V2PREP = Path("training-data-preparation-v2")
SHEETS = {
    "sheet-4": "Impresso Ad Classifier - ASsessment - 4 - Impresso Ad Classifier - ASsessment - 4.csv",
    "sheet-CV": "Impresso Ad Classifier - Assessment CV - Data.csv",
    "sheet-SC": "Impresso Ad Classifier - Assessment SC - Data.csv",
}
# commit where the original (pre-CV-cleaning) v1 3800 + 3800 files still existed
ORIG_V1_COMMIT = "db1e738"

# per-row character limits (normal distribution, clipped to the range)
MIN_MEAN, MIN_SD, MIN_RANGE = 20, 2.5, (15, 25)
MAX_MEAN, MAX_SD, MAX_RANGE = 400, 25, (350, 450)

# when the same id appears with different labels, the earlier source in this list wins
PRIORITY = ["sheet-4", "sheet-CV", "sheet-SC", "v2-human", "v1v2-test", "v1-clean", "v1-orig-tune", "v2-agree", "v2-impresso-ads"]


def jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip() and not l.startswith("#")]


def git_ids(path):
    out = subprocess.run(["git", "show", f"{ORIG_V1_COMMIT}:{path}"], capture_output=True, text=True, check=True).stdout
    return {json.loads(l)["id"] for l in out.splitlines() if l.strip()}


def sheet_rows(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        r = list(csv.reader(f))
    return [dict(zip(r[1], row)) for row in r[2:]]  # row 0 is a banner, row 1 the header


def load_sheet(name):
    rows = []
    for r in sheet_rows(HERE / SHEETS[name]):
        if name in ("sheet-CV", "sheet-SC"):
            verdict = r["Your Verdict"].strip()
            if verdict not in ("ad", "non-ad"):  # blank, Mixed, Skip
                continue
            rows.append(dict(id=r["Article URL"].rstrip("/").split("/")[-1], label=verdict, ft=r["Article Text"].strip()))
        else:  # same rules as v2's clean_review_csv_to_jsonl.py, but rows without a decision are dropped
            decision = r["Your Decision"].strip()
            if r["Unsure"].strip().upper() == "TRUE" or not decision:
                continue
            label = "ad" if decision == "ann_ads_public_notices" else "non-ad"
            rows.append(dict(id=r["id"].strip(), label=label, ft=r["Text"].strip()))
    return rows


def main():
    orig_v1 = git_ids("fine-tuning-data/ads_3800_finetuning.jsonl") | git_ids("fine-tuning-data/non_ads_3800_finetuning.jsonl")
    # original hand-annotated v1 tuning set (100 + 100), carried into v2's tuning set
    orig_v1_tune = git_ids("fine-tuning-data/ads_100_for_hyperparameters.jsonl") | git_ids("fine-tuning-data/non_ads_100_for_hyperparameters.jsonl")
    agree = {x["id"] for x in jsonl(V2PREP / "ads-nonads_inspection_sample_ft_agree_all.jsonl")}
    human = {x["id"] for x in jsonl(V2PREP / "human_annotations.jsonl")}
    # v2 rows from sheets 2 / 3.5 that had no decision (v2 turned them into non-ads)
    no_decision = {"ZBT-1867-01-31-a-i0007", "DCWR-1882-12-16-a-i0018", "PDHD-1878-10-05-a-i0067", "KEAD-1899-07-29-a-i0098"}

    rows, dropped = [], collections.Counter()

    # cleaned v1 (train + tuning)
    for c, label in (("ads", "ad"), ("non_ads", "non-ad")):
        for f in (f"{c}_3725_finetuning.jsonl", f"{c}_200_for_hyperparameters.jsonl"):
            for x in jsonl(V1 / f):
                rows.append(dict(id=x["id"], label=label, ft=x["ft"], lg=x.get("lg"), source="v1-clean"))

    # v2 (train + tuning), minus the original v1 3800 part
    for c, label in (("ads", "ad"), ("non_ads", "non-ad")):
        for f in (f"{c}_8623_finetuning.jsonl", f"{c}_300_for_hyperparameters.jsonl"):
            for x in jsonl(V2 / f):
                i = x["id"]
                if i in orig_v1:
                    dropped["v2 row from original v1 3800 (replaced by cleaned v1)"] += 1
                    continue
                if i in no_decision:
                    dropped["v2 row with no human decision"] += 1
                    continue
                if i in human:
                    src = "v2-human"
                elif i in agree:
                    src = "v2-agree"
                elif i in orig_v1_tune:
                    src = "v1-orig-tune"
                else:
                    src = "v2-impresso-ads" if label == "ad" else "v2-other"
                rows.append(dict(id=i, label=label, ft=x["ft"], lg=x.get("lg"), source=src))

    # v1/v2 test set (identical files in both versions)
    for c, label in (("ads", "ad"), ("non_ads", "non-ad")):
        for x in jsonl(V2 / f"{c}_100_for_testing.jsonl"):
            rows.append(dict(id=x["id"], label=label, ft=x["ft"], lg=x.get("lg"), source="v1v2-test"))

    for name in SHEETS:
        for x in load_sheet(name):
            rows.append(dict(x, lg=None, source=name))

    kept = rows

    # deduplicate by id
    rank = lambda r: PRIORITY.index(r["source"]) if r["source"] in PRIORITY else len(PRIORITY)
    by_id = collections.defaultdict(list)
    for r in kept:
        by_id[r["id"]].append(r)
    dup_same, dup_conflict, final = collections.Counter(), collections.Counter(), []
    conflicts = []
    for i, group in by_id.items():
        group.sort(key=rank)
        final.append(group[0])
        for other in group[1:]:
            key = f"{group[0]['source']} <-> {other['source']}"
            if other["label"] == group[0]["label"]:
                dup_same[key] += 1
            else:
                dup_conflict[key] += 1
                conflicts.append((i, group[0]["source"], group[0]["label"], other["source"], other["label"]))

    # length trimming: each row gets its own min / max character limit, drawn from a normal
    # distribution (min ~ N(20, 2.5) clipped to 15-25, max ~ N(400, 25) clipped to 350-450).
    # Shorter than min -> removed; longer than max -> only the first max characters are kept.
    # Done before text dedup (truncation can create new identical texts) and before balancing.
    rng = random.Random(42)
    too_short, truncated, trimmed = collections.Counter(), collections.Counter(), []
    for r in sorted(final, key=lambda r: r["id"]):
        lo = round(min(max(rng.gauss(MIN_MEAN, MIN_SD), MIN_RANGE[0]), MIN_RANGE[1]))
        hi = round(min(max(rng.gauss(MAX_MEAN, MAX_SD), MAX_RANGE[0]), MAX_RANGE[1]))
        text = r["ft"].strip()
        if len(text) < lo:
            too_short[(r["source"], r["label"])] += 1
            continue
        if len(text) > hi:
            truncated[(r["source"], r["label"])] += 1
            text = text[:hi]
        trimmed.append(dict(r, ft=text))
    final = trimmed

    # exact-text duplicates under different ids
    by_text = collections.defaultdict(list)
    for r in final:
        t = " ".join(r["ft"].split())
        if t:
            by_text[t].append(r)
    text_same, text_conflict, final2 = collections.Counter(), collections.Counter(), []
    removed = set()
    for t, group in by_text.items():
        if len(group) < 2:
            continue
        group.sort(key=rank)
        for other in group[1:]:
            key = f"{group[0]['source']} <-> {other['source']}"
            (text_same if other["label"] == group[0]["label"] else text_conflict)[key] += 1
            removed.add(id(other))
    final = [r for r in final if id(r) not in removed]

    # balance the classes: randomly drop the surplus from the larger class
    ads = sorted((r for r in final if r["label"] == "ad"), key=lambda r: r["id"])
    non = sorted((r for r in final if r["label"] == "non-ad"), key=lambda r: r["id"])
    bigger, smaller = (ads, non) if len(ads) > len(non) else (non, ads)
    surplus = random.Random(42).sample(bigger, len(bigger) - len(smaller))
    print("Removed to balance classes:", dict(collections.Counter(r["source"] for r in surplus)))
    surplus_ids = {id(r) for r in surplus}
    final = [r for r in final if id(r) not in surplus_ids]

    for c, label in (("ads", "ad"), ("non_ads", "non-ad")):
        with open(HERE / f"v3_pool_{c}.jsonl", "w", encoding="utf-8") as f:
            for r in sorted((r for r in final if r["label"] == label), key=lambda r: r["id"]):
                f.write(json.dumps(dict(id=r["id"], lg=r["lg"], ft=r["ft"], type=label, source=r["source"]), ensure_ascii=False) + "\n")

    print("Dropped:", dict(dropped))
    print("Removed as too short:", dict(too_short), "total", sum(too_short.values()))
    print("Truncated to max length:", dict(truncated), "total", sum(truncated.values()))
    print("Same-id duplicates, same label (kept first):", dict(dup_same))
    print("Same-id duplicates, CONFLICTING label (kept first):", dict(dup_conflict))
    for c in conflicts:
        print("   ", *c)
    print("Same-text duplicates, same label:", dict(text_same))
    print("Same-text duplicates, CONFLICTING label:", dict(text_conflict))
    table = collections.Counter((r["source"], r["label"]) for r in final)
    print(f"\n{'source':18} {'ads':>6} {'non-ads':>8}")
    for s in PRIORITY + ["v2-other"]:
        if table[(s, 'ad')] or table[(s, 'non-ad')]:
            print(f"{s:18} {table[(s, 'ad')]:6} {table[(s, 'non-ad')]:8}")
    print(f"{'TOTAL':18} {sum(v for (s, l), v in table.items() if l == 'ad'):6} {sum(v for (s, l), v in table.items() if l == 'non-ad'):8}")


if __name__ == "__main__":
    main()
