#!/usr/bin/env python3
"""Build the v3 candidate pool: v2 data with the original v1 3800+3800 swapped for the
cleaned v1 set, plus the human annotations v2 did not use (sheets 4, CV, SC).

Run from the repo root (needs the S3 keys in .env for the OCR-quality step and
OPENAI_API_KEY in .env for the relabelling step):
    .venv/bin/python training-data-preparation-v3/build_v3_pool.py               # with relabelling
    .venv/bin/python training-data-preparation-v3/build_v3_pool.py --no-relabel  # without

Writes training-data-preparation-v3/v3_pool_{ads,non_ads}.jsonl (each row has a "source"
field) and prints a summary plus every duplicate / label conflict found.
The v1/v2 test set (100 + 100, the same files in both versions) is included in the pool.
"""
import argparse
import bz2
import collections
import hashlib
import time
import csv
import json
import os
import random
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import boto3
import requests
from dotenv import load_dotenv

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

# impresso OCR quality scores (one file per newspaper-year); rows below the threshold are dropped,
# rows without a score are kept. Scores are cached locally so re-runs don't hit S3 again.
OCRQA_BUCKET, OCRQA_PREFIX = "42-processed-data-final", "ocrqa/ocrqa-ocrqa-wp_v1.0.6_v1-0-1"
OCRQA_MIN = 0.5
OCRQA_CACHE = HERE / "ocrqa_scores.json"

# relabelling with OpenAI under the official ann_ads_public_notices definition. Ground truth is kept:
# human annotations and impresso's own ad labels (cleaned-v1 ads, v2 impresso ads). Only labels that
# came from the v1 model / v2 OpenAI agreement (v2-agree) or from topic selection (cleaned-v1 non-ads)
# are sent.
# The new label replaces the old one. Answers are cached, so re-runs cost nothing.
RELABEL_MODEL = "gpt-6-luna"
def needs_relabel(r):
    return r["source"] == "v2-agree" or (r["source"] == "v1-clean" and r["label"] == "non-ad")
RELABEL_CACHE = HERE / "relabel_cache.json"
RELABEL_CHANGES = HERE / "relabel_changes.jsonl"
# same as v2's openai_compare_ad_classification.py, with the official definition of ads added
RELABEL_INSTRUCTIONS = (
    "You classify historical newspaper texts into one of two labels only: "
    "'ad' or 'non-ad'. "
    "Return 'ad' if the text is any form of advertisement, commercial notice, "
    "classified ad, service offer, product offer, recruitment ad, auction ad, "
    "or promotional notice, or any other content placed or paid for by a party other than "
    "the newspaper, or a formal notice required by law or convention. This includes: "
    "death, birth and marriage announcements placed by families or institutions; "
    "auction, tender, bankruptcy and other legal notices; court summons and "
    "government-mandated public notices; cinema and event advertisements. "
    "Ask: is there an identifiable external sender who is not a journalist, and is "
    "publication likely paid for or legally required? If yes, return 'ad'. "
    "Return 'non-ad' for obituaries or necrologies written by the editorial team, "
    "government-produced recurring informational tables, recurring programme listings, "
    "and everything else. "
    "Use only the provided text. Do not explain your answer."
)
RELABEL_SCHEMA = {
    "type": "object",
    "properties": {"classification": {"type": "string", "enum": ["ad", "non-ad"]}},
    "required": ["classification"],
    "additionalProperties": False,
}

# when the same id appears with different labels, the earlier source in this list wins
PRIORITY = ["sheet-4", "sheet-CV", "sheet-SC", "v2-human", "v1v2-test", "v1-clean", "v1-orig-tune", "v2-agree", "v2-impresso-ads"]


def jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip() and not l.startswith("#")]


def git_ids(path):
    out = subprocess.run(["git", "show", f"{ORIG_V1_COMMIT}:{path}"], capture_output=True, text=True, check=True).stdout
    return {json.loads(l)["id"] for l in out.splitlines() if l.strip()}


def ocrqa_scores(ids):
    """Return {id: ocrqa score} for the given ids, from the local cache or S3."""
    cache = json.loads(OCRQA_CACHE.read_text()) if OCRQA_CACHE.exists() else {"files_done": [], "scores": {}}
    groups = {re.match(r"(.+)-(\d{4})-\d{2}-\d{2}-", i).group(1, 2) for i in ids}
    todo = [g for g in groups if f"{g[0]}-{g[1]}" not in cache["files_done"]]
    if todo:
        load_dotenv(HERE.parent / ".env")
        s3 = boto3.client("s3", aws_access_key_id=os.environ["SE_ACCESS_KEY"],
                          aws_secret_access_key=os.environ["SE_SECRET_KEY"], endpoint_url=os.environ["SE_HOST_URL"])
        wanted = set(ids)

        def fetch(g):
            key = f"{OCRQA_PREFIX}/{g[0]}/{g[0]}-{g[1]}.jsonl.bz2"
            try:
                data = bz2.decompress(s3.get_object(Bucket=OCRQA_BUCKET, Key=key)["Body"].read()).decode("utf-8")
            except s3.exceptions.NoSuchKey:
                return g, {}
            found = {}
            for line in data.splitlines():
                if line.strip():
                    row = json.loads(line)
                    if row.get("ci_id") in wanted and row.get("ocrqa") is not None:
                        found[row["ci_id"]] = row["ocrqa"]
            return g, found

        print(f"Fetching OCR quality scores for {len(todo)} newspaper-years from S3 ...")
        with ThreadPoolExecutor(16) as pool:
            for g, found in pool.map(fetch, todo):
                cache["scores"].update(found)
                cache["files_done"].append(f"{g[0]}-{g[1]}")
        OCRQA_CACHE.write_text(json.dumps(cache))
    return {i: cache["scores"][i] for i in ids if i in cache["scores"]}


def relabel(rows):
    """Return {id: 'ad'|'non-ad'} from RELABEL_MODEL for the given rows (cached), plus token usage."""
    key = hashlib.sha256((RELABEL_MODEL + RELABEL_INSTRUCTIONS).encode()).hexdigest()[:12]
    cache = json.loads(RELABEL_CACHE.read_text()) if RELABEL_CACHE.exists() else {}
    done = cache.setdefault(key, {})
    todo = [r for r in rows if r["id"] not in done]
    if todo:
        load_dotenv(HERE.parent / ".env")
        headers = {"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}", "Content-Type": "application/json"}

        def classify(r):
            payload = {
                "model": RELABEL_MODEL,
                "store": False,
                "instructions": RELABEL_INSTRUCTIONS,
                "input": f"Classify this text:\n\n{r['ft']}",
                "max_output_tokens": 64,
                "reasoning": {"effort": "none"},  # answer directly; reasoning would eat the output budget
                "text": {"format": {"type": "json_schema", "name": "ad_classification_result",
                                    "strict": True, "schema": RELABEL_SCHEMA}},
            }
            for attempt in range(8):
                try:
                    resp = requests.post("https://api.openai.com/v1/responses", headers=headers, json=payload, timeout=60)
                    if resp.status_code in (408, 409, 429, 500, 502, 503, 504):
                        raise RuntimeError(f"retryable {resp.status_code}")
                    if resp.status_code != 200:  # other errors won't go away by retrying
                        print(f"  {r['id']}: HTTP {resp.status_code} {resp.text[:200]}")
                        return r["id"], None
                    out = resp.json()
                    text = "".join(c["text"] for o in out["output"] if o.get("type") == "message"
                                   for c in o["content"] if c.get("type") == "output_text")
                    usage = out.get("usage", {})
                    return r["id"], {"label": json.loads(text)["classification"],
                                     "in": usage.get("input_tokens", 0), "out": usage.get("output_tokens", 0)}
                except (requests.RequestException, RuntimeError, ValueError, KeyError) as e:
                    if attempt == 7:
                        print(f"  giving up on {r['id']}: {e}")
                        return r["id"], None
                    time.sleep(2 ** attempt)

        print(f"Relabelling {len(todo)} rows with {RELABEL_MODEL} ...")
        with ThreadPoolExecutor(16) as pool:
            for n, (i, res) in enumerate(pool.map(classify, todo), 1):
                if res:
                    done[i] = res
                if n % 500 == 0:
                    RELABEL_CACHE.write_text(json.dumps(cache))
                    print(f"  {n}/{len(todo)}")
        RELABEL_CACHE.write_text(json.dumps(cache))
    return {r["id"]: done[r["id"]] for r in rows if r["id"] in done}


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
    p = argparse.ArgumentParser(description="Build the v3 candidate pool.")
    p.add_argument("--no-relabel", dest="relabel", action="store_false",
                   help=f"Skip the {RELABEL_MODEL} relabelling step (gives the pool without it)")
    args = p.parse_args()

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

    # OCR quality: drop rows whose impresso OCR score is below OCRQA_MIN; keep rows without a score
    scores = ocrqa_scores([r["id"] for r in final])
    low_ocr = collections.Counter((r["source"], r["label"]) for r in final if r["id"] in scores and scores[r["id"]] < OCRQA_MIN)
    no_score = collections.Counter(r["label"] for r in final if r["id"] not in scores)
    final = [r for r in final if not (r["id"] in scores and scores[r["id"]] < OCRQA_MIN)]

    # letter ratio: drop rows with more than twice as many non-letter characters as letters
    # (whitespace not counted); catches OCR junk that the OCR score misses
    def junk(text):
        letters = sum(c.isalpha() for c in text)
        others = sum(1 for c in text if not c.isalpha() and not c.isspace())
        return others > 2 * letters
    low_letters = collections.Counter((r["source"], r["label"]) for r in final if junk(r["ft"]))
    final = [r for r in final if not junk(r["ft"])]

    # ground truth = human annotations + impresso's own ad labels; marked before relabelling,
    # so rows whose label is changed by the relabelling are never counted as ground truth
    for r in final:
        r["ground_truth"] = not needs_relabel(r)

    # relabel non-ground-truth rows with OpenAI under the official definition of ads
    flips, usage = collections.Counter(), {"in": 0, "out": 0, "rows": 0}
    if args.relabel:
        results = relabel([r for r in final if needs_relabel(r)])
        changed = []
        for r in final:
            res = results.get(r["id"])
            if not res:
                continue
            usage["in"] += res["in"]
            usage["out"] += res["out"]
            usage["rows"] += 1
            if res["label"] != r["label"]:
                flips[(r["source"], f"{r['label']} -> {res['label']}")] += 1
                changed.append(dict(id=r["id"], source=r["source"], old=r["label"], new=res["label"], ft=r["ft"]))
                r["label"] = res["label"]
        with open(RELABEL_CHANGES, "w", encoding="utf-8") as f:
            for c in changed:
                f.write(json.dumps(c, ensure_ascii=False) + "\n")

    # balance the classes: drop the surplus from the larger class, taking random non-ground-truth
    # rows first; ground truth (human labels, impresso ads) is only touched if that isn't enough
    ads = sorted((r for r in final if r["label"] == "ad"), key=lambda r: r["id"])
    non = sorted((r for r in final if r["label"] == "non-ad"), key=lambda r: r["id"])
    bigger, smaller = (ads, non) if len(ads) > len(non) else (non, ads)
    n_drop = len(bigger) - len(smaller)
    rng = random.Random(42)
    other = [r for r in bigger if not r["ground_truth"]]
    truth = [r for r in bigger if r["ground_truth"]]
    surplus = rng.sample(other, min(n_drop, len(other)))
    if n_drop > len(other):
        print(f"WARNING: removing {n_drop - len(other)} ground-truth rows to balance the classes")
        surplus += rng.sample(truth, n_drop - len(other))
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
    print(f"Removed for OCR quality < {OCRQA_MIN}:", dict(low_ocr), "total", sum(low_ocr.values()))
    print("Kept without an OCR score:", dict(no_score))
    print("Removed for non-letters > 2x letters:", dict(low_letters), "total", sum(low_letters.values()))
    if args.relabel:
        print(f"Relabelled with {RELABEL_MODEL}: {usage['rows']} rows, tokens in {usage['in']} / out {usage['out']}")
        print("Label changes:", dict(flips), "total", sum(flips.values()), f"(listed in {RELABEL_CHANGES.name})")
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
