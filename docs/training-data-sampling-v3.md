# How the v3 training data was sampled

How the v3 candidate pool was put together. It starts from the final v2 data, puts the **cleaned** v1 set in place of the original v1 3,800 + 3,800, and adds the v1/v2 test set and the human annotations that v2 didn't use. Then it cleans the texts and relabels everything that isn't ground truth with an OpenAI model, under the official definition of an ad. **Ground truth** means human annotations and impresso's own ad labels. Everything is done by one script, [`training-data-preparation-v3/build_v3_pool.py`](../training-data-preparation-v3/build_v3_pool.py), run from the repo root with `.venv/bin/python`. It needs the S3 keys in `.env` for the OCR-quality step and `OPENAI_API_KEY` for the relabelling step. Pass `--no-relabel` to skip the relabelling (step 11). The inputs are the five Google Sheets exported as CSV into the same folder. For how the earlier data was built, see [training-data-sampling-v1.md](training-data-sampling-v1.md) and [training-data-sampling-v2.md](training-data-sampling-v2.md).

Output: `training-data-preparation-v3/v3_pool_ads.jsonl` and `v3_pool_non_ads.jsonl`, with **8,002 per class**. Every text is between 15 and 450 characters long. Every row has a `source` field. [`split_v3.py`](../training-data-preparation-v3/split_v3.py) then splits the pool into test, tuning and training files in `training-data/v3/` (see [Splits](#splits)).

## Steps

1. **Start from the final v2 data.** The training and tuning files in `training-data/v2/` together hold 8,923 per class.
2. **Remove the original v1 data from it.**
   - 7,600 rows came from the original (pre-cleaning) v1 3,800 + 3,800. These files only exist in git history, at commit `db1e738`.
   - 4 non-ads came from sheets 2 / 3.5 but had **no decision** filled in. v2's `clean_review_csv_to_jsonl.py` turned them into non-ads anyway.
   - That leaves 5,123 ads / 5,119 non-ads.
3. **Add the cleaned v1 set** (`training-data/v1/`): training 3,725 + tuning 200 per class, so 3,925 + 3,925.
4. **Add the v1/v2 test set**, 100 + 100. v1 and v2 used the same test files, so there is only one set to add.
5. **Add the human annotations v2 didn't use**: sheet 4, CV and SC (see the sheets table below).
   - Sheets 4, 2 and 3.5 use the same rules: rows marked "Unsure" or without a decision are dropped. A decision of `ann_ads_public_notices` counts as **ad**, and every other category counts as non-ad.
   - In CV and SC, only rows with the verdict `ad` or `non-ad` are kept. Blank, `Mixed` and `Skip` rows are dropped.
6. **Deduplicate by article ID.** When an ID appears in more than one source, one copy is kept, chosen by this priority: sheet 4 > CV > SC > v2 human > v1/v2 test > cleaned v1 > original v1 tuning > v2 agreed > impresso ads. 329 duplicates were found, all with the same label:
   - 193 between the test set and cleaned v1. Cleaned v1 contained 100 test ads in its tuning set, and 77 + 16 test non-ads in its training and tuning sets.
   - 136 between cleaned v1 and the original v1 tuning set (100 ads, 36 non-ads).
7. **Trim by length.** Each row gets its own minimum and maximum length, drawn from a normal distribution (seed 42):
   - minimum: mean 20 characters, standard deviation 2.5, kept within 15–25
   - maximum: mean 400 characters, standard deviation 25, kept within 350–450

   Texts shorter than their minimum are **removed**, and texts longer than their maximum are **cut** to their first *max* characters.
   - Removed: **343**, mostly OCR junk: 263 v2-agreed non-ads, 23 v2-agreed ads, 37 impresso ads, 17 cleaned-v1 ads, 2 SC non-ads and 1 test ad.
   - Cut: **7,130**, mostly cleaned-v1 non-ads (3,386), impresso ads (1,867) and cleaned-v1 ads (1,442).
8. **Deduplicate by text** (identical text under different IDs, ignoring whitespace). This runs after the trimming, because cutting texts can make two of them identical. 4 were removed: 2 impresso ads, 1 cleaned-v1 ad and 1 v2-agreed non-ad. All had the same label.
9. **Filter by OCR quality.** Each row gets impresso's OCR quality score (`s3://42-processed-data-final/ocrqa/ocrqa-ocrqa-wp_v1.0.6_v1-0-1/`, one file per newspaper-year), and rows scoring **below 0.5 are removed**. The scores are cached in `training-data-preparation-v3/ocrqa_scores.json`, so later runs don't download them again.
   - Removed: **64** (49 ads, 15 non-ads).
   - Rows **without a score are kept**: 2,625 ads and 1,929 non-ads (about a quarter of the pool). Their 357 newspapers have no OCR scores at all, mostly English and Luxembourg titles. Dropping them would remove almost all of the English data.
10. **Filter by letter ratio.** Rows with **more than twice as many non-letter characters as letters** are removed. Spaces are not counted. This catches OCR junk that the OCR score misses, for example `.„, f 6Ft 1'.4 0 • ____--- ,, •. •.....`.
    - Removed: **182** (78 ads, 104 non-ads), mostly v2-agreed non-ads (95) and impresso ads (51).
11. **Relabel with OpenAI under the official definition of an ad.** Earlier labels used a narrower idea of "ad". v2's OpenAI prompt listed only commercial ads, and v1's non-ads were picked by topic. So death notices, legal and official notices and club meeting notices often ended up as non-ads, while the human sheets count them as ads (`ann_ads_public_notices`).
    - **What is sent:** only labels that are not ground truth, **10,136 rows** (see the table below):
      - the v2 agreed rows, whose labels came from the v1 model plus OpenAI
      - the cleaned-v1 non-ads, which were picked by topic and never hand-checked

      Ground truth keeps its labels: all human annotations, and every ad labelled by impresso itself (cleaned-v1 ads and v2 impresso ads).
    - **How:** `gpt-6-luna` with reasoning effort `none`, given the v2 prompt (`openai_compare_ad_classification.py`) plus the official definition. The definition includes ads, classifieds, death, birth and marriage notices placed by families or institutions, legal, auction and bankruptcy notices, government-mandated notices, and cinema and event ads, with the test "is there an identifiable external sender who is not a journalist, and is publication likely paid for or legally required?". Editorial obituaries, recurring official tables and recurring listings are non-ads.
    - **Result:** the model's label replaces the old one. **1,239 labels changed** (12% of the rows sent), listed in `training-data-preparation-v3/relabel_changes.jsonl`:
      - 1,067 non-ad → ad: 678 v2-agreed and 389 cleaned-v1 non-ads, mostly death and family notices, meeting notices and official notices
      - 172 ad → non-ad, all v2-agreed, mostly market and price lists and newspaper boilerplate
    - **Answers are cached** in `training-data-preparation-v3/relabel_cache.json` (keyed by model and prompt), so re-runs cost nothing.
    - **Cost:** the rows used now took 3.36M input and 0.16M output tokens, about **$0.42** at $0.10 / $0.50 per million tokens. An earlier run also sent the impresso ads (16,590 rows in total, about **$0.69** actually spent). Those answers are cached but not used.
12. **Balance the classes, keeping all ground truth.** The relabelling turned many non-ads into ads, leaving 9,937 ads against 8,002 non-ads. The 1,935 surplus ads are removed at random (seed 42), but **only from rows that are not ground truth**: v2 agreed rows and relabelled cleaned-v1 rows. Ground truth (human labels and impresso's ad labels) is only touched if there aren't enough other rows, and the script then prints a warning. That didn't happen here.
    - Removed: 1,666 v2-agreed ads and 269 cleaned-v1 rows that the relabelling had turned into ads. The result is **8,002 per class**.
    - Every ground-truth row that passed the filters in steps 7–10 is in the final pool.

### Which labels are ground truth and which were relabelled

| Source | Where the label comes from | In step 11 |
|---|---|---|
| Sheets 2, 3.5, 4 (incl. v2 human review) | human, official definition | **kept** (ground truth) |
| Sheets CV, SC | human, own ad / non-ad judgement | **kept** (ground truth) |
| v1/v2 test set, original v1 tuning set | human, checked in v1 | **kept** (ground truth) |
| Cleaned-v1 ads | impresso's ad label (+ 72 moved to ads by hand in the v1 cleaning) | **kept** (ground truth) |
| v2 impresso ads | impresso's ad label | **kept** (ground truth) |
| Cleaned-v1 non-ads | topic selection | **relabelled** |
| v2 agreed rows | v1 model + `gpt-5.4-mini` agreement | **relabelled** |

### What the relabelling changed

| | Without relabelling (`--no-relabel`) | With relabelling |
|---|---|---|
| Non-ads before balancing | 8,897 | 8,002 (−895: 1,067 became ads, 172 came in from ads) |
| Ads before balancing | 9,042 | 9,937 |
| Ads removed by balancing (all non-ground-truth) | 145 | 1,935 |
| **Final pool per class** | **8,897** | **8,002** |
| Texts under 100 characters (ads / non-ads) | 974 / 86 | 718 / 117 |

So the relabelling moves about 900 notices from the non-ad side to the ad side. The non-ads become the smaller class, and balancing removes almost 2,000 ads, all taken from the relabelled v2-agreed and cleaned-v1 rows. Of the 1,239 changed labels, 522 are in the final pool: 230 v2-agreed and 120 cleaned-v1 rows turned into ads, and 172 v2-agreed rows turned into non-ads.

No label conflicts were found, either between IDs or between identical texts.

## Composition

| Source | Ads | Non-ads |
|---|---|---|
| Sheet 4 (new) | 283 | 201 |
| Sheet CV (new) | 13 | 26 |
| Sheet SC (new) | 2 | 37 |
| v2 human review (sheets 2 + 3.5) | 307 | 213 |
| v1/v2 test set | 97 | 100 |
| Cleaned v1 (training + tuning): ads kept, non-ads relabelled | 3,895 | 3,439 |
| Original v1 tuning set (not already in cleaned v1) | 0 | 64 |
| v2 rows where v1 and OpenAI agreed, relabelled | 720 | 3,922 |
| v2 impresso-labelled ads | 2,685 | 0 |
| **Total** | **8,002** | **8,002** |

Ground truth in the pool: all 7,162 ground-truth ads (3,775 cleaned-v1 impresso ads, 2,685 v2 impresso ads and 702 human-labelled ads) and all 641 human-labelled non-ads. The other 120 cleaned-v1 ads and 230 of the v2-agreed ads were non-ads that step 11 turned into ads. 172 of the v2-agreed non-ads were ads that step 11 turned into non-ads.

The balancing in step 12 removed 1,666 v2-agreed ads and 269 relabelled cleaned-v1 ads. No ground truth was removed.

After all filtering, the text (`ft`) totals about 396K words for ads and 427K for non-ads. The median length is 337 characters (53 words) for ads and 353 characters (56 words) for non-ads, so the two classes are now similar in length.

## Splits

`python training-data-preparation-v3/split_v3.py` (seed 42) writes:

| File (`training-data/v3/`) | Ads | Non-ads | What's in it |
|---|---|---|---|
| `*_230_for_testing.jsonl` | 230 | 230 | **a random sample of the ground truth**: ads from human labels and impresso ad labels, non-ads from human labels |
| `*_300_for_hyperparameters.jsonl` | 300 | 300 | random from the rest; tuning set for `optimize_hyperparams.py` |
| `*_7472_finetuning.jsonl` | 7,472 | 7,472 | everything else; `fine_tune_model.py` holds out 15% of it for validation |

- **Why the test set looks like this:** it contains no relabelled rows, so every test label comes from a human or from impresso. It is drawn fully at random from all ground truth of each class.
  - Ads: 126 cleaned-v1 and 88 v2 impresso ads, plus 16 human-labelled.
  - Non-ads: 82 sheet 4, 72 v2 human review, 24 original v1 tuning, 23 old test set, 18 SC and 11 CV.
- **The half limit:** the test set may never take more than half of a class's ground truth, and the script stops with an error if it would. It takes 3% of the 7,162 ground-truth ads and **36% of the 641 human-labelled non-ads**.
- No article appears in more than one split.
- **Not comparable with v2.** v2 was trained on part of this ground truth (sheets 2 / 3.5, the v2 impresso ads, and the original v1 ads), so scoring v2 on this test set would overrate it. To compare v2 and v3, use only the test rows v2 never saw: sheet 4, CV, SC and the old v1/v2 test set.

## Human-review sheets (Google Sheets)

| Sheet "Impresso Ad Classifier - …" | What it is | Usable (ad / non-ad) | Used in |
|---|---|---|---|
| Assessment - 2 | 300 v1/OpenAI disagreements | 175 (93 / 82) | v2, v3 |
| Assessment - 3.5 | 550 more disagreements | 353 (217 / 136) | v2, v3 |
| Assessment - 3 | corrupted copy of 3.5, never annotated | – | – |
| ASsessment - 4 | 540 more disagreements (`..._remaining_remaining_sampled_540.jsonl`) | 489 (285 / 204) | v3 |
| Assessment CV | 89 articles, about half annotated | 39 (13 / 26) | v3 |
| Assessment SC | the same 89 articles; annotates the rows CV left blank | 41 (2 / 39) | v3 |

Sheets 2, 3.5 and 4 contain only short texts (100–400 characters), because of the limit used when the v2 sample was drawn. The CV / SC texts are full length, up to about 14,500 characters. None of the articles in sheets 4, CV and SC are in any v1 or v2 file.

## Open issues

- **Short text:** the trimming removed the worst junk, but 835 rows are still under 100 characters: 718 ads and 117 non-ads, so the model may learn "short means ad".
- **Some OCR junk is still in.** impresso's OCR score misses most junk: `^ n _ i « de 8 C __ äkt 88…` scores **1.0**. The letter-ratio filter in step 10 removes the worst cases. If spaces are counted, 606 rows are still less than half letters.
- **Texts are cut mid-word.** The maximum-length cut takes the first *max* characters exactly, so most cut texts end in the middle of a word.
- **The relabelling isn't checked.** Spot checks show many correct changes (death notices, meeting notices and official *AVIS* → ad; market price lists and newspaper boilerplate → non-ad), but also some wrong ones, such as editorial articles and society news ("Nous apprenons le mariage…") becoming ads. A human review of `relabel_changes.jsonl` (1,239 rows), or of a sample to measure its accuracy, would show how much to trust it.- **Human-labelled rows still use their old definitions.** SC labels 18 union and club meeting notices ("category official announcements") as non-ads, and the v1/v2 test set and original v1 tuning set were labelled before the official definition. None of these were relabelled.
- **Some test labels use the old definition.** Some test non-ads (from the old test set, the original v1 tuning set, CV and SC) were labelled before the official definition, so a few of them may be notices labelled non-ad.
