# How the v3 training data was sampled

How the v3 candidate pool was put together. It uses no new model labelling. It starts from the final v2 data, puts the **cleaned** v1 set in place of the original v1 3,800 + 3,800, and adds the v1/v2 test set and the human annotations that v2 didn't use. Everything is done by one script, [`training-data-preparation-v3/build_v3_pool.py`](../training-data-preparation-v3/build_v3_pool.py), run from the repo root. The inputs are the five Google Sheets exported as CSV into the same folder. For how the earlier data was built, see [training-data-sampling-v1.md](training-data-sampling-v1.md) and [training-data-sampling-v2.md](training-data-sampling-v2.md).

Output: `training-data-preparation-v3/v3_pool_ads.jsonl` and `v3_pool_non_ads.jsonl`, with **9,018 per class**. Every text is between 15 and 450 characters long. Every row has a `source` field. The pool is not yet split into training, tuning and test sets.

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
9. **Balance the classes.** That left 9,167 ads and 9,018 non-ads, so 149 random ads were removed (seed 42), giving **9,018 per class**.

No label conflicts were found, either between IDs or between identical texts.

## Composition

| Source | Ads | Non-ads |
|---|---|---|
| Sheet 4 (new) | 278 | 204 |
| Sheet CV (new) | 12 | 26 |
| Sheet SC (new) | 2 | 37 |
| v2 human review (sheets 2 + 3.5) | 305 | 218 |
| v1/v2 test set | 97 | 100 |
| Cleaned v1 (training + tuning) | 3,738 | 3,832 |
| Original v1 tuning set (not already in cleaned v1) | 0 | 64 |
| v2 rows where v1 and OpenAI agreed | 1,865 | 4,537 |
| v2 impresso-labelled ads | 2,721 | 0 |
| **Total** | **9,018** | **9,018** |

The random balancing in step 9 removed 69 cleaned-v1 ads, 39 impresso ads, 26 agreed ads, 7 sheet-4 ads, 5 v2-human ads, 2 test ads and 1 CV ad.

After trimming, the text (`ft`) totals about 426K words for ads and 483K for non-ads. The median length is 301 characters (50 words) for ads and 353 characters (56 words) for non-ads, so the two classes are now similar in length.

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

- **No held-out test set.** The v1/v2 test set is now in the pool, so v3 can't be compared with v2 on it. A new test set has to be held out from the pool, or annotated separately.
- **Short text:** the trimming removed the worst junk, but 1,077 rows are still under 100 characters, and 6 have no letters at all.
- **Texts are cut mid-word.** The maximum-length cut takes the first *max* characters exactly, so most cut texts end in the middle of a word.
- **SC labels official announcements as non-ads.** 18 SC rows are tagged "category official announcements" and labelled non-ad. Sheets 2, 3.5 and 4 count public notices as ads (`ann_ads_public_notices`), so the two label definitions differ.
- **No tuning split yet.** v2 used 300 + 300.
