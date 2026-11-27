# How the v1 training data was sampled

How the v1 training data (`training-data/v1/`) was put together, in Sep–Oct 2025. Ads come from items impresso already labels as ads. Non-ads come from articles whose topics all look like non-ad topics, plus some hand-checking. A 4-fold cross-validation then moved non-ads that turned out to be ads. Scripts are in [`training-data-preparation-v1/`](../training-data-preparation-v1/).

Most of this was reconstructed from the working files in the git tag `archive/saving_work` (folders `ads_files/`, `non-ads-stuff/`, `non_ads_files/`, `cleaning_topics/`) and from the local cross-validation files. Some steps have no script or note left, and those are marked **not recorded**.

## Ads

1. **10,000 ad IDs** (`ads_files/ads_articles_10000.jsonl`) were taken from content items that impresso labels as ads (`tp: "ad"`). They come from 52 newspapers, mostly EXP, IMP, LLE, GDL and JDG. *How the 10,000 were picked is not recorded.*
2. **Attach text** from S3 (`s3_compiler.py`), then **filter** with `clean_jsonl.py` (minimum text length 15 characters). **9,485** were left.
3. **Random subsets:** 5,000 were taken from those, then 4,000 from the 5,000. *The script and seed are not recorded.*
4. **Split the 4,000** into 3,800 for training, 100 for tuning and 100 for testing, with no overlap. The README says the tuning and test sets were hand-checked. *For ads, no notes from that check survive.*

No v1 ad is tagged German: they are tagged French or have no language tag. A simple word check finds only about 114 German-looking ads among the untagged ones, for example from luxwort, tageblatt and DTT.

## Non-ads

impresso has no "non-ad" label, so non-ads were selected by topic.

1. **Tag the topics.** For each topic model (`tm-de-all-v2.0`, `tm-fr-all-v2.0`, `tm-lb-all-v2.1`, 100 topics each), both `gpt-4o-mini` and `deepseek-chat` tagged each topic as ad, non-ad or unknown, based on its top words (`gpt_tagger.py`, `deepseek_tagger.py`). Where they disagreed, the topic became `unknown` (`comparer_tagger.py`).
   - Non-ad topics: **80 de, 88 fr, 69 lb (237)**. They are listed in `cleaning_topics/non_ads.json` (`collect_non_ads.py`) and in [`topics_non_ads_filter.jq`](../training-data-preparation-v1/helper-scripts-for-data-preparation/topics_non_ads_filter.jq).
2. **Select articles** from the topic-model output on S3 (`s3_multi_prefix_runner.py` with that jq filter). An article is kept only if **all** of its topics are non-ad topics.
   - From those, **10,000 article IDs** were sampled (`non_ads_article_ids_10000.jsonl`: 8,297 fr, 1,700 de, 3 lb).
3. **Training pool:** a random 5,000 of those 10,000 got their text attached and were filtered, leaving **4,000** (`non_ads_4000_finetuning.jsonl`). The shortest item in it is 121 characters and the longest about 3,000. *The exact filter settings are not recorded.*
4. **Tuning set (hand-checked):** a separate random 1,000 of the 10,000 got text and were filtered, leaving 126.
   - These were checked by hand (`first_non_ads_sorting.txt`): 23 were marked as ads and removed, leaving 103. 100 of them became the tuning set.
5. **Test set (hand-checked):** 151 items from the 4,000 pool were checked by hand (`second_non_ads_sorting.txt`), and 24 were marked as ads.
   - The test set has 100 non-ads: 97 of the checked items, 2 other items from the 4,000 pool and 1 item from outside it.
6. **3,800 for training** (`non_ads_3800_finetuning.jsonl`): the 4,000 pool minus the test items and a few others. It shares no IDs with the tuning or test sets.

## Original v1 sets (before cleaning)

| | Ads | Non-ads |
|---|---|---|
| Training | 3,800 | 3,800 |
| Tuning | 100 | 100 |
| Test | 100 | 100 |

These are the "original 3,800 + 3,800" that v2 later built on. They exist only in git history, for example at commit `db1e738` under `fine-tuning-data/`.

## Cross-validation cleaning (Oct 2025)

Scripts and per-fold results are in [`cross-validation-cleaning/`](../training-data-preparation-v1/cross-validation-cleaning/). The fold data is only on the local machine.

1. **722 of the 3,800 training non-ads were swapped** for other articles before the CV. The CV used [`non_ads_3800.jsonl`](../training-data-preparation-v1/helper-scripts-for-data-preparation/non_ads_3800.jsonl): 3,078 of the original non-ads plus 722 other articles from the same 10,000-article topic sample. *The reason is not recorded.*
   - 77 of the 722 are test-set non-ads, so this swap put test items into training.
2. **4 folds.** The 3,800 + 3,800 were split into 4 folds. Each time, a model was trained on 3 folds (2,850 per class) and predicted the 4th (950 per class).
3. **Review the disagreements.**
   - 132 ads were predicted as non-ads. None of them were changed.
   - 237 non-ads were predicted as ads (`predictions/non_ads_predictions_dissagree.jsonl`). After looking at the article pages (`split_jsonl_agreement.py`, `jsonl2url.py`), **75 were moved to the ads file**, and the other 162 stayed non-ads.
4. **Rebalance.** That left 3,875 ads and 3,725 non-ads (`all_data_cleaned.jsonl/`). 150 random ads were removed: 147 original ads and 3 of the moved non-ads. This matches `filter.py`, which drops 150 random lines. The result was **3,725 + 3,725**.
5. **New tuning set, 200 + 200.**
   - Ads: the original 100 tuning ads plus all 100 test ads.
   - Non-ads: 2 from the original tuning set, 16 test non-ads and 182 other articles from the 10,000-article topic sample.

So no items were dropped for being wrong. The only label fix was moving 75 non-ads to ads, 72 of which are in the final set. The 147 + 3 that left were removed at random to balance the classes.

The final training ads file still has 72 rows with `"type": "non-ad"`: the moved items, whose field was never updated. Training uses the file, not the field, so they count as ads.

## Final v1 data

| File (`training-data/v1/`) | Ads | Non-ads |
|---|---|---|
| `*_3725_finetuning.jsonl` | 3,725 (3,653 original ads + 72 moved non-ads) | 3,725 |
| `*_200_for_hyperparameters.jsonl` | 200 | 200 |

There is no clean test set for v1. The shared 100 + 100 test set overlaps v1's tuning set (100 ads, 16 non-ads) and its training set (77 non-ads).

Text length: the median is about 290 characters for ads and about 1,170 for non-ads. Non-ads are 2,539 fr, 937 untagged, 247 de and 2 en.

## Open issues

- **Ads have almost no German** (about 114, none tagged `de`), while 247 non-ads are tagged `de`. The model may partly learn "German means non-ad".
- **Non-ads are much longer than ads.** The model may partly learn "long means non-ad".
- **The test set leaked into training**, through the 722-item swap and the new tuning set.
- **Missing records:** how the 10,000 ad IDs were picked, the non-ad text-filter settings, the seeds of the random subsets, and why 722 non-ads were swapped.
