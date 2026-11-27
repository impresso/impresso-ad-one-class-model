# How the v2 training data was sampled

How the v2 training data (`fine-tuning-data/v2/`) was put together. Labels come from three sources: the v1 model and an OpenAI model where they agree, a human where they disagree, and impresso's existing ad labels to add more ads. All scripts are in [`data_preparation_second_finetuning/`](../data_preparation_second_finetuning/). The step-by-step script table is in the [README](../README.md#v2-data-mar-may-2026).

## Steps

1. **Sample 1 ad + 1 non-ad per newspaper-year**, using the v1 model's predictions on S3 (`content-item-classification-base-multilingual_v1-0-0`, articles only). The script is `sample_balanced_articles.py` with seed 42.
   - An ID-only run gave 5,892 newspaper-years, or **11,784 rows** (`ads-nonads_inspection_sample.jsonl`).
   - The run that was actually used also fetched the text (`--text-root s3://122-rebuilt-final/`). It only accepted items whose text is **1–400 characters** long. Newspaper-years without both an ad and a non-ad of that length were dropped. That left 5,592 newspaper-years, or **11,184 rows** (`..._ft.jsonl`).
   - This is a different random draw from the 11,784 rows, not a filtered subset of them.
2. **OpenAI check.** `gpt-5.4-mini` labelled the same 11,184 rows (`openai_compare_ad_classification.py`).
   - **Agree: 6,715** (1,914 ad / 4,801 non-ad). Kept with that label and not checked by a human.
   - **Disagree: 4,469.** In 3,678 of these, v1 said ad and OpenAI said non-ad. (The file has 4,471 lines because it also holds a comment line and a blank line.)
3. **Filter the disagreements** (`filter_ft_jsonl.py`). Rows with no letters or fewer than 100 characters were dropped. That left **1,732**.
4. **Human review of 850 of them**, in two newspaper-balanced batches (`sample_balanced_by_newspaper.py`, seed 42): 300 rows, then 550 more from the remaining rows.
   - **532 kept (310 ad / 222 non-ad).** Rows marked "Unsure" were dropped (`clean_review_csv_to_jsonl.py`), and the kept rows are in `human_annotations.jsonl`.
   - The human sided with OpenAI 364 times and with v1 168 times.
5. **Combine:** 6,715 agreed + 532 human-labelled = **7,247 rows** (2,224 ad / 5,023 non-ad).
6. **Add ads to balance the classes.**
   - `sample_one_ad_per_newspaper_year.py` (seed 42) took 1 random item per newspaper-year from items impresso already labels as ads (`s3://122-rebuilt-final/`). That gave 5,589 ads.
   - `sample_rebuilt_ads_into_new_data.py` then took **2,800** of those at random, skipping any already in the data. No seed is recorded for this step.
   - Result: **10,047 rows**.
7. **Deduplicate** against the v1 train, tuning and test files (`deduplicate_new_data_all.py`). This removed 1 ad, leaving **10,046 rows, or 5,023 per class**.
8. **Append the original v1 data** (3,800 + 3,800), giving **8,823 per class**. These are the files from *before* v1's cross-validation cleaning, not the cleaned 3,725 + 3,725 set (see the README's known issues).
9. **Build the tuning set.** 200 random rows per class were moved into it (`move_ads_to_hyperparameters.py`). It already held the original 100 + 100, so it grew to **300 + 300**. That leaves **8,623 per class for training**.

The test set (100 + 100) is the original v1 test set, unchanged. It shares no IDs with the training or tuning data. All 7,247 rows from step 5 are in the final train or tuning files.

## Human-review sheets (Google Sheets)

| Sheet "Impresso Ad Classifier - …" | What it is | Used in v2? |
|---|---|---|
| Assessment - 2 | the 300-row batch | yes |
| Assessment - 3.5 | the 550-row batch | yes |
| Assessment - 3 | corrupted copy of 3.5, never annotated | no |
| ASsessment - 4 | 540 more of the remaining disagreements (`..._remaining_remaining_sampled_540.jsonl`), annotated | no: available for v3 |
| Assessment (CV) | half complete | no: available for v3 |
| Assessment SC | half complete | no: available for v3 |

The annotations for sheet 4 exist only in Google Sheets. The exported copy in the repo has no decisions in it.

## Ideas for v3

- Use the annotated sheet 4 (540 rows).
- A stronger OpenAI model for the agreement check.
- Start from the cleaned v1 set (`fine-tuning-data/v1/`) instead of the original 3,800 + 3,800.
- Rethink the 400-character limit in step 1. It means the relabelled data contains only short items.
