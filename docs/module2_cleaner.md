# Module 2: Intelligent Data Cleaning & Transformation (`gatekeeper.cleaner`)

`gatekeeper.cleaner` is the second stage of the **Data Gatekeeper** pipeline. It consumes raw tabular data (and optionally Module 1's `profiling_report.json`) in read-only mode, applies config-driven repairs, and writes `cleaned_data.csv` alongside a deterministic audit log (`cleaning_log.json`).

## Architecture (`src/gatekeeper/cleaner/`)

1. **`schema.py` (`infer_cleaning_schema`, `evaluate_schema_compliance`)**: Infers expected physical/semantic types, valid numeric bounds excluding sentinel placeholders (`365243`, `"XNA"`), allowed categories, and regex string formats.
2. **`cleaning.py` (`replace_sentinels`, `normalize_columns`, `remove_duplicates`)**: Converts configured sentinels to `NaN`, standardises whitespace/dates/category casing, and removes exact and blocked `rapidfuzz` near-duplicates.
3. **`imputation.py` (`impute_missing_values`)**: Applies configurable statistical (`median`, `mean`, `most_frequent`) and ML (`KNNImputer`, `IterativeImputer` with `BayesianRidge`) imputation with automatic subsampled fitting (`max_ml_rows`) for large datasets.
4. **`transform.py` (`transform_features`)**: Extracts interpretable financial features (`AGE_YEARS`, `EMPLOYED_YEARS`, `CREDIT_INCOME_RATIO`, `ANNUITY_INCOME_RATIO`) and supports optional scaling/encoding.
5. **`scoring.py` (`compute_quality_score`, `compare_quality_scores`)**: Computes a deterministic 0–100 quality score across completeness (35%), validity (30%), uniqueness (20%), and consistency (15%) before and after cleaning.
6. **`api.py` & `cli.py`**: Exposes `clean_dataframe()`, `clean_file()`, and `python -m gatekeeper clean`.

## CLI Usage

```bash
PYTHONPATH=src python -m gatekeeper clean \
  --input data/raw/application_train.csv \
  --output-data results/cleaned_data.csv \
  --output-log results/cleaning_log.json \
  --profiling-report results/profiling_report.json \
  --config config/pipeline.yaml
```
