# Module 1 Benchmark — Home Credit `application_train.csv`

This folder showcases the real output produced by **`gatekeeper.profiler`** on the full Home Credit Default Risk training table (**307,511 rows × 122 columns**, executed end-to-end via `python -m gatekeeper profile`).

## Key Findings Detected Automatically (`65 findings`)

* **Disguised Missing & Sentinel Values:**
  * `DAYS_EMPLOYED`: `55,374` rows (`18.01%`) encoded with sentinel value `365243` (1,000 years in the future).
  * `CODE_GENDER` and `ORGANIZATION_TYPE`: disguised missing string `"XNA"`.
* **Completeness:** `49` columns exceed the `40%` missing-value warning threshold defined in `config/pipeline.yaml`.
* **Privacy & Sensitive Attributes:** Sensitive credit-risk attributes (`DAYS_BIRTH`, `CODE_GENDER`, `AMT_INCOME_TOTAL`, `CNT_FAM_MEMBERS`, `FLAG_EMAIL`, `FLAG_PHONE`) flagged automatically without exposing raw values.

## Diagnostic Visualisations

### 1. Missing Data Matrix
![Missing Heatmap](missing_heatmap.png)

### 2. Outlier Distribution (Robust Z-Score)
![Outlier Distribution](outlier_distribution.png)

### 3. Feature Correlation Heatmap
![Correlation Heatmap](correlation_heatmap.png)
