# Automated Data Cleaning & Validation System (`data-gatekeeper-home-credit`)

Config-driven, reproducible data-quality and preparation pipeline built for the **Home Credit Default Risk** dataset.

## Project Status

| Module | Package | Status | Highlights |
| :--- | :--- | :--- | :--- |
| **Module 1 — Advanced Data Profiling & Metadata Intelligence** | `gatekeeper.profiler` | **Complete (95 unit tests passing)** | Physical & semantic type inference, rule engine (`65 findings` on `application_train.csv`), headless diagnostic plots, strict JSON report (`docs/modules/profiling_report.schema.json`), and CLI (`python -m gatekeeper profile`). |
| **Module 2 — Intelligent Data Cleaning & Transformation** | `gatekeeper.cleaner` | **Complete (104 unit tests passing)** | Sentinel replacement, KNN/categorical imputation, fuzzy deduplication (`rapidfuzz`), audit log (`cleaning_log.json`), and quality scoring. |
| **Module 3 — Schema & Domain Validation + Anomaly Detection** | `gatekeeper.validator` | Planned | Business rule checks, cross-column invariants, Isolation Forest outlier detection, and validation report (`validation_report.json`). |
| **Module 4 — Integration, Orchestration & Production Engineering** | `gatekeeper` (`pipeline.py`) | In Progress (Foundations Ready) | YAML config (`config/pipeline.yaml`), logging, CI (`ruff` + `pytest`), unified CLI (`python pipeline.py --input ... --output ...`), data versioning, and Docker containerisation. |

## Quickstart — Run Module 1 Profiler

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run unit test suite (104 tests)
PYTHONPATH=src pytest -v

# 3. Profile a CSV dataset (writes results/profiling_report.json + results/plots/*.png)
PYTHONPATH=src python -m gatekeeper profile \
  --input data/raw/application_train.csv \
  --output results/profiling_report.json \
  --plots-dir results/plots \
  --config config/pipeline.yaml
```

## Quickstart — Run Module 2 Cleaner

```bash
# Clean a CSV dataset (writes results/cleaned_data.csv + results/cleaning_log.json)
PYTHONPATH=src python -m gatekeeper clean \
  --input data/raw/application_train.csv \
  --output-data results/cleaned_data.csv \
  --output-log results/cleaning_log.json \
  --config config/pipeline.yaml
```

## Documentation & Benchmark Results

* **Module 1 Technical Guide & Function Signatures:** [`docs/module1_profiler.md`](docs/module1_profiler.md)
* **JSON Output Contract (Draft 2020-12 Schema):** [`docs/modules/profiling_report.schema.json`](docs/modules/profiling_report.schema.json)
* **Module 2 Technical Guide & Function Signatures:** [`docs/module2_cleaner.md`](docs/module2_cleaner.md)
* **Cleaning Log Output Contract (JSON Schema):** [`docs/modules/cleaning_log.schema.json`](docs/modules/cleaning_log.schema.json)
* **Full Home Credit Benchmark (`307,511 × 122`) & Diagnostic Plots:** [`examples/module1_home_credit/`](examples/module1_home_credit/README.md)
* **Full Home Credit Module 2 Cleaning Benchmark (`90.98 -> 99.73` quality score):** [`examples/module2_home_credit/`](examples/module2_home_credit/)
