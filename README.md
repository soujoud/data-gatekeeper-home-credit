# Automated Data Cleaning & Validation System

An end-to-end backend **data gatekeeper** that automatically profiles, cleans, and validates raw datasets before they enter downstream analytics or machine learning pipelines.

* **Programme:** CadetX Virtual Work Experience (Independent Track)
* **Primary Domain:** Finance & Credit Risk (*Home Credit Default Risk*)
* **Design Principle:** Domain-agnostic core driven by YAML configuration (`config/pipeline.yaml`).

---

## Pipeline Architecture

```text
[Raw Dataset] ──▶ [1. Profiler] ──▶ [2. Cleaner] ──▶ [3. Validator] ──▶ [Clean Data & JSON Reports]
```

| Module | Core Responsibilities | Output Artifacts |
| :--- | :--- | :--- |
| **1. Profiler** | Type & semantic inference (`DAYS_*`, IDs), sensitive attribute / PII flagging, missing-value matrix, and automated backend plots. | `profiling_report.json` + charts |
| **2. Cleaner** | Sentinel handling (`365243`, `XNA`), statistical & ML imputation (`KNNImputer`), fuzzy deduplication (`rapidfuzz`), and quality delta scoring. | `cleaned_data.csv` + `cleaning_log.json` |
| **3. Validator** | Financial domain rules, ML anomaly detection (`IsolationForest`, `LOF`, `MLPRegressor`), and NLP column classification. | `validation_report.json` |
| **4. Automate** | Single-command CLI (`pipeline.py`), YAML configuration, structured logging, `pytest` suite, and Docker containerisation. | Production CLI + Docker image |

---

## Repository Structure

```text
data-gatekeeper-home-credit/
├── .github/
│   ├── workflows/ci.yml           # Automated linting (ruff) and testing (pytest)
│   └── pull_request_template.md   # PR review checklist
├── config/
│   └── pipeline.yaml              # Pipeline thresholds and domain validation rules
├── docs/
│   ├── presentations/             # Slide decks for mentor presentations
│   └── project_description.md     # Initial project scoping and domain rationale
├── scripts/
│   └── download_data.py           # Kaggle API download helper (creates data/raw/)
├── src/gatekeeper/
│   ├── profiler/                  # Module 1: Metadata & profiling engine
│   ├── cleaner/                   # Module 2: Imputation, deduplication & scoring
│   ├── validator/                 # Module 3: Rule engine & AI anomaly detection
│   └── utils/                     # Shared config loader and logging utilities
├── tests/
│   ├── fixtures/                  # Lightweight synthetic CSVs for CI and unit tests
│   └── unit/                      # Unit test suite
├── .gitignore
├── LICENSE
├── pytest.ini
├── README.md
├── requirements.txt
└── requirements-dev.txt
```

---

## Quickstart

### 1. Local Setup
```bash
git clone https://github.com
cd data-gatekeeper-home-credit

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
```

### 2. Data Preparation
Raw Kaggle files are excluded from version control. Download the *Home Credit Default Risk* dataset into `data/raw/` via the provided helper script (requires `~/.kaggle/kaggle.json`):
```bash
python scripts/download_data.py
```

### 3. Quality Checks & Tests
```bash
ruff check .
pytest
```
