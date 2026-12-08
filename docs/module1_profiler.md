# Module 1 — Advanced Data Profiling & Metadata Intelligence

## 1. Purpose & Privacy Guarantees

`gatekeeper.profiler` inspects a tabular dataset **without modifying it** and generates:

1. A deterministic, JSON-serialisable profiling report (`profiling_report.json`) conforming to [`docs/modules/profiling_report.schema.json`](modules/profiling_report.schema.json).
2. Up to three headless diagnostic PNG plots (`missing_heatmap.png`, `outlier_distribution.png`, `correlation_heatmap.png`).

**Privacy-by-design guarantee:** Reports and plots never leak raw high-cardinality values (such as emails, phone numbers, IBANs, person names, or free text). Value counts (`top_values`) are restricted to low-cardinality columns (`categorical`, `binary_flag`, `constant`), and format inconsistencies are reported exclusively via anonymised shapes (e.g. `9-9-9`, `9/9/9`).

---

## 2. Package Architecture

| File | Responsibility |
| :--- | :--- |
| `src/gatekeeper/profiler/metadata.py` | Physical & semantic type inference (`email`, `iban`, `phone`, `date`, `identifier`, `amount`, `duration_days`, `binary_flag`, `categorical`, `person_name`, `free_text`, `numeric`, `constant`, `mixed`, `empty`, `unknown`). |
| `src/gatekeeper/profiler/engine.py` | Missing-value summary, cardinality labelling, numeric stats & histograms, type-issue detection, correlation summary, and report assembly (`build_profile`). |
| `src/gatekeeper/profiler/rules.py` | Rule engine producing severity-sorted findings (`sentinel_value`, `disguised_missing`, `empty_column`, `constant_column`, `high_missing`, `extreme_outliers`, `inconsistent_format`, `potential_pii`, `sensitive_attribute`). |
| `src/gatekeeper/profiler/visuals.py` | Backend `matplotlib.figure.Figure` plots (`missing_heatmap`, `outlier_distribution`, `correlation_heatmap`). |
| `src/gatekeeper/profiler/api.py` | Public entry points (`profile_dataframe`, `profile_file`, `read_dataset`, `write_report`). |
| `src/gatekeeper/cli.py` & `__main__.py` | Command-line interface (`python -m gatekeeper profile ...`). |

---

## 3. Public Function Signatures

### `gatekeeper.profiler.api`

* **`read_dataset(path: str | Path) -> pd.DataFrame`**
  Reads a CSV dataset without modifying the source file. Raises `FileNotFoundError` if missing or `ValueError` for unsupported extensions.
* **`write_report(report: dict[str, Any], output_path: str | Path) -> Path`**
  Serialises `report` using strict JSON (`allow_nan=False`, UTF-8, trailing newline) and returns the written `Path`.
* **`profile_dataframe(df: pd.DataFrame, config: dict[str, Any] | None = None, *, dataset_name: str | None = None, sample_size: int = 10_000, plots_dir: str | Path | None = None, report_path: str | Path | None = None) -> dict[str, Any]`**
  Profiles an in-memory `pd.DataFrame`. When `plots_dir` is provided, draws diagnostic charts and adds an `artifacts` dictionary (using paths relative to `report_path.parent` when `report_path` is set).
* **`profile_file(input_path: str | Path, output_path: str | Path | None = None, config_path: str | Path | None = None, *, plots_dir: str | Path | None = None, make_plots: bool = True, sample_size: int = 10_000) -> dict[str, Any]`**
  Loads YAML configuration via `gatekeeper.utils.config_loader.load_config`, reads `input_path`, runs `profile_dataframe`, and writes `profiling_report.json` plus diagnostic charts.

---

## 4. Integration Guide (CLI & Python)

### Command-Line Interface

```bash
# Profile a CSV using defaults from config/pipeline.yaml (writes results/profiling_report.json + results/plots/)
python -m gatekeeper profile --input data/raw/application_train.csv

# Custom output paths
python -m gatekeeper profile \
  --input data/raw/application_train.csv \
  --output results/profiling_report.json \
  --plots-dir results/plots \
  --config config/pipeline.yaml

# Fast statistical profiling without generating PNG charts
python -m gatekeeper profile --input data/raw/application_train.csv --no-plots
```

### Python Integration (Downstream Modules 2 & 3)

```python
from gatekeeper.profiler.api import profile_file

report = profile_file(
    input_path="data/raw/application_train.csv",
    output_path="results/profiling_report.json",
    config_path="config/pipeline.yaml",
)

high_severity = [f for f in report["findings"] if f["severity"] == "high"]
```
