import json
from pathlib import Path

import numpy as np
import pandas as pd

from gatekeeper.profiler.api import profile_dataframe

SCHEMA_PATH = Path("docs/modules/profiling_report.schema.json")


def test_profiling_report_schema_matches_generated_report(tmp_path):
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    assert schema["$schema"] == "https://json-schema.org" + "/draft/2020-12/schema"
    assert set(schema["required"]).issubset(schema["properties"].keys())

    rng = np.random.default_rng(7)
    df = pd.DataFrame(
        {
            "SK_ID_CURR": range(50),
            "AMT_INCOME_TOTAL": rng.normal(50000, 10000, 50),
            "DAYS_EMPLOYED": [365243 if i % 5 == 0 else -1000 - i for i in range(50)],
            "CODE_GENDER": ["F", "M", "XNA", "F", "M"] * 10,
            "FLAG_EMAIL": [0, 1] * 25,
            "contact_email": [f"u{i}@example.com" for i in range(50)],
            "SPARSE": [None if i < 35 else float(i) for i in range(50)],
            "constant_col": ["A"] * 50,
            "empty_col": [None] * 50,
        }
    )
    config = {
        "profiler": {
            "missing_threshold_warning": 0.4,
            "sensitive_keywords": ["GENDER", "INCOME", "EMAIL"],
            "sentinel_values": [365243, "XNA"],
        }
    }
    report = profile_dataframe(
        df,
        config,
        dataset_name="schema_check",
        plots_dir=tmp_path / "plots",
        report_path=tmp_path / "report.json",
    )

    for key in schema["required"]:
        assert key in report
    assert set(report.keys()).issubset(schema["properties"].keys())
    assert report["report_version"] == schema["properties"]["report_version"]["const"]

    col_def = schema["$defs"]["column"]
    allowed_inferred = set(col_def["properties"]["inferred_type"]["enum"])
    allowed_semantic = set(col_def["properties"]["semantic_type"]["enum"])
    allowed_cardinality = set(col_def["properties"]["cardinality"]["enum"])
    col_required = set(col_def["required"])

    for col in report["columns"].values():
        assert col_required.issubset(col.keys())
        assert col["inferred_type"] in allowed_inferred
        assert col["semantic_type"] in allowed_semantic
        assert col["cardinality"] in allowed_cardinality

    finding_def = schema["$defs"]["finding"]
    allowed_finding_types = set(finding_def["properties"]["type"]["enum"])
    allowed_severities = set(finding_def["properties"]["severity"]["enum"])
    for finding in report["findings"]:
        assert set(finding.keys()) == {"column", "type", "severity", "detail"}
        assert finding["type"] in allowed_finding_types
        assert finding["severity"] in allowed_severities
