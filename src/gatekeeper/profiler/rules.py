"""Rule engine for Module 1.

Turns the statistical profile into ``findings``: sentinel values, disguised
missing values, very incomplete, empty or constant columns, outlier-heavy
columns, inconsistent formats, potential PII and sensitive attributes.

Findings never contain raw data values: they only hold counts, ratios, the
configured sentinel value and anonymous format shapes such as ``9-9-9``.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from typing import Any

import pandas as pd
from pandas.api import types as ptypes

from gatekeeper.utils.logger import get_logger

logger = get_logger(__name__)

SEVERITY_RANK = {"high": 0, "medium": 1, "low": 2}
DEFAULT_MISSING_THRESHOLD = 0.40
DEFAULT_OUTLIER_RATIO = 0.10
HIGH_MISSING_RATIO = 0.70
SENTINEL_HIGH_RATIO = 0.05
SENTINEL_MEDIUM_RATIO = 0.001
FORMAT_SAMPLE_SIZE = 5_000
MAX_FORMATS = 10
MIN_FORMATS = 2
DOMINANT_FORMAT_SHARE = 0.95
PII_SEMANTICS = ("email", "iban", "phone")
VALUE_PII_SEMANTICS = ("email", "iban")
# A column name such as DAYS_LAST_PHONE_CHANGE is not a phone number.
NON_PII_SEMANTICS = ("duration_days", "amount", "date", "constant", "empty")
FORMAT_SEMANTICS = ("phone", "identifier", "iban")
DEFAULT_PII_KEYWORDS = frozenset({"EMAIL", "PHONE", "IBAN", "SSN", "PASSPORT"})
DEFAULT_SENSITIVE_KEYWORDS = frozenset(
    {
        "GENDER", "BIRTH", "INCOME", "FAMILY", "RELIGION",
        "ETHNICITY", "MARITAL", "NATIONALITY", "DISABILITY",
    }
)


@dataclass(frozen=True)
class RuleSettings:
    """Thresholds and keyword lists read from the ``profiler`` config section."""

    missing_threshold: float
    outlier_ratio: float
    sentinels: dict[str, list[Any]]
    pii_keywords: frozenset[str]
    sensitive_keywords: frozenset[str]


def _upper_set(values: Any) -> frozenset[str]:
    return frozenset(str(value).upper() for value in values or [])


def _sentinel_map(raw: Any) -> dict[str, list[Any]]:
    """Accept a global list or a ``{column or "*": [values]}`` mapping."""
    if isinstance(raw, dict):
        return {str(key): list(values or []) for key, values in raw.items()}
    return {"*": list(raw or [])}


def load_settings(config: dict[str, Any] | None) -> RuleSettings:
    """Build the rule settings from the pipeline configuration."""
    section = (config or {}).get("profiler") or {}
    legacy = _upper_set(section.get("sensitive_keywords"))
    if "pii_keywords" in section:
        pii = _upper_set(section["pii_keywords"])
    else:
        pii = (legacy & DEFAULT_PII_KEYWORDS) or DEFAULT_PII_KEYWORDS
    if "sensitive_attributes" in section:
        sensitive = _upper_set(section["sensitive_attributes"])
    else:
        sensitive = (legacy - DEFAULT_PII_KEYWORDS) or DEFAULT_SENSITIVE_KEYWORDS
    return RuleSettings(
        missing_threshold=float(
            section.get("missing_threshold_warning", DEFAULT_MISSING_THRESHOLD)
        ),
        outlier_ratio=float(section.get("outlier_ratio_warning", DEFAULT_OUTLIER_RATIO)),
        sentinels=_sentinel_map(section.get("sentinel_values")),
        pii_keywords=pii,
        sensitive_keywords=sensitive,
    )


def _finding(
    column: str, kind: str, severity: str, detail: dict[str, Any]
) -> dict[str, Any]:
    return {"column": column, "type": kind, "severity": severity, "detail": detail}


def _ratio_severity(ratio: float) -> str:
    if ratio >= SENTINEL_HIGH_RATIO:
        return "high"
    return "medium" if ratio >= SENTINEL_MEDIUM_RATIO else "low"


def _sentinel_findings(
    name: str, series: pd.Series, n_rows: int, settings: RuleSettings
) -> list[dict[str, Any]]:
    numeric = ptypes.is_numeric_dtype(series) and not ptypes.is_bool_dtype(series)
    values = [*settings.sentinels.get("*", []), *settings.sentinels.get(name, [])]
    findings = []
    for value in values:
        is_text = isinstance(value, str)
        if is_text == numeric:  # text sentinels for text columns, numbers for numbers
            continue
        count = int((series == value).sum())
        if count:
            ratio = count / n_rows
            kind = "disguised_missing" if is_text else "sentinel_value"
            detail = {"value": value, "count": count, "ratio": round(ratio, 6)}
            findings.append(_finding(name, kind, _ratio_severity(ratio), detail))
    return findings


def _completeness_findings(
    name: str, entry: dict[str, Any], settings: RuleSettings
) -> list[dict[str, Any]]:
    if entry["cardinality"] == "empty":
        return [_finding(name, "empty_column", "high", {"missing_ratio": 1.0})]
    if entry["cardinality"] == "constant":
        return [_finding(name, "constant_column", "low", {"n_unique": 1})]
    ratio = entry["missing_ratio"]
    if ratio > settings.missing_threshold:
        severity = "high" if ratio >= HIGH_MISSING_RATIO else "medium"
        return [_finding(name, "high_missing", severity, {"missing_ratio": ratio})]
    return []


def _outlier_findings(
    name: str, entry: dict[str, Any], settings: RuleSettings
) -> list[dict[str, Any]]:
    count = entry["stats"].get("n_outliers_iqr", 0)
    non_null = entry["non_null_count"]
    if not non_null or count / non_null < settings.outlier_ratio:
        return []
    detail = {"n_outliers": count, "ratio": round(count / non_null, 6)}
    return [_finding(name, "extreme_outliers", "medium", detail)]


def _shape(value: str) -> str:
    """Anonymous format of a value: digits become 9, letters become A."""
    return re.sub(r"[A-Za-z]+", "A", re.sub(r"\d+", "9", value.strip()))


def _format_findings(
    name: str, series: pd.Series, entry: dict[str, Any]
) -> list[dict[str, Any]]:
    is_datetime = ptypes.is_datetime64_any_dtype(series)
    text_date = entry["inferred_type"] == "datetime" and not is_datetime
    if ptypes.is_numeric_dtype(series) or not (
        text_date or entry["semantic_type"] in FORMAT_SEMANTICS
    ):
        return []
    values = series.dropna()
    if len(values) > FORMAT_SAMPLE_SIZE:
        values = values.sample(n=FORMAT_SAMPLE_SIZE, random_state=42)
    shapes = Counter(_shape(str(value)) for value in values)
    if not MIN_FORMATS <= len(shapes) <= MAX_FORMATS:
        return []
    share = shapes.most_common(1)[0][1] / sum(shapes.values())
    if share >= DOMINANT_FORMAT_SHARE:
        return []
    detail = {
        "n_formats": len(shapes),
        "dominant_share": round(share, 4),
        "formats": [shape for shape, _ in shapes.most_common(3)],
    }
    return [_finding(name, "inconsistent_format", "medium", detail)]


def _identity_findings(
    name: str, entry: dict[str, Any], settings: RuleSettings
) -> list[dict[str, Any]]:
    semantic = entry["semantic_type"]
    if semantic == "binary_flag":  # a flag only says whether a value exists
        return []
    tokens = set(re.split(r"[^A-Z0-9]+", name.upper()))
    findings = []
    pii_names = sorted(tokens & settings.pii_keywords)
    if semantic in PII_SEMANTICS:
        match = "values" if semantic in VALUE_PII_SEMANTICS else "name"
        detail = {"match": match, "kind": semantic}
        findings.append(_finding(name, "potential_pii", "high", detail))
    elif pii_names and semantic not in NON_PII_SEMANTICS:
        detail = {"match": "name", "keyword": pii_names[0]}
        findings.append(_finding(name, "potential_pii", "medium", detail))
    sensitive_names = sorted(tokens & settings.sensitive_keywords)
    if sensitive_names:
        detail = {"match": "name", "keyword": sensitive_names[0]}
        findings.append(_finding(name, "sensitive_attribute", "medium", detail))
    return findings


def detect_findings(
    df: pd.DataFrame,
    columns: dict[str, dict[str, Any]],
    config: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Apply every rule and return the findings, most severe first.

    Args:
        df: the profiled dataset (never modified).
        columns: the ``columns`` section of the profile, in column order.
        config: pipeline configuration (``profiler`` section is used).
    """
    settings = load_settings(config)
    n_rows = len(df)
    findings: list[dict[str, Any]] = []
    for position, (name, entry) in enumerate(columns.items()):
        series = df.iloc[:, position]
        if n_rows:
            findings += _sentinel_findings(name, series, n_rows, settings)
        findings += _completeness_findings(name, entry, settings)
        findings += _outlier_findings(name, entry, settings)
        findings += _format_findings(name, series, entry)
        findings += _identity_findings(name, entry, settings)
    findings.sort(key=lambda finding: SEVERITY_RANK[finding["severity"]])
    logger.info("Rule engine produced %d findings", len(findings))
    return findings
