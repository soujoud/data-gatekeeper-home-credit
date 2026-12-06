"""Metadata extraction for Module 1.

For every column, infer a logical type (integer, float, boolean, datetime,
string, mixed, ...) and a semantic type (email, date, identifier, amount, ...).
Values are only inspected, never modified, and are never written to the logs.
"""

from __future__ import annotations

import re
from typing import Any

import pandas as pd
from pandas.api import types as ptypes

from gatekeeper.utils.logger import get_logger

logger = get_logger(__name__)

MATCH_RATIO = 0.9  # share of values that must match a value pattern
CATEGORICAL_MAX_UNIQUE = 20
CATEGORICAL_MAX_RATIO = 0.05
IDENTIFIER_MIN_UNIQUE_RATIO = 0.5

# Column-name hints (case-insensitive). Callers can override any key.
DEFAULT_NAME_HINTS: dict[str, str] = {
    "identifier": r"(?:^|_)id(?:_|$)",
    "duration_days": r"(?:^|_)days(?:_|$)",
    "amount": r"(?:^|_)(?:amt|amount|price|cost|salary|income)(?:_|$)",
    "person_name": r"(?:^|_)name(?:_|$)",
    "phone": r"(?:^|_)(?:phone|tel|mobile)(?:_|$)",
}

_EMAIL = r"^[^@\s]+@[^@\s]+\.[^@\s]+$"
_IBAN = r"^[A-Z]{2}\d{2}[A-Z0-9]{11,30}$"
_DATE = (
    r"^\d{4}-\d{2}-\d{2}(?:[ T]\d{2}:\d{2}(?::\d{2})?)?$"
    r"|^\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4}$"
)
_NUMERIC = r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$"
_NUMERIC_TYPES = ("integer", "float")


def _value_kind(value: Any) -> str:
    """Classify one value as boolean, number, text or other."""
    if ptypes.is_bool(value):
        return "boolean"
    if ptypes.is_number(value):
        return "number"
    if isinstance(value, str):
        return "number" if re.match(_NUMERIC, value.strip()) else "text"
    return "other"


def _match_ratio(text: pd.Series, pattern: str) -> float:
    return float(text.str.match(pattern).mean())


def _sample_values(series: pd.Series, sample_size: int, random_state: int) -> pd.Series:
    """Non-null values, sampled deterministically when the column is large."""
    values = series.dropna()
    if len(values) > sample_size:
        values = values.sample(n=sample_size, random_state=random_state)
    return values


def _analyse_values(values: pd.Series) -> tuple[str, dict[str, bool]]:
    """Infer the logical type of a non-numeric-dtype column from its values."""
    kinds = {_value_kind(v) for v in values}
    flags = {"mixed_types": len(kinds) > 1, "numeric_stored_as_string": False}
    if flags["mixed_types"]:
        return "mixed", flags
    kind = next(iter(kinds))
    if kind == "boolean":
        return "boolean", flags
    if kind == "number":
        flags["numeric_stored_as_string"] = all(isinstance(v, str) for v in values)
        whole = all(float(v).is_integer() for v in values)
        return ("integer" if whole else "float"), flags
    if kind == "text":
        text = values.astype(str).str.strip()
        is_date = _match_ratio(text, _DATE) >= MATCH_RATIO
        return ("datetime" if is_date else "string"), flags
    return "object", flags


def _is_binary_flag(series: pd.Series, n_unique: int) -> bool:
    """True when the column only holds the values 0 and 1."""
    if n_unique > 2:
        return False
    unique = pd.to_numeric(pd.Series(series.dropna().unique()), errors="coerce")
    return bool(unique.notna().all() and set(unique) <= {0, 1})


def _special_semantic(series: pd.Series, info: dict[str, Any]) -> str | None:
    """Semantic types that do not depend on the column name."""
    inferred, n_unique = info["inferred_type"], info["n_unique"]
    if info["mixed_types"]:
        return "mixed"
    if n_unique == 1:
        return "constant"
    if inferred == "datetime":
        return "date"
    if inferred == "boolean" or (
        inferred in _NUMERIC_TYPES and _is_binary_flag(series, n_unique)
    ):
        return "binary_flag"
    return None


def _semantic_numeric(
    name: str, inferred: str, ratio: float, hints: dict[str, re.Pattern[str]]
) -> str:
    if hints["duration_days"].search(name):
        return "duration_days"
    if hints["amount"].search(name):
        return "amount"
    is_id = inferred == "integer" and ratio >= IDENTIFIER_MIN_UNIQUE_RATIO
    if is_id and hints["identifier"].search(name):
        return "identifier"
    return "numeric"


def _semantic_text(
    values: pd.Series,
    name: str,
    n_unique: int,
    ratio: float,
    hints: dict[str, re.Pattern[str]],
) -> str:
    text = values.astype(str).str.strip()
    for label, pattern in (("email", _EMAIL), ("iban", _IBAN)):
        if _match_ratio(text, pattern) >= MATCH_RATIO:
            return label
    if hints["phone"].search(name):
        return "phone"
    if n_unique <= CATEGORICAL_MAX_UNIQUE or ratio <= CATEGORICAL_MAX_RATIO:
        return "categorical"
    if hints["identifier"].search(name) and ratio >= IDENTIFIER_MIN_UNIQUE_RATIO:
        return "identifier"
    return "person_name" if hints["person_name"].search(name) else "free_text"


def _semantic_type(
    series: pd.Series,
    name: str,
    info: dict[str, Any],
    values: pd.Series,
    hints: dict[str, re.Pattern[str]],
) -> str:
    special = _special_semantic(series, info)
    if special is not None:
        return special
    ratio = info["n_unique"] / info["non_null_count"]
    if info["inferred_type"] in _NUMERIC_TYPES:
        return _semantic_numeric(name, info["inferred_type"], ratio, hints)
    if info["inferred_type"] == "string":
        return _semantic_text(values, name, info["n_unique"], ratio, hints)
    return "unknown"


def _describe_column(
    series: pd.Series,
    name: str,
    hints: dict[str, re.Pattern[str]],
    sample_size: int,
    random_state: int,
) -> dict[str, Any]:
    non_null = int(series.notna().sum())
    info: dict[str, Any] = {
        "inferred_type": "empty",
        "semantic_type": "empty",
        "mixed_types": False,
        "numeric_stored_as_string": False,
        "non_null_count": non_null,
        "n_unique": int(series.nunique(dropna=True)),
    }
    if non_null == 0:
        return info
    values = _sample_values(series, sample_size, random_state)
    if ptypes.is_bool_dtype(series):
        info["inferred_type"] = "boolean"
    elif ptypes.is_datetime64_any_dtype(series):
        info["inferred_type"] = "datetime"
    elif ptypes.is_integer_dtype(series):
        info["inferred_type"] = "integer"
    elif ptypes.is_float_dtype(series):
        info["inferred_type"] = "float"
    else:
        info["inferred_type"], flags = _analyse_values(values)
        info.update(flags)
    info["semantic_type"] = _semantic_type(series, name, info, values, hints)
    return info


def infer_column_types(
    df: pd.DataFrame,
    *,
    sample_size: int = 10_000,
    random_state: int = 42,
    name_hints: dict[str, str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Infer the logical and semantic type of every column of ``df``.

    Args:
        df: dataset to inspect (never modified).
        sample_size: maximum number of non-null values inspected per column
            when matching value patterns (keeps large datasets fast).
        random_state: seed for the deterministic sampling.
        name_hints: optional regex overrides for the column-name hints, for
            example ``{"amount": r"^cash_"}``.

    Returns:
        A mapping ``column name -> metadata`` with the keys ``inferred_type``,
        ``semantic_type``, ``mixed_types``, ``numeric_stored_as_string``,
        ``non_null_count`` and ``n_unique``.
    """
    merged = {**DEFAULT_NAME_HINTS, **(name_hints or {})}
    hints = {key: re.compile(pattern, re.IGNORECASE) for key, pattern in merged.items()}
    result: dict[str, dict[str, Any]] = {}
    for position, column in enumerate(df.columns):
        name = str(column)
        info = _describe_column(
            df.iloc[:, position], name, hints, sample_size, random_state
        )
        if info["mixed_types"]:
            logger.warning("Column %r contains mixed value types", name)
        result[name] = info
    logger.info("Inferred metadata for %d columns", len(result))
    return result
