"""Zero-dependency JSON-schema structured output validator for agent tool responses."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Mapping

_TYPE_MAP = {
    "string": str,
    "integer": int,
    "number": (int, float),
    "boolean": bool,
    "array": list,
    "object": dict,
}


@dataclass(frozen=True)
class SchemaValidationResult:
    """Validation result for a structured LLM/agent JSON payload."""

    valid: bool
    error_count: int
    errors: List[str]

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def validate_structured_output(
    payload: Mapping[str, Any],
    schema: Mapping[str, Any],
) -> SchemaValidationResult:
    """Validate a JSON object against required keys, field types, enums, and numeric bounds."""
    if not isinstance(payload, Mapping):
        raise ValueError("payload must be a mapping.")
    errors: List[str] = []

    required = schema.get("required", [])
    for key in required:
        if key not in payload:
            errors.append(f"Missing required field '{key}'.")

    properties: Mapping[str, Mapping[str, Any]] = schema.get("properties", {})
    if schema.get("additionalProperties") is False:
        extra = sorted(set(payload.keys()) - set(properties.keys()))
        if extra:
            errors.append(f"Unexpected additional fields: {extra}.")

    for field, rules in properties.items():
        if field not in payload:
            continue
        val = payload[field]
        expected_type = rules.get("type")
        if expected_type:
            py_type = _TYPE_MAP.get(expected_type)
            # In Python bool is a subclass of int, so guard integer/number checks
            if expected_type in {"integer", "number"} and isinstance(val, bool):
                errors.append(f"Field '{field}' expected {expected_type}, got boolean.")
                continue
            if py_type is not None and not isinstance(val, py_type):
                errors.append(f"Field '{field}' expected {expected_type}, got {type(val).__name__}.")
                continue

        if "enum" in rules and val not in rules["enum"]:
            errors.append(f"Field '{field}' value {val!r} not in allowed enum {rules['enum']}.")
        if "minimum" in rules and isinstance(val, (int, float)) and val < rules["minimum"]:
            errors.append(f"Field '{field}' value {val} < minimum {rules['minimum']}.")
        if "maximum" in rules and isinstance(val, (int, float)) and val > rules["maximum"]:
            errors.append(f"Field '{field}' value {val} > maximum {rules['maximum']}.")

    return SchemaValidationResult(valid=not errors, error_count=len(errors), errors=errors)
