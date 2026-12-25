"""Unit tests for aid_toolkit.schema_guard."""

from aid_toolkit.schema_guard import validate_structured_output


def test_validate_structured_output_valid_and_errors() -> None:
    schema = {
        "required": ["action", "confidence"],
        "additionalProperties": False,
        "properties": {
            "action": {"type": "string", "enum": ["allow", "block"]},
            "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        },
    }
    ok = validate_structured_output({"action": "block", "confidence": 0.92}, schema)
    assert ok.valid is True
    assert ok.error_count == 0

    bad = validate_structured_output({"action": "delete", "confidence": True, "extra": 1}, schema)
    assert bad.valid is False
    assert bad.error_count == 3
