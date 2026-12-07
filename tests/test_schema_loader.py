"""Tests for configuration loading, dynamic JSON Schema generation, and normalization."""

from __future__ import annotations

import json

import pytest

from app.schema_loader import (
    FieldDefinition,
    build_extraction_json_schema,
    collect_vocabulary_hints,
    load_config,
    normalize_and_evaluate,
)


def test_load_default_config() -> None:
    cfg = load_config()
    assert cfg.stt.model == "small"
    assert "small" in cfg.stt.available_models
    assert cfg.stt.language == "en"
    assert cfg.llm.provider == "ollama"
    assert cfg.llm.default_model == "qwen3:8b"
    assert "gemma3:4b" in cfg.llm.available_models

    field_ids = [f.id for f in cfg.fields]
    assert field_ids == [
        "location_or_organisation",
        "room",
        "sensor_id",
        "sensor_type",
        "issue",
        "user_id",
    ]
    sensor_id_field = next(f for f in cfg.fields if f.id == "sensor_id")
    assert sensor_id_field.required is False


def test_choice_field_requires_options() -> None:
    with pytest.raises(ValueError, match="must define non-empty 'options'"):
        FieldDefinition(
            id="sensor_type",
            label="Sensor Type",
            question="What is the sensor type?",
            type="choice",
            options=[],
        )


def test_build_flat_json_schema_has_no_defs_or_refs() -> None:
    cfg = load_config()
    schema = build_extraction_json_schema(cfg.fields)
    serialized = json.dumps(schema)
    assert "$defs" not in serialized
    assert "$ref" not in serialized
    assert schema["additionalProperties"] is False
    assert set(schema["required"]) == {f.id for f in cfg.fields}

    sensor_type_schema = schema["properties"]["sensor_type"]["properties"]["value"]
    assert sensor_type_schema["enum"] == ["bedsense", "pendant", "door sensor", None]


def test_normalize_complete_even_when_optional_sensor_id_is_null() -> None:
    cfg = load_config()
    raw = {
        "location_or_organisation": {"value": "  Sunrise Care Home ", "evidence": "from Sunrise Care Home"},
        "room": {"value": "204", "evidence": "room 204"},
        "sensor_id": {"value": "N/A", "evidence": "not mentioned"},
        "sensor_type": {"value": "BEDSENSE", "evidence": "the bedsense unit"},
        "issue": {"value": "delayed notification", "evidence": "delayed by ten minutes"},
        "user_id": {"value": "U-4821", "evidence": "user ID is U-4821"},
    }

    results, api_payload, missing = normalize_and_evaluate(raw, cfg.fields)
    assert missing == []
    assert api_payload["sensor_id"] is None
    assert api_payload["location_or_organisation"] == "Sunrise Care Home"
    assert api_payload["sensor_type"] == "bedsense"

    sensor_id_res = next(r for r in results if r.id == "sensor_id")
    assert sensor_id_res.found is False
    assert sensor_id_res.evidence is None


def test_invalid_choice_value_is_rejected_and_marked_missing() -> None:
    cfg = load_config()
    raw = {
        "location_or_organisation": {"value": "Oakwood", "evidence": "Oakwood"},
        "room": {"value": "12", "evidence": "room 12"},
        "sensor_id": {"value": None, "evidence": None},
        "sensor_type": {"value": "smartwatch", "evidence": "smartwatch"},
        "issue": {"value": "device not working", "evidence": "not turning on"},
        "user_id": {"value": "U-9", "evidence": "U-9"},
    }

    _, api_payload, missing = normalize_and_evaluate(raw, cfg.fields)
    assert api_payload["sensor_type"] is None
    assert missing == ["sensor_type"]


def test_collect_vocabulary_hints_merges_and_dedups() -> None:
    cfg = load_config()
    updated_fields = [
        f.model_copy(update={"known_values": ["Amersfoort", "bedsense", "Utrecht"]})
        if f.id == "location_or_organisation"
        else f
        for f in cfg.fields
    ]
    custom_cfg = cfg.model_copy(update={"fields": updated_fields})
    hints = collect_vocabulary_hints(
        custom_cfg,
        extra_hotwords="Zorggroep Elde Maasduinen, amersfoort\nNieuwegein",
    )
    assert "Amersfoort" in hints
    assert "Utrecht" in hints
    assert "Zorggroep Elde Maasduinen" in hints
    assert "Nieuwegein" in hints
    # Case-insensitive dedup keeps only one entry for bedsense / Amersfoort
    assert sum(1 for h in hints if h.lower() == "bedsense") == 1
    assert sum(1 for h in hints if h.lower() == "amersfoort") == 1
