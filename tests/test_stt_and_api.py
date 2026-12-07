"""Integration tests for FastAPI endpoints and faster-whisper audio transcription."""

from __future__ import annotations

import io
import wave

from fastapi.testclient import TestClient

from app.main import app


def _make_silent_wav_bytes(duration_seconds: float = 1.0, sample_rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    num_frames = int(duration_seconds * sample_rate)
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x00\x00" * num_frames)
    return buf.getvalue()


def test_root_and_config_and_health_endpoints() -> None:
    client = TestClient(app)

    root_res = client.get("/")
    assert root_res.status_code == 200
    assert "Voice Information Extractor" in root_res.text

    cfg_res = client.get("/api/config")
    assert cfg_res.status_code == 200
    cfg_data = cfg_res.json()
    assert len(cfg_data["fields"]) == 6
    assert cfg_data["llm"]["default_model"] == "qwen3:8b"

    health_res = client.get("/api/health")
    assert health_res.status_code == 200
    health_data = health_res.json()
    assert "llm" in health_data
    assert health_data["stt"]["model"] == "small"


def test_transcribe_wav_endpoint_with_faster_whisper_and_hotwords() -> None:
    client = TestClient(app)
    wav_bytes = _make_silent_wav_bytes(1.0)

    res = client.post(
        "/api/transcribe",
        files={"file": ("silence.wav", wav_bytes, "audio/wav")},
        data={
            "stt_model": "small",
            "language": "en",
            "hotwords": "Amersfoort, Zorggroep Elde",
        },
    )
    assert res.status_code == 200, res.text
    data = res.json()
    assert "transcript" in data
    assert data["model"] == "small"
    assert data["duration_seconds"] >= 0.9


def test_extract_endpoint_live_or_graceful_error() -> None:
    client = TestClient(app)
    res = client.post(
        "/api/extract",
        json={
            "transcript": (
                "Worker: Which site? Customer: Harbor View Clinic, room 305. "
                "The door sensor device is not working at all for user U-119."
            ),
            "model": "qwen3:8b",
        },
    )
    assert res.status_code in (200, 503), res.text
    if res.status_code == 200:
        data = res.json()
        assert data["status"] == "complete"
        assert data["api_payload"]["room"] == "305"
        assert data["api_payload"]["sensor_type"] == "door sensor"
        assert data["api_payload"]["issue"] == "device not working"
