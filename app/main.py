"""FastAPI server for local single-pass voice-to-structured-data extraction."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.extractor import (
    BaseExtractor,
    ExtractionResult,
    ExtractorConnectionError,
    ExtractorError,
    create_extractor,
)
from app.schema_loader import AppConfig, collect_vocabulary_hints, load_config
from app.stt import _UNSET, Transcriber, TranscriptionError, TranscriptionResult

STATIC_DIR = Path(__file__).resolve().parent / "static"


class ExtractRequest(BaseModel):
    """Payload for extracting structured fields from an existing transcript."""

    transcript: str = Field(..., min_length=1)
    model: str | None = None


class ProcessAudioResponse(BaseModel):
    """Combined single-pass response from audio upload -> STT -> extraction."""

    transcription: TranscriptionResult
    extraction: ExtractionResult


class AppState:
    """Mutable runtime container supporting live config reloads."""

    def __init__(self) -> None:
        self.config: AppConfig = load_config()
        self.extractor: BaseExtractor = create_extractor(self.config.llm)
        self.transcriber: Transcriber = Transcriber(self.config.stt)

    def reload(self) -> AppConfig:
        new_config = load_config()
        stt_changed = new_config.stt != self.config.stt
        self.config = new_config
        self.extractor = create_extractor(new_config.llm)
        if stt_changed:
            self.transcriber = Transcriber(new_config.stt)
        return new_config


state = AppState()

app = FastAPI(
    title="Local Voice Information Extractor",
    version="0.1.0",
    description="Single-pass local speech-to-text and structured information extraction.",
)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _serialize_config(cfg: AppConfig) -> dict[str, Any]:
    return {
        "fields": [f.model_dump() for f in cfg.fields],
        "vocabulary_hints": cfg.vocabulary_hints,
        "stt": cfg.stt.model_dump(),
        "llm": {
            "provider": cfg.llm.provider,
            "default_model": cfg.llm.default_model,
            "available_models": cfg.llm.available_models,
        },
    }


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/config")
async def get_config() -> dict[str, Any]:
    return _serialize_config(state.config)


@app.post("/api/config/reload")
async def reload_config() -> dict[str, Any]:
    try:
        cfg = state.reload()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to reload config: {exc}") from exc
    return _serialize_config(cfg)


@app.get("/api/health")
async def health() -> dict[str, Any]:
    llm_health = await state.extractor.health_check()
    return {
        "status": "ok" if llm_health.get("connected") else "degraded",
        "llm": {
            "provider": state.extractor.provider_name,
            "default_model": state.config.llm.default_model,
            "available_models": state.config.llm.available_models,
            **llm_health,
        },
        "stt": {
            "model": state.config.stt.model,
            "active_model": state.transcriber.active_model,
            "language": state.config.stt.language,
            "device": state.config.stt.device,
            "compute_type": state.config.stt.compute_type,
            "loaded": state.transcriber.is_loaded,
        },
    }


@app.post("/api/transcribe", response_model=TranscriptionResult)
async def transcribe_audio(
    file: UploadFile = File(...),
    stt_model: str | None = Form(None),
    language: str | None = Form(None),
    hotwords: str | None = Form(None),
) -> TranscriptionResult:
    audio_bytes = await file.read()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Uploaded audio file is empty.")

    hints = collect_vocabulary_hints(state.config, extra_hotwords=hotwords)
    target_language: str | None | object = _UNSET if language is None else language

    try:
        return await asyncio.to_thread(
            state.transcriber.transcribe_bytes,
            audio_bytes,
            file.filename or "recording.webm",
            hints,
            stt_model,
            target_language,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except TranscriptionError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/extract", response_model=ExtractionResult)
async def extract_from_transcript(request: ExtractRequest) -> ExtractionResult:
    cleaned = request.transcript.strip()
    if not cleaned:
        raise HTTPException(status_code=400, detail="Transcript cannot be empty.")

    try:
        return await state.extractor.extract(
            transcript=cleaned,
            fields=state.config.fields,
            model=request.model,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except NotImplementedError as exc:
        raise HTTPException(status_code=501, detail=str(exc)) from exc
    except ExtractorConnectionError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ExtractorError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.post("/api/process-audio", response_model=ProcessAudioResponse)
async def process_audio(
    file: UploadFile = File(...),
    model: str | None = Form(None),
    stt_model: str | None = Form(None),
    language: str | None = Form(None),
    hotwords: str | None = Form(None),
) -> ProcessAudioResponse:
    audio_bytes = await file.read()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Uploaded audio file is empty.")

    hints = collect_vocabulary_hints(state.config, extra_hotwords=hotwords)
    target_language: str | None | object = _UNSET if language is None else language

    try:
        transcription = await asyncio.to_thread(
            state.transcriber.transcribe_bytes,
            audio_bytes,
            file.filename or "recording.webm",
            hints,
            stt_model,
            target_language,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except TranscriptionError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    if not transcription.transcript.strip():
        raise HTTPException(
            status_code=422,
            detail="No speech detected in the audio recording. Please speak clearly and try again.",
        )

    try:
        extraction = await state.extractor.extract(
            transcript=transcription.transcript,
            fields=state.config.fields,
            model=model,
        )
    except NotImplementedError as exc:
        raise HTTPException(status_code=501, detail=str(exc)) from exc
    except ExtractorConnectionError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ExtractorError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    return ProcessAudioResponse(transcription=transcription, extraction=extraction)
