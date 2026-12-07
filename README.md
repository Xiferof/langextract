# Local Voice Information Extraction System

A 100% local, single-pass speech-to-structured-information pipeline built with **FastAPI**, **`faster-whisper` (`small` multilingual default)**, and **Ollama** (`qwen3:8b` default, `gemma3:4b` selectable).

## Features

- **Live Microphone & Audio Upload**: Record directly in the browser or upload `.wav` / `.webm` / `.mp3` / `.m4a` audio files.
- **Local Speech-to-Text with Proper-Noun Tuning**: Uses `faster-whisper` (`small` multilingual by default, CPU `int8`) with runtime model switching (`small`, `small.en`, `medium`, `large-v3-turbo`), spoken language selection (`en`, `auto`, `nl`), and `hotwords` + `initial_prompt` boosting for Dutch locations and care organisations.
- **Config-Driven Questions (`config/questions.yaml`)**: Supports `extraction` (free-text), `choice` (strict enum), `required: true/false`, and `known_values` (soft proper-noun hints that boost STT and help the LLM fix minor phonetic misspellings).
- **Inline Editing in the UI**: Every extracted value can be edited, cleared, or toggled directly in the UI, updating the red/green status banner and API-ready JSON payload immediately.
- **Pluggable Extractor Abstraction (`app/extractor.py`)**: Uses `BaseExtractor` with `OllamaStructuredExtractor` by default and includes a `LangExtractExtractor` stub ready for Google's `langextract` later.

## Prerequisites

- Python 3.11+ and [`uv`](https://docs.astral.sh/uv/)
- [Ollama](https://ollama.com/) running locally (`ollama serve`) with `qwen3:8b` and/or `gemma3:4b` pulled:
  ```bash
  ollama pull qwen3:8b
  ollama pull gemma3:4b
  ```

## Quick Start

1. Install dependencies:
   ```bash
   uv sync
   ```
2. Start the server (using port `8080` so it does not conflict with services on port `8000`):
   ```bash
   uv run uvicorn app.main:app --reload --port 8080
   ```
3. Open [http://127.0.0.1:8080](http://127.0.0.1:8080) in your browser.

## Tuning Proper Nouns & Dutch Place Names

You can improve recognition of Dutch organisations and locations in three ways:
1. **In the UI (`STT Tuning`)**:
   - Keep **Whisper Model** on `small` (multilingual) or switch to `medium` / `large-v3-turbo` for stronger Dutch/mixed-language proper-noun accuracy.
   - Set **Spoken Language** to `en`, `auto` (EN/NL), or `nl`.
   - Enter comma-separated place or organisation names under **Custom Hotwords / Dutch Place Names** (persisted in `localStorage`).
2. **In `config/questions.yaml`**:
   - Add common organisation/place names under `location_or_organisation.known_values`. Unlike `choice`, `known_values` still lets any unlisted value be extracted while boosting Whisper hotwords and helping the LLM normalize minor phonetic misspellings.
3. **Inline UI Correction**:
   - Edit any extracted text field or click any `choice` pill directly in the UI before copying or sending the API JSON payload.

## Adding More Questions

Edit `config/questions.yaml` and append a new entry under `fields:`:

```yaml
  - id: callback_number
    label: Callback Number
    question: What is the caller's phone number?
    type: extraction # or "choice" with `options: [...]`
    required: false
    hint: Phone number to call back on, if provided.
```

Then click **Reload Schema** in the UI (or `POST /api/config/reload`). Both the LLM JSON Schema and the UI cards update automatically.

## Plugging in Google `langextract` Later

1. Install the package: `uv add langextract`
2. Implement `LangExtractExtractor.extract()` in `app/extractor.py` (see its docstring for the contract).
3. Set `llm.provider: langextract` in `config/questions.yaml`.

## Running Tests

```bash
uv run pytest -v
```
