# AGENTS.md — yt-mp3

## Project Overview

YouTube audio downloader and converter. Single-file Python/FastAPI backend (`main.py`) with a
vanilla HTML/CSS/JS frontend (`templates/index.html`). Uses yt-dlp + ffmpeg for downloading and
converting audio. Optional LLM-powered metadata parsing via the ai.smuzzies.com gateway.

**Stack:** Python 3.12, FastAPI, uvicorn, yt-dlp, ffmpeg, httpx, Jinja2

## Build & Run Commands

```bash
# Install dependencies
pip install -r requirements.txt

# Run the server (development)
uvicorn main:app --host 0.0.0.0 --port 8000 --reload

# Run the server (production)
uvicorn main:app --host 0.0.0.0 --port 8000

# Docker build and run
docker build -t yt-mp3 .
docker run -p 8000:8000 yt-mp3
```

### System Dependencies

- `ffmpeg` must be installed (audio conversion, probing, thumbnail embedding)
- `yt-dlp` is installed via pip but depends on system ffmpeg

### Environment Variables

| Variable             | Required | Purpose                                            |
|----------------------|----------|----------------------------------------------------|
| `AI_API_KEY`         | No       | Enables LLM metadata parsing (artist/title cleanup)|

## Tests

`tests/test_main.py` covers link parsing, error messages, the lookup cache and file cleanup without network access.

```bash
pip install pytest
python -m pytest
```

Check the download pipeline with a short video in every format. Homebrew's ffmpeg has no `libvorbis`, so test OGG in the Docker image.

## Linting & Formatting

No linter or formatter is configured. If adding one, use ruff:

```bash
pip install ruff
ruff check .               # lint
ruff format .              # format
```

## Code Style Guidelines

### Python (`main.py`)

**Imports** — stdlib first (one per line), blank line, then third-party. Use `from` imports
for specific symbols. No wildcard imports.

```python
import asyncio
import json
import os
from pathlib import Path

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
```

**Naming:**
- Functions: `snake_case`; prefix private/internal helpers with underscore (`_fetch_video_info`)
- Route handlers: plain `snake_case` (`index`, `download`, `progress`)
- Constants: `UPPER_SNAKE_CASE` (`TASK_TTL`, `VALID_FORMATS`)
- Variables: `snake_case`

**Types:**
- Use Python 3.10+ syntax: `str | None`, `Path | None` (not `Optional[str]`)
- Use built-in generics: `dict[str, dict]`, `list[str]`, `tuple[Path | None, str | None]`
- Type hints on all function signatures (parameters + return types)

**Formatting:**
- 4-space indentation
- Double quotes for all strings
- No semicolons
- ~120 char line length (soft limit)
- Two blank lines between top-level functions/classes
- No trailing commas required

**No comments or docstrings** — code should be self-documenting. Only add comments for
genuinely complex logic that can't be simplified.

**No docblocks** — never add documentation blocks (PHPDoc, JSDoc, Python docstrings) to
functions or classes.

**Error handling:**
- Use `try/except Exception` with fallback return values (empty dict, `None`, etc.)
- Store errors in task dict: `task["status"] = "error"`, `task["error"] = str(e)`
- Return HTTP errors as `JSONResponse({"error": "message"}, status_code=XXX)`
- No custom exception classes
- No logging (yet)

**Architecture patterns:**
- In-memory task store (`tasks` dict), no database
- Async throughout: `async def` for all I/O functions
- `asyncio.create_subprocess_exec()` for external process calls (yt-dlp, ffmpeg)
- Background tasks via `asyncio.create_task()`
- SSE (Server-Sent Events) for progress streaming to frontend
- `lookups` caches video info and metadata for 30 minutes per video, so `/info`, `/metadata` and `/download` share one yt-dlp extraction (`--load-info-json`)
- `_load_info` tries the `visionos` client first (about 2 s) and then the yt-dlp defaults (about 5 s). Check both after a yt-dlp upgrade
- YouTube sometimes refuses a link it just gave (HTTP 403). `_run_download` then drops the cached info and tries once more with the yt-dlp defaults
- Untrimmed audio streams from yt-dlp into ffmpeg through an OS pipe. If that fails -> download to file -> convert from file
- Finished files stay available for 10 minutes; running tasks never expire

**Function style:**
- Use `def` / `async def` declarations (no lambdas for named functions)
- Inner functions for SSE event streams and cleanup callbacks
- Group related statements: no blank line between variable assignment and immediate use. Do use blank lines to separate distinct logical blocks within functions

### JavaScript (inline in `templates/index.html`)

- Vanilla JS, no frameworks
- `const` for DOM refs and constants; `let` for mutable state
- Arrow functions for callbacks; regular `function` for named utilities
- `camelCase` naming
- Semicolons used consistently
- Single quotes for strings
- `async/await` for fetch; `EventSource` for SSE

### CSS (inline in `templates/index.html`)

- CSS custom properties in `:root`
- Flat class naming (`.dl-btn`, `.preview-thumb`, `.progress-fill`)
- Flat dark theme; red is reserved for the mark, the chosen format, the trim selection and the download button

## Project Structure

```
yt-mp3/
  main.py              # All backend logic (FastAPI app, routes, download pipeline)
  templates/
    index.html         # Single-page frontend (HTML + inline CSS + inline JS)
  static/fonts/        # Self-hosted Syne and JetBrains Mono (cached for a year; rename a file when it changes)
  tests/               # pytest
  requirements.txt     # Python dependencies
  Dockerfile           # Container definition (python:3.12-slim + ffmpeg)
  .gitignore
  AGENTS.md
```

## Key Endpoints

| Method | Path               | Purpose                              |
|--------|--------------------|--------------------------------------|
| GET    | `/`                | Serve the frontend                   |
| GET    | `/info?url=`       | Fetch video info (title, duration, highest MP4 quality) |
| GET    | `/metadata?url=`   | Clean artist and title for the tags  |
| POST   | `/download`        | Start a download task (returns task_id) |
| GET    | `/progress/{id}`   | SSE stream of download/convert progress |
| POST   | `/cancel/{id}`     | Stop a download and remove its files |
| GET    | `/file/{id}`       | Download the converted file          |
| GET    | `/robots.txt`      | Robots exclusion                     |

## Conventions

- **Minimal changes**: only modify what's needed
- **Verify first**: understand the code before implementing changes
- **Concise over verbose**: prefer one-liners when readability allows
- **Simple over clever**: avoid unnecessary abstractions
- **Performance-aware**: efficient solutions, no premature optimization
- **Self-documenting code**: no comments unless complex logic requires it
