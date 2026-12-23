import asyncio
import json
import os
import re
import shutil
import tempfile
import time
import uuid
from collections.abc import Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import parse_qs, quote, urlparse

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

ROOT = Path(__file__).parent
YT_HOSTS = {"youtube.com", "m.youtube.com", "music.youtube.com", "youtube-nocookie.com"}
VIDEO_ID_RE = re.compile(r"[\w-]{11}")
PROGRESS_RE = re.compile(r"\[download\]\s+([\d.]+)%")
OUT_TIME_RE = re.compile(r"out_time_us=(\d+)")
ERROR_RE = re.compile(r"ERROR:\s*(?:\[[^\]]+\]\s*)?(?:[\w-]{11}:\s*)?(.+)")
FILE_TTL = 600
INFO_TTL = 1800
AUDIO_CODECS = {"mp3": "libmp3lame", "aac": "aac", "ogg": "libvorbis"}
VALID_BITRATES = {128, 192, 320}
VIDEO_FORMATS = {
    "best": "bv*[ext=mp4]+ba[ext=m4a]/b[ext=mp4]/best[ext=mp4]/best",
    "1080": "bv*[height<=1080][ext=mp4]+ba[ext=m4a]/b[height<=1080][ext=mp4]/best[height<=1080]",
    "720": "bv*[height<=720][ext=mp4]+ba[ext=m4a]/b[height<=720][ext=mp4]/best[height<=720]",
    "480": "bv*[height<=480][ext=mp4]+ba[ext=m4a]/b[height<=480][ext=mp4]/best[height<=480]",
}
FORMAT_MIME = {
    "mp3": "audio/mpeg",
    "aac": "audio/aac",
    "ogg": "audio/ogg",
    "mp4": "video/mp4",
}
YTDLP = ("yt-dlp", "--no-playlist", *(("--force-ipv6",) if os.getenv("YTDLP_FORCE_IPV6") == "1" else ()))
# This client needs no JavaScript challenge, which saves about 3 seconds. The yt-dlp defaults are the second attempt.
FAST_CLIENT = ("--extractor-args", "youtube:player_client=visionos")
REFUSED = "HTTP Error 403"
FFMPEG = ("ffmpeg", "-y", "-nostats", "-loglevel", "error")

tasks: dict[str, dict] = {}
lookups: dict[tuple[str, str], tuple[float, asyncio.Task]] = {}


class DownloadRequest(BaseModel):
    url: str = ""
    format: str = "mp3"
    bitrate: int = 192
    video_quality: str = "best"
    start: float | None = Field(default=None, ge=0)
    end: float | None = Field(default=None, gt=0)
    title: str = Field(default="", max_length=300)
    artist: str = Field(default="", max_length=300)


class ImmutableStaticFiles(StaticFiles):
    def file_response(self, *args, **kwargs):
        response = super().file_response(*args, **kwargs)
        response.headers["Cache-Control"] = "public, max-age=31536000, immutable"
        return response


@asynccontextmanager
async def lifespan(app: FastAPI):
    cleanup = asyncio.create_task(_cleanup_expired())
    yield
    cleanup.cancel()


app = FastAPI(lifespan=lifespan)
app.mount("/static", ImmutableStaticFiles(directory=ROOT / "static"), name="static")
templates = Jinja2Templates(directory=ROOT / "templates")


@app.get("/robots.txt", response_class=PlainTextResponse)
async def robots() -> str:
    paths = ("/download", "/progress/", "/file/", "/info", "/metadata", "/cancel/")
    return "User-agent: *\nAllow: /\n" + "".join(f"Disallow: {path}\n" for path in paths)


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse(request, "index.html")


def _video_id(link: str) -> str | None:
    link = link.strip()
    parsed = urlparse(link if "://" in link else f"https://{link}")
    host = (parsed.hostname or "").removeprefix("www.")
    parts = parsed.path.strip("/").split("/")

    if host == "youtu.be":
        candidate = parts[0]
    elif host in YT_HOSTS and parts[0] == "watch":
        candidate = parse_qs(parsed.query).get("v", [""])[0]
    elif host in YT_HOSTS and parts[0] in {"shorts", "live", "embed"} and len(parts) > 1:
        candidate = parts[1]
    else:
        return None
    return candidate if VIDEO_ID_RE.fullmatch(candidate) else None


def _short_error(output: str) -> str:
    errors = ERROR_RE.findall(output)
    return errors[-1] if errors else (output.strip().splitlines() or ["Unknown error"])[-1]


async def _lookup(kind: str, video_id: str, load: Callable[[str], Awaitable[dict]]) -> dict:
    key = (kind, video_id)
    cached = lookups.get(key)
    if cached is None or time.time() - cached[0] > INFO_TTL:
        cached = lookups[key] = (time.time(), asyncio.create_task(load(video_id)))
    try:
        return await asyncio.shield(cached[1])
    except Exception:
        if lookups.get(key) is cached:
            del lookups[key]
        raise


async def _load_info(video_id: str, clients: tuple[tuple[str, ...], ...] = (FAST_CLIENT, ())) -> dict:
    for client in clients:
        proc = await asyncio.create_subprocess_exec(
            *YTDLP, *client, "-j", f"https://www.youtube.com/watch?v={video_id}",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await proc.communicate()
        if proc.returncode == 0:
            break
    else:
        raise RuntimeError(_short_error(stderr.decode(errors="replace")))

    data = json.loads(stdout)
    if data.get("is_live"):
        raise RuntimeError("This is a live stream. Try again when it has ended.")

    heights = [
        f["height"] for f in data.get("formats", [])
        if f.get("height") and f.get("ext") == "mp4" and f.get("vcodec") != "none"
    ]
    thumbnails = [t["url"] for t in reversed(data.get("thumbnails") or []) if t.get("url")]
    return {
        "raw": stdout,
        "title": data.get("title") or "",
        "uploader": data.get("uploader") or data.get("channel") or "",
        "duration": float(data.get("duration") or 0),
        "max_height": max(heights, default=0),
        "thumbnails": [*thumbnails[:3], f"https://i.ytimg.com/vi/{video_id}/hqdefault.jpg"],
    }


async def _load_metadata(video_id: str) -> dict:
    info = await _lookup("info", video_id, _load_info)
    return await _parse_metadata(info["title"], info["uploader"])


@app.get("/info")
async def info(url: str = ""):
    video_id = _video_id(url)
    if not video_id:
        return JSONResponse({"error": "Invalid YouTube URL"}, status_code=400)
    try:
        data = await _lookup("info", video_id, _load_info)
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=400)
    return JSONResponse({
        "id": video_id,
        "title": data["title"],
        "uploader": data["uploader"],
        "duration": int(data["duration"]),
        "max_height": data["max_height"],
        "thumbnail": f"https://i.ytimg.com/vi/{video_id}/mqdefault.jpg",
    })


@app.get("/metadata")
async def metadata(url: str = ""):
    video_id = _video_id(url)
    if not video_id:
        return JSONResponse({"error": "Invalid YouTube URL"}, status_code=400)
    try:
        return JSONResponse(await _lookup("metadata", video_id, _load_metadata))
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=400)


@app.post("/download")
async def download(body: DownloadRequest):
    video_id = _video_id(body.url)
    if not video_id:
        return JSONResponse({"error": "Invalid YouTube URL"}, status_code=400)
    if body.end is not None and body.end <= (body.start or 0):
        return JSONResponse({"error": "End must be later than start"}, status_code=400)

    if body.format not in FORMAT_MIME:
        body.format = "mp3"
    if body.bitrate not in VALID_BITRATES:
        body.bitrate = 192
    if body.video_quality not in VIDEO_FORMATS:
        body.video_quality = "best"

    task_id = uuid.uuid4().hex[:12]
    task = tasks[task_id] = {
        "status": "running",
        "progress": 0,
        "stage": "Getting video info",
        "error": None,
        "filename": None,
        "title": None,
        "artist": None,
        "output_path": None,
        "output_format": body.format,
        "tmp_dir": tempfile.mkdtemp(),
        "finished": None,
    }
    task["runner"] = asyncio.create_task(_run_download(task, video_id, body))
    return JSONResponse({"task_id": task_id})


@app.post("/cancel/{task_id}")
async def cancel(task_id: str):
    task = tasks.get(task_id)
    if not task:
        return JSONResponse({"error": "Task not found"}, status_code=404)
    if task["status"] == "running":
        task.update(status="error", error="Cancelled", finished=time.time())
        task["runner"].cancel()
    return JSONResponse({"cancelled": True})


# The second model is tried when the first one fails, for example while it is overloaded.
METADATA_MODELS = ("claude-haiku-5-5", "gpt-6-luna")
METADATA_PROMPT = """Given this YouTube video info, extract the artist name and clean song/track title.

YouTube title: "{title}"
Uploader: "{uploader}"

Rules:
- Remove noise like (Official Video), (Official Audio), (Lyrics), (Music Video), [Official Music Video], (4K Remaster), (Remastered XXXX), (Official Visualizer), (Audio), [HD], [HQ], etc.
- Keep meaningful qualifiers like (Live at ...), (feat. ...), (Remix), (Acoustic), (Deluxe), etc.
- The artist is usually before " - " in the title, or matches the uploader/channel name
- For compilations/mixes, the artist is usually the uploader
- The title should NOT contain the artist name as a prefix (no "Artist - Title" in the title field)
- Return ONLY valid JSON: {{"artist": "...", "title": "..."}}"""


def _display_title(artist: str, title: str) -> str:
    if not artist or title.lower().startswith(artist.lower()):
        return title
    return f"{artist} - {title}"


async def _parse_metadata(title: str, uploader: str) -> dict:
    api_key = os.environ.get("AI_API_KEY")
    if not api_key:
        return {"artist": "", "title": title}

    async with httpx.AsyncClient(timeout=5) as client:
        for model in METADATA_MODELS:
            try:
                res = await client.post(
                    "https://ai.smuzzies.com/v1/chat/completions",
                    headers={"Authorization": f"Bearer {api_key}"},
                    json={
                        "model": model,
                        "reasoning_effort": "none",
                        "response_format": {"type": "json_object"},
                        "messages": [{"role": "user", "content": METADATA_PROMPT.format(title=title, uploader=uploader)}],
                    },
                )
                content = res.json()["choices"][0]["message"]["content"]
                parsed = json.loads(content.strip().removeprefix("```json").removesuffix("```").strip())
                return {"artist": parsed.get("artist") or "", "title": parsed.get("title") or title}
            except Exception:
                continue
    return {"artist": "", "title": title}


async def _download_thumbnail(urls: list[str], tmp_dir: str) -> Path | None:
    async with httpx.AsyncClient(follow_redirects=True, timeout=10) as client:
        for url in urls:
            try:
                res = await client.get(url)
            except httpx.HTTPError:
                continue
            if res.is_success and res.content:
                path = Path(tmp_dir) / f"thumb{Path(urlparse(url).path).suffix or '.jpg'}"
                path.write_bytes(res.content)
                return path
    return None


def _trim_args(start: float | None, end: float | None) -> tuple[list[str], list[str]]:
    seek = ["-ss", str(start)] if start is not None else []
    length = ["-t", str(end - (start or 0))] if end is not None else []
    return seek, length


def _audio_cmd(
    source: str,
    out_path: Path,
    body: DownloadRequest,
    title: str,
    artist: str,
    thumb_path: Path | None,
) -> list[str]:
    seek, length = _trim_args(body.start, body.end)
    cmd = [*FFMPEG, *seek, *length, "-i", source]
    if thumb_path:
        cmd += ["-i", str(thumb_path), "-map", "0:a:0", "-map", "1:0"]
    else:
        cmd += ["-map", "0:a:0"]

    cmd += ["-c:a", AUDIO_CODECS[body.format], "-b:a", f"{body.bitrate}k"]
    cmd += ["-metadata", f"title={title}", "-metadata", f"artist={artist}", "-metadata", "comment="]
    if thumb_path:
        cmd += [
            "-c:v", "mjpeg", "-q:v", "2", "-pix_fmt", "yuvj420p", "-disposition:v", "attached_pic",
            "-id3v2_version", "3",
            "-metadata:s:v", "title=Album cover",
            "-metadata:s:v", "comment=Cover (front)",
        ]
    return [*cmd, "-progress", "pipe:1", str(out_path)]


def _video_trim_cmd(source: Path, out_path: Path, body: DownloadRequest) -> list[str]:
    seek, length = _trim_args(body.start, body.end)
    return [
        *FFMPEG, *seek, *length, "-i", str(source),
        "-map", "0:v:0", "-map", "0:a?", "-c", "copy",
        "-movflags", "+faststart",
        "-progress", "pipe:1", str(out_path),
    ]


def _set_stage(task: dict, stage: str) -> None:
    task["stage"] = stage
    task["progress"] = 0


async def _kill(*procs: asyncio.subprocess.Process) -> None:
    for proc in procs:
        if proc.returncode is None:
            proc.kill()
            await proc.wait()


async def _follow(stream: asyncio.StreamReader, task: dict, length: float = 0) -> str:
    tail: list[str] = []
    async for line in stream:
        text = line.decode(errors="replace").strip()
        percent = 0.0
        if match := PROGRESS_RE.search(text):
            percent = float(match[1])
        elif length and (match := OUT_TIME_RE.search(text)):
            percent = min(int(match[1]) / 1_000_000 / length * 100, 99)
        task["progress"] = max(task["progress"], percent)
        tail = [*tail[-24:], text] if text else tail
    return "\n".join(tail)


async def _run(cmd: list[str], task: dict, length: float = 0) -> None:
    proc = await asyncio.create_subprocess_exec(
        *cmd, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT
    )
    try:
        output = await _follow(proc.stdout, task, length)
        if await proc.wait() != 0:
            raise RuntimeError(_short_error(output))
    finally:
        await _kill(proc)


async def _stream_audio(download_cmd: list[str], convert_cmd: list[str], task: dict, length: float) -> None:
    read_fd, write_fd = os.pipe()
    procs = []
    try:
        procs.append(await asyncio.create_subprocess_exec(
            *download_cmd, stdout=write_fd, stderr=asyncio.subprocess.PIPE
        ))
        procs.append(await asyncio.create_subprocess_exec(
            *convert_cmd, stdin=read_fd, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT
        ))
    except BaseException:
        await _kill(*procs)
        raise
    finally:
        os.close(read_fd)
        os.close(write_fd)

    downloader, converter = procs
    try:
        download_log, convert_log = await asyncio.gather(
            _follow(downloader.stderr, {"progress": 0}), _follow(converter.stdout, task, length)
        )
        if await downloader.wait() != 0:
            raise RuntimeError(_short_error(download_log))
        if await converter.wait() != 0:
            raise RuntimeError(_short_error(convert_log))
    finally:
        await _kill(*procs)


def _downloaded(tmp_dir: str) -> Path:
    files = [f for f in Path(tmp_dir).glob("source.*") if f.suffix != ".part"]
    if not files:
        raise RuntimeError("No file was downloaded")
    return files[0]


async def _make_audio(task: dict, source: list[str], video: dict, body: DownloadRequest, title: str, artist: str) -> None:
    tmp_dir = task["tmp_dir"]
    out_path = task["output_path"]
    length = (body.end or video["duration"]) - (body.start or 0)
    thumb_path = await _download_thumbnail(video["thumbnails"], tmp_dir) if body.format == "mp3" else None
    download_cmd = [*YTDLP, "-f", "bestaudio/best", "-N", "4", "--newline"]

    if body.start is None and body.end is None:
        _set_stage(task, f"Converting to {body.format.upper()}")
        convert_cmd = _audio_cmd("pipe:0", out_path, body, title, artist, thumb_path)
        try:
            await _stream_audio([*download_cmd, "-o", "-", *source], convert_cmd, task, length)
            return
        except RuntimeError as e:
            out_path.unlink(missing_ok=True)
            if REFUSED in str(e):
                raise

    _set_stage(task, "Downloading audio")
    await _run([*download_cmd, "-o", os.path.join(tmp_dir, "source.%(ext)s"), *source], task)

    _set_stage(task, f"Converting to {body.format.upper()}")
    source_path = _downloaded(tmp_dir)
    await _run(_audio_cmd(str(source_path), out_path, body, title, artist, thumb_path), task, length)
    source_path.unlink()


async def _make_video(task: dict, source: list[str], video: dict, body: DownloadRequest) -> None:
    tmp_dir = task["tmp_dir"]
    out_path = task["output_path"]

    _set_stage(task, "Downloading video")
    await _run([
        *YTDLP, "-f", VIDEO_FORMATS[body.video_quality], "-N", "4", "--newline",
        "--merge-output-format", "mp4", "-o", os.path.join(tmp_dir, "source.%(ext)s"), *source,
    ], task)
    source_path = _downloaded(tmp_dir)

    if body.start is None and body.end is None:
        source_path.replace(out_path)
        return

    _set_stage(task, "Trimming video")
    length = (body.end or video["duration"]) - (body.start or 0)
    await _run(_video_trim_cmd(source_path, out_path, body), task, length)
    source_path.unlink()


async def _make_file(task: dict, video: dict, body: DownloadRequest, title: str, artist: str) -> None:
    info_path = Path(task["tmp_dir"]) / "info.json"
    info_path.write_bytes(video["raw"])
    source = ["--load-info-json", str(info_path)]

    if body.format == "mp4":
        await _make_video(task, source, video, body)
    else:
        await _make_audio(task, source, video, body, title, artist)


async def _run_download(task: dict, video_id: str, body: DownloadRequest) -> None:
    try:
        video = await _lookup("info", video_id, _load_info)
        task["output_path"] = Path(task["tmp_dir"]) / f"output.{body.format}"

        title = body.title.strip()
        artist = body.artist.strip()
        if not title and body.format == "mp4":
            title = video["title"]
        elif not title:
            parsed = await _lookup("metadata", video_id, _load_metadata)
            title = parsed["title"]
            artist = artist or parsed["artist"]

        try:
            await _make_file(task, video, body, title, artist)
        except RuntimeError as e:
            if REFUSED not in str(e):
                raise
            # YouTube sometimes hands out links that it then refuses. Those must not stay in the cache.
            lookups.pop(("info", video_id), None)
            _set_stage(task, "Getting video info")
            video = await _lookup("info", video_id, lambda v: _load_info(v, clients=((),)))
            await _make_file(task, video, body, title, artist)

        display_title = _display_title(artist, title) or "audio"
        task["filename"] = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", f"{display_title}.{body.format}")
        task["title"] = title
        task["artist"] = artist
        task["progress"] = 100
        task["stage"] = "Done"
        task["status"] = "complete"
    except Exception as e:
        task["status"] = "error"
        task["error"] = str(e)
    finally:
        task["finished"] = time.time()
        if task["status"] != "complete":
            shutil.rmtree(task["tmp_dir"], ignore_errors=True)


@app.get("/progress/{task_id}")
async def progress(task_id: str):
    if task_id not in tasks:
        return JSONResponse({"error": "Task not found"}, status_code=404)

    def event(name: str, data: dict) -> str:
        return f"event: {name}\ndata: {json.dumps(data)}\n\n"

    async def event_stream():
        task = tasks[task_id]
        while task["status"] == "running":
            yield event("progress", {"percent": task["progress"], "stage": task["stage"]})
            await asyncio.sleep(0.25)

        if task["status"] == "error":
            yield event("error", {"error": task["error"]})
        else:
            yield event("progress", {"percent": 100, "stage": "Done"})
            yield event("complete", {key: task[key] for key in ("filename", "title", "artist")})

    return StreamingResponse(event_stream(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


@app.get("/file/{task_id}")
async def file(task_id: str):
    task = tasks.get(task_id)
    if not task or task["status"] != "complete":
        return JSONResponse({"error": "File not available"}, status_code=404)
    return FileResponse(
        path=task["output_path"],
        media_type=FORMAT_MIME[task["output_format"]],
        headers={"Content-Disposition": f"attachment; filename*=UTF-8''{quote(task['filename'])}"},
    )


async def _cleanup_expired() -> None:
    while True:
        await asyncio.sleep(60)
        now = time.time()
        for task_id, task in list(tasks.items()):
            if task["finished"] and now - task["finished"] > FILE_TTL:
                shutil.rmtree(task["tmp_dir"], ignore_errors=True)
                del tasks[task_id]
        for key, (created, lookup) in list(lookups.items()):
            if lookup.done() and now - created > INFO_TTL:
                del lookups[key]
