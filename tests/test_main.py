import asyncio
import functools
import json
import time

import httpx
import pytest

import main


@pytest.mark.parametrize("link", [
    "https://www.youtube.com/watch?v=jNQXAC9IVRw",
    "https://m.youtube.com/watch?v=jNQXAC9IVRw&list=PL123",
    "https://music.youtube.com/watch?feature=share&v=jNQXAC9IVRw",
    "youtu.be/jNQXAC9IVRw?t=3",
    "https://youtube.com/shorts/jNQXAC9IVRw",
    "https://www.youtube.com/live/jNQXAC9IVRw?si=abc",
])
def test_accepts_every_kind_of_video_link(link):
    assert main._video_id(link) == "jNQXAC9IVRw"


@pytest.mark.parametrize("link", [
    "",
    "https://www.youtube.com/playlist?list=PL123",
    "https://youtube.com.evil.com/watch?v=jNQXAC9IVRw",
    "https://www.youtube.com/watch?v=--exec",
])
def test_rejects_other_links(link):
    assert main._video_id(link) is None


def test_short_error_drops_the_yt_dlp_prefix():
    output = "WARNING: old version\nERROR: [youtube] jNQXAC9IVRw: Private video. Sign in to continue"
    assert main._short_error(output) == "Private video. Sign in to continue"


def test_cleanup_keeps_running_tasks_and_removes_expired_files(tmp_path, monkeypatch):
    long_ago = time.time() - main.FILE_TTL - 1
    running, expired = tmp_path / "running", tmp_path / "expired"
    running.mkdir()
    expired.mkdir()
    monkeypatch.setattr(main, "tasks", {
        "running": {"finished": None, "tmp_dir": str(running)},
        "expired": {"finished": long_ago, "tmp_dir": str(expired)},
    })
    sleep = asyncio.sleep

    async def run_once():
        ticks = 0

        async def tick(_):
            nonlocal ticks
            ticks += 1
            if ticks > 1:
                raise asyncio.CancelledError
            await sleep(0)

        monkeypatch.setattr(main.asyncio, "sleep", tick)
        with pytest.raises(asyncio.CancelledError):
            await main._cleanup_expired()

    asyncio.run(run_once())
    assert list(main.tasks) == ["running"]
    assert running.exists() and not expired.exists()


def test_lookups_are_shared_and_failures_are_retried(monkeypatch):
    monkeypatch.setattr(main, "lookups", {})
    calls = []

    async def load(video_id):
        calls.append(video_id)
        await asyncio.sleep(0)
        if len(calls) == 1:
            raise RuntimeError("offline")
        return {"title": video_id}

    async def scenario():
        with pytest.raises(RuntimeError):
            await main._lookup("info", "a", load)
        return await asyncio.gather(*(main._lookup("info", "a", load) for _ in range(3)))

    assert asyncio.run(scenario()) == [{"title": "a"}] * 3
    assert len(calls) == 2


def test_info_falls_back_to_the_default_clients(tmp_path, monkeypatch):
    script = tmp_path / "yt-dlp"
    script.write_text('#!/bin/sh\ncase "$*" in *visionos*) echo "ERROR: blocked" >&2; exit 1;; esac\necho \'{"title": "ok"}\'\n')
    script.chmod(0o755)
    monkeypatch.setattr(main, "YTDLP", (str(script),))

    assert asyncio.run(main._load_info("jNQXAC9IVRw"))["title"] == "ok"


def test_refused_link_is_replaced_and_leaves_the_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "lookups", {})
    loads, made = [], []

    async def load_info(video_id, clients=(main.FAST_CLIENT, ())):
        loads.append(clients)
        return {"title": "Song", "raw": f"links {len(loads)}"}

    async def make_file(task, video, *_):
        made.append(video["raw"])
        if len(made) == 1:
            raise RuntimeError("unable to download video data: HTTP Error 403: Forbidden")

    monkeypatch.setattr(main, "_load_info", load_info)
    monkeypatch.setattr(main, "_make_file", make_file)
    task = {"tmp_dir": str(tmp_path), "status": "running", "progress": 0}

    async def scenario():
        await main._run_download(task, "jNQXAC9IVRw", main.DownloadRequest(format="mp4"))
        return await main._lookup("info", "jNQXAC9IVRw", load_info)

    cached = asyncio.run(scenario())
    assert task["status"] == "complete"
    assert made == ["links 1", "links 2"]
    assert loads[1] == ((),)
    assert cached["raw"] == "links 2"


@pytest.mark.parametrize("working, expected", [
    ({"claude-haiku-5-5", "gpt-6-luna"}, {"artist": "a-ha", "title": "Take On Me"}),
    ({"gpt-6-luna"}, {"artist": "a-ha", "title": "Take On Me"}),
    (set(), {"artist": "", "title": "a-ha - Take On Me [HD]"}),
])
def test_metadata_uses_the_next_model_when_one_fails(monkeypatch, working, expected):
    def answer(request):
        if json.loads(request.content)["model"] not in working:
            return httpx.Response(529, json={"error": {"message": "overloaded"}})
        content = json.dumps({"artist": "a-ha", "title": "Take On Me"})
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    client = functools.partial(httpx.AsyncClient, transport=httpx.MockTransport(answer))
    monkeypatch.setattr(main.httpx, "AsyncClient", client)
    monkeypatch.setenv("AI_API_KEY", "test")

    assert asyncio.run(main._parse_metadata("a-ha - Take On Me [HD]", "a-ha")) == expected
