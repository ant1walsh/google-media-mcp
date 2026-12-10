"""Offline tests: the Gemini API is replaced by an httpx.MockTransport."""

from __future__ import annotations

import base64
import json
import os
import stat
from pathlib import Path

import httpx
import pytest

from mcp.server.mcpserver.exceptions import ToolError

from google_media_mcp import credentials, server
from google_media_mcp.client import GeminiClient
from google_media_mcp.credentials import CredentialError, CredentialResolver

PNG = b"\x89PNG\r\n\x1a\n" + b"0" * 32
MP4 = b"\x00\x00\x00\x18ftypmp42" + b"1" * 64


@pytest.fixture(autouse=True)
def clean_env(monkeypatch, tmp_path):
    for name in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "GOOGLE_MEDIA_MCP_CONFIG"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(credentials, "DEFAULT_CONFIG_PATH", tmp_path / "missing.json")
    monkeypatch.setattr(credentials, "_resolver", None)
    monkeypatch.setenv(server.OUTPUT_DIR_ENV_VAR, str(tmp_path / "out"))
    monkeypatch.setattr(server, "_client", None)
    monkeypatch.setattr(server, "_client_key", None)


def install_mock(monkeypatch, handler):
    """Route server.get_client() through a mock transport; return the list of requests seen."""
    seen: list[httpx.Request] = []

    def wrapped(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return handler(request)

    monkeypatch.setenv("GEMINI_API_KEY", "AIzaTest-Key123")
    real_init = GeminiClient.__init__

    def init(self, api_key, base_url=server.GeminiClient.__init__.__defaults__[0], transport=None):
        real_init(self, api_key, base_url, transport=httpx.MockTransport(wrapped))

    monkeypatch.setattr(GeminiClient, "__init__", init)
    return seen


class Result:
    def __init__(self, is_error: bool):
        self.is_error = is_error


async def call(name: str, args: dict):
    """Call a tool; return (Result, parsed JSON on success or error text on failure)."""
    try:
        result = await server.mcp.call_tool(name, args)
    except ToolError as e:
        return Result(True), str(e)
    if result.is_error:
        return Result(True), result.content[0].text
    return Result(False), json.loads(result.content[0].text)


# ---------------------------------------------------------------- credentials


def test_env_precedence(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "google")
    assert CredentialResolver().resolve().source == "env:GOOGLE_API_KEY"
    monkeypatch.setenv("GEMINI_API_KEY", "gemini")
    r = CredentialResolver().resolve()
    assert (r.api_key, r.source) == ("gemini", "env:GEMINI_API_KEY")
    resolver = CredentialResolver()
    resolver.set_api_key("explicit")
    assert resolver.resolve().source == "explicit"


def test_config_file_and_placeholder(tmp_path, monkeypatch):
    cfg = tmp_path / "c.json"
    resolver = CredentialResolver(cfg)
    resolver.create_config_template()
    assert stat.S_IMODE(cfg.stat().st_mode) == 0o600
    with pytest.raises(CredentialError):
        resolver.resolve()  # template placeholder is not a key
    cfg.write_text(json.dumps({"api_key": "  from-file  "}))
    assert resolver.resolve().api_key == "from-file"
    monkeypatch.setenv("GOOGLE_MEDIA_MCP_CONFIG", str(cfg))
    assert CredentialResolver().resolve().api_key == "from-file"


def test_missing_key_message_and_no_leak(monkeypatch):
    with pytest.raises(CredentialError, match="GEMINI_API_KEY"):
        CredentialResolver().resolve()
    monkeypatch.setenv("GEMINI_API_KEY", "secret-value")
    assert "secret-value" not in repr(CredentialResolver().resolve())


async def test_tool_reports_missing_key():
    result, text = await call("generate_image", {"prompt": "x"})
    assert result.is_error and "No Gemini API key" in text


# ---------------------------------------------------------------- images


async def test_generate_image(monkeypatch, tmp_path):
    ref = tmp_path / "ref.jpg"
    ref.write_bytes(b"\xff\xd8\xff" + b"j" * 10)

    def handler(req):
        assert req.url.path == "/v1beta/interactions"
        assert req.headers["x-goog-api-key"] == "AIzaTest-Key123"
        body = json.loads(req.content)
        assert body["model"] == "gemini-nano-banana-3"
        assert body["input"][0] == {"type": "text", "text": "a cat"}
        assert body["input"][1]["type"] == "image" and body["input"][1]["mime_type"] == "image/jpeg"
        assert body["response_format"] == {"type": "image", "aspect_ratio": "16:9", "image_size": "2K"}
        return httpx.Response(200, json={
            "id": "int-1", "status": "completed",
            "steps": [
                {"type": "user_input", "content": []},
                {"type": "model_output", "content": [
                    {"type": "text", "text": "Here you go"},
                    {"type": "image", "data": base64.b64encode(PNG).decode()},
                ]},
            ],
        })

    install_mock(monkeypatch, handler)
    result, out = await call("generate_image", {
        "prompt": "a cat", "reference_images": [str(ref)], "aspect_ratio": "16:9",
        "resolution": "2K", "save_path": "sub/cat",
    })
    assert not result.is_error, out
    path = Path(out["path"])
    assert path.is_absolute() and path.name == "cat.png" and path.read_bytes() == PNG
    assert out["interaction_id"] == "int-1" and out["model_text"] == "Here you go"


async def test_generate_image_default_path_and_no_image(monkeypatch):
    responses = iter([
        {"id": "a", "status": "completed", "steps": [{"type": "model_output", "content": [
            {"type": "image", "data": base64.b64encode(PNG).decode()}]}]},
        {"id": "b", "status": "completed", "steps": [{"type": "model_output", "content": [
            {"type": "text", "text": "I can't draw that"}]}]},
    ])
    install_mock(monkeypatch, lambda req: httpx.Response(200, json=next(responses)))
    _, out = await call("generate_image", {"prompt": "x"})
    assert Path(out["path"]).parent == Path(os.environ[server.OUTPUT_DIR_ENV_VAR]).resolve()
    result, text = await call("generate_image", {"prompt": "y"})
    assert result.is_error and "I can't draw that" in text


async def test_input_validation(monkeypatch):
    install_mock(monkeypatch, lambda req: pytest.fail("should not reach the API"))
    for args in (
        {"prompt": "x", "resolution": "512"},
        {"prompt": "x", "aspect_ratio": "7:3"},
        {"prompt": ""},
    ):
        result, _ = await call("generate_image", args)
        assert result.is_error, args
    result, _ = await call("start_video", {"prompt": "x", "duration_seconds": 20})
    assert result.is_error
    result, text = await call("generate_image", {"prompt": "x", "reference_images": ["/nope.png"]})
    assert result.is_error and "not found" in text


async def test_api_error_surfaces(monkeypatch):
    install_mock(monkeypatch, lambda req: httpx.Response(403, json={"error": {"message": "API key not valid"}}))
    result, text = await call("generate_image", {"prompt": "x"})
    assert result.is_error and "API key not valid" in text and "AIzaTest-Key123" not in text


# ---------------------------------------------------------------- video


async def test_video_uri_flow(monkeypatch):
    state = {"polls": 0}

    def handler(req):
        path = req.url.path
        if req.method == "POST" and path == "/v1beta/interactions":
            body = json.loads(req.content)
            assert body["model"] == "gemini-omni-1.2-flash"
            assert body["response_format"] == {
                "type": "video", "delivery": "uri", "duration": "8s", "resolution": "1080p", "aspect_ratio": "9:16",
            }
            assert body["previous_interaction_id"] == "prev"
            return httpx.Response(200, json={"id": "v1_x", "status": "completed", "steps": [
                {"type": "model_output", "content": [{
                    "type": "video", "mime_type": "video/mp4",
                    "uri": "https://generativelanguage.googleapis.com/v1beta/files/abc-123:download?alt=media",
                }]},
            ]})
        if req.method == "GET" and path == "/v1beta/files/abc-123":
            state["polls"] += 1
            return httpx.Response(200, json={"name": "files/abc-123",
                                             "state": "PROCESSING" if state["polls"] == 1 else "ACTIVE"})
        if path == "/v1beta/files/abc-123:download":
            assert req.url.params["alt"] == "media"
            return httpx.Response(302, headers={"location": "https://storage.example/blob"})
        if req.url.host == "storage.example":
            return httpx.Response(200, content=MP4)
        return httpx.Response(404)

    install_mock(monkeypatch, handler)
    _, start = await call("start_video", {
        "prompt": "a marble", "duration_seconds": 8, "resolution": "1080p",
        "aspect_ratio": "9:16", "previous_interaction_id": "prev",
    })
    assert start["operation"] == "omni:abc-123" and start["interaction_id"] == "v1_x"

    _, first = await call("check_video", {"operation": "omni:abc-123"})
    assert first["status"] == "processing"
    _, done = await call("check_video", {"operation": "omni:abc-123", "save_path": "clips/"})
    assert done["status"] == "completed" and done["bytes"] == len(MP4)
    path = Path(done["path"])
    assert path.parent.name == "clips" and path.suffix == ".mp4" and path.read_bytes() == MP4
    assert not list(path.parent.glob("*.part"))


async def test_video_inline_and_interaction_poll(monkeypatch):
    def handler(req):
        if req.method == "POST":
            body = json.loads(req.content)
            if body["input"][-1]["text"] == "inline":
                return httpx.Response(200, json={"id": "i1", "status": "completed", "steps": [
                    {"type": "model_output", "content": [
                        {"type": "video", "mime_type": "video/mp4", "data": base64.b64encode(MP4).decode()}]}]})
            return httpx.Response(200, json={"id": "i2", "status": "in_progress"})
        if req.url.path == "/v1beta/interactions/i2":
            return httpx.Response(200, json={"id": "i2", "status": "completed", "steps": [
                {"type": "model_output", "content": [
                    {"type": "video", "mime_type": "video/mp4", "data": base64.b64encode(MP4).decode()}]}]})
        return httpx.Response(404)

    install_mock(monkeypatch, handler)
    _, inline = await call("start_video", {"prompt": "inline", "save_path": "v.mp4"})
    assert inline["status"] == "completed" and Path(inline["path"]).read_bytes() == MP4

    _, pending = await call("start_video", {"prompt": "slow"})
    assert pending["operation"] == "interaction:i2" and pending["status"] == "in_progress"
    _, done = await call("check_video", {"operation": pending["operation"]})
    assert Path(done["path"]).read_bytes() == MP4


async def test_bad_handle(monkeypatch):
    install_mock(monkeypatch, lambda req: httpx.Response(404))
    result, text = await call("check_video", {"operation": "operations/xyz"})
    assert result.is_error and "Unrecognized operation handle" in text


async def test_tools_listed():
    names = {t.name for t in await server.mcp.list_tools()}
    assert names == {"generate_image", "start_video", "check_video"}


@pytest.mark.parametrize("value", ["YOUR_GEMINI_API_KEY_HERE", "PASTE_KEY_HERE", "your-api-key-here", "<key>"])
def test_placeholders_rejected(monkeypatch, value):
    monkeypatch.setenv("GEMINI_API_KEY", value)
    with pytest.raises(CredentialError):
        CredentialResolver().resolve()
