"""Async client for Gemini image (Nano Banana 3) and video (Gemini Omni 1.2 Flash) generation.

Both models are called through the Gemini Interactions API
(``POST /v1beta/interactions``). A finished interaction lists its outputs in
``steps``; the generated media is in the ``content`` of the ``model_output``
step, as ``{"type": "image"|"video", "mime_type": ..., "data": <base64>}`` or,
for video delivered by URI, ``{"type": "video", "uri": ".../files/<id>:download?alt=media"}``.
"""

from __future__ import annotations

import base64
import logging
import os
import re
import tempfile
from pathlib import Path
from typing import Any

import httpx

logger = logging.getLogger(__name__)

DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
API_REVISION = "2026-05-20"

IMAGE_MODEL = "gemini-nano-banana-3"
VIDEO_MODEL = "gemini-omni-1.2-flash"

MAX_REFERENCE_IMAGES = 14
MAX_INLINE_IMAGE_BYTES = 20 * 1024 * 1024

INPUT_IMAGE_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".heic": "image/heic",
    ".heif": "image/heif",
}

_FILE_ID_RE = re.compile(r"/files/([^/:?]+)")


class GeminiAPIError(Exception):
    """Raised when the Gemini API returns an error or an unexpected response."""


def load_image_part(image_path: str | os.PathLike[str]) -> dict[str, str]:
    """Read a local image and return it as an Interactions API image input item."""
    path = Path(image_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Image file not found: {path}")
    mime_type = INPUT_IMAGE_TYPES.get(path.suffix.lower())
    if mime_type is None:
        raise ValueError(
            f"Unsupported image type '{path.suffix}' for {path}; "
            f"use one of {', '.join(sorted(INPUT_IMAGE_TYPES))}"
        )
    size = path.stat().st_size
    if size > MAX_INLINE_IMAGE_BYTES:
        raise ValueError(f"{path} is {size} bytes; inline images are limited to 20 MB")
    return {
        "type": "image",
        "mime_type": mime_type,
        "data": base64.b64encode(path.read_bytes()).decode("ascii"),
    }


def output_blocks(interaction: dict[str, Any], block_type: str) -> list[dict[str, Any]]:
    """Return the content blocks of ``block_type`` from an interaction's model output."""
    blocks: list[dict[str, Any]] = []
    for step in interaction.get("steps") or []:
        if step.get("type") == "model_output":
            blocks += [c for c in step.get("content") or [] if c.get("type") == block_type]
    # Tolerate the flat ``outputs`` list some API revisions return.
    blocks += [c for c in interaction.get("outputs") or [] if c.get("type") == block_type]
    return blocks


def file_id_from_uri(uri: str) -> str | None:
    match = _FILE_ID_RE.search(uri)
    return match.group(1) if match else None


def sniff_image_mime(data: bytes) -> str:
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return "application/octet-stream"


def write_atomic(target: Path, data: bytes) -> None:
    """Write ``data`` to ``target`` via a temp file in the same directory."""
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.", suffix=".part")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.replace(tmp, target)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


class GeminiClient:
    """Thin async wrapper over the Gemini REST endpoints this server needs."""

    def __init__(
        self,
        api_key: str,
        base_url: str = DEFAULT_BASE_URL,
        transport: httpx.AsyncBaseTransport | None = None,
    ):
        if not api_key:
            raise ValueError("api_key is required")
        self.base_url = base_url.rstrip("/")
        self._http = httpx.AsyncClient(
            base_url=self.base_url + "/",
            headers={"x-goog-api-key": api_key, "Api-Revision": API_REVISION},
            # Generation is synchronous on the API side: a 4K or 15 s video can
            # take several minutes to come back from the create call.
            timeout=httpx.Timeout(connect=15.0, read=600.0, write=120.0, pool=15.0),
            follow_redirects=True,
            transport=transport,
        )

    async def aclose(self) -> None:
        await self._http.aclose()

    async def __aenter__(self) -> "GeminiClient":
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

    async def _request(self, method: str, path: str, json: dict[str, Any] | None = None) -> dict[str, Any]:
        try:
            response = await self._http.request(method, path.lstrip("/"), json=json)
        except httpx.HTTPError as e:
            raise GeminiAPIError(f"Request to {path} failed: {type(e).__name__}: {e}") from e
        if response.is_error:
            message = response.text[:1000]
            try:
                message = response.json().get("error", {}).get("message") or message
            except ValueError:
                pass
            raise GeminiAPIError(f"HTTP {response.status_code} from {path}: {message}")
        try:
            return response.json()
        except ValueError as e:
            raise GeminiAPIError(f"Non-JSON response from {path}") from e

    # ------------------------------------------------------------------ images

    async def generate_image(
        self,
        prompt: str,
        reference_images: list[str] | None = None,
        aspect_ratio: str | None = None,
        image_size: str | None = None,
        output_mime_type: str | None = None,
        model: str | None = None,
        previous_interaction_id: str | None = None,
    ) -> dict[str, Any]:
        """Generate or edit an image. Returns ``{"data": bytes, "mime_type", "interaction_id", "text"}``."""
        reference_images = reference_images or []
        if len(reference_images) > MAX_REFERENCE_IMAGES:
            raise ValueError(f"At most {MAX_REFERENCE_IMAGES} reference images are supported")

        items: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
        items += [load_image_part(p) for p in reference_images]

        response_format: dict[str, Any] = {"type": "image"}
        if aspect_ratio:
            response_format["aspect_ratio"] = aspect_ratio
        if image_size:
            response_format["image_size"] = image_size
        if output_mime_type:
            response_format["mime_type"] = output_mime_type

        body: dict[str, Any] = {
            "model": model or IMAGE_MODEL,
            "input": items,
            "response_format": response_format,
        }
        if previous_interaction_id:
            body["previous_interaction_id"] = previous_interaction_id

        interaction = await self._request("POST", "interactions", body)
        images = [b for b in output_blocks(interaction, "image") if b.get("data")]
        if not images:
            text = " ".join(b.get("text", "") for b in output_blocks(interaction, "text")).strip()
            detail = f" Model said: {text[:500]}" if text else ""
            raise GeminiAPIError(
                f"No image returned (interaction status: {interaction.get('status', 'unknown')}).{detail}"
            )
        data = base64.b64decode(images[0]["data"])
        return {
            "data": data,
            "mime_type": images[0].get("mime_type") or sniff_image_mime(data),
            "interaction_id": interaction.get("id"),
            "text": " ".join(b.get("text", "") for b in output_blocks(interaction, "text")).strip() or None,
        }

    # ------------------------------------------------------------------ video

    async def start_video(
        self,
        prompt: str,
        image_path: str | None = None,
        aspect_ratio: str | None = None,
        duration_seconds: int | None = None,
        resolution: str | None = None,
        model: str | None = None,
        previous_interaction_id: str | None = None,
    ) -> dict[str, Any]:
        """Create a video interaction.

        Returns a dict with ``status``, ``interaction_id`` and, depending on what
        the API sent back, ``file_id`` (URI delivery), ``data`` (inline bytes) or
        neither (still running; poll the interaction).
        """
        items: list[dict[str, Any]] = []
        if image_path:
            items.append(load_image_part(image_path))
        items.append({"type": "text", "text": prompt})

        response_format: dict[str, Any] = {"type": "video", "delivery": "uri"}
        if aspect_ratio:
            response_format["aspect_ratio"] = aspect_ratio
        if resolution:
            response_format["resolution"] = resolution
        if duration_seconds is not None:
            response_format["duration"] = f"{int(duration_seconds)}s"

        body: dict[str, Any] = {
            "model": model or VIDEO_MODEL,
            "input": items,
            "response_format": response_format,
        }
        if previous_interaction_id:
            body["previous_interaction_id"] = previous_interaction_id

        interaction = await self._request("POST", "interactions", body)
        return self._summarize_video_interaction(interaction, body["model"])

    async def get_interaction_video(self, interaction_id: str) -> dict[str, Any]:
        """Fetch an interaction; finished video comes back inline as base64."""
        interaction = await self._request("GET", f"interactions/{_quote(interaction_id)}")
        return self._summarize_video_interaction(interaction, interaction.get("model"))

    async def get_file_state(self, file_id: str) -> str:
        """Return a Files API state: PROCESSING, ACTIVE or FAILED."""
        info = await self._request("GET", f"files/{_quote(file_id)}")
        return str(info.get("state") or info.get("status") or "STATE_UNSPECIFIED").upper()

    async def download_file(self, file_id: str, target: Path) -> int:
        """Stream a Files API file to ``target`` atomically; return bytes written."""
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.", suffix=".part")
        written = 0
        try:
            with os.fdopen(fd, "wb") as f:
                async with self._http.stream(
                    "GET", f"files/{_quote(file_id)}:download", params={"alt": "media"}
                ) as response:
                    if response.is_error:
                        body = (await response.aread()).decode(errors="replace")[:500]
                        raise GeminiAPIError(f"Download failed: HTTP {response.status_code}: {body}")
                    async for chunk in response.aiter_bytes():
                        f.write(chunk)
                        written += len(chunk)
            if written == 0:
                raise GeminiAPIError("Download returned an empty file")
            os.replace(tmp, target)
            return written
        except httpx.HTTPError as e:
            raise GeminiAPIError(f"Download failed: {type(e).__name__}: {e}") from e
        finally:
            Path(tmp).unlink(missing_ok=True)

    @staticmethod
    def _summarize_video_interaction(interaction: dict[str, Any], model: str | None) -> dict[str, Any]:
        status = str(interaction.get("status") or "unknown").lower()
        result: dict[str, Any] = {
            "status": status,
            "interaction_id": interaction.get("id"),
            "model": model,
        }
        if status in {"failed", "cancelled", "incomplete"}:
            error = interaction.get("error") or {}
            raise GeminiAPIError(
                f"Video interaction {result['interaction_id']} {status}: "
                f"{error.get('message') if isinstance(error, dict) else error}"
            )
        for block in output_blocks(interaction, "video"):
            if block.get("data"):
                result["data"] = base64.b64decode(block["data"])
                result["mime_type"] = block.get("mime_type", "video/mp4")
                return result
            if block.get("uri"):
                result["file_id"] = file_id_from_uri(block["uri"])
                result["mime_type"] = block.get("mime_type", "video/mp4")
                if result["file_id"] is None:
                    raise GeminiAPIError(f"Unrecognized video URI: {block['uri']}")
                return result
        return result


def _quote(value: str) -> str:
    from urllib.parse import quote

    return quote(value, safe="")
