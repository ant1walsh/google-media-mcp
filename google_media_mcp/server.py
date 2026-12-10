"""MCP server for Gemini image and video generation.

Tools:
- ``generate_image``: generate or edit an image with Nano Banana 3.
- ``start_video``: start a video with Gemini Omni 1.2 Flash.
- ``check_video``: check a video handle and download the finished .mp4.

Speaks MCP over stdio. Logs go to stderr, so stdout stays clean for the protocol.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any, Literal

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import Field

from . import __version__
from .client import (
    IMAGE_MODEL,
    MAX_REFERENCE_IMAGES,
    VIDEO_MODEL,
    GeminiAPIError,
    GeminiClient,
    write_atomic,
)
from .credentials import CredentialError, get_resolver

logger = logging.getLogger("google_media_mcp")

OUTPUT_DIR_ENV_VAR = "GOOGLE_MEDIA_MCP_OUTPUT_DIR"
FILE_HANDLE_PREFIX = "omni:"
INTERACTION_HANDLE_PREFIX = "interaction:"

ImageAspectRatio = Literal[
    "1:1", "2:3", "3:2", "3:4", "4:3", "4:5", "5:4", "9:16", "16:9", "21:9",
    "1:4", "4:1", "1:8", "8:1",
]
ImageSize = Literal["1K", "2K", "4K", "8K"]
VideoAspectRatio = Literal["16:9", "9:16"]
VideoResolution = Literal["360p", "720p", "1080p", "4k"]

EXTENSIONS = {"image/png": ".png", "image/jpeg": ".jpg", "image/webp": ".webp", "video/mp4": ".mp4"}

mcp = MCPServer(
    "google-media-mcp",
    version=__version__,
    instructions=(
        "Generate images with Nano Banana 3 (generate_image) and videos with Gemini Omni 1.2 "
        "Flash (start_video, then check_video until it reports completed). Files are saved "
        "locally and their absolute paths are returned."
    ),
)

_client: GeminiClient | None = None
_client_key: str | None = None


def get_client() -> GeminiClient:
    """Return a client for the currently resolved key, rebuilding it if the key changed."""
    global _client, _client_key
    try:
        resolved = get_resolver().resolve()
    except CredentialError as e:
        raise ToolError(str(e)) from e
    if _client is None or resolved.api_key != _client_key:
        _client = GeminiClient(api_key=resolved.api_key)
        _client_key = resolved.api_key
        logger.info("Gemini client ready (API key from %s)", resolved.source)
    return _client


def output_dir() -> Path:
    return Path(os.getenv(OUTPUT_DIR_ENV_VAR) or os.getcwd()).expanduser()


def resolve_save_path(save_path: str | None, stem: str, mime_type: str) -> Path:
    """Absolute target path. Relative paths resolve against the output directory."""
    ext = EXTENSIONS.get(mime_type, "")
    if save_path:
        path = Path(save_path).expanduser()
        if not path.is_absolute():
            path = output_dir() / path
        if path.is_dir() or save_path.endswith(("/", os.sep)):
            path = path / f"{stem}_{datetime.now():%Y%m%d_%H%M%S}{ext}"
        elif not path.suffix and ext:
            path = path.with_suffix(ext)
        return path.resolve()
    return (output_dir() / f"{stem}_{datetime.now():%Y%m%d_%H%M%S_%f}{ext}").resolve()


def _fail(action: str, e: Exception) -> ToolError:
    logger.error("%s failed: %s", action, e)
    return ToolError(f"{action} failed: {e}")


@mcp.tool()
async def generate_image(
    prompt: Annotated[
        str,
        Field(
            min_length=1,
            description="Detailed description of the image to create. With reference images, describe the edit.",
        ),
    ],
    reference_images: Annotated[
        list[str] | None,
        Field(
            max_length=MAX_REFERENCE_IMAGES,
            description=f"Up to {MAX_REFERENCE_IMAGES} local image paths (PNG/JPEG/WebP/HEIC) to edit, restyle or compose from.",
        ),
    ] = None,
    aspect_ratio: Annotated[
        ImageAspectRatio | None, Field(description="Output aspect ratio. Omit to let the model choose.")
    ] = None,
    resolution: Annotated[ImageSize | None, Field(description="Output size. The API default is 1K.")] = None,
    output_format: Annotated[
        Literal["png", "jpeg"] | None, Field(description="Output file format. Omit for the API default.")
    ] = None,
    previous_interaction_id: Annotated[
        str | None, Field(description="interaction_id from an earlier generate_image call, to refine that image.")
    ] = None,
    model: Annotated[str | None, Field(description=f"Model override. Defaults to {IMAGE_MODEL}.")] = None,
    save_path: Annotated[
        str | None,
        Field(description=f"Target file or directory. Relative paths resolve against ${OUTPUT_DIR_ENV_VAR} or the working directory."),
    ] = None,
) -> dict[str, Any]:
    """Generate or edit an image with Nano Banana 3 and save it locally."""
    client = get_client()
    try:
        result = await client.generate_image(
            prompt=prompt,
            reference_images=reference_images,
            aspect_ratio=aspect_ratio,
            image_size=resolution,
            output_mime_type={"png": "image/png", "jpeg": "image/jpeg"}.get(output_format or ""),
            model=model,
            previous_interaction_id=previous_interaction_id,
        )
        path = resolve_save_path(save_path, "image", result["mime_type"])
        write_atomic(path, result["data"])
    except (GeminiAPIError, OSError, ValueError) as e:
        raise _fail("generate_image", e) from e

    logger.info("Saved image %s (%d bytes)", path, len(result["data"]))
    return {
        "path": str(path),
        "bytes": len(result["data"]),
        "mime_type": result["mime_type"],
        "interaction_id": result["interaction_id"],
        "model": model or IMAGE_MODEL,
        "aspect_ratio": aspect_ratio,
        "resolution": resolution,
        "model_text": result["text"],
    }


@mcp.tool()
async def start_video(
    prompt: Annotated[
        str,
        Field(
            min_length=1,
            description="Subject, motion, camera work and style. With image_path, describe how that frame should move.",
        ),
    ],
    image_path: Annotated[
        str | None, Field(description="Local PNG/JPEG/WebP path used as the opening frame.")
    ] = None,
    aspect_ratio: Annotated[VideoAspectRatio | None, Field(description="API default is 16:9.")] = None,
    duration_seconds: Annotated[
        int | None,
        Field(ge=3, le=15, description="Clip length in whole seconds, 3-15 (3-10 when extending). API default is 10."),
    ] = None,
    resolution: Annotated[
        VideoResolution | None, Field(description="API default is 720p; 1080p and 4k are upscaled.")
    ] = None,
    previous_interaction_id: Annotated[
        str | None, Field(description="interaction_id from an earlier start_video, to edit or extend that clip.")
    ] = None,
    model: Annotated[str | None, Field(description=f"Model override. Defaults to {VIDEO_MODEL}.")] = None,
    save_path: Annotated[
        str | None, Field(description="Target .mp4 path, used if the API returns the video inline.")
    ] = None,
) -> dict[str, Any]:
    """Start a video with Gemini Omni 1.2 Flash. Pass the returned `operation` to check_video to download it."""
    client = get_client()
    try:
        result = await client.start_video(
            prompt=prompt,
            image_path=image_path,
            aspect_ratio=aspect_ratio,
            duration_seconds=duration_seconds,
            resolution=resolution,
            model=model,
            previous_interaction_id=previous_interaction_id,
        )
        response: dict[str, Any] = {
            "status": result["status"],
            "interaction_id": result["interaction_id"],
            "model": result["model"],
        }
        if "data" in result:
            path = resolve_save_path(save_path, "video", result["mime_type"])
            write_atomic(path, result["data"])
            response.update(status="completed", path=str(path), bytes=len(result["data"]))
        elif result.get("file_id"):
            response["operation"] = f"{FILE_HANDLE_PREFIX}{result['file_id']}"
            response["note"] = "Call check_video with this operation to download the .mp4."
        elif result["interaction_id"]:
            response["operation"] = f"{INTERACTION_HANDLE_PREFIX}{result['interaction_id']}"
            response["note"] = "Still generating. Call check_video with this operation shortly."
        else:
            raise GeminiAPIError("API returned neither a video nor an interaction id")
    except (GeminiAPIError, OSError, ValueError) as e:
        raise _fail("start_video", e) from e
    return response


@mcp.tool()
async def check_video(
    operation: Annotated[
        str,
        Field(description="The `operation` handle from start_video ('omni:<file id>' or 'interaction:<id>')."),
    ],
    save_path: Annotated[
        str | None,
        Field(description=f"Target .mp4 path or directory. Relative paths resolve against ${OUTPUT_DIR_ENV_VAR} or the working directory."),
    ] = None,
) -> dict[str, Any]:
    """Check a video started with start_video; once ready, download it and return the file path."""
    client = get_client()
    try:
        if operation.startswith(FILE_HANDLE_PREFIX):
            file_id = operation[len(FILE_HANDLE_PREFIX):]
            if not file_id:
                raise ValueError("Empty file id in operation handle")
            state = await client.get_file_state(file_id)
            if state == "FAILED":
                raise GeminiAPIError(f"Video file {file_id} failed processing")
            if state != "ACTIVE":
                return {"operation": operation, "status": state.lower(), "note": "Not ready yet; check again shortly."}
            path = resolve_save_path(save_path, "video", "video/mp4")
            written = await client.download_file(file_id, path)
        elif operation.startswith(INTERACTION_HANDLE_PREFIX):
            result = await client.get_interaction_video(operation[len(INTERACTION_HANDLE_PREFIX):])
            if "data" not in result:
                return {"operation": operation, "status": result["status"], "note": "Not ready yet; check again shortly."}
            path = resolve_save_path(save_path, "video", result.get("mime_type", "video/mp4"))
            write_atomic(path, result["data"])
            written = len(result["data"])
        else:
            raise ValueError(
                f"Unrecognized operation handle {operation!r}; expected 'omni:<file id>' or 'interaction:<id>'"
            )
    except (GeminiAPIError, OSError, ValueError) as e:
        raise _fail("check_video", e) from e

    logger.info("Saved video %s (%d bytes)", path, written)
    return {"operation": operation, "status": "completed", "path": str(path), "bytes": written}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Google Media MCP server (stdio)")
    parser.add_argument("--config", help="Path to a JSON config file holding {\"api_key\": ...}")
    parser.add_argument(
        "--api-key",
        help="Gemini API key. Prefer GEMINI_API_KEY: command-line arguments are visible to other local users.",
    )
    parser.add_argument("--output-dir", help=f"Default directory for saved files (or set {OUTPUT_DIR_ENV_VAR}).")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    parser.add_argument("--check", action="store_true", help="Check credential resolution and exit.")
    args = parser.parse_args(argv)

    logging.basicConfig(
        stream=sys.stderr,
        level=args.log_level,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
        force=True,  # MCPServer() already configured logging at import time
    )
    if args.log_level != "DEBUG":
        logging.getLogger("httpx").setLevel(logging.WARNING)

    resolver = get_resolver()
    if args.config:
        resolver.set_config_path(args.config)
    if args.api_key:
        resolver.set_api_key(args.api_key)
    if args.output_dir:
        os.environ[OUTPUT_DIR_ENV_VAR] = args.output_dir

    try:
        source = resolver.resolve().source
        logger.info("API key found (%s)", source)
    except CredentialError as e:
        if args.check:
            print(f"error: {e}", file=sys.stderr)
            sys.exit(1)
        # Start anyway: the key is resolved again on each tool call.
        logger.warning("%s Tools will fail until a key is configured.", e)
        source = None

    if args.check:
        print(f"ok: API key found ({source})", file=sys.stderr)
        return

    mcp.run("stdio")


if __name__ == "__main__":
    main()
