# Google Media MCP Server

MCP server (stdio) for Gemini media generation:

- **Images:** Nano Banana 3 (`gemini-nano-banana-3`)
- **Video:** Gemini Omni 1.2 Flash (`gemini-omni-1.2-flash`)

Both are called through the Gemini Interactions API (`POST /v1beta/interactions`). Generated files are saved locally and the tools return their absolute paths.

Requires Python 3.10+ and a paid-tier Gemini API key.

## Install

```bash
./setup.sh
```

This creates `.venv/`, installs the package there, and writes a config template at `~/.config/google-media-mcp/config.json` (mode 600) if none exists.

## Credentials

The API key is resolved on every tool call, from the first source that has one:

| Order | Source | Notes |
|---|---|---|
| 1 | `--api-key` flag | Visible to other local users in the process list; prefer the env var. |
| 2 | `GEMINI_API_KEY` env var | The usual route: set it in your MCP client's `env` block. |
| 3 | `GOOGLE_API_KEY` env var | The Google SDK convention. |
| 4 | Config file `{"api_key": "..."}` | Path from `--config`, else `GOOGLE_MEDIA_MCP_CONFIG`, else `~/.config/google-media-mcp/config.json`. |

Placeholder values (`YOUR_GEMINI_API_KEY_HERE`) are ignored. The key is never logged, only its source. A warning is logged if the config file is readable by other users. Check your setup with:

```bash
.venv/bin/google-media-mcp --check
```

The server starts even without a key; each tool call then returns an error that says how to configure one.

## MCP client config

```json
{
  "mcpServers": {
    "google-media": {
      "command": "/absolute/path/to/google-media-mcp/.venv/bin/google-media-mcp",
      "args": ["--output-dir", "/absolute/path/for/outputs"],
      "env": { "GEMINI_API_KEY": "your-api-key" }
    }
  }
}
```

Relative `save_path` values resolve against `--output-dir` / `GOOGLE_MEDIA_MCP_OUTPUT_DIR`, else the server's working directory. Without `save_path`, files get a timestamped name there.

## Tools

### `generate_image`

| Parameter | Notes |
|---|---|
| `prompt` (required) | What to create, or the edit to make. |
| `reference_images` | Up to 14 local PNG/JPEG/WebP/HEIC paths. |
| `aspect_ratio` | `1:1 2:3 3:2 3:4 4:3 4:5 5:4 9:16 16:9 21:9 1:4 4:1 1:8 8:1` |
| `resolution` | `1K` (API default), `2K`, `4K`, `8K`. (`512` is not supported by Nano Banana 3.) |
| `output_format` | `png` or `jpeg`. |
| `previous_interaction_id` | Refine an earlier result (returned as `interaction_id`). |
| `save_path`, `model` | Optional. |

### `start_video`

| Parameter | Notes |
|---|---|
| `prompt` (required) | Subject, motion, camera, style. |
| `image_path` | Opening frame. |
| `aspect_ratio` | `16:9` (default) or `9:16`. |
| `duration_seconds` | 3–15 (API default 10; 3–10 when extending). |
| `resolution` | `360p`, `720p` (default), `1080p`, `4k` (the last two are upscaled). |
| `previous_interaction_id` | Edit or extend an earlier clip. |
| `save_path`, `model` | Optional. |

Returns an `operation` handle (`omni:<file id>` or `interaction:<id>`), or, if the API returned the video inline, the saved `path` directly. Generation runs inside the create call and can take minutes for long or 4K clips.

### `check_video`

`operation` (required), `save_path` (optional file or directory). Returns `status`; once the video is ready, downloads it and returns `path` and `bytes`.

## Development

```bash
.venv/bin/python -m pytest
```

Tests run offline against a mocked API.

## License

MIT
