#!/usr/bin/env bash
# Install the Google Media MCP server into a local virtualenv and create a config template.
set -euo pipefail
cd "$(dirname "$0")"

PYTHON="${PYTHON:-python3}"
if ! "$PYTHON" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)'; then
    echo "Error: Python 3.10 or newer is required (found $("$PYTHON" --version 2>&1))" >&2
    exit 1
fi

echo "Creating .venv and installing google-media-mcp..."
"$PYTHON" -m venv .venv
.venv/bin/python -m pip install --quiet --upgrade pip
.venv/bin/python -m pip install --quiet -e '.[dev]'

CONFIG_FILE="${GOOGLE_MEDIA_MCP_CONFIG:-$HOME/.config/google-media-mcp/config.json}"
if [ ! -f "$CONFIG_FILE" ]; then
    mkdir -p "$(dirname "$CONFIG_FILE")"
    (umask 077 && printf '{\n  "api_key": "YOUR_GEMINI_API_KEY_HERE"\n}\n' > "$CONFIG_FILE")
    echo "Created $CONFIG_FILE (mode 600). Put your key in it, or set GEMINI_API_KEY instead."
else
    chmod 600 "$CONFIG_FILE"
    echo "Config file already exists: $CONFIG_FILE"
fi

echo
echo "Server command: $(pwd)/.venv/bin/google-media-mcp"
echo "Check credentials: $(pwd)/.venv/bin/google-media-mcp --check"
