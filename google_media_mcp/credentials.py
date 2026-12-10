"""Credential resolution for the Google Media MCP server.

The Gemini API key is resolved from the first source that yields a usable value:

1. An explicit key set at startup (``--api-key``) or by code via ``set_api_key``.
2. The ``GEMINI_API_KEY`` environment variable. MCP clients pass credentials this
   way, through the ``env`` block of the server entry in their config.
3. The ``GOOGLE_API_KEY`` environment variable (the Google SDK convention).
4. A JSON config file holding ``{"api_key": "..."}``. Its path is ``--config``,
   else ``GOOGLE_MEDIA_MCP_CONFIG``, else
   ``~/.config/google-media-mcp/config.json``.

Placeholder values such as the template's ``YOUR_GEMINI_API_KEY_HERE`` are
ignored, so an unedited template never reaches the API. The key itself is never
logged; only the name of the source it came from.
"""

from __future__ import annotations

import json
import logging
import os
import re
import stat
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

ENV_VARS = ("GEMINI_API_KEY", "GOOGLE_API_KEY")
CONFIG_ENV_VAR = "GOOGLE_MEDIA_MCP_CONFIG"
DEFAULT_CONFIG_PATH = Path.home() / ".config" / "google-media-mcp" / "config.json"
PLACEHOLDER = "YOUR_GEMINI_API_KEY_HERE"


class CredentialError(Exception):
    """Raised when no usable API key can be found."""


@dataclass(frozen=True)
class ResolvedKey:
    api_key: str
    source: str

    def __repr__(self) -> str:  # never print the key itself
        return f"ResolvedKey(source={self.source!r})"


def is_placeholder(value: str) -> bool:
    """True for template values such as YOUR_GEMINI_API_KEY_HERE, PASTE_KEY_HERE or
    your-api-key-here. Real Gemini keys mix upper case, lower case and digits."""
    return bool(
        re.fullmatch(r"[A-Z_]+", value)
        or (re.fullmatch(r"[a-z-]+", value) and "key" in value)
        or value.upper().startswith("YOUR_")
        or "<" in value
    )


def _clean(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    value = value.strip()
    if not value:
        return None
    if is_placeholder(value):
        logger.warning("Ignoring placeholder API key value %r", value)
        return None
    return value


class CredentialResolver:
    """Resolves the Gemini API key from the sources listed in the module docstring."""

    def __init__(self, config_path: str | os.PathLike[str] | None = None):
        self._explicit_key: str | None = None
        self._config_path_override = Path(config_path).expanduser() if config_path else None

    @property
    def config_path(self) -> Path:
        if self._config_path_override is not None:
            return self._config_path_override
        env_path = os.getenv(CONFIG_ENV_VAR)
        if env_path:
            return Path(env_path).expanduser()
        return DEFAULT_CONFIG_PATH

    def set_config_path(self, path: str | os.PathLike[str] | None) -> None:
        self._config_path_override = Path(path).expanduser() if path else None

    def set_api_key(self, api_key: str | None) -> None:
        """Set an explicit key that takes precedence over every other source."""
        self._explicit_key = _clean(api_key)

    def clear(self) -> None:
        self._explicit_key = None

    def resolve(self) -> ResolvedKey:
        """Return the key and where it came from, or raise ``CredentialError``.

        Resolution runs on every call (it is cheap), so a key added to the
        environment or config file after startup is picked up without a restart.
        """
        if self._explicit_key:
            return ResolvedKey(self._explicit_key, "explicit")

        for name in ENV_VARS:
            key = _clean(os.getenv(name))
            if key:
                return ResolvedKey(key, f"env:{name}")

        key = self._load_from_config()
        if key:
            return ResolvedKey(key, f"config:{self.config_path}")

        raise CredentialError(
            "No Gemini API key configured. Set GEMINI_API_KEY (for example in the "
            "'env' block of your MCP client config), set GOOGLE_API_KEY, or put "
            f'{{"api_key": "..."}} in {self.config_path}.'
        )

    def get_api_key(self) -> str:
        return self.resolve().api_key

    def _load_from_config(self) -> str | None:
        path = self.config_path
        if not path.is_file():
            return None
        try:
            mode = path.stat().st_mode
            if mode & (stat.S_IRGRP | stat.S_IROTH):
                logger.warning(
                    "Config file %s is readable by other users; run: chmod 600 %s", path, path
                )
            config = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as e:
            logger.warning("Could not read config file %s: %s", path, e)
            return None
        if not isinstance(config, dict):
            logger.warning("Config file %s must hold a JSON object", path)
            return None
        return _clean(config.get("api_key"))

    def create_config_template(self) -> Path:
        """Write a template config file (mode 0600) if none exists; return its path."""
        path = self.config_path
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump({"api_key": PLACEHOLDER}, f, indent=2)
                f.write("\n")
        return path


_resolver: CredentialResolver | None = None


def get_resolver() -> CredentialResolver:
    """Return the process-wide resolver."""
    global _resolver
    if _resolver is None:
        _resolver = CredentialResolver()
    return _resolver
