"""Configuration file (0600), environment variable, and flag resolution for tts-axi.

Precedence per field: CLI flag > environment variable > user config file > default.
Secrets are never returned in error messages or logs; ``collect_secrets`` exposes
raw secret values solely to the output redaction boundary.
"""

from __future__ import annotations

import json
import os
import stat
import tempfile
import unicodedata
import urllib.parse
from collections.abc import Mapping
from pathlib import Path

from .contracts import (
    API_KEY_ENV,
    CONFIG_PATH_ENV,
    DEFAULT_MODEL,
    DEFAULT_VOICE,
    ENDPOINT_ENV,
    MAX_CONFIG_BYTES,
    MODEL_ENV,
    OPENAI_API_KEY_ENV,
    PLAYER_ENV,
    PROG,
    VALID_PLAYERS,
    VOICE_ENV,
    Endpoint,
    ResolvedConfig,
    SecretValue,
    failure,
)

_ALLOWED_CONFIG_KEYS = frozenset({"endpoint", "voice", "model", "api_key", "player"})
_OPENAI_HOST = "api.openai.com"
_SOURCE_KINDS = {
    "--endpoint": "flag",
    ENDPOINT_ENV: "env",
    "config file": "config",
}


def _has_whitespace_or_controls(value: str) -> bool:
    return any(ch.isspace() or unicodedata.category(ch).startswith("C") for ch in value)


def _has_controls(value: str) -> bool:
    return any(unicodedata.category(ch).startswith("C") for ch in value)


def resolve_config_path(environ: Mapping[str, str], home: Path | None = None) -> Path:
    """Resolve the user config file path."""
    explicit = environ.get(CONFIG_PATH_ENV, "").strip()
    if explicit:
        return Path(explicit).expanduser()
    xdg = environ.get("XDG_CONFIG_HOME", "").strip()
    if xdg:
        return Path(xdg).expanduser() / "tts-axi" / "config.json"
    base_home = Path.home() if home is None else Path(home)
    return base_home / ".config" / "tts-axi" / "config.json"


def display_path(path: Path, home: Path | None = None) -> str:
    """Format a path with the home directory collapsed to ~."""
    resolved = str(path)
    home_str = str(Path.home() if home is None else Path(home)).rstrip(os.sep)
    if home_str:
        if resolved == home_str:
            return "~"
        if resolved.startswith(home_str + os.sep):
            return "~" + resolved[len(home_str) :]
    return resolved


def validate_endpoint_url(
    raw: str, source: str, *, source_kind: str | None = None
) -> Endpoint:
    """Validate and normalize an OpenAI-compatible TTS endpoint URL."""
    url = raw.strip()
    if not url or _has_whitespace_or_controls(url) or "?" in url or "#" in url:
        raise failure(
            f"Endpoint URL from {source} is invalid.",
            "Use an http:// or https:// URL without query or fragment, "
            "for example http://127.0.0.1:8083 or https://api.openai.com/v1.",
        )
    try:
        parts = urllib.parse.urlsplit(url)
        port = parts.port
    except ValueError:
        raise failure(
            f"Endpoint URL from {source} is invalid.",
            "Use a valid URL such as http://127.0.0.1:8083 or https://api.openai.com/v1.",
        ) from None

    scheme = parts.scheme.lower()
    if scheme not in ("https", "http"):
        raise failure(
            f"Endpoint URL from {source} must use http:// or https://.",
            "Set a valid TTS endpoint URL, for example http://127.0.0.1:8083.",
        )
    if not parts.netloc or "@" in parts.netloc or not parts.hostname:
        raise failure(
            f"Endpoint URL from {source} must include a host and no username or password.",
            "Use a clean URL such as http://127.0.0.1:8083.",
        )
    if port is not None and not 1 <= port <= 65535:
        raise failure(
            f"Endpoint URL from {source} has an invalid port.",
            "Use a port between 1 and 65535, for example http://127.0.0.1:8083.",
        )

    clean_path = parts.path.rstrip("/")
    if clean_path.endswith("/v1/audio/speech"):
        base_path = clean_path[: -len("/v1/audio/speech")]
        speech_path = clean_path
    elif clean_path.endswith("/v1"):
        base_path = clean_path[: -len("/v1")]
        speech_path = f"{clean_path}/audio/speech"
    else:
        base_path = clean_path
        speech_path = f"{clean_path}/v1/audio/speech"

    base_url = f"{scheme}://{parts.netloc}{base_path}"
    return Endpoint(
        base_url=base_url,
        speech_path=speech_path,
        scheme=scheme,
        host=parts.hostname,
        port=port,
        base_path=base_path,
        source=source_kind or _SOURCE_KINDS.get(source, source),
    )


def validate_token_field(raw: str, field_name: str, source: str) -> str:
    """Validate a non-empty identifier such as voice or model."""
    value = raw.strip()
    if not value or _has_controls(value):
        raise failure(
            f"Invalid {field_name} value from {source}.",
            f"Provide a non-empty {field_name} name without control characters.",
        )
    return value


def validate_api_key(raw: str, source: str) -> str:
    """Validate an API key without echoing it in errors."""
    key = raw.strip()
    if not key:
        raise failure(
            f"API key from {source} is empty.",
            f"Provide a non-empty key via {PROG} config --api-key-stdin or {API_KEY_ENV}.",
        )
    if _has_whitespace_or_controls(key):
        raise failure(
            f"API key from {source} contains invalid whitespace or control characters.",
            f"Check your API key value and update it with {PROG} config --api-key-stdin.",
        )
    return key


def validate_player_name(raw: str, source: str) -> str:
    """Validate an audio player backend name."""
    value = raw.strip().lower()
    if value not in VALID_PLAYERS:
        raise failure(
            f"Unsupported audio player from {source}: {value}.",
            f"Valid players: {', '.join(VALID_PLAYERS)}.",
        )
    return value


def _read_config_file(path: Path) -> tuple[dict[str, str], bool, bool | None]:
    """Read raw string fields from the JSON config file.

    Returns ``(data, exists, mode_ok)``.
    """
    try:
        st = path.stat()
    except FileNotFoundError:
        return {}, False, None
    except OSError:
        raise failure(
            f"Could not inspect config file {display_path(path)}.",
            f"Check file permissions on {display_path(path)} or set {CONFIG_PATH_ENV}.",
        ) from None

    mode_ok: bool | None = None
    if os.name == "posix":
        mode_ok = (stat.S_IMODE(st.st_mode) & 0o077) == 0

    if st.st_size > MAX_CONFIG_BYTES:
        raise failure(
            f"Config file {display_path(path)} is too large.",
            f"Remove {display_path(path)} and recreate it with {PROG} config.",
        )

    try:
        raw = path.read_bytes()
    except OSError:
        raise failure(
            f"Could not read config file {display_path(path)}.",
            f"Check file permissions on {display_path(path)} or recreate it with {PROG} config.",
        ) from None

    try:
        parsed = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        raise failure(
            f"Config file {display_path(path)} is not valid UTF-8 JSON.",
            f"Fix or remove {display_path(path)} and reconfigure with {PROG} config.",
        ) from None

    if not isinstance(parsed, dict):
        raise failure(
            f"Config file {display_path(path)} must contain a JSON object.",
            f"Fix or remove {display_path(path)} and reconfigure with {PROG} config.",
        )

    result: dict[str, str] = {}
    for key, value in parsed.items():
        if key not in _ALLOWED_CONFIG_KEYS:
            raise failure(
                f"Config file {display_path(path)} contains an unsupported key: {key}.",
                f"Allowed keys: {', '.join(sorted(_ALLOWED_CONFIG_KEYS))}.",
            )
        if not isinstance(value, str):
            raise failure(
                f"Config field '{key}' in {display_path(path)} must be a string.",
                f"Fix {display_path(path)} or rewrite it with {PROG} config.",
            )
        result[key] = value
    return result, True, mode_ok


def write_config_file(path: Path, data: Mapping[str, str]) -> None:
    """Write the config file atomically with 0600 permissions."""
    parent = path.parent
    try:
        parent_existed = parent.exists()
        parent.mkdir(parents=True, exist_ok=True)
        if os.name == "posix" and not parent_existed:
            os.chmod(parent, 0o700)
    except OSError:
        raise failure(
            f"Could not create config directory {display_path(parent)}.",
            f"Check directory permissions or set {CONFIG_PATH_ENV} to a writable path.",
        ) from None

    payload = (json.dumps(dict(sorted(data.items())), indent=2) + "\n").encode("utf-8")
    tmp_path: Path | None = None
    try:
        fd, tmp_name = tempfile.mkstemp(prefix=".config-", suffix=".tmp", dir=str(parent))
        tmp_path = Path(tmp_name)
        try:
            if os.name == "posix":
                os.fchmod(fd, 0o600)
            offset = 0
            while offset < len(payload):
                written = os.write(fd, payload[offset:])
                if written <= 0:
                    raise OSError("short write to config file")
                offset += written
        finally:
            os.close(fd)
        os.replace(tmp_path, path)
        if os.name == "posix":
            os.chmod(path, 0o600)
    except OSError:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
        raise failure(
            f"Could not write config file {display_path(path)}.",
            f"Check permissions on {display_path(parent)} or set {CONFIG_PATH_ENV}.",
        ) from None


def read_stored_config(
    environ: Mapping[str, str], home: Path | None = None
) -> tuple[Path, dict[str, str]]:
    """Read the raw stored config dictionary for mutation."""
    path = resolve_config_path(environ, home=home)
    data, _, _ = _read_config_file(path)
    return path, data


def resolve_config(
    environ: Mapping[str, str],
    *,
    flag_endpoint: str | None = None,
    flag_voice: str | None = None,
    flag_model: str | None = None,
    flag_api_key: str | None = None,
    flag_player: str | None = None,
    home: Path | None = None,
) -> ResolvedConfig:
    """Resolve effective configuration with precedence: flags > env > config > defaults."""
    config_path = resolve_config_path(environ, home=home)
    file_data, config_exists, config_mode_ok = _read_config_file(config_path)

    # Endpoint
    endpoint: Endpoint | None = None
    if flag_endpoint is not None:
        endpoint = validate_endpoint_url(flag_endpoint, "--endpoint", source_kind="flag")
    elif environ.get(ENDPOINT_ENV, "").strip():
        endpoint = validate_endpoint_url(environ[ENDPOINT_ENV], ENDPOINT_ENV, source_kind="env")
    elif file_data.get("endpoint", "").strip():
        endpoint = validate_endpoint_url(
            file_data["endpoint"], "config file", source_kind="config"
        )

    # Voice
    if flag_voice is not None:
        voice = validate_token_field(flag_voice, "voice", "--voice")
        voice_source = "flag"
    elif environ.get(VOICE_ENV, "").strip():
        voice = validate_token_field(environ[VOICE_ENV], "voice", VOICE_ENV)
        voice_source = "env"
    elif file_data.get("voice", "").strip():
        voice = validate_token_field(file_data["voice"], "voice", "config file")
        voice_source = "config"
    else:
        voice = DEFAULT_VOICE
        voice_source = "default"

    # Model
    if flag_model is not None:
        model = validate_token_field(flag_model, "model", "--model")
        model_source = "flag"
    elif environ.get(MODEL_ENV, "").strip():
        model = validate_token_field(environ[MODEL_ENV], "model", MODEL_ENV)
        model_source = "env"
    elif file_data.get("model", "").strip():
        model = validate_token_field(file_data["model"], "model", "config file")
        model_source = "config"
    else:
        model = DEFAULT_MODEL
        model_source = "default"

    # API key (OPENAI_API_KEY only applies to api.openai.com)
    api_key: SecretValue | None = None
    if flag_api_key is not None:
        api_key = SecretValue(validate_api_key(flag_api_key, "--api-key"), "flag")
    elif environ.get(API_KEY_ENV, "").strip():
        api_key = SecretValue(validate_api_key(environ[API_KEY_ENV], API_KEY_ENV), "env")
    elif (
        endpoint is not None
        and endpoint.host.lower() == _OPENAI_HOST
        and environ.get(OPENAI_API_KEY_ENV, "").strip()
    ):
        api_key = SecretValue(
            validate_api_key(environ[OPENAI_API_KEY_ENV], OPENAI_API_KEY_ENV), "env"
        )
    elif file_data.get("api_key", "").strip():
        api_key = SecretValue(validate_api_key(file_data["api_key"], "config file"), "config")

    # Player
    if flag_player is not None:
        player = validate_player_name(flag_player, "--player")
        player_source = "flag"
    elif environ.get(PLAYER_ENV, "").strip():
        player = validate_player_name(environ[PLAYER_ENV], PLAYER_ENV)
        player_source = "env"
    elif file_data.get("player", "").strip():
        player = validate_player_name(file_data["player"], "config file")
        player_source = "config"
    else:
        player = "auto"
        player_source = "default"

    return ResolvedConfig(
        config_path=config_path,
        config_exists=config_exists,
        config_mode_ok=config_mode_ok,
        endpoint=endpoint,
        voice=voice,
        voice_source=voice_source,
        model=model,
        model_source=model_source,
        api_key=api_key,
        player=player,
        player_source=player_source,
    )


def collect_secrets(
    environ: Mapping[str, str],
    extra: tuple[str, ...] = (),
    home: Path | None = None,
) -> tuple[str, ...]:
    """Collect raw secret values for output redaction. Never raises."""
    found: list[str] = []
    for raw in extra:
        if raw and raw.strip():
            found.append(raw.strip())
    for env_name in (API_KEY_ENV, OPENAI_API_KEY_ENV):
        val = environ.get(env_name, "").strip()
        if val:
            found.append(val)
    try:
        path = resolve_config_path(environ, home=home)
        raw_bytes = path.read_bytes()
        parsed = json.loads(raw_bytes.decode("utf-8"))
        if isinstance(parsed, dict):
            key = parsed.get("api_key")
            if isinstance(key, str) and key.strip():
                found.append(key.strip())
    except (OSError, UnicodeDecodeError, ValueError):
        pass
    # Deduplicate preserving order
    return tuple(dict.fromkeys(found))
