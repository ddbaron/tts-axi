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
    DEFAULT_MIC_COURTESY,
    DEFAULT_MIC_QUIET_GAP,
    DEFAULT_MODEL,
    DEFAULT_VOICE,
    ENDPOINT_ENV,
    MAX_CONFIG_BYTES,
    MIC_COURTESY_ENV,
    MIC_QUIET_GAP_ENV,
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
    usage_error,
)

_ALLOWED_CONFIG_KEYS = frozenset(
    {"endpoint", "voice", "model", "api_key", "player", "mic_courtesy", "mic_quiet_gap"}
)
_TRUE_TOKENS = frozenset({"true"})
_FALSE_TOKENS = frozenset({"false"})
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


def validate_endpoint_url(raw: str, source: str, *, source_kind: str | None = None) -> Endpoint:
    """Validate and normalize an OpenAI-compatible TTS endpoint URL."""
    err_fn = usage_error if source.startswith("--") else failure
    url = raw.strip()
    if not url or _has_whitespace_or_controls(url) or "?" in url or "#" in url:
        raise err_fn(
            f"Endpoint URL from {source} is invalid.",
            "Use an http:// or https:// URL without query or fragment, "
            "for example http://127.0.0.1:8083 or https://api.openai.com/v1.",
        )
    try:
        parts = urllib.parse.urlsplit(url)
        port = parts.port
    except ValueError:
        raise err_fn(
            f"Endpoint URL from {source} is invalid.",
            "Use a valid URL such as http://127.0.0.1:8083 or https://api.openai.com/v1.",
        ) from None

    scheme = parts.scheme.lower()
    if scheme not in ("https", "http"):
        raise err_fn(
            f"Endpoint URL from {source} must use http:// or https://.",
            "Set a valid TTS endpoint URL, for example http://127.0.0.1:8083.",
        )
    if not parts.netloc or "@" in parts.netloc or not parts.hostname:
        raise err_fn(
            f"Endpoint URL from {source} must include a host and no username or password.",
            "Use a clean URL such as http://127.0.0.1:8083.",
        )
    if port is not None and not 1 <= port <= 65535:
        raise err_fn(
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
    err_fn = usage_error if source.startswith("--") else failure
    value = raw.strip()
    if not value or _has_controls(value):
        raise err_fn(
            f"Invalid {field_name} value from {source}.",
            f"Provide a non-empty {field_name} name without control characters.",
        )
    return value


def validate_api_key(raw: str, source: str) -> str:
    """Validate an API key without echoing it in errors."""
    err_fn = usage_error if source.startswith("--") else failure
    key = raw.strip()
    if not key:
        raise err_fn(
            f"API key from {source} is empty.",
            f"Provide a non-empty key via {PROG} config --api-key-stdin or {API_KEY_ENV}.",
        )
    if _has_whitespace_or_controls(key):
        raise err_fn(
            f"API key from {source} contains invalid whitespace or control characters.",
            f"Check your API key value and update it with {PROG} config --api-key-stdin.",
        )
    return key


def validate_player_name(raw: str, source: str) -> str:
    """Validate an audio player backend name."""
    err_fn = usage_error if source.startswith("--") else failure
    value = raw.strip().lower()
    if value not in VALID_PLAYERS:
        raise err_fn(
            f"Unsupported audio player from {source}: {value}.",
            f"Valid players: {', '.join(VALID_PLAYERS)}.",
        )
    return value


def validate_mic_courtesy(raw: str, source: str) -> bool:
    """Validate a boolean microphone courtesy setting."""
    value = raw.strip().lower()
    if value in _TRUE_TOKENS:
        return True
    if value in _FALSE_TOKENS:
        return False
    err_fn = usage_error if source.startswith("--") else failure
    raise err_fn(
        f"Invalid mic courtesy value from {source}: {raw.strip() or raw}.",
        "Use true or false.",
    )


def validate_mic_quiet_gap(raw: str, source: str) -> float:
    """Validate a finite, non-negative microphone quiet-gap duration in seconds."""
    err_fn = usage_error if source.startswith("--") else failure
    text = raw.strip()
    try:
        value = float(text)
    except ValueError:
        raise err_fn(
            f"Invalid mic quiet gap from {source}: {text or raw}.",
            "Pass a finite non-negative number of seconds, e.g. 1.5 or 0.",
        ) from None
    if value != value or value in (float("inf"), float("-inf")) or value < 0:
        raise err_fn(
            f"Invalid mic quiet gap from {source}: {text or raw}.",
            "Pass a finite non-negative number of seconds, e.g. 1.5 or 0.",
        )
    return value


def format_mic_courtesy(value: bool) -> str:
    return "true" if value else "false"


def format_mic_quiet_gap(value: float) -> str:
    return "0" if value == 0 else f"{value:g}"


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
    flag_mic_courtesy: bool | None = None,
    flag_mic_quiet_gap: float | None = None,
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
        endpoint = validate_endpoint_url(file_data["endpoint"], "config file", source_kind="config")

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

    # Microphone courtesy
    if flag_mic_courtesy is not None:
        mic_courtesy = flag_mic_courtesy
        mic_courtesy_source = "flag"
    elif environ.get(MIC_COURTESY_ENV, "").strip():
        mic_courtesy = validate_mic_courtesy(environ[MIC_COURTESY_ENV], MIC_COURTESY_ENV)
        mic_courtesy_source = "env"
    elif file_data.get("mic_courtesy", "").strip():
        mic_courtesy = validate_mic_courtesy(file_data["mic_courtesy"], "config file")
        mic_courtesy_source = "config"
    else:
        mic_courtesy = DEFAULT_MIC_COURTESY
        mic_courtesy_source = "default"

    # Microphone quiet gap
    if flag_mic_quiet_gap is not None:
        mic_quiet_gap = flag_mic_quiet_gap
        mic_quiet_gap_source = "flag"
    elif environ.get(MIC_QUIET_GAP_ENV, "").strip():
        mic_quiet_gap = validate_mic_quiet_gap(environ[MIC_QUIET_GAP_ENV], MIC_QUIET_GAP_ENV)
        mic_quiet_gap_source = "env"
    elif file_data.get("mic_quiet_gap", "").strip():
        mic_quiet_gap = validate_mic_quiet_gap(file_data["mic_quiet_gap"], "config file")
        mic_quiet_gap_source = "config"
    else:
        mic_quiet_gap = DEFAULT_MIC_QUIET_GAP
        mic_quiet_gap_source = "default"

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
        mic_courtesy=mic_courtesy,
        mic_courtesy_source=mic_courtesy_source,
        mic_quiet_gap=mic_quiet_gap,
        mic_quiet_gap_source=mic_quiet_gap_source,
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
