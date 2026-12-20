"""Command handlers for tts-axi: home, say, config, and doctor."""

from __future__ import annotations

import os
import sys
import tempfile
import threading
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import TextIO

from . import config, mic, player, transport
from .contracts import (
    API_KEY_ENV,
    DEFAULT_FILE_FORMAT,
    DEFAULT_FORMAT,
    DEFAULT_SAMPLE_RATE,
    DEFAULT_TIMEOUT_SECONDS,
    DOCTOR_TIMEOUT_SECONDS,
    EXTENSION_TO_FORMAT,
    MAX_SAMPLE_RATE,
    MAX_SPEED,
    MIN_SAMPLE_RATE,
    MIN_SPEED,
    OPENAI_API_KEY_ENV,
    PROG,
    VALID_FORMATS,
    CliError,
    ExitCode,
    ParsedCommand,
    SpeechRequest,
    failure,
    usage_error,
)

SinkFactory = Callable[..., player.AudioSink]


def _parse_float_option(
    raw: str,
    flag: str,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
    strictly_positive: bool = False,
) -> float:
    try:
        value = float(raw)
    except ValueError:
        raise usage_error(
            f"Invalid numeric value for {flag}: {raw}.",
            f"Pass a valid number for {flag}.",
        ) from None
    if value != value or value in (float("inf"), float("-inf")):
        raise usage_error(
            f"Invalid numeric value for {flag}: {raw}.",
            f"Pass a finite number for {flag}.",
        )
    if strictly_positive and value <= 0:
        raise usage_error(
            f"{flag} must be greater than 0.",
            f"Pass a positive number for {flag}.",
        )
    if min_value is not None and value < min_value:
        raise usage_error(
            f"{flag} must be between {min_value} and {max_value}.",
            f"Pass a value between {min_value} and {max_value} for {flag}.",
        )
    if max_value is not None and value > max_value:
        raise usage_error(
            f"{flag} must be between {min_value} and {max_value}.",
            f"Pass a value between {min_value} and {max_value} for {flag}.",
        )
    return value


def _parse_sample_rate(raw: str) -> int:
    try:
        value = int(raw)
    except ValueError:
        raise usage_error(
            f"Invalid integer for --sample-rate: {raw}.",
            f"Pass an integer between {MIN_SAMPLE_RATE} and {MAX_SAMPLE_RATE}, e.g. 24000.",
        ) from None
    if not MIN_SAMPLE_RATE <= value <= MAX_SAMPLE_RATE:
        raise usage_error(
            f"--sample-rate must be between {MIN_SAMPLE_RATE} and {MAX_SAMPLE_RATE}.",
            "Use 24000 for standard OpenAI-compatible 24 kHz PCM.",
        )
    return value


def _resolve_format(explicit: str | None, output_path: Path | None) -> str:
    if explicit is not None:
        fmt = explicit.strip().lower()
        if fmt not in VALID_FORMATS:
            raise usage_error(
                f"Unsupported audio format: {explicit}.",
                f"Valid formats: {', '.join(VALID_FORMATS)}.",
            )
        return fmt
    if output_path is not None:
        return EXTENSION_TO_FORMAT.get(output_path.suffix.lower(), DEFAULT_FILE_FORMAT)
    return DEFAULT_FORMAT


def _resolve_input_text(
    cmd: ParsedCommand,
    *,
    stdin_stream: TextIO,
    stdin_isatty: bool,
) -> str:
    flag_text = cmd.options.get("--text")
    has_pos = len(cmd.positionals) > 0
    if flag_text is not None and has_pos:
        raise usage_error(
            "Provide text as a positional argument or with --text, not both.",
            f'Example: {PROG} say "Hello world" or echo "Hello" | {PROG} say',
        )

    if flag_text is not None:
        raw_text = flag_text
    elif has_pos:
        pos = cmd.positionals[0]
        raw_text = stdin_stream.read() if pos == "-" else pos
    else:
        if stdin_isatty:
            raise usage_error(
                "No text provided to speak.",
                f'Pass text as an argument ({PROG} say "Hello") or pipe via stdin.',
            )
        raw_text = stdin_stream.read()

    text = raw_text.strip()
    if not text:
        raise usage_error(
            "Input text is empty.",
            f'Provide non-empty text, for example: {PROG} say "Build complete"',
        )
    return text


def executable_path(*, home: Path | None = None) -> str:
    path = os.path.abspath(sys.argv[0])
    return config.display_path(Path(path), home=home)


def handle_home(
    environ: Mapping[str, str],
    *,
    home: Path | None = None,
) -> tuple[dict[str, object], ExitCode]:
    """Local-only orientation view (no network request)."""
    doc: dict[str, object] = {
        "bin": executable_path(home=home),
        "description": (
            "Speak text aloud or save synthesized audio via OpenAI-compatible TTS endpoints."
        ),
    }
    try:
        cfg = config.resolve_config(environ, home=home)
    except CliError as err:
        doc["ready"] = False
        doc["config"] = {
            "status": "invalid",
            "detail": err.message,
        }
        doc["help"] = [
            err.help_line,
            f"{PROG} doctor --offline",
            f"{PROG} config --help",
        ]
        return doc, ExitCode.OK

    players = player.detect_available_players(audio_format=DEFAULT_FORMAT)
    try:
        player.resolve_audio_player(
            requested_player=cfg.player,
            audio_format=DEFAULT_FORMAT,
        )
        player_ready = True
    except CliError:
        player_ready = False
    ready = cfg.endpoint is not None and player_ready

    help_lines: list[str] = []
    if cfg.endpoint is None:
        help_lines.append(f"{PROG} config --endpoint http://127.0.0.1:8083")
    else:
        help_lines.append(f'{PROG} say "Hello from {PROG}"')
    help_lines.append(f"{PROG} doctor")
    help_lines.append(f"{PROG} --help")

    doc.update(
        {
            "ready": ready,
            "endpoint": cfg.endpoint.base_url if cfg.endpoint else None,
            "voice": cfg.voice,
            "model": cfg.model,
            "api_key_configured": cfg.api_key is not None,
            "players": players,
            "config_path": config.display_path(cfg.config_path, home=home),
            "help": help_lines,
        }
    )
    return doc, ExitCode.OK


def _parse_mic_courtesy_switches(cmd: ParsedCommand) -> bool | None:
    enable = "--mic-courtesy" in cmd.switches
    disable = "--no-mic-courtesy" in cmd.switches
    if enable and disable:
        raise usage_error(
            "Cannot combine --mic-courtesy and --no-mic-courtesy.",
            "Pass either --mic-courtesy or --no-mic-courtesy, not both.",
        )
    if enable:
        return True
    if disable:
        return False
    return None


def handle_config(
    cmd: ParsedCommand,
    environ: Mapping[str, str],
    *,
    stdin_stream: TextIO,
    home: Path | None = None,
    mic_probe: mic.MicProbe | None = None,
) -> tuple[dict[str, object], ExitCode]:
    """View or update ~/.config/tts-axi/config.json (0600)."""
    set_key = "--api-key-stdin" in cmd.switches
    clear_key = "--clear-api-key" in cmd.switches
    if set_key and clear_key:
        raise usage_error(
            "Cannot combine --api-key-stdin and --clear-api-key.",
            f"Run {PROG} config --api-key-stdin or {PROG} config --clear-api-key separately.",
        )
    flag_mic_courtesy = _parse_mic_courtesy_switches(cmd)

    config_path, stored = config.read_stored_config(environ, home=home)
    updated = dict(stored)
    mutated = False

    if "--endpoint" in cmd.options:
        ep = config.validate_endpoint_url(
            cmd.options["--endpoint"], "--endpoint", source_kind="flag"
        )
        updated["endpoint"] = ep.base_url
        mutated = True
    if "--voice" in cmd.options:
        updated["voice"] = config.validate_token_field(cmd.options["--voice"], "voice", "--voice")
        mutated = True
    if "--model" in cmd.options:
        updated["model"] = config.validate_token_field(cmd.options["--model"], "model", "--model")
        mutated = True
    if "--player" in cmd.options:
        updated["player"] = config.validate_player_name(cmd.options["--player"], "--player")
        mutated = True
    if flag_mic_courtesy is not None:
        updated["mic_courtesy"] = config.format_mic_courtesy(flag_mic_courtesy)
        mutated = True
    if "--mic-quiet-gap" in cmd.options:
        gap = config.validate_mic_quiet_gap(cmd.options["--mic-quiet-gap"], "--mic-quiet-gap")
        updated["mic_quiet_gap"] = config.format_mic_quiet_gap(gap)
        mutated = True
    if set_key:
        raw_key = stdin_stream.read()
        updated["api_key"] = config.validate_api_key(raw_key, "stdin")
        mutated = True
    if clear_key:
        updated.pop("api_key", None)
        mutated = True

    if mutated:
        config.write_config_file(config_path, updated)

    cfg = config.resolve_config(environ, home=home)
    probe = mic.default_mic_probe() if mic_probe is None else mic_probe
    help_lines = [f"{PROG} doctor", f'{PROG} say "Hello world"']
    if cfg.endpoint is None:
        help_lines.insert(0, f"{PROG} config --endpoint http://127.0.0.1:8083")

    doc: dict[str, object] = {
        "saved": mutated,
        "config_path": config.display_path(cfg.config_path, home=home),
        "endpoint": cfg.endpoint.base_url if cfg.endpoint else None,
        "endpoint_source": cfg.endpoint.source if cfg.endpoint else None,
        "voice": cfg.voice,
        "voice_source": cfg.voice_source,
        "model": cfg.model,
        "model_source": cfg.model_source,
        "player": cfg.player,
        "player_source": cfg.player_source,
        "mic_courtesy": cfg.mic_courtesy,
        "mic_courtesy_source": cfg.mic_courtesy_source,
        "mic_quiet_gap": cfg.mic_quiet_gap,
        "mic_quiet_gap_source": cfg.mic_quiet_gap_source,
        "mic_detection_supported": probe.is_supported(),
        "api_key_configured": cfg.api_key is not None,
        "api_key_source": cfg.api_key.source if cfg.api_key else None,
        "help": help_lines,
    }
    return doc, ExitCode.OK


def _stream_to_file(
    output_path: Path,
    *,
    endpoint: config.Endpoint,
    request: SpeechRequest,
    api_key: config.SecretValue | None,
    timeout: float,
) -> transport.StreamStats:
    parent = output_path.parent
    try:
        parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise failure(
            f"Could not create output directory for {output_path}: {exc}.",
            "Check directory permissions or choose another --output path.",
        ) from None

    tmp_path: Path | None = None
    try:
        fd, tmp_name = tempfile.mkstemp(prefix=".tts-axi-", suffix=".tmp", dir=str(parent))
        tmp_path = Path(tmp_name)
        with os.fdopen(fd, "wb") as handle:
            stats = transport.stream_speech(
                endpoint,
                request,
                api_key=api_key,
                timeout=timeout,
                on_chunk=handle.write,
            )
        os.replace(tmp_path, output_path)
        tmp_path = None
        return stats
    except OSError as exc:
        raise failure(
            f"Could not write output file {output_path}: {exc}.",
            "Check file permissions and available disk space.",
        ) from None
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def handle_say(
    cmd: ParsedCommand,
    environ: Mapping[str, str],
    *,
    stdin_stream: TextIO,
    stdin_isatty: bool,
    home: Path | None = None,
    sink_factory: SinkFactory = player.open_audio_sink,
    mic_probe: mic.MicProbe | None = None,
) -> tuple[dict[str, object], ExitCode]:
    """Synthesize text and stream it to the local audio device or a file."""
    text = _resolve_input_text(cmd, stdin_stream=stdin_stream, stdin_isatty=stdin_isatty)
    flag_mic_courtesy = _parse_mic_courtesy_switches(cmd)
    flag_mic_quiet_gap: float | None = None
    if "--mic-quiet-gap" in cmd.options:
        flag_mic_quiet_gap = config.validate_mic_quiet_gap(
            cmd.options["--mic-quiet-gap"], "--mic-quiet-gap"
        )
    cfg = config.resolve_config(
        environ,
        flag_endpoint=cmd.options.get("--endpoint"),
        flag_voice=cmd.options.get("--voice"),
        flag_model=cmd.options.get("--model"),
        flag_api_key=cmd.options.get("--api-key"),
        flag_player=cmd.options.get("--player"),
        flag_mic_courtesy=flag_mic_courtesy,
        flag_mic_quiet_gap=flag_mic_quiet_gap,
        home=home,
    )
    if cfg.endpoint is None:
        raise failure(
            "No TTS endpoint is configured.",
            f"Run {PROG} config --endpoint URL, set TTS_AXI_ENDPOINT, or pass --endpoint URL.",
        )

    speed: float | None = None
    if "--speed" in cmd.options:
        speed = _parse_float_option(
            cmd.options["--speed"],
            "--speed",
            min_value=MIN_SPEED,
            max_value=MAX_SPEED,
        )

    instructions: str | None = None
    if "--instructions" in cmd.options:
        raw_inst = cmd.options["--instructions"].strip()
        if not raw_inst:
            raise usage_error(
                "--instructions cannot be empty.",
                "Pass non-empty delivery instructions or omit --instructions.",
            )
        instructions = raw_inst

    sample_rate = DEFAULT_SAMPLE_RATE
    if "--sample-rate" in cmd.options:
        sample_rate = _parse_sample_rate(cmd.options["--sample-rate"])

    timeout = DEFAULT_TIMEOUT_SECONDS
    if "--timeout" in cmd.options:
        timeout = _parse_float_option(
            cmd.options["--timeout"],
            "--timeout",
            strictly_positive=True,
        )

    output_raw = cmd.options.get("--output")
    output_path = Path(output_raw).expanduser() if output_raw is not None else None
    audio_format = _resolve_format(cmd.options.get("--format"), output_path)

    request = SpeechRequest(
        text=text,
        model=cfg.model,
        voice=cfg.voice,
        response_format=audio_format,
        speed=speed,
        instructions=instructions,
    )

    if output_path is not None:
        stats = _stream_to_file(
            output_path,
            endpoint=cfg.endpoint,
            request=request,
            api_key=cfg.api_key,
            timeout=timeout,
        )
        doc: dict[str, object] = {
            "ok": True,
            "mode": "file",
            "output": str(output_path),
            "endpoint": cfg.endpoint.base_url,
            "model": cfg.model,
            "voice": cfg.voice,
            "format": audio_format,
            "chars": len(text),
            "bytes": stats.total_bytes,
            "ttfa_ms": stats.ttfa_ms,
            "total_ms": stats.total_ms,
        }
        return doc, ExitCode.OK

    # Validate player availability before entering any unbounded microphone wait.
    if sink_factory is player.open_audio_sink:
        player.resolve_audio_player(
            requested_player=cfg.player,
            audio_format=audio_format,
        )

    probe = mic.default_mic_probe() if mic_probe is None else mic_probe
    courtesy_active = cfg.mic_courtesy and probe.is_supported()

    if not courtesy_active:
        sink = sink_factory(
            requested_player=cfg.player,
            audio_format=audio_format,
            sample_rate=sample_rate,
        )
        try:
            stats = transport.stream_speech(
                cfg.endpoint,
                request,
                api_key=cfg.api_key,
                timeout=timeout,
                on_chunk=sink.write,
            )
            sink.finish()
        except BaseException:
            sink.abort()
            raise

        doc = {
            "ok": True,
            "mode": "play",
            "endpoint": cfg.endpoint.base_url,
            "model": cfg.model,
            "voice": cfg.voice,
            "format": audio_format,
            "player": sink.name,
            "chars": len(text),
            "bytes": stats.total_bytes,
            "ttfa_ms": stats.ttfa_ms,
            "total_ms": stats.total_ms,
        }
        return doc, ExitCode.OK

    sink: player.AudioSink | None = None
    waited_ms = 0
    cancel_event = threading.Event()
    interrupt_lock = threading.Lock()
    http_interrupt: list[Callable[[], None]] = []

    def _on_interrupt_ready(fn: Callable[[], None]) -> None:
        with interrupt_lock:
            http_interrupt.append(fn)

    def _on_mic_trigger() -> None:
        assert sink is not None
        sink.abort()
        with interrupt_lock:
            callbacks = list(http_interrupt)
        for fn in callbacks:
            fn()

    watcher = mic.MicWatcher(
        probe.is_input_active,
        on_trigger=_on_mic_trigger,
        cancel_event=cancel_event,
        armed=False,
    )

    try:
        watcher.start()
        waited_ms = watcher.wait_for_quiet_gap(quiet_gap=cfg.mic_quiet_gap)
        sink = sink_factory(
            requested_player=cfg.player,
            audio_format=audio_format,
            sample_rate=sample_rate,
        )
        buffers_until_finish = bool(getattr(sink, "buffers_until_finish", False))
        audible_started = False

        def _on_chunk(chunk: bytes) -> None:
            nonlocal audible_started, waited_ms
            if not buffers_until_finish and not audible_started:
                audible_started = True
                waited_ms += watcher.wait_for_quiet_gap(quiet_gap=cfg.mic_quiet_gap)
                watcher.arm()
            if cancel_event.is_set():
                return
            assert sink is not None
            sink.write(chunk)

        stats = transport.stream_speech(
            cfg.endpoint,
            request,
            api_key=cfg.api_key,
            timeout=timeout,
            on_chunk=_on_chunk,
            cancel_event=cancel_event,
            on_interrupt_ready=_on_interrupt_ready,
        )
        if not watcher.triggered:
            if buffers_until_finish:
                waited_ms += watcher.wait_for_quiet_gap(quiet_gap=cfg.mic_quiet_gap)
                watcher.arm()
            sink.finish()
        completed_naturally = watcher.mark_completed()
        yielded = watcher.triggered and not completed_naturally
    except BaseException:
        watcher.stop()
        if sink is not None:
            sink.abort()
        raise
    finally:
        watcher.stop()

    doc = {
        "ok": True,
        "mode": "play",
        "endpoint": cfg.endpoint.base_url,
        "model": cfg.model,
        "voice": cfg.voice,
        "format": audio_format,
        "player": sink.name,
        "chars": len(text),
        "bytes": stats.total_bytes,
        "ttfa_ms": stats.ttfa_ms,
        "total_ms": stats.total_ms,
    }
    if waited_ms > 0:
        doc["waited_for_mic_ms"] = waited_ms
    if yielded:
        doc["interrupted_by_mic"] = True
    return doc, ExitCode.OK


def handle_doctor(
    cmd: ParsedCommand,
    environ: Mapping[str, str],
    *,
    home: Path | None = None,
    mic_probe: mic.MicProbe | None = None,
) -> tuple[dict[str, object], ExitCode]:
    """Check configuration, local audio playback capability, and server reachability."""
    offline = "--offline" in cmd.switches
    cfg = config.resolve_config(environ, home=home)
    probe = mic.default_mic_probe() if mic_probe is None else mic_probe
    players = player.detect_available_players(audio_format=DEFAULT_FORMAT)

    problems: list[str] = []
    help_lines: list[str] = []

    if cfg.config_exists and cfg.config_mode_ok is False:
        problems.append(
            f"Config file {config.display_path(cfg.config_path, home=home)} "
            "is readable by group or others (expected 0600)."
        )
        help_lines.append(f"chmod 600 {config.display_path(cfg.config_path, home=home)}")

    if cfg.endpoint is None:
        problems.append("No TTS endpoint is configured.")
        help_lines.append(f"{PROG} config --endpoint http://127.0.0.1:8083")

    selected_player: str | None = None
    try:
        selected_player = player.resolve_audio_player(
            requested_player=cfg.player,
            audio_format=DEFAULT_FORMAT,
        )
    except CliError as exc:
        problems.append(exc.message)
        help_lines.append(exc.help_line)

    server_reachable: bool | None = None
    server_detail: str | None = None
    if cfg.endpoint is not None and not offline:
        reachable, detail = transport.probe_endpoint(
            cfg.endpoint,
            api_key=cfg.api_key,
            timeout=DOCTOR_TIMEOUT_SECONDS,
        )
        server_reachable = reachable
        server_detail = detail
        if not reachable:
            problems.append(detail)
            if "(authentication required)" in detail:
                help_lines.append(
                    f"Configure a valid API key with {PROG} config --api-key-stdin "
                    f"or set {API_KEY_ENV} (or {OPENAI_API_KEY_ENV} for api.openai.com)."
                )
            else:
                help_lines.append(f"Verify your TTS service at {cfg.endpoint.base_url} is running.")

    if not help_lines:
        help_lines.append(f'{PROG} say "Doctor check complete"')

    doc: dict[str, object] = {
        "ok": len(problems) == 0,
        "problem_count": len(problems),
        "problems": problems,
        "config_path": config.display_path(cfg.config_path, home=home),
        "endpoint": cfg.endpoint.base_url if cfg.endpoint else None,
        "voice": cfg.voice,
        "model": cfg.model,
        "api_key_configured": cfg.api_key is not None,
        "player": selected_player if selected_player is not None else cfg.player,
        "players": players,
        "mic_courtesy": cfg.mic_courtesy,
        "mic_quiet_gap": cfg.mic_quiet_gap,
        "mic_detection_supported": probe.is_supported(),
        "offline": offline,
        "server_reachable": server_reachable,
        "server_detail": server_detail,
        "help": help_lines,
    }
    return doc, ExitCode.OK if not problems else ExitCode.FAILURE
