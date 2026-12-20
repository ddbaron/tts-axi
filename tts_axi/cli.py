"""Strict AXI command-line parser, help documents, dispatch, and output boundary."""

from __future__ import annotations

import os
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import BinaryIO, TextIO

from . import commands, config, hooks, mic, output
from ._version import VERSION
from .contracts import (
    API_KEY_ENV,
    CONFIG_PATH_ENV,
    DEFAULT_FORMAT,
    DEFAULT_MIC_QUIET_GAP,
    DEFAULT_MODEL,
    DEFAULT_SAMPLE_RATE,
    DEFAULT_VOICE,
    ENDPOINT_ENV,
    MIC_COURTESY_ENV,
    MIC_QUIET_GAP_ENV,
    MODEL_ENV,
    OPENAI_API_KEY_ENV,
    PLAYER_ENV,
    PROG,
    VALID_FORMATS,
    VALID_PLAYERS,
    VOICE_ENV,
    CliError,
    ExitCode,
    ParsedCommand,
    usage_error,
)

_VERSION_FLAGS = ("--version", "-v", "-V")
_ROOT_FLAGS = ("--help", "--version", "-v", "-V")
_COMMANDS = ("say", "config", "doctor", "setup", "context")

_VALUE_FLAGS: dict[str, tuple[str, ...]] = {
    "say": (
        "--text",
        "--endpoint",
        "--voice",
        "--model",
        "--api-key",
        "--speed",
        "--instructions",
        "--format",
        "--output",
        "--player",
        "--sample-rate",
        "--timeout",
        "--mic-quiet-gap",
    ),
    "config": ("--endpoint", "--voice", "--model", "--player", "--mic-quiet-gap"),
    "doctor": (),
    "setup": (),
    "context": (),
}

_SWITCH_FLAGS: dict[str, frozenset[str]] = {
    "say": frozenset({"--mic-courtesy", "--no-mic-courtesy"}),
    "config": frozenset(
        {"--api-key-stdin", "--clear-api-key", "--mic-courtesy", "--no-mic-courtesy"}
    ),
    "doctor": frozenset({"--offline"}),
    "setup": frozenset({"--project", "--user", "--dry-run", "--status", "--uninstall"}),
    "context": frozenset(),
}

_MAX_POSITIONALS: dict[str, int] = {
    "say": 1,
    "config": 0,
    "doctor": 0,
    "setup": 1,
    "context": 0,
}

_USAGE: dict[str, str] = {
    "say": (
        f"{PROG} say [--endpoint URL] [--voice NAME] [--model NAME] [--api-key KEY] "
        f"[--speed FLOAT] [--instructions TEXT] [--format FORMAT] [--output PATH] "
        f"[--player NAME] [--sample-rate HZ] [--timeout SEC] "
        f"[--mic-courtesy | --no-mic-courtesy] [--mic-quiet-gap SEC] "
        f"[--text TEXT | -- <text>]"
    ),
    "config": (
        f"{PROG} config [--endpoint URL] [--voice NAME] [--model NAME] [--player NAME] "
        f"[--mic-courtesy | --no-mic-courtesy] [--mic-quiet-gap SEC] "
        f"[--api-key-stdin | --clear-api-key]"
    ),
    "doctor": f"{PROG} doctor [--offline]",
    "setup": f"{PROG} setup hooks [--project | --user] [--status | --uninstall] [--dry-run]",
    "context": f"{PROG} context",
}

_FLAG_SUMMARY: dict[str, tuple[str, ...]] = {
    "say": _VALUE_FLAGS["say"] + ("--mic-courtesy", "--no-mic-courtesy", "--help"),
    "config": (
        "--endpoint",
        "--voice",
        "--model",
        "--player",
        "--mic-courtesy",
        "--no-mic-courtesy",
        "--mic-quiet-gap",
        "--api-key-stdin",
        "--clear-api-key",
        "--help",
    ),
    "doctor": ("--offline", "--help"),
    "setup": tuple(sorted(_SWITCH_FLAGS["setup"])) + ("--help",),
    "context": ("--help",),
}


def _is_option_token(token: str) -> bool:
    return token.startswith("-") and token != "-"


def _option_name(token: str) -> str:
    return token.split("=", 1)[0]


def _printable(value: str) -> str:
    return value.encode("utf-8", "backslashreplace").decode("utf-8")


def _flag_help(name: str) -> str:
    return f"Valid flags for {name}: {', '.join(_FLAG_SUMMARY[name])}; usage: {_USAGE[name]}"


def _missing_value_error(name: str, flag: str) -> CliError:
    printable = _printable(flag)
    return usage_error(
        f"Flag {printable} for {name} needs a value.",
        f"Write {printable} followed by a value, or {printable}=VALUE if the value "
        f"starts with '-'; {_flag_help(name)}",
    )


def _parse_subcommand(name: str, tokens: Sequence[str]) -> ParsedCommand | None:
    value_flags = _VALUE_FLAGS[name]
    switches = _SWITCH_FLAGS[name]
    max_pos = _MAX_POSITIONALS[name]
    options: dict[str, str] = {}
    seen_switches: set[str] = set()
    positionals: list[str] = []
    errors: list[CliError] = []
    help_requested = False
    delimiter = False
    pending: str | None = None

    for token in tokens:
        if pending is not None:
            if not _is_option_token(token):
                options[pending] = token
                pending = None
                continue
            errors.append(_missing_value_error(name, pending))
            pending = None
        if delimiter:
            if len(positionals) < max_pos:
                positionals.append(token)
            else:
                errors.append(
                    usage_error(
                        f"Unexpected extra argument for {name}.",
                        f"Usage: {_USAGE[name]}",
                    )
                )
            continue
        if token == "--":
            delimiter = True
            continue
        if _is_option_token(token):
            flag = _option_name(token)
            if flag in ("--help", "-h"):
                help_requested = True
                continue
            if flag in value_flags:
                if flag in options:
                    errors.append(
                        usage_error(
                            f"Repeated flag for {name}: {_printable(flag)}",
                            f"Give {_printable(flag)} at most once; {_flag_help(name)}",
                        )
                    )
                elif "=" in token:
                    options[flag] = token.split("=", 1)[1]
                else:
                    pending = flag
                continue
            if flag in switches:
                if "=" in token:
                    errors.append(
                        usage_error(
                            f"Flag {_printable(flag)} for {name} does not take a value.",
                            _flag_help(name),
                        )
                    )
                elif flag in seen_switches:
                    errors.append(
                        usage_error(
                            f"Repeated flag for {name}: {_printable(flag)}",
                            f"Give {_printable(flag)} at most once; {_flag_help(name)}",
                        )
                    )
                else:
                    seen_switches.add(flag)
                continue
            errors.append(
                usage_error(
                    f"Unknown flag for {name}: {_printable(flag)}",
                    _flag_help(name),
                )
            )
            continue
        if len(positionals) < max_pos:
            positionals.append(token)
        else:
            errors.append(
                usage_error(
                    f"Unexpected extra argument for {name}.",
                    f"Usage: {_USAGE[name]}",
                )
            )

    if pending is not None:
        errors.append(_missing_value_error(name, pending))
    if help_requested:
        return None
    if errors:
        raise errors[0]
    return ParsedCommand(
        name=name,
        positionals=tuple(positionals),
        options=dict(options),
        switches=frozenset(seen_switches),
    )


def _root_help_document() -> dict[str, object]:
    return {
        "usage": f"{PROG} <command> [options]",
        "commands": [
            "say -- speak text via an OpenAI-compatible /v1/audio/speech endpoint",
            "config -- view or store endpoint, voice, model, player, and optional API key (0600)",
            "doctor -- check configuration, local audio playback, and server reachability",
            "setup hooks -- opt in to session-start TTS readiness",
            "context -- check TTS readiness with a bounded probe",
        ],
        "env": [
            f"{ENDPOINT_ENV} -- TTS server base URL (e.g. http://127.0.0.1:8083)",
            f"{VOICE_ENV} -- default voice name (default: {DEFAULT_VOICE})",
            f"{MODEL_ENV} -- default model name (default: {DEFAULT_MODEL})",
            f"{API_KEY_ENV} -- optional Bearer API key for any endpoint",
            f"{OPENAI_API_KEY_ENV} -- used automatically only for api.openai.com",
            f"{PLAYER_ENV} -- audio player override ({', '.join(VALID_PLAYERS)})",
            f"{MIC_COURTESY_ENV} -- wait/yield when microphone input is active (default: true)",
            (
                f"{MIC_QUIET_GAP_ENV} -- quiet gap in seconds after mic closes "
                f"(default: {DEFAULT_MIC_QUIET_GAP:g})"
            ),
            f"{CONFIG_PATH_ENV} -- override config file path",
        ],
        "examples": [
            f"{PROG} config --endpoint http://127.0.0.1:8083 --voice alloy --model tts-1",
            f'{PROG} say "Build finished and all checks are green."',
            f'echo "Deployment complete" | {PROG} say --speed 1.1',
            f'{PROG} say --output summary.mp3 "Saved for later playback."',
            f"{PROG} doctor",
        ],
        "help": [f"Run {PROG} <command> --help for flags, defaults, and examples."],
    }


def _subcommand_help_document(name: str) -> dict[str, object]:
    if name == "say":
        return {
            "usage": _USAGE["say"],
            "flags": [
                "--text TEXT -- text to speak (alternative to positional argument or stdin)",
                "--endpoint URL -- override OpenAI-compatible server URL",
                (
                    f"--voice NAME -- voice name (default: {DEFAULT_VOICE}; "
                    "typical: alloy for OpenAI-compatible, af_heart for Kokoro, "
                    "narrator for Breeze)"
                ),
                f"--model NAME -- model name (default: {DEFAULT_MODEL})",
                "--api-key KEY -- optional Bearer API key (prefer config or env var)",
                "--speed FLOAT -- speech rate multiplier (0.25 to 4.0)",
                "--instructions TEXT -- delivery/style instructions if supported by the server",
                (
                    f"--format FORMAT -- audio format ({', '.join(VALID_FORMATS)}; "
                    f"default: {DEFAULT_FORMAT})"
                ),
                "--output PATH -- write audio to a file instead of playing locally",
                f"--player NAME -- local player backend ({', '.join(VALID_PLAYERS)})",
                f"--sample-rate HZ -- raw PCM sample rate in Hz (default: {DEFAULT_SAMPLE_RATE})",
                "--timeout SEC -- request timeout in seconds (default: 60)",
                "--mic-courtesy -- wait for active mic and yield if mic opens (default: on)",
                "--no-mic-courtesy -- disable microphone courtesy for this invocation",
                (
                    "--mic-quiet-gap SEC -- quiet gap in seconds after mic closes "
                    f"(default: {DEFAULT_MIC_QUIET_GAP:g})"
                ),
            ],
            "examples": [
                f'{PROG} say "Hello from the command line."',
                f'printf "Spoken from stdin" | {PROG} say',
                f'{PROG} say --voice alloy --instructions "Speak calmly" "All tests passed."',
                f'{PROG} say --output clip.wav "Save to WAV file."',
            ],
        }
    if name == "config":
        return {
            "usage": _USAGE["config"],
            "flags": [
                "--endpoint URL -- save default OpenAI-compatible server URL",
                (
                    "--voice NAME -- save default voice name "
                    "(typical: alloy for OpenAI-compatible, af_heart for Kokoro, "
                    "narrator for Breeze)"
                ),
                "--model NAME -- save default model name",
                f"--player NAME -- save default audio player ({', '.join(VALID_PLAYERS)})",
                "--mic-courtesy -- save microphone courtesy enabled",
                "--no-mic-courtesy -- save microphone courtesy disabled",
                (
                    "--mic-quiet-gap SEC -- save default quiet gap in seconds "
                    f"(default: {DEFAULT_MIC_QUIET_GAP:g})"
                ),
                "--api-key-stdin -- read optional API key from stdin and store with mode 0600",
                "--clear-api-key -- remove stored API key from config file",
            ],
            "examples": [
                f"{PROG} config",
                f"{PROG} config --endpoint http://127.0.0.1:8083 --voice alloy",
                f"printf '%s' \"$KEY\" | {PROG} config --api-key-stdin",
            ],
        }
    if name in ("setup", "context"):
        return _hook_help_document(name)
    return {
        "usage": _USAGE["doctor"],
        "flags": [
            "--offline -- skip network reachability probe and check local setup only",
        ],
        "examples": [
            f"{PROG} doctor",
            f"{PROG} doctor --offline",
        ],
    }


def _hook_help_document(name: str) -> dict[str, object]:
    if name == "context":
        return {
            "command": "context -- show local TTS readiness and a bounded reachability probe",
            "usage": _USAGE[name],
            "flags": ["--help: show this help"],
            "examples": [f"{PROG} context", f"{PROG} context > tts-readiness.toon"],
        }
    return {
        "command": "setup hooks -- opt in to SessionStart for Claude Code, Codex, and OpenCode",
        "usage": _USAGE[name],
        "flags": [
            "--project: use the current directory (default)",
            "--user: use user-level settings",
            "--status: inspect only",
            "--uninstall: remove the tts-axi entries",
            "--dry-run: show planned changes without writing",
            "--help: show this help",
        ],
        "examples": [
            f"{PROG} setup hooks",
            f"{PROG} setup hooks --user --status",
            f"{PROG} setup hooks --uninstall --dry-run",
        ],
    }


def _extract_flag_secret(argv: Sequence[str]) -> tuple[str, ...]:
    """Best-effort extraction of --api-key from raw argv for redaction on errors."""
    found: list[str] = []
    for idx, token in enumerate(argv):
        if token == "--":
            break
        if token.startswith("--api-key="):
            val = token.split("=", 1)[1]
            if val:
                found.append(val)
        elif token == "--api-key" and idx + 1 < len(argv):
            value = argv[idx + 1]
            if value != "--" and not _is_option_token(value):
                found.append(value)
    return tuple(found)


def run_cli(
    argv: Sequence[str],
    *,
    environ: Mapping[str, str] | None = None,
    stdin_stream: TextIO | None = None,
    stdin_isatty: bool | None = None,
    stdout_stream: BinaryIO | None = None,
    home: Path | None = None,
    sink_factory: commands.SinkFactory | None = None,
    mic_probe: mic.MicProbe | None = None,
) -> int:
    """Execute tts-axi with injectable streams/env and return the process exit code."""
    env = os.environ if environ is None else environ
    in_stream = sys.stdin if stdin_stream is None else stdin_stream
    is_tty = in_stream.isatty() if stdin_isatty is None else stdin_isatty
    extra_secrets = _extract_flag_secret(argv)

    def _emit(doc: Mapping[str, object]) -> None:
        secrets = config.collect_secrets(env, extra=extra_secrets, home=home)
        output.write_document(doc, stream=stdout_stream, secrets=secrets)

    try:
        if not argv:
            doc, code = commands.handle_home(env, home=home)
            _emit(doc)
            return int(code)

        first = argv[0]
        if len(argv) == 1 and first in _VERSION_FLAGS:
            target = sys.stdout.buffer if stdout_stream is None else stdout_stream
            target.write((VERSION + "\n").encode("utf-8"))
            target.flush()
            return int(ExitCode.OK)

        if first in ("--help", "-h"):
            if len(argv) > 1:
                raise usage_error(
                    f"{first} takes no further arguments.",
                    f"Run {PROG} --help on its own; each command accepts its own --help.",
                )
            _emit(_root_help_document())
            return int(ExitCode.OK)

        if first in _VERSION_FLAGS:
            raise usage_error(
                f"{first} cannot be combined with other arguments.",
                f"Run {PROG} --version by itself, or {PROG} --help for commands.",
            )

        if _is_option_token(first):
            raise usage_error(
                f"Unknown flag: {_printable(_option_name(first))}",
                f"Valid flags: {', '.join(_ROOT_FLAGS)}; commands: {', '.join(_COMMANDS)}; "
                f"usage: {PROG} <command> [options]",
            )

        if first not in _COMMANDS:
            raise usage_error(
                f"Unknown command: {_printable(first)}",
                f"Valid commands: {', '.join(_COMMANDS)}. Run {PROG} --help for usage.",
            )

        parsed = _parse_subcommand(first, argv[1:])
        if parsed is None:
            _emit(_subcommand_help_document(first))
            return int(ExitCode.OK)

        if parsed.name == "say":
            kwargs: dict[str, object] = {
                "stdin_stream": in_stream,
                "stdin_isatty": is_tty,
                "home": home,
            }
            if sink_factory is not None:
                kwargs["sink_factory"] = sink_factory
            if mic_probe is not None:
                kwargs["mic_probe"] = mic_probe
            doc, code = commands.handle_say(parsed, env, **kwargs)  # type: ignore[arg-type]
        elif parsed.name == "config":
            doc, code = commands.handle_config(
                parsed, env, stdin_stream=in_stream, home=home, mic_probe=mic_probe
            )
        elif parsed.name == "doctor":
            doc, code = commands.handle_doctor(parsed, env, home=home, mic_probe=mic_probe)
        elif parsed.name == "setup":
            doc, code = hooks.run_setup(parsed, env, home=home)
        else:
            doc, code = hooks.context_document(env, home=home), ExitCode.OK

        _emit(doc)
        return int(code)
    except CliError as err:
        _emit(output.error_document(err))
        return int(err.exit_code)
    except KeyboardInterrupt:
        err = CliError(
            ExitCode.FAILURE,
            "Interrupted during speech playback.",
            f"Run {PROG} say again to retry.",
        )
        _emit(output.error_document(err))
        return int(err.exit_code)


def main(argv: Sequence[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    return run_cli(args)
