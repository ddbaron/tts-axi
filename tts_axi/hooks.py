"""Opt-in session-start integrations and a bounded, read-only readiness probe."""

from __future__ import annotations

import json
import os
import shlex
import shutil
import sys
import tempfile
import threading
from collections.abc import Mapping
from pathlib import Path
from queue import Empty, SimpleQueue

from . import config, player, transport
from .contracts import (
    DEFAULT_FORMAT,
    PROG,
    CliError,
    Endpoint,
    ExitCode,
    ParsedCommand,
    SecretValue,
    failure,
    usage_error,
)

_MARKER = "# tts-axi:session-start"
_PLUGIN_FILE = "tts-axi.js"
_PLUGIN_MARKER = "// tts-axi:managed-plugin"
_MATCHER = "startup|resume"
_PROBE_TIMEOUT = 2.0
_OPENCODE_PLUGIN = """\
// tts-axi:managed-plugin
// Managed by `tts-axi setup hooks`. Run setup again instead of editing this file.
//
// An OpenCode V2 plugin, written against the plugin API at
// https://opencode.ai/docs/build/plugins/server. It imports nothing from
// @opencode/plugin, so OpenCode loads it without an install.
//
// Once per session it runs `tts-axi context` and adds that compact readiness
// report to the session's system instructions. A failed or timed-out run adds
// nothing.
import { execFile } from "node:child_process"

const command = __TTS_AXI_COMMAND__

function readiness(cwd) {
  return new Promise((resolve) => {
    execFile(command, ["context"], { cwd, encoding: "utf8", timeout: 5000 }, (error, stdout) => {
      resolve(error ? "" : String(stdout).trim())
    })
  })
}

export default {
  id: "tts-axi",
  async setup(ctx) {
    const sessions = new Map()
    await ctx.session.hook("context", async (event) => {
      if (!sessions.has(event.sessionID)) {
        sessions.set(event.sessionID, readiness(ctx.location.directory))
      }
      const text = await sessions.get(event.sessionID)
      if (text) {
        event.system.push({ type: "text", text })
      }
    })
  },
}
"""


def _probe(endpoint: Endpoint, api_key: SecretValue | None, result: SimpleQueue[str]) -> None:
    try:
        reachable, detail = transport.probe_endpoint(
            endpoint,
            api_key=api_key,
            timeout=_PROBE_TIMEOUT,
        )
    except (CliError, OSError, ValueError):
        result.put("unreachable")
        return
    if reachable:
        result.put("reachable")
    elif "timed out" in detail.lower():
        result.put("timeout")
    else:
        result.put("unreachable")


def context_document(
    environ: Mapping[str, str],
    *,
    home: Path | None = None,
) -> dict[str, object]:
    """Check local readiness and endpoint reachability without synthesizing audio."""
    doc: dict[str, object] = {
        "tool": PROG,
        "configured": False,
        "ready": False,
        "endpoint": None,
        "voice": None,
        "player_available": False,
        "reachability": "skipped",
    }
    try:
        cfg = config.resolve_config(environ, home=home)
    except CliError:
        doc["reachability"] = "invalid_config"
        return doc

    doc["voice"] = cfg.voice
    try:
        player.resolve_audio_player(
            requested_player=cfg.player,
            audio_format=DEFAULT_FORMAT,
        )
        player_available = True
    except CliError:
        player_available = False
    doc["player_available"] = player_available

    if cfg.endpoint is None:
        return doc

    doc["configured"] = True
    doc["endpoint"] = cfg.endpoint.origin

    result: SimpleQueue[str] = SimpleQueue()
    threading.Thread(target=_probe, args=(cfg.endpoint, cfg.api_key, result), daemon=True).start()
    try:
        doc["reachability"] = result.get(timeout=_PROBE_TIMEOUT)
    except Empty:
        doc["reachability"] = "timeout"
    doc["ready"] = player_available and doc["reachability"] == "reachable"
    return doc


def _portable_command(environ: Mapping[str, str]) -> str:
    executable = Path(sys.argv[0]).absolute()
    candidate = shutil.which(PROG, path=environ.get("PATH", os.defpath))
    return (
        PROG if candidate and Path(candidate).resolve() == executable.resolve() else str(executable)
    )


def _hook_command(environ: Mapping[str, str]) -> str:
    return f"{shlex.quote(_portable_command(environ))} context 2>/dev/null || true {_MARKER}"


def _opencode_plugin(environ: Mapping[str, str]) -> str:
    command = json.dumps(_portable_command(environ))
    return _OPENCODE_PLUGIN.replace("__TTS_AXI_COMMAND__", command, 1)


def _managed(handler: object) -> bool:
    return (
        isinstance(handler, dict)
        and isinstance(handler.get("command"), str)
        and handler["command"].endswith(f" {_MARKER}")
    )


def _read_hooks(path: Path) -> dict:
    try:
        if path.exists() and not path.is_file():
            raise ValueError
        doc = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    if not isinstance(doc, dict):
        raise ValueError
    return doc


def _plan_hooks(path: Path, desired: dict, action: str) -> tuple[dict, str, bool]:
    try:
        doc = _read_hooks(path)
        hooks = doc.get("hooks", {})
        if not isinstance(hooks, dict):
            raise ValueError
        session = hooks.get("SessionStart", [])
        if not isinstance(session, list):
            raise ValueError

        others = []
        managed = []
        insert_at = None
        for group in session:
            if not isinstance(group, dict) or not isinstance(group.get("hooks"), list):
                raise ValueError
            handlers = group["hooks"]
            owned = [handler for handler in handlers if _managed(handler)]
            if not owned:
                others.append(group)
                continue
            if insert_at is None:
                insert_at = len(others)
            managed.append(group)
            remaining = [handler for handler in handlers if not _managed(handler)]
            if remaining:
                others.append({**group, "hooks": remaining})
    except (OSError, UnicodeError, ValueError):
        raise failure(
            f"Cannot read valid hook settings at {config.display_path(path)}.",
            f"Repair the JSON settings and rerun {PROG} setup hooks.",
        ) from None

    state = "missing" if not managed else "installed" if managed == [desired] else "stale"
    if action == "status" or (action == "uninstall" and not managed):
        return doc, state, False

    if action == "install":
        others.insert(len(others) if insert_at is None else insert_at, desired)
    changed = others != session
    if changed:
        if others:
            hooks["SessionStart"] = others
        else:
            hooks.pop("SessionStart", None)
        doc["hooks"] = hooks
    return doc, "installed" if action == "install" else "missing", changed


def _plan_plugin(path: Path, source: str, action: str) -> tuple[str | None, str, bool]:
    try:
        current = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        current = None
    except (OSError, UnicodeError, ValueError):
        raise failure(
            f"Cannot read a valid OpenCode plugin at {config.display_path(path)}.",
            f"Repair or remove the file and rerun {PROG} setup hooks.",
        ) from None

    owned = current is not None and current.splitlines()[:1] == [_PLUGIN_MARKER]
    if current is None:
        state = "missing"
    elif not owned:
        state = "conflict"
    elif current == source:
        state = "installed"
    else:
        state = "stale"

    if action == "status":
        return None, state, False
    if action == "install":
        if state == "conflict":
            raise failure(
                f"Refusing to overwrite the unmanaged file at {config.display_path(path)}.",
                f"Move or remove the file and rerun {PROG} setup hooks.",
            )
        return source, "installed", state in ("missing", "stale")
    if state == "conflict":
        return None, "conflict", False
    return None, "missing", state in ("installed", "stale")


def _write_text(path: Path, text: str) -> None:
    temp_path = None
    try:
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, prefix=".tts-axi-", delete=False
        ) as temp_file:
            temp_path = Path(temp_file.name)
            temp_file.write(text)
        os.replace(temp_path, path)
    except OSError:
        raise failure(
            f"Could not write {config.display_path(path)}.",
            f"Check directory permissions and rerun {PROG} setup hooks.",
        ) from None
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def _write_hooks(path: Path, doc: dict) -> None:
    _write_text(path, json.dumps(doc, indent=2, ensure_ascii=True) + "\n")


def _write_plugin(path: Path, source: str | None) -> None:
    if source is not None:
        _write_text(path, source)
        return
    try:
        path.unlink(missing_ok=True)
    except OSError:
        raise failure(
            f"Could not remove the OpenCode plugin at {config.display_path(path)}.",
            f"Check directory permissions and rerun {PROG} setup hooks.",
        ) from None


def _target_path(path: Path, root: Path, user: bool) -> Path:
    if user:
        return Path(os.path.realpath(path))
    current = path
    while current != root and current.parent != current:
        if current.is_symlink():
            raise failure(
                "Refusing to follow a symbolic link in project scope: "
                f"{config.display_path(current)}.",
                "Replace the link with a regular file or directory, then rerun "
                f"{PROG} setup hooks.",
            )
        current = current.parent
    return path


def run_setup(
    parsed: ParsedCommand,
    environ: Mapping[str, str],
    *,
    home: Path | None = None,
) -> tuple[dict[str, object], ExitCode]:
    if parsed.positionals != ("hooks",):
        raise usage_error("Expected setup hooks.", f"Run {PROG} setup hooks --help.")
    switches = parsed.switches
    if {"--user", "--project"} <= switches or {"--status", "--uninstall"} <= switches:
        raise usage_error(
            "Choose one scope and one hook operation.",
            f"Run {PROG} setup hooks with --project or --user, and at most one of "
            "--status and --uninstall.",
        )

    user = "--user" in switches
    scope = "--user" if user else "--project"
    root = (Path.home() if home is None else home) if user else Path.cwd()
    codex_home = environ.get("CODEX_HOME") if user else None
    codex_dir = Path(codex_home).expanduser() if codex_home else root / ".codex"
    claude_home = environ.get("CLAUDE_CONFIG_DIR") if user else None
    claude_dir = Path(claude_home).expanduser() if claude_home else root / ".claude"
    opencode_home = environ.get("OPENCODE_CONFIG_DIR") if user else None
    xdg_home = environ.get("XDG_CONFIG_HOME") if user else None
    if opencode_home:
        opencode_dir = Path(opencode_home).expanduser()
    elif xdg_home:
        opencode_dir = Path(xdg_home).expanduser() / "opencode"
    elif user:
        opencode_dir = root / ".config" / "opencode"
    else:
        opencode_dir = root / ".opencode"
    paths = {
        "claude_code": claude_dir / "settings.json",
        "codex": codex_dir / "hooks.json",
        "opencode": opencode_dir / "plugins" / _PLUGIN_FILE,
    }
    action = (
        "status"
        if "--status" in switches
        else "uninstall"
        if "--uninstall" in switches
        else "install"
    )
    dry_run = "--dry-run" in switches
    desired = {
        "matcher": _MATCHER,
        "hooks": [{"type": "command", "command": _hook_command(environ), "timeout": 5}],
    }

    plugin = _opencode_plugin(environ)
    results: dict[str, str] = {}
    errors: list[dict[str, str]] = []
    failure_help: list[str] = []
    changed = False
    would_change = False
    for name, path in paths.items():
        try:
            path = _target_path(path, root, user)
            payload, state, target_changed = (
                _plan_plugin(path, plugin, action)
                if name == "opencode"
                else _plan_hooks(path, desired, action)
            )
        except CliError as error:
            results[name] = "failed"
            errors.append({"target": name, "error": error.message})
            failure_help.append(error.help_line)
            continue
        would_change = would_change or target_changed
        if target_changed and not dry_run:
            try:
                if name == "opencode":
                    _write_plugin(path, payload)
                else:
                    _write_hooks(path, payload)
            except CliError as error:
                results[name] = "failed"
                errors.append({"target": name, "error": error.message})
                failure_help.append(error.help_line)
                continue
            changed = True
        if action == "install":
            results[name] = "installed" if target_changed else "unchanged"
        else:
            results[name] = state
    result: dict[str, object] = {
        "scope": scope.removeprefix("--"),
        "changed": changed,
        **results,
    }
    if errors:
        result["errors"] = errors
    if dry_run:
        result["would_change"] = would_change
    next_steps = (
        [
            f"{PROG} setup hooks {scope} --status -- inspect installed integrations",
            f"{PROG} context -- check TTS readiness without synthesizing audio",
        ]
        if action == "install"
        else [
            f"{PROG} setup hooks {scope} -- install or repair the session-start integrations",
        ]
    )
    result["help"] = [*dict.fromkeys(failure_help), *next_steps]
    return result, ExitCode.FAILURE if errors else ExitCode.OK
