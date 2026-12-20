"""Test opt-in hook files and execute their actual readiness commands."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from uuid import uuid4

import pytest

from .conftest import FakeTTSServer, _hook_environment, _setup, decode_toon, invoke_cli

_PLUGIN_RUNNER = """\
import { pathToFileURL } from "node:url"

const plugin = (await import(pathToFileURL(process.env.TTS_AXI_PLUGIN).href)).default
const sessions = JSON.parse(process.env.TTS_AXI_PLUGIN_SESSIONS)
const requests = Number(process.env.TTS_AXI_PLUGIN_REQUESTS)
const runs = []
let contextHook

await plugin.setup({
  location: { directory: process.env.TTS_AXI_PLUGIN_CWD },
  session: {
    hook: async (name, callback) => {
      if (name !== "context") throw new Error(`unexpected hook: ${name}`)
      contextHook = callback
    },
  },
})

for (const sessionID of sessions) {
  for (let index = 0; index < requests; index += 1) {
    const event = { sessionID, system: [] }
    await contextHook(event)
    runs.push(event.system)
  }
}

process.stdout.write(JSON.stringify({ runs }))
"""


def _plugin_runs(
    plugin: Path,
    tmp_path: Path,
    env: dict[str, str],
    sessions: list[str],
    session_cwd: Path,
    requests: int = 2,
) -> list[list[dict]]:
    """Run the generated plugin as an ES module against a stub OpenCode V2 context."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is required to execute the generated OpenCode plugin")
    module = tmp_path / "tts-axi-plugin.mjs"
    module.write_text(plugin.read_text(encoding="utf-8"), encoding="utf-8")
    runner = tmp_path / "opencode-plugin-runner.mjs"
    runner.write_text(_PLUGIN_RUNNER, encoding="utf-8")
    proc = subprocess.run(
        [node, str(runner)],
        env={
            **env,
            "TTS_AXI_PLUGIN": str(module),
            "TTS_AXI_PLUGIN_CWD": str(session_cwd),
            "TTS_AXI_PLUGIN_SESSIONS": json.dumps(sessions),
            "TTS_AXI_PLUGIN_REQUESTS": str(requests),
        },
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
    runs = json.loads(proc.stdout)["runs"]
    assert isinstance(runs, list)
    return runs


def test_setup_hook_lifecycle_and_native_command(
    tmp_path: Path,
    fake_tts: FakeTTSServer,
) -> None:
    project, home, env, executable = _hook_environment(tmp_path)

    def setup(*args: str) -> dict:
        return decode_toon(_setup(executable, project, env, *args).stdout)

    preview = setup("--dry-run")
    assert preview["would_change"] is True
    assert preview["changed"] is False
    assert preview["claude_code"] == preview["codex"] == preview["opencode"] == "installed"
    assert list(project.iterdir()) == []
    missing = setup("--status")
    assert missing["claude_code"] == missing["codex"] == missing["opencode"] == "missing"

    claude = project / ".claude" / "settings.json"
    codex = project / ".codex" / "hooks.json"
    opencode = project / ".opencode" / "plugins" / "tts-axi.js"
    unrelated = {
        "hooks": {
            "SessionStart": [
                {
                    "matcher": "startup",
                    "hooks": [{"type": "command", "command": "printf unrelated"}],
                }
            ]
        },
        "env": {"TEST_FLAG": "true"},
    }
    claude.parent.mkdir()
    claude.write_text(json.dumps(unrelated), encoding="utf-8")
    installed = setup()
    assert installed["changed"] is True
    assert installed["claude_code"] == installed["codex"] == installed["opencode"] == "installed"
    state = setup("--status")
    assert state["claude_code"] == state["codex"] == state["opencode"] == "installed"
    unchanged = setup()
    assert unchanged["changed"] is False
    assert unchanged["claude_code"] == unchanged["codex"] == unchanged["opencode"] == "unchanged"
    plugin = opencode.read_text(encoding="utf-8")

    codex_doc = json.loads(codex.read_text())
    session = codex_doc["hooks"]["SessionStart"]
    command = session[0]["hooks"][0]["command"]
    assert session[0]["matcher"] == "startup|resume"
    marker = uuid4().hex
    hook_env = {**env, "TTS_AXI_API_KEY": marker, "TTS_AXI_ENDPOINT": fake_tts.url}
    result = subprocess.run(
        ["/bin/sh", "-c", command],
        input='{"hook_event_name":"SessionStart","source":"startup"}',
        cwd=project,
        env=hook_env,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 0
    assert marker not in (result.stdout + result.stderr)
    ctx_doc = decode_toon(result.stdout)
    assert ctx_doc["configured"] is True
    assert ctx_doc["reachability"] == "reachable"
    assert [(req.method, req.path) for req in fake_tts.state.requests] == [("GET", "/health")]

    session[0]["hooks"][0]["command"] = "/missing/tts-axi context # tts-axi:session-start"
    codex.write_text(json.dumps(codex_doc), encoding="utf-8")
    assert setup("--status")["codex"] == "stale"
    assert setup()["changed"] is True
    repaired = json.loads(codex.read_text())["hooks"]["SessionStart"]
    assert len(repaired) == 1 and repaired[0]["hooks"][0]["command"] == command

    opencode.write_text(plugin + "\n// local edit\n", encoding="utf-8")
    assert setup("--status")["opencode"] == "stale"
    assert setup()["changed"] is True
    assert opencode.read_text(encoding="utf-8") == plugin

    assert setup("--user")["changed"] is True
    assert (home / ".claude" / "settings.json").is_file()
    assert (home / ".codex" / "hooks.json").is_file()
    assert (home / ".config" / "opencode" / "plugins" / "tts-axi.js").is_file()
    assert setup("--uninstall")["changed"] is True
    assert json.loads(claude.read_text()) == unrelated
    assert not opencode.exists()
    assert setup("--uninstall")["changed"] is False
    user_state = setup("--user", "--status")
    assert user_state["codex"] == user_state["opencode"] == "installed"


def test_opencode_plugin_injects_compact_readiness(
    tmp_path: Path,
    fake_tts: FakeTTSServer,
) -> None:
    project, _, env, executable = _hook_environment(tmp_path)
    _setup(executable, project, env)
    plugin = project / ".opencode" / "plugins" / "tts-axi.js"
    marker = uuid4().hex
    hook_env = {**env, "TTS_AXI_API_KEY": marker, "TTS_AXI_ENDPOINT": fake_tts.url}
    expected = decode_toon(
        subprocess.run(
            [str(executable), "context"],
            cwd=project,
            env=hook_env,
            capture_output=True,
            text=True,
            timeout=10,
        ).stdout
    )
    assert expected["reachability"] == "reachable"
    fake_tts.state.requests.clear()

    runs = _plugin_runs(plugin, tmp_path, hook_env, ["first", "second"], project)

    assert len(runs) == 4
    for system in runs:
        assert len(system) == 1
        assert system[0]["type"] == "text"
        assert decode_toon(system[0]["text"]) == expected
        assert marker not in system[0]["text"]
    assert [(req.method, req.path) for req in fake_tts.state.requests] == [
        ("GET", "/health"),
        ("GET", "/health"),
    ]


def test_opencode_plugin_stays_silent_when_the_probe_cannot_run(
    tmp_path: Path,
    fake_tts: FakeTTSServer,
) -> None:
    project, _, env, executable = _hook_environment(tmp_path)
    _setup(executable, project, env)
    plugin = project / ".opencode" / "plugins" / "tts-axi.js"
    hook_env = {**env, "TTS_AXI_API_KEY": uuid4().hex, "TTS_AXI_ENDPOINT": fake_tts.url}

    runs = _plugin_runs(plugin, tmp_path, hook_env, ["broken"], tmp_path / "missing")

    assert len(runs) == 2
    assert all(system == [] for system in runs)
    assert not fake_tts.state.requests


def test_opencode_setup_leaves_an_unmanaged_plugin_alone(tmp_path: Path) -> None:
    project, _, env, executable = _hook_environment(tmp_path)
    plugin = project / ".opencode" / "plugins" / "tts-axi.js"
    plugin.parent.mkdir(parents=True)
    original = "export default {}\n"
    plugin.write_text(original, encoding="utf-8")

    assert decode_toon(_setup(executable, project, env, "--status").stdout)["opencode"] == (
        "conflict"
    )

    refused = _setup(executable, project, env, check=False)
    assert refused.returncode == 1
    refused_doc = decode_toon(refused.stdout)
    assert refused_doc["opencode"] == "failed"
    assert refused_doc["claude_code"] == refused_doc["codex"] == "installed"
    assert refused_doc["changed"] is True
    assert refused_doc["errors"][0]["target"] == "opencode"
    assert refused_doc["errors"][0]["error"].startswith("Refusing")
    assert plugin.read_text(encoding="utf-8") == original
    assert (project / ".claude" / "settings.json").is_file()
    assert (project / ".codex" / "hooks.json").is_file()

    removed = decode_toon(_setup(executable, project, env, "--uninstall").stdout)
    assert removed["opencode"] == "conflict"
    assert removed["changed"] is True
    assert plugin.read_text(encoding="utf-8") == original


def test_setup_reports_each_target_independently(tmp_path: Path) -> None:
    project, _, env, executable = _hook_environment(tmp_path)
    codex = project / ".codex" / "hooks.json"
    codex.parent.mkdir()
    broken = "{not json"
    codex.write_text(broken, encoding="utf-8")

    preview = _setup(executable, project, env, "--dry-run", check=False)
    assert preview.returncode == 1
    preview_doc = decode_toon(preview.stdout)
    assert preview_doc["claude_code"] == preview_doc["opencode"] == "installed"
    assert preview_doc["codex"] == "failed"
    assert preview_doc["changed"] is False
    assert preview_doc["would_change"] is True

    installed = _setup(executable, project, env, check=False)
    assert installed.returncode == 1
    doc = decode_toon(installed.stdout)
    assert doc["changed"] is True
    assert doc["claude_code"] == doc["opencode"] == "installed"
    assert doc["codex"] == "failed"
    assert doc["errors"][0]["target"] == "codex"
    assert doc["errors"][0]["error"].startswith("Cannot read valid hook settings")
    assert any("Repair the JSON settings" in line for line in doc["help"])
    assert (project / ".claude" / "settings.json").is_file()
    assert (project / ".opencode" / "plugins" / "tts-axi.js").is_file()
    assert codex.read_text(encoding="utf-8") == broken

    inspected = _setup(executable, project, env, "--status", check=False)
    assert inspected.returncode == 1
    status = decode_toon(inspected.stdout)
    assert status["claude_code"] == status["opencode"] == "installed"
    assert status["codex"] == "failed"
    assert status["errors"][0]["target"] == "codex"

    removed = _setup(executable, project, env, "--uninstall", check=False)
    assert removed.returncode == 1
    uninstalled = decode_toon(removed.stdout)
    assert uninstalled["changed"] is True
    assert uninstalled["claude_code"] == uninstalled["opencode"] == "missing"
    assert uninstalled["codex"] == "failed"
    assert json.loads((project / ".claude" / "settings.json").read_text()) == {"hooks": {}}
    assert not (project / ".opencode" / "plugins" / "tts-axi.js").exists()
    assert codex.read_text(encoding="utf-8") == broken


@pytest.mark.skipif(
    os.name != "posix" or os.geteuid() == 0,
    reason="requires POSIX directory permissions without root",
)
def test_setup_continues_after_a_write_failure(tmp_path: Path) -> None:
    project, _, env, executable = _hook_environment(tmp_path)
    claude_dir = project / ".claude"
    claude_dir.mkdir()
    (claude_dir / "settings.json").write_text("{}", encoding="utf-8")
    os.chmod(claude_dir, 0o500)
    try:
        proc = _setup(executable, project, env, check=False)
    finally:
        os.chmod(claude_dir, 0o700)

    assert proc.returncode == 1
    doc = decode_toon(proc.stdout)
    assert doc["changed"] is True
    assert doc["claude_code"] == "failed"
    assert doc["codex"] == doc["opencode"] == "installed"
    assert doc["errors"][0]["target"] == "claude_code"
    assert (project / ".codex" / "hooks.json").is_file()
    assert (project / ".opencode" / "plugins" / "tts-axi.js").is_file()


def test_context_missing_config_skips_network(
    tmp_path: Path,
    fake_tts: FakeTTSServer,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "tts_axi.player.detect_available_players",
        lambda **_kwargs: ["ffplay"],
    )
    code, doc, _ = invoke_cli(["context"], home=tmp_path)
    assert code == 0
    assert doc == {
        "tool": "tts-axi",
        "configured": False,
        "ready": False,
        "endpoint": None,
        "voice": "alloy",
        "player_available": True,
        "reachability": "skipped",
    }
    assert not fake_tts.state.requests


def test_context_invalid_config_exits_zero_without_network(
    tmp_path: Path,
    fake_tts: FakeTTSServer,
) -> None:
    code, doc, _ = invoke_cli(
        ["context"],
        env={"TTS_AXI_ENDPOINT": "ftp://invalid.example"},
        home=tmp_path,
    )
    assert code == 0
    assert doc == {
        "tool": "tts-axi",
        "configured": False,
        "ready": False,
        "endpoint": None,
        "voice": None,
        "player_available": False,
        "reachability": "invalid_config",
    }
    assert not fake_tts.state.requests


def test_context_hides_endpoint_base_path_and_checks_player(
    tmp_path: Path,
    fake_tts: FakeTTSServer,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    marker = uuid4().hex
    monkeypatch.setattr(
        "tts_axi.player.detect_available_players",
        lambda **_kwargs: ["ffplay"],
    )
    code, doc, raw = invoke_cli(
        ["context"],
        env={
            "TTS_AXI_ENDPOINT": f"{fake_tts.url}/{marker}",
            "TTS_AXI_VOICE": "narrator",
        },
        home=tmp_path,
    )
    assert code == 0
    assert marker not in raw
    assert doc == {
        "tool": "tts-axi",
        "configured": True,
        "ready": True,
        "endpoint": fake_tts.url,
        "voice": "narrator",
        "player_available": True,
        "reachability": "reachable",
    }
    assert all(req.method == "GET" for req in fake_tts.state.requests)

    monkeypatch.setattr(
        "tts_axi.player.detect_available_players",
        lambda **_kwargs: [],
    )
    code2, doc2, _ = invoke_cli(
        ["context"],
        env={"TTS_AXI_ENDPOINT": fake_tts.url},
        home=tmp_path,
    )
    assert code2 == 0
    assert isinstance(doc2, dict)
    assert doc2["player_available"] is False
    assert doc2["reachability"] == "reachable"
    assert doc2["ready"] is False


@pytest.mark.parametrize(("delay", "state"), [(0, "unreachable"), (5, "timeout")])
def test_context_returns_readiness_even_when_server_is_unavailable(
    tmp_path: Path,
    fake_tts: FakeTTSServer,
    monkeypatch: pytest.MonkeyPatch,
    delay: float,
    state: str,
) -> None:
    monkeypatch.setattr(
        "tts_axi.player.detect_available_players",
        lambda **_kwargs: ["ffplay"],
    )
    fake_tts.state.health_status = 503
    fake_tts.state.get_delay = delay
    started = time.monotonic()
    code, doc, _ = invoke_cli(
        ["context"],
        env={"TTS_AXI_ENDPOINT": fake_tts.url},
        home=tmp_path,
    )
    assert time.monotonic() - started < 4
    assert code == 0
    assert isinstance(doc, dict)
    assert doc["configured"] is True
    assert doc["ready"] is False
    assert doc["reachability"] == state
    assert [(req.method, req.path) for req in fake_tts.state.requests] == [("GET", "/health")]
