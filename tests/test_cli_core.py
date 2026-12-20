"""Tests for CLI fast-path version, help, home view, and strict argument parsing."""

from __future__ import annotations

from pathlib import Path

from tests.conftest import invoke_cli
from tts_axi._entry import main as entry_main
from tts_axi._version import VERSION


def test_version_flags(capsys) -> None:
    for flag in ("--version", "-v", "-V"):
        code = entry_main([flag])
        captured = capsys.readouterr()
        assert code == 0
        assert captured.out == f"{VERSION}\n"
        assert captured.err == ""


def test_version_cannot_be_combined(tmp_path: Path) -> None:
    code, doc, _ = invoke_cli(["--version", "say"], home=tmp_path)
    assert code == 2
    assert isinstance(doc, dict)
    assert "cannot be combined" in doc["error"]
    assert doc["help"]


def test_root_help(tmp_path: Path) -> None:
    code, doc, _ = invoke_cli(["--help"], home=tmp_path)
    assert code == 0
    assert isinstance(doc, dict)
    assert "usage" in doc
    assert "commands" in doc
    assert "examples" in doc


def test_subcommand_help(tmp_path: Path) -> None:
    for sub in ("say", "config", "doctor", "setup", "context"):
        code, doc, _ = invoke_cli([sub, "--help"], home=tmp_path)
        assert code == 0
        assert isinstance(doc, dict)
        assert sub in str(doc["usage"])
        assert doc["flags"]
        assert doc["examples"]


def test_bare_home_unconfigured(tmp_path: Path) -> None:
    code, doc, _ = invoke_cli([], home=tmp_path)
    assert code == 0
    assert isinstance(doc, dict)
    assert list(doc.keys())[:2] == ["bin", "description"]
    assert doc["bin"]
    assert "TTS" in str(doc["description"])
    assert doc["ready"] is False
    assert doc["endpoint"] is None
    assert doc["api_key_configured"] is False
    assert doc["help"]


def test_bare_home_invalid_config_still_identifies_tool(tmp_path: Path) -> None:
    code, doc, _ = invoke_cli(
        [],
        env={"TTS_AXI_ENDPOINT": "not-a-url"},
        home=tmp_path,
    )
    assert code == 0
    assert isinstance(doc, dict)
    assert list(doc.keys())[:2] == ["bin", "description"]
    assert doc["ready"] is False
    assert doc["config"]["status"] == "invalid"
    assert doc["help"]


def test_bare_home_reports_endpoint_base_path(tmp_path: Path) -> None:
    code, doc, _ = invoke_cli(
        [],
        env={"TTS_AXI_ENDPOINT": "https://proxy.example.com/tts"},
        home=tmp_path,
    )
    assert code == 0
    assert isinstance(doc, dict)
    assert doc["endpoint"] == "https://proxy.example.com/tts"


def test_bare_home_not_ready_for_unavailable_configured_player(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(
        "tts_axi.player.detect_available_players",
        lambda **_kwargs: ["coreaudio"],
    )
    monkeypatch.setattr("tts_axi.player.shutil.which", lambda _name: None)
    code, doc, _ = invoke_cli(
        [],
        env={
            "TTS_AXI_ENDPOINT": "http://127.0.0.1:8083",
            "TTS_AXI_PLAYER": "ffplay",
        },
        home=tmp_path,
    )
    assert code == 0
    assert isinstance(doc, dict)
    assert doc["ready"] is False


def test_missing_api_key_value_does_not_redact_option_tokens(tmp_path: Path) -> None:
    code, doc, raw = invoke_cli(["say", "--api-key", "--", "hello"], home=tmp_path)
    assert code == 2
    assert isinstance(doc, dict)
    assert "--api-key" in doc["error"]
    assert "[REDACTED]" not in raw

    code2, doc2, raw2 = invoke_cli(["say", "--api-key", "--text", "hi"], home=tmp_path)
    assert code2 == 2
    assert isinstance(doc2, dict)
    assert "--text" in raw2
    assert "[REDACTED]" not in raw2


def test_unknown_command_and_flags(tmp_path: Path) -> None:
    code, doc, _ = invoke_cli(["bogus"], home=tmp_path)
    assert code == 2
    assert isinstance(doc, dict)
    assert "Unknown command" in doc["error"]

    code2, doc2, _ = invoke_cli(["say", "--nope", "hi"], home=tmp_path)
    assert code2 == 2
    assert isinstance(doc2, dict)
    assert "Unknown flag" in doc2["error"]

    code3, doc3, _ = invoke_cli(["say", "--voice"], home=tmp_path)
    assert code3 == 2
    assert isinstance(doc3, dict)
    assert "needs a value" in doc3["error"]

    code4, doc4, _ = invoke_cli(["say", "--voice", "a", "--voice", "b", "hi"], home=tmp_path)
    assert code4 == 2
    assert isinstance(doc4, dict)
    assert "Repeated flag" in doc4["error"]

    code5, doc5, _ = invoke_cli(["--bogus"], home=tmp_path)
    assert code5 == 2
    assert isinstance(doc5, dict)
    assert "Unknown flag" in doc5["error"]

    code6, doc6, _ = invoke_cli(["--help", "extra"], home=tmp_path)
    assert code6 == 2
    assert isinstance(doc6, dict)

    for bad_setup in (
        ["setup"],
        ["setup", "other"],
        ["setup", "hooks", "--user", "--project"],
        ["setup", "hooks", "--status", "--uninstall"],
    ):
        s_code, s_doc, _ = invoke_cli(bad_setup, home=tmp_path)
        assert s_code == 2
        assert isinstance(s_doc, dict)
        assert s_doc["help"]


def test_invalid_flag_values_exit_2_while_env_and_config_exit_1(tmp_path: Path) -> None:
    flag_cases = [
        ["config", "--endpoint", "ftp://example.com"],
        ["config", "--endpoint", "http://user:pass@example.com"],
        ["config", "--voice", "   "],
        ["config", "--model", "\x00bad"],
        ["config", "--player", "winamp"],
        ["say", "--endpoint", "not-a-url", "hello"],
        ["say", "--voice", "   ", "hello"],
        ["say", "--model", "   ", "hello"],
        ["say", "--player", "winamp", "hello"],
        ["say", "--api-key", "   ", "hello"],
    ]
    for argv in flag_cases:
        code, doc, _ = invoke_cli(
            argv,
            env={"TTS_AXI_ENDPOINT": "http://127.0.0.1:8083"},
            home=tmp_path,
        )
        assert code == 2, f"Expected exit 2 for {argv}, got {code}: {doc}"
        assert isinstance(doc, dict)
        assert doc["error"]
        assert doc["help"]

    env_cases = [
        {"TTS_AXI_ENDPOINT": "ftp://example.com"},
        {"TTS_AXI_VOICE": "\x00bad"},
        {"TTS_AXI_MODEL": "\x00bad"},
        {"TTS_AXI_PLAYER": "winamp"},
    ]
    for env_override in env_cases:
        code, doc, _ = invoke_cli(["config"], env=env_override, home=tmp_path)
        assert code == 1, f"Expected exit 1 for {env_override}, got {code}: {doc}"
        assert isinstance(doc, dict)
        assert doc["error"]

    cfg_dir = tmp_path / ".config" / "tts-axi"
    cfg_dir.mkdir(parents=True)
    cfg_file = cfg_dir / "config.json"
    cfg_file.write_text('{"player": "winamp"}\n', encoding="utf-8")
    code_cfg, doc_cfg, _ = invoke_cli(["config"], home=tmp_path)
    assert code_cfg == 1
    assert isinstance(doc_cfg, dict)


def test_mic_courtesy_help_and_env_docs(tmp_path: Path) -> None:
    code, root_doc, _ = invoke_cli(["--help"], home=tmp_path)
    assert code == 0
    assert isinstance(root_doc, dict)
    env_text = " ".join(str(x) for x in root_doc.get("env", []))
    assert "TTS_AXI_MIC_COURTESY" in env_text
    assert "TTS_AXI_MIC_QUIET_GAP" in env_text

    for sub in ("say", "config"):
        sub_code, sub_doc, _ = invoke_cli([sub, "--help"], home=tmp_path)
        assert sub_code == 0
        assert isinstance(sub_doc, dict)
        flags_text = " ".join(str(x) for x in sub_doc.get("flags", []))
        assert "--mic-courtesy" in flags_text
        assert "--no-mic-courtesy" in flags_text
        assert "--mic-quiet-gap" in flags_text
