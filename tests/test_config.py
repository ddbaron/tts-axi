"""Tests for config file storage (0600), precedence, URL normalization, and redaction."""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path

import pytest
import toon_format

from tests.conftest import FakeMicProbe, invoke_cli
from tts_axi.config import resolve_config, validate_endpoint_url
from tts_axi.output import REDACTED, encode_document


@pytest.mark.parametrize(
    ("raw", "expected_base", "expected_speech"),
    [
        ("http://127.0.0.1:8083", "http://127.0.0.1:8083", "/v1/audio/speech"),
        ("http://127.0.0.1:8083/", "http://127.0.0.1:8083", "/v1/audio/speech"),
        ("http://127.0.0.1:8083/v1", "http://127.0.0.1:8083", "/v1/audio/speech"),
        ("http://127.0.0.1:8083/v1/", "http://127.0.0.1:8083", "/v1/audio/speech"),
        ("http://127.0.0.1:8083/v1/audio/speech", "http://127.0.0.1:8083", "/v1/audio/speech"),
        ("https://proxy.example.com/tts", "https://proxy.example.com/tts", "/tts/v1/audio/speech"),
        (
            "https://proxy.example.com/tts/v1",
            "https://proxy.example.com/tts",
            "/tts/v1/audio/speech",
        ),
    ],
)
def test_endpoint_normalization(raw: str, expected_base: str, expected_speech: str) -> None:
    ep = validate_endpoint_url(raw, "test")
    assert ep.base_url == expected_base
    assert ep.speech_path == expected_speech


def test_config_write_permissions_and_redaction(tmp_path: Path) -> None:
    secret = "sk-super-secret-token-999"
    code, doc, raw_out = invoke_cli(
        [
            "config",
            "--endpoint",
            "http://127.0.0.1:8083/v1",
            "--voice",
            "narrator",
            "--model",
            "breeze-tts-2",
            "--api-key-stdin",
        ],
        stdin_text=secret + "\n",
        stdin_isatty=False,
        home=tmp_path,
    )
    assert code == 0
    assert isinstance(doc, dict)
    assert doc["saved"] is True
    assert doc["endpoint"] == "http://127.0.0.1:8083"
    assert doc["voice"] == "narrator"
    assert doc["model"] == "breeze-tts-2"
    assert doc["api_key_configured"] is True
    assert secret not in raw_out

    cfg_file = tmp_path / ".config" / "tts-axi" / "config.json"
    assert cfg_file.exists()
    if os.name == "posix":
        assert stat.S_IMODE(cfg_file.stat().st_mode) == 0o600
        assert stat.S_IMODE(cfg_file.parent.stat().st_mode) == 0o700


def test_config_preserves_existing_parent_directory_mode(tmp_path: Path) -> None:
    existing = tmp_path / "existing"
    existing.mkdir()
    if os.name == "posix":
        os.chmod(existing, 0o755)
    cfg_file = existing / "config.json"
    code, doc, _ = invoke_cli(
        ["config", "--endpoint", "http://127.0.0.1:8083"],
        env={"TTS_AXI_CONFIG": str(cfg_file)},
        home=tmp_path / "home",
    )
    assert code == 0
    assert isinstance(doc, dict)
    assert doc["saved"] is True
    assert cfg_file.exists()
    if os.name == "posix":
        assert stat.S_IMODE(existing.stat().st_mode) == 0o755
        assert stat.S_IMODE(cfg_file.stat().st_mode) == 0o600


def test_document_encoding_redacts_secrets_in_values_and_keys() -> None:
    secret = "sk-super-secret-token-999"
    text = encode_document(
        {
            "error": f"server echoed {secret}",
            "nested": [secret],
            secret: secret,
        },
        secrets=(secret,),
    ).decode("utf-8")
    assert secret not in text
    assert REDACTED in text
    decoded = toon_format.decode(text)
    assert decoded == {
        "error": f"server echoed {REDACTED}",
        "nested": [REDACTED],
        REDACTED: REDACTED,
    }


def test_config_write_completes_partial_writes(tmp_path: Path, monkeypatch) -> None:
    real_write = os.write
    calls = 0

    def partial_write(fd: int, data: bytes) -> int:
        nonlocal calls
        calls += 1
        return real_write(fd, data[:7])

    monkeypatch.setattr("tts_axi.config.os.write", partial_write)
    code, doc, _ = invoke_cli(
        ["config", "--endpoint", "http://127.0.0.1:8083", "--voice", "narrator"],
        home=tmp_path,
    )
    assert code == 0
    assert isinstance(doc, dict)
    assert doc["saved"] is True
    assert calls > 1
    cfg_file = tmp_path / ".config" / "tts-axi" / "config.json"
    assert json.loads(cfg_file.read_text(encoding="utf-8")) == {
        "endpoint": "http://127.0.0.1:8083",
        "voice": "narrator",
    }


def test_endpoint_source_uses_normalized_kind(tmp_path: Path) -> None:
    direct = validate_endpoint_url("http://127.0.0.1:8083", "--endpoint")
    assert direct.source == "flag"

    invoke_cli(
        ["config", "--endpoint", "http://127.0.0.1:8083"],
        home=tmp_path,
    )
    cfg_file = resolve_config({}, home=tmp_path)
    assert cfg_file.endpoint is not None
    assert cfg_file.endpoint.source == "config"

    cfg_env = resolve_config(
        {"TTS_AXI_ENDPOINT": "http://127.0.0.1:8084"},
        home=tmp_path,
    )
    assert cfg_env.endpoint is not None
    assert cfg_env.endpoint.source == "env"

    cfg_flag = resolve_config(
        {"TTS_AXI_ENDPOINT": "http://127.0.0.1:8084"},
        flag_endpoint="http://127.0.0.1:8085",
        home=tmp_path,
    )
    assert cfg_flag.endpoint is not None
    assert cfg_flag.endpoint.source == "flag"

    code, doc, _ = invoke_cli(
        ["config"],
        env={"TTS_AXI_ENDPOINT": "http://127.0.0.1:8084"},
        home=tmp_path,
    )
    assert code == 0
    assert isinstance(doc, dict)
    assert doc["endpoint_source"] == "env"

    code2, doc2, _ = invoke_cli(
        ["config", "--endpoint", "http://127.0.0.1:8086"],
        home=tmp_path,
    )
    assert code2 == 0
    assert isinstance(doc2, dict)
    assert doc2["endpoint_source"] == "config"


def test_config_clear_api_key(tmp_path: Path) -> None:
    invoke_cli(
        ["config", "--endpoint", "http://127.0.0.1:8083", "--api-key-stdin"],
        stdin_text="sk-temp-123",
        stdin_isatty=False,
        home=tmp_path,
    )
    code, doc, _ = invoke_cli(["config", "--clear-api-key"], home=tmp_path)
    assert code == 0
    assert isinstance(doc, dict)
    assert doc["api_key_configured"] is False


def test_precedence_flags_over_env_over_config(tmp_path: Path) -> None:
    invoke_cli(
        [
            "config",
            "--endpoint",
            "http://127.0.0.1:8081",
            "--voice",
            "from-config",
            "--model",
            "model-config",
        ],
        home=tmp_path,
    )
    env = {
        "TTS_AXI_ENDPOINT": "http://127.0.0.1:8082",
        "TTS_AXI_VOICE": "from-env",
        "TTS_AXI_MODEL": "model-env",
        "TTS_AXI_API_KEY": "env-secret",
    }
    cfg_env = resolve_config(env, home=tmp_path)
    assert cfg_env.endpoint is not None
    assert cfg_env.endpoint.base_url == "http://127.0.0.1:8082"
    assert cfg_env.voice == "from-env"
    assert cfg_env.model == "model-env"
    assert cfg_env.api_key is not None and cfg_env.api_key.source == "env"

    cfg_flag = resolve_config(
        env,
        flag_endpoint="http://127.0.0.1:8083",
        flag_voice="from-flag",
        flag_model="model-flag",
        flag_api_key="flag-secret",
        home=tmp_path,
    )
    assert cfg_flag.endpoint is not None
    assert cfg_flag.endpoint.base_url == "http://127.0.0.1:8083"
    assert cfg_flag.voice == "from-flag"
    assert cfg_flag.model == "model-flag"
    assert cfg_flag.api_key is not None and cfg_flag.api_key.value == "flag-secret"


def test_openai_env_key_overrides_stored_config_key(tmp_path: Path) -> None:
    invoke_cli(
        ["config", "--endpoint", "https://api.openai.com/v1", "--api-key-stdin"],
        stdin_text="stored-key",
        stdin_isatty=False,
        home=tmp_path,
    )
    cfg = resolve_config({"OPENAI_API_KEY": "env-openai-key"}, home=tmp_path)
    assert cfg.api_key is not None
    assert cfg.api_key.value == "env-openai-key"
    assert cfg.api_key.source == "env"

    cfg_tts = resolve_config(
        {"TTS_AXI_API_KEY": "tts-env-key", "OPENAI_API_KEY": "env-openai-key"},
        home=tmp_path,
    )
    assert cfg_tts.api_key is not None
    assert cfg_tts.api_key.value == "tts-env-key"

    cfg_flag = resolve_config(
        {"OPENAI_API_KEY": "env-openai-key"},
        flag_api_key="flag-key",
        home=tmp_path,
    )
    assert cfg_flag.api_key is not None
    assert cfg_flag.api_key.value == "flag-key"


def test_openai_api_key_only_for_openai_host(tmp_path: Path) -> None:
    local_cfg = resolve_config(
        {"TTS_AXI_ENDPOINT": "http://127.0.0.1:8083", "OPENAI_API_KEY": "sk-openai-only"},
        home=tmp_path,
    )
    assert local_cfg.api_key is None

    openai_cfg = resolve_config(
        {"TTS_AXI_ENDPOINT": "https://api.openai.com/v1", "OPENAI_API_KEY": "sk-openai-only"},
        home=tmp_path,
    )
    assert openai_cfg.api_key is not None
    assert openai_cfg.api_key.value == "sk-openai-only"


def test_mic_courtesy_defaults_and_config_output(tmp_path: Path) -> None:
    cfg = resolve_config({}, home=tmp_path)
    assert cfg.mic_courtesy is True
    assert cfg.mic_courtesy_source == "default"
    assert cfg.mic_quiet_gap == 1.5
    assert cfg.mic_quiet_gap_source == "default"

    code, doc, _ = invoke_cli(
        ["config"],
        home=tmp_path,
        mic_probe=FakeMicProbe(supported=True),
    )
    assert code == 0
    assert isinstance(doc, dict)
    assert doc["mic_courtesy"] is True
    assert doc["mic_courtesy_source"] == "default"
    assert doc["mic_quiet_gap"] == 1.5
    assert doc["mic_quiet_gap_source"] == "default"
    assert doc["mic_detection_supported"] is True

    code2, doc2, _ = invoke_cli(
        ["config"],
        home=tmp_path,
        mic_probe=FakeMicProbe(supported=False),
    )
    assert code2 == 0
    assert isinstance(doc2, dict)
    assert doc2["mic_detection_supported"] is False


def test_mic_courtesy_config_persistence_and_precedence(tmp_path: Path) -> None:
    code, doc, _ = invoke_cli(
        ["config", "--no-mic-courtesy", "--mic-quiet-gap", "0"],
        home=tmp_path,
    )
    assert code == 0
    assert isinstance(doc, dict)
    assert doc["saved"] is True
    assert doc["mic_courtesy"] is False
    assert doc["mic_courtesy_source"] == "config"
    assert doc["mic_quiet_gap"] == 0.0
    assert doc["mic_quiet_gap_source"] == "config"

    cfg_file = tmp_path / ".config" / "tts-axi" / "config.json"
    stored = json.loads(cfg_file.read_text(encoding="utf-8"))
    assert stored["mic_courtesy"] == "false"
    assert stored["mic_quiet_gap"] == "0"

    cfg_from_file = resolve_config({}, home=tmp_path)
    assert cfg_from_file.mic_courtesy is False
    assert cfg_from_file.mic_courtesy_source == "config"
    assert cfg_from_file.mic_quiet_gap == 0.0
    assert cfg_from_file.mic_quiet_gap_source == "config"

    env = {"TTS_AXI_MIC_COURTESY": "true", "TTS_AXI_MIC_QUIET_GAP": "2.25"}
    cfg_from_env = resolve_config(env, home=tmp_path)
    assert cfg_from_env.mic_courtesy is True
    assert cfg_from_env.mic_courtesy_source == "env"
    assert cfg_from_env.mic_quiet_gap == 2.25
    assert cfg_from_env.mic_quiet_gap_source == "env"

    cfg_from_flag = resolve_config(
        env,
        flag_mic_courtesy=False,
        flag_mic_quiet_gap=0.75,
        home=tmp_path,
    )
    assert cfg_from_flag.mic_courtesy is False
    assert cfg_from_flag.mic_courtesy_source == "flag"
    assert cfg_from_flag.mic_quiet_gap == 0.75
    assert cfg_from_flag.mic_quiet_gap_source == "flag"


@pytest.mark.parametrize("bad_gap", ["-0.1", "nan", "inf", "-inf", "abc"])
def test_mic_quiet_gap_flag_validation_errors(tmp_path: Path, bad_gap: str) -> None:
    code, doc, _ = invoke_cli(["config", "--mic-quiet-gap", bad_gap], home=tmp_path)
    assert code == 2
    assert isinstance(doc, dict)
    assert "mic-quiet-gap" in doc["error"].lower() or "quiet" in doc["error"].lower()

    code2, doc2, _ = invoke_cli(
        ["say", "--mic-quiet-gap", bad_gap, "hello"],
        env={"TTS_AXI_ENDPOINT": "http://127.0.0.1:8083"},
        home=tmp_path,
    )
    assert code2 == 2
    assert isinstance(doc2, dict)


def test_mic_courtesy_conflicting_flags_and_invalid_env_or_config(tmp_path: Path) -> None:
    for argv in (
        ["config", "--mic-courtesy", "--no-mic-courtesy"],
        ["say", "--mic-courtesy", "--no-mic-courtesy", "hello"],
    ):
        code, doc, _ = invoke_cli(argv, home=tmp_path)
        assert code == 2
        assert isinstance(doc, dict)
        assert "cannot combine" in doc["error"].lower()

    code_env_bool, doc_env_bool, _ = invoke_cli(
        ["config"],
        env={"TTS_AXI_MIC_COURTESY": "maybe"},
        home=tmp_path,
    )
    assert code_env_bool == 1
    assert isinstance(doc_env_bool, dict)

    code_env_gap, doc_env_gap, _ = invoke_cli(
        ["config"],
        env={"TTS_AXI_MIC_QUIET_GAP": "nan"},
        home=tmp_path,
    )
    assert code_env_gap == 1
    assert isinstance(doc_env_gap, dict)

    cfg_dir = tmp_path / ".config" / "tts-axi"
    cfg_dir.mkdir(parents=True)
    cfg_file = cfg_dir / "config.json"
    cfg_file.write_text('{"mic_courtesy": "maybe"}\n', encoding="utf-8")
    code_cfg_bool, doc_cfg_bool, _ = invoke_cli(["config"], home=tmp_path)
    assert code_cfg_bool == 1
    assert isinstance(doc_cfg_bool, dict)

    cfg_file.write_text('{"mic_quiet_gap": "inf"}\n', encoding="utf-8")
    code_cfg_gap, doc_cfg_gap, _ = invoke_cli(["config"], home=tmp_path)
    assert code_cfg_gap == 1
    assert isinstance(doc_cfg_gap, dict)


@pytest.mark.parametrize("raw", ["1", "0", "yes", "no", "on", "off"])
def test_mic_courtesy_rejects_undocumented_boolean_aliases(tmp_path: Path, raw: str) -> None:
    code, doc, _ = invoke_cli(
        ["config"],
        env={"TTS_AXI_MIC_COURTESY": raw},
        home=tmp_path,
    )
    assert code == 1
    assert isinstance(doc, dict)
    assert "Invalid mic courtesy value" in doc["error"]
    assert any("true or false" in line for line in doc["help"])


def test_mic_courtesy_boolean_contract_is_case_insensitive(tmp_path: Path) -> None:
    cfg_true = resolve_config({"TTS_AXI_MIC_COURTESY": "TRUE"}, home=tmp_path)
    assert cfg_true.mic_courtesy is True
    cfg_false = resolve_config({"TTS_AXI_MIC_COURTESY": "False"}, home=tmp_path)
    assert cfg_false.mic_courtesy is False
