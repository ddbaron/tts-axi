"""Offline tests for `tts-axi doctor`."""

from __future__ import annotations

import os
from pathlib import Path

from tests.conftest import FakeMicProbe, FakeTTSServer, invoke_cli


def test_doctor_healthy_online(fake_tts: FakeTTSServer, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(
        "tts_axi.player.detect_available_players",
        lambda **_kwargs: ["ffplay"],
    )
    code, doc, _ = invoke_cli(
        ["doctor"],
        env={"TTS_AXI_ENDPOINT": fake_tts.url},
        home=tmp_path,
    )
    assert code == 0
    assert isinstance(doc, dict)
    assert doc["ok"] is True
    assert doc["problem_count"] == 0
    assert doc["server_reachable"] is True


def test_doctor_falls_back_to_v1_models(
    fake_tts: FakeTTSServer, tmp_path: Path, monkeypatch
) -> None:
    fake_tts.state.health_status = 404
    fake_tts.state.models_status = 200
    monkeypatch.setattr(
        "tts_axi.player.detect_available_players",
        lambda **_kwargs: ["ffplay"],
    )
    code, doc, _ = invoke_cli(
        ["doctor"],
        env={"TTS_AXI_ENDPOINT": fake_tts.url},
        home=tmp_path,
    )
    assert code == 0
    assert isinstance(doc, dict)
    assert doc["server_reachable"] is True
    assert "/v1/models" in str(doc["server_detail"])


def test_doctor_offline_skips_network(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(
        "tts_axi.player.detect_available_players",
        lambda **_kwargs: ["ffplay"],
    )
    code, doc, _ = invoke_cli(
        ["doctor", "--offline"],
        env={"TTS_AXI_ENDPOINT": "http://127.0.0.1:1"},
        home=tmp_path,
    )
    assert code == 0
    assert isinstance(doc, dict)
    assert doc["offline"] is True
    assert doc["server_reachable"] is None
    assert doc["problem_count"] == 0


def test_doctor_reports_unavailable_configured_player(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(
        "tts_axi.player.detect_available_players",
        lambda **_kwargs: ["coreaudio"],
    )
    monkeypatch.setattr("tts_axi.player.shutil.which", lambda _name: None)
    code, doc, _ = invoke_cli(
        ["doctor", "--offline"],
        env={
            "TTS_AXI_ENDPOINT": "http://127.0.0.1:8083",
            "TTS_AXI_PLAYER": "ffplay",
        },
        home=tmp_path,
    )
    assert code == 1
    assert isinstance(doc, dict)
    assert doc["ok"] is False
    assert doc["player"] == "ffplay"
    assert any("ffplay" in problem for problem in doc["problems"])


def test_doctor_reports_format_incompatible_configured_player(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(
        "tts_axi.player.detect_available_players",
        lambda **_kwargs: ["coreaudio"],
    )
    code, doc, _ = invoke_cli(
        ["doctor", "--offline"],
        env={
            "TTS_AXI_ENDPOINT": "http://127.0.0.1:8083",
            "TTS_AXI_PLAYER": "afplay",
        },
        home=tmp_path,
    )
    assert code == 1
    assert isinstance(doc, dict)
    assert doc["ok"] is False
    assert any("afplay" in problem and "pcm" in problem for problem in doc["problems"])
    assert not any("--format pcm" in line for line in doc["help"])
    assert any("wav" in line for line in doc["help"])


def test_doctor_accepts_available_configured_player(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(
        "tts_axi.player.detect_available_players",
        lambda **_kwargs: ["coreaudio"],
    )
    monkeypatch.setattr(
        "tts_axi.player.shutil.which",
        lambda name: f"/usr/bin/{name}",
    )
    code, doc, _ = invoke_cli(
        ["doctor", "--offline"],
        env={
            "TTS_AXI_ENDPOINT": "http://127.0.0.1:8083",
            "TTS_AXI_PLAYER": "ffplay",
        },
        home=tmp_path,
    )
    assert code == 0
    assert isinstance(doc, dict)
    assert doc["ok"] is True
    assert doc["player"] == "ffplay"


def test_doctor_unreachable_help_preserves_endpoint_base_path(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(
        "tts_axi.player.detect_available_players",
        lambda **_kwargs: ["ffplay"],
    )
    endpoint = "http://127.0.0.1:1/tts"
    code, doc, _ = invoke_cli(
        ["doctor"],
        env={"TTS_AXI_ENDPOINT": endpoint},
        home=tmp_path,
    )
    assert code == 1
    assert isinstance(doc, dict)
    assert any(endpoint in line for line in doc["help"])


def test_doctor_auth_failure_help_suggests_api_key(
    fake_tts: FakeTTSServer, tmp_path: Path, monkeypatch
) -> None:
    fake_tts.state.required_bearer = "expected-key"
    monkeypatch.setattr(
        "tts_axi.player.detect_available_players",
        lambda **_kwargs: ["ffplay"],
    )
    code, doc, _ = invoke_cli(
        ["doctor"],
        env={"TTS_AXI_ENDPOINT": fake_tts.url},
        home=tmp_path,
    )
    assert code == 1
    assert isinstance(doc, dict)
    assert any("authentication required" in problem for problem in doc["problems"])
    help_text = " ".join(str(line) for line in doc["help"])
    assert "api-key-stdin" in help_text
    assert "TTS_AXI_API_KEY" in help_text
    assert "Verify your TTS service" not in help_text


def test_doctor_reports_problems(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(
        "tts_axi.player.detect_available_players",
        lambda **_kwargs: [],
    )
    cfg_dir = tmp_path / ".config" / "tts-axi"
    cfg_dir.mkdir(parents=True)
    cfg_file = cfg_dir / "config.json"
    cfg_file.write_text('{"voice": "narrator"}\n', encoding="utf-8")
    if os.name == "posix":
        os.chmod(cfg_file, 0o644)

    code, doc, _ = invoke_cli(["doctor", "--offline"], home=tmp_path)
    assert code == 1
    assert isinstance(doc, dict)
    assert doc["ok"] is False
    assert doc["problem_count"] >= 2


def test_doctor_reports_mic_courtesy_and_detection_support(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(
        "tts_axi.player.detect_available_players",
        lambda **_kwargs: ["ffplay"],
    )
    code, doc, _ = invoke_cli(
        ["doctor", "--offline"],
        env={"TTS_AXI_ENDPOINT": "http://127.0.0.1:8083"},
        home=tmp_path,
        mic_probe=FakeMicProbe(supported=True),
    )
    assert code == 0
    assert isinstance(doc, dict)
    assert doc["ok"] is True
    assert doc["mic_courtesy"] is True
    assert doc["mic_quiet_gap"] == 1.5
    assert doc["mic_detection_supported"] is True

    code2, doc2, _ = invoke_cli(
        ["doctor", "--offline"],
        env={"TTS_AXI_ENDPOINT": "http://127.0.0.1:8083"},
        home=tmp_path,
        mic_probe=FakeMicProbe(supported=False),
    )
    assert code2 == 0
    assert isinstance(doc2, dict)
    assert doc2["ok"] is True
    assert doc2["problem_count"] == 0
    assert doc2["mic_detection_supported"] is False
