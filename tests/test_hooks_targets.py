"""Test setup target path resolution for scopes, symlinks, and app config dirs."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from .conftest import _hook_environment, _setup, decode_toon


@pytest.mark.skipif(os.name != "posix", reason="symlink behavior is POSIX-specific")
def test_setup_follows_symlinked_user_config(tmp_path: Path) -> None:
    project, home, env, executable = _hook_environment(tmp_path)
    dotfiles = tmp_path / "dotfiles"
    dotfiles.mkdir()

    claude_settings = dotfiles / "claude-settings.json"
    claude_settings.write_text("{}", encoding="utf-8")
    (home / ".claude").mkdir()
    (home / ".claude" / "settings.json").symlink_to(claude_settings)
    codex_dir = dotfiles / "codex"
    codex_dir.mkdir()
    (home / ".codex").symlink_to(codex_dir, target_is_directory=True)
    opencode_dir = dotfiles / "opencode"
    opencode_dir.mkdir()
    (home / ".config").mkdir()
    (home / ".config" / "opencode").symlink_to(opencode_dir, target_is_directory=True)

    installed = decode_toon(_setup(executable, project, env, "--user").stdout)
    assert installed["claude_code"] == installed["codex"] == installed["opencode"] == "installed"
    assert (home / ".claude" / "settings.json").is_symlink()
    assert (home / ".codex").is_symlink()
    assert (home / ".config" / "opencode").is_symlink()
    assert json.loads(claude_settings.read_text(encoding="utf-8"))["hooks"]["SessionStart"]
    assert (codex_dir / "hooks.json").is_file()
    assert (opencode_dir / "plugins" / "tts-axi.js").is_file()

    state = decode_toon(_setup(executable, project, env, "--user", "--status").stdout)
    assert state["claude_code"] == state["codex"] == state["opencode"] == "installed"

    removed = decode_toon(_setup(executable, project, env, "--user", "--uninstall").stdout)
    assert removed["claude_code"] == removed["codex"] == removed["opencode"] == "missing"
    assert (home / ".claude" / "settings.json").is_symlink()
    assert (home / ".codex").is_symlink()
    assert (home / ".config" / "opencode").is_symlink()
    assert not (opencode_dir / "plugins" / "tts-axi.js").exists()


@pytest.mark.skipif(os.name != "posix", reason="symlink behavior is POSIX-specific")
def test_project_setup_refuses_symlinked_settings_file(tmp_path: Path) -> None:
    project, home, env, executable = _hook_environment(tmp_path)
    user_settings = home / ".claude" / "settings.json"
    user_settings.parent.mkdir()
    user_settings.write_text("{}", encoding="utf-8")
    project_settings = project / ".claude" / "settings.json"
    project_settings.parent.mkdir()
    project_settings.symlink_to(user_settings)

    installed = _setup(executable, project, env, check=False)
    assert installed.returncode == 1
    doc = decode_toon(installed.stdout)
    assert doc["changed"] is True
    assert doc["claude_code"] == "failed"
    assert doc["codex"] == doc["opencode"] == "installed"
    assert doc["errors"][0]["target"] == "claude_code"
    assert "symbolic link" in doc["errors"][0]["error"]
    assert user_settings.read_text(encoding="utf-8") == "{}"
    assert project_settings.is_symlink()

    inspected = _setup(executable, project, env, "--status", check=False)
    assert inspected.returncode == 1
    status = decode_toon(inspected.stdout)
    assert status["claude_code"] == "failed"
    assert status["codex"] == status["opencode"] == "installed"

    removed = _setup(executable, project, env, "--uninstall", check=False)
    assert removed.returncode == 1
    uninstalled = decode_toon(removed.stdout)
    assert uninstalled["claude_code"] == "failed"
    assert uninstalled["codex"] == uninstalled["opencode"] == "missing"
    assert user_settings.read_text(encoding="utf-8") == "{}"
    assert project_settings.is_symlink()


@pytest.mark.skipif(os.name != "posix", reason="symlink behavior is POSIX-specific")
def test_project_setup_refuses_symlinked_config_directory(tmp_path: Path) -> None:
    project, home, env, executable = _hook_environment(tmp_path)
    external = home / "opencode"
    external.mkdir()
    (project / ".opencode").symlink_to(external, target_is_directory=True)

    installed = _setup(executable, project, env, check=False)
    assert installed.returncode == 1
    doc = decode_toon(installed.stdout)
    assert doc["opencode"] == "failed"
    assert doc["claude_code"] == doc["codex"] == "installed"
    assert doc["errors"][0]["target"] == "opencode"
    assert not (external / "plugins").exists()
    assert (project / ".opencode").is_symlink()

    removed = _setup(executable, project, env, "--uninstall", check=False)
    assert removed.returncode == 1
    uninstalled = decode_toon(removed.stdout)
    assert uninstalled["opencode"] == "failed"
    assert uninstalled["claude_code"] == uninstalled["codex"] == "missing"
    assert not (external / "plugins").exists()
    assert (project / ".opencode").is_symlink()


def test_opencode_user_scope_honors_opencode_config_dir(tmp_path: Path) -> None:
    project, home, env, executable = _hook_environment(tmp_path)
    xdg = home / "xdg"
    custom = tmp_path / "custom-opencode"
    xdg_env = {**env, "XDG_CONFIG_HOME": str(xdg)}
    custom_env = {**xdg_env, "OPENCODE_CONFIG_DIR": str(custom)}

    xdg_install = decode_toon(_setup(executable, project, xdg_env, "--user").stdout)
    assert xdg_install["opencode"] == "installed"
    xdg_plugin = xdg / "opencode" / "plugins" / "tts-axi.js"
    assert xdg_plugin.is_file()
    assert not (home / ".config" / "opencode" / "plugins" / "tts-axi.js").exists()

    xdg_status = decode_toon(_setup(executable, project, xdg_env, "--user", "--status").stdout)
    assert xdg_status["opencode"] == "installed"

    custom_install = decode_toon(_setup(executable, project, custom_env, "--user").stdout)
    assert custom_install["opencode"] == "installed"
    custom_plugin = custom / "plugins" / "tts-axi.js"
    assert custom_plugin.is_file()
    assert xdg_plugin.is_file()

    custom_removed = decode_toon(
        _setup(executable, project, custom_env, "--user", "--uninstall").stdout
    )
    assert custom_removed["opencode"] == "missing"
    assert not custom_plugin.exists()
    assert xdg_plugin.is_file()

    xdg_removed = decode_toon(_setup(executable, project, xdg_env, "--user", "--uninstall").stdout)
    assert xdg_removed["opencode"] == "missing"
    assert not xdg_plugin.exists()
