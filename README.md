# tts-axi

[![PyPI](https://img.shields.io/pypi/v/tts-axi)](https://pypi.org/project/tts-axi/) [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Agent-ergonomic (AXI) CLI for streaming text-to-speech via any OpenAI-compatible `POST /v1/audio/speech` server.

`tts-axi` streams audio directly to your local speakers as soon as the first chunk arrives (zero external binaries required on macOS via native CoreAudio, with `pw-play`, `paplay`, `aplay`, `ffplay`, and `sox` support on Linux/macOS), or writes audio to a file. It emits compact [TOON](https://toonformat.dev/) output on stdout, redacts API keys everywhere, and translates network, server, and audio device failures into actionable errors.

Agents load the bundled skill at `.agents/skills/tts-axi/SKILL.md` when a task calls for speaking text aloud or saving audio. Bare `tts-axi` starts with its `bin` path and one-line `description`, then local readiness and next steps, without a network request. For session-start readiness, opt in to the Claude Code, Codex, or OpenCode integration.

## Install

Install with `uv` or `pipx` (Python 3.11+ required). Stable releases are published to [PyPI](https://pypi.org/project/tts-axi/):

```sh
uv tool install tts-axi
```

or with `pipx`:

```sh
pipx install tts-axi
```

Or install the pinned `v0.1.2` release directly from GitHub:

```sh
uv tool install 'git+https://github.com/ddbaron/tts-axi@v0.1.2'
```

or with `pipx`:

```sh
pipx install 'git+https://github.com/ddbaron/tts-axi@v0.1.2'
```

Install the agent skill (optional):

```sh
npx skills add https://github.com/ddbaron/tts-axi/tree/v0.1.2/.agents/skills/tts-axi --skill tts-axi
```

## Session-start readiness

Run from your project root to opt in for the current project. Add `--user` to use user-level settings.

```sh
tts-axi setup hooks --dry-run
tts-axi setup hooks
tts-axi setup hooks --status
tts-axi setup hooks --uninstall
```

The installer adds only the `tts-axi` integration: a `SessionStart` hook in Claude Code's `.claude/settings.json`, a `SessionStart` hook in Codex's `.codex/hooks.json`, and a managed plugin at OpenCode's `.opencode/plugins/tts-axi.js`. With `--user`, the same files live under `~/.claude`, `~/.codex`, and OpenCode's config directory: `OPENCODE_CONFIG_DIR`, else `$XDG_CONFIG_HOME/opencode`, else `~/.config/opencode`. `CLAUDE_CONFIG_DIR` and `CODEX_HOME` override the Claude Code and Codex locations. Run the install command again to repair a moved executable or a stale plugin. An unchanged install reports `changed: false`. An unmanaged file at the OpenCode plugin path is reported as `conflict` by `--status`, refused by install, and left untouched by `--uninstall`. In Codex, review and trust the new or repaired definition through `/hooks`. Current Codex enables hooks by default. If you disabled hooks, enable `[features].hooks` in Codex first. Restart OpenCode after an install or repair so it loads the plugin. With `--user`, symlinked configuration files and directories are followed and updated in place, so dotfile-managed configs work. Project-scope setup refuses a symlinked target and leaves it untouched.

`tts-axi context` is the command run at session start. It emits one compact TOON block with configuration status, endpoint origin, voice, local player availability, and readiness. With an endpoint configured, it probes server reachability with a two-second budget and exits `0` even if the server is unavailable. The probe never synthesizes speech or plays audio.

## Quick Start

### 1. Point `tts-axi` at your TTS server

`tts-axi` works with any OpenAI-compatible `/v1/audio/speech` server (such as self-hosted `breeze-server`, Kokoro-FastAPI, NeMo-Speech, or OpenAI's API). No default server is hardcoded.

Save your server endpoint, voice, and model to `~/.config/tts-axi/config.json` (created atomically with `0600` permissions inside a `0700` directory):

```sh
tts-axi config \
  --endpoint http://127.0.0.1:8083 \
  --voice alloy \
  --model tts-1
```

Typical voices depend on the server: `alloy` for OpenAI-compatible endpoints, `af_heart` for Kokoro, or `narrator` for Breeze.

If your server requires a Bearer API key, pipe it via stdin so it stays out of shell history and process listings:

```sh
read -r -s KEY; printf '%s' "$KEY" | tts-axi config --api-key-stdin; unset KEY
```

Verify configuration, local playback readiness, and server reachability without synthesizing audio:

```sh
tts-axi doctor
```

### 2. Speak text

```sh
# Speak an argument (streams 24 kHz 16-bit mono PCM as soon as first audio arrives)
tts-axi say "Build finished and all checks are green."

# Speak from stdin
echo "Deployment complete." | tts-axi say

# Customize voice, speed, or delivery instructions (when supported by your server)
tts-axi say \
  --voice alloy \
  --speed 1.1 \
  --instructions "Speak calmly and clearly." \
  "All 42 unit tests passed."

# Write audio to a file instead of playing locally (format inferred from extension)
tts-axi say --output summary.mp3 "Saved for later playback."
tts-axi say --output summary.wav "Saved as WAV."
```

## Configuration

Precedence per field: **CLI flags > environment variables > `~/.config/tts-axi/config.json` > defaults**.

### Environment variables

- `TTS_AXI_ENDPOINT` - Base URL of an OpenAI-compatible TTS server (e.g. `http://127.0.0.1:8083`, `http://tts.example.local:8083/v1`, or `https://api.openai.com/v1`). Trailing `/v1` or `/v1/audio/speech` suffixes are normalized automatically.
- `TTS_AXI_VOICE` - Default voice name (default: `alloy`).
- `TTS_AXI_MODEL` - Default model name (default: `tts-1`).
- `TTS_AXI_API_KEY` - Optional Bearer API key sent to the configured endpoint.
- `OPENAI_API_KEY` - Used automatically **only** when the endpoint host is `api.openai.com` (never sent to self-hosted endpoints).
- `TTS_AXI_PLAYER` - Audio player backend override (`auto`, `coreaudio`, `ffplay`, `sox`, `pw-play`, `paplay`, `aplay`, `afplay`).
- `TTS_AXI_MIC_COURTESY` - Enable or disable microphone courtesy (`true`/`false`, default: `true`).
- `TTS_AXI_MIC_QUIET_GAP` - Seconds of quiet after microphone activity stops before speaking (non-negative float, default: `1.5`).
- `TTS_AXI_CONFIG` - Override config file path (default: `$XDG_CONFIG_HOME/tts-axi/config.json` or `~/.config/tts-axi/config.json`).

API keys are never printed in stdout, stderr, errors, or `doctor` output.

## Microphone Courtesy

To avoid talking over dictation or calls, `tts-axi` enables **microphone courtesy** by default for local playback:

- **Before speaking:** If any application is actively capturing audio from a microphone, `tts-axi` holds playback until capture stops and remains quiet for the configured quiet gap (default `1.5` seconds).
- **While speaking:** `tts-axi` keeps monitoring and stops playback immediately if a microphone becomes active, exiting `0` with `interrupted_by_mic: true`.
- **Detection:** On macOS, `tts-axi` reads the system CoreAudio HAL input-process state (`kAudioHardwarePropertyProcessObjectList` / `kAudioProcessPropertyIsRunningInput`), so it works with any dictation or conferencing app without app-specific hooks.
- **Fallback & file output:** On non-macOS platforms, or if microphone detection is unavailable or fails, `tts-axi` fails open and speaks normally. Writing to a file (`--output PATH`) never waits for or monitors the microphone.

```sh
# Speak immediately without waiting for or yielding to the microphone
tts-axi say --no-mic-courtesy "Urgent alert."

# Use a 2-second quiet gap after dictation ends
tts-axi say --mic-quiet-gap 2.0 "Build finished."

# Persist microphone courtesy settings in ~/.config/tts-axi/config.json
tts-axi config --mic-quiet-gap 2.0
tts-axi config --no-mic-courtesy
```

## Local Audio Playback

- **macOS:** Uses built-in **CoreAudio** (`AudioToolbox.framework` `AudioQueue`) for zero-dependency low-latency PCM streaming, falling back to `ffplay` or `sox` (`play`). Non-PCM formats (`mp3`, `wav`, etc.) stream via `ffplay`/`sox` or play via built-in `afplay`.
- **Linux:** For default PCM playback, auto-detects standard streaming players in order: `pw-play` (PipeWire), `paplay` (PulseAudio), `aplay` (ALSA), `ffplay` (FFmpeg), and `play` (SoX). Non-PCM formats prefer `ffplay`/`sox`, then `pw-play`/`paplay`.
- Use `--output PATH` on headless machines without an audio device.

## Output and Exit Codes

- **stdout:** Compact TOON document (or bare version string for `--version`, `-v`, `-V`). `say` reports `ok`, `mode`, `endpoint`, `model`, `voice`, `format`, `chars`, `bytes`, `ttfa_ms` (time to first audio byte), and `total_ms` (plus `waited_for_mic_ms` when it waited for the mic, and `interrupted_by_mic: true` when playback yielded to the mic).
- **stderr:** Empty on normal operation.
- **Next steps:** Responses with follow-up commands include a `help` array, including errors.
- **Diagnostics:** `doctor` reports `problem_count` (including `0`), `problems[]`, detected `players[]`, `mic_courtesy`, `mic_quiet_gap`, `mic_detection_supported`, and `server_reachable`. `context` reports only the endpoint origin; `config`, `doctor`, `say`, and bare `tts-axi` report the configured endpoint URL.
- **Exit codes:** `0` success, `1` configuration/network/server/playback failure, `2` usage error (including invalid flag values) or empty input.

## Development

```sh
uv venv .venv
uv pip install --python .venv/bin/python -r requirements-dev.txt -e .
.venv/bin/pytest -q
.venv/bin/ruff check .
.venv/bin/ruff format --check .
.venv/bin/python scripts/check_line_counts.py
.venv/bin/python -m build
.venv/bin/twine check dist/*
```

## License

MIT - see [LICENSE](LICENSE).
