---
name: tts-axi
description: "Speak text aloud on the local machine or save synthesized audio via any OpenAI-compatible /v1/audio/speech endpoint with compact TOON output."
---

# tts-axi

Use `tts-axi` from the shell when a task calls for speaking text aloud on the local machine or saving text-to-speech audio to a file.

## Readiness

If the session includes a `tts-axi context` block, read its `ready` field before speaking. When needed, run `tts-axi context` for a fresh two-second reachability check. The optional `tts-axi setup hooks` command enables this context in Claude Code, Codex, and OpenCode. Set up hooks only on explicit request.

```sh
tts-axi --version
tts-axi
tts-axi doctor
```

- `tts-axi` (no arguments) prints local configuration status and detected audio players without a network call.
- `tts-axi context` emits one compact TOON readiness block (configuration, endpoint origin, voice, local player availability, and a two-second server reachability check) without synthesizing audio and always exits `0`.
- `tts-axi doctor` checks config, permissions, local audio players, and endpoint reachability without generating audio. Use `--offline` to skip the network probe.
- Configuration lives in `~/.config/tts-axi/config.json` (mode `0600`) or `TTS_AXI_*` environment variables. Never print or pass API keys in chat or logs.

## Speak text

```sh
tts-axi say "Build finished and all checks are green."
printf '%s\n' "Deployment complete." | tts-axi say
tts-axi say --voice alloy --speed 1.1 "Tests passed."
tts-axi say --instructions "Speak calmly and clearly." "Summary ready."
tts-axi say --output summary.mp3 "Saved for later playback."
```

- Pass text as a single positional argument, via `--text TEXT`, or via stdin (when piped or with `-`).
- Typical voices depend on the server: `alloy` for OpenAI-compatible endpoints (default), `af_heart` for Kokoro, or `narrator` for Breeze.
- Audio streams as soon as the first chunk arrives (`pcm` 24 kHz 16-bit mono by default for local playback).
- Use `--output PATH` to write audio to a file instead of playing locally (format is inferred from extension unless `--format` is set).

## Output and errors

All command output is one TOON document on stdout; `say` includes `ttfa_ms` and `total_ms`. Bare `--version`, `-v`, and `-V` print a single version line.

Exit codes: `0` success, `1` configuration/network/server/playback failure, `2` invalid command usage (including invalid flag values) or empty input. Errors contain an `error` message and a `help` array of corrective commands on stdout. `context` shows only the endpoint origin; `config`, `doctor`, and `say` show the configured endpoint URL. API keys are always redacted.
