# Live translation worker

Speech in English goes in over a WebSocket; the same words come out in one of 73 languages, in the speaker's own voice.
Free and local. Cortex Desktop's Translate tab (Shift + backtick popout) uses it. The whole feature's start-here page is
Carbon Cortex `docs/architecture/popout-live-translate.md`; this page is the worker only.

| Part | Model (all Apache-2.0, pinned in `translate_service/download.py`) |
|---|---|
| Hearing | `CohereLabs/cohere-transcribe-2.0-nano`, without ums and repeats |
| Translating | `tencent/Hy-MT3-7B` Q4 on llama.cpp |
| Speaking | `k2-fsa/OmniVoice`, cloning the line he just said, so his tone comes too |

- **The GPU is empty until somebody translates.** The process starts with no model. The first line loads them; 45 s after
  the last line closes the process ends itself and Docker starts the light one again (`server.py`).
- **Fast:** work starts 160 ms into a pause and is thrown away if he goes on (`turns.py`). A run-on is let go at the end of
  each sentence he has moved past.
- **Who may use it:** a token the Cortex gateway signs with `FORGE_TOKEN`. One person at a time.
- **Voice samples:** the last good sample per person, `D:\Forge\translate-voices\<user id>.pt`. It never leaves that PC.

Deploy: push to main, then Conduit `deploy { project: "carbon-forge", env: "prod-translate", ref: "<sha>" }`.
Tests: `python -m pytest tests/test_translate.py -q` (no model).
