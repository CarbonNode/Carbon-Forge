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
- **Fast:** work starts 96 ms into a pause and is thrown away if he goes on (`turns.py`). A run-on is let go at the end of
  each sentence he has moved past. OmniVoice's passes are recorded once and replayed (`replay.py`), twice as fast.
- **Measured** on laybackrig, 2026-12-30, with another voice server on the card: hearing 0.13 to 0.28 s, translating 0.2 to
  0.45 s, speaking 0.37 s, so about a second after he pauses, and 1.7 s after a sentence he runs straight on from (3.0 s when it
  looked for a finished sentence every 960 ms; every 320 ms is erratic, 1.8 to 2.4 s). First press 10.5 s with no file in memory. 9.7 GB of graphics
  memory while on. `TRANSLATE_STEPS` 16 is 0.12 s faster and garbled 5 of 92 lines; 24 garbled none.
- **Tried and dropped:** a hand-written recognition loop (same words, 5% faster); Hy-MT3-1.8B (half the time, weaker
  slang; `TRANSLATE_MT_FILE` still takes it); weights on the Windows drive (loading took 30 s, not 10).
- **Shared-GPU auto-fit:** `download.py` pins both `Hy-MT3-7B-Q4_K_M.gguf` and `Hy-MT3-1.8B-Q8_0.gguf`. When laybackrig's 4090 has ≥10.5 GB free, it runs `Hy-MT3-7B` on GPU (`full-gpu`, ~9.7 GB). When a game test shares the card (7.5–10.5 GB free), it automatically switches to `Hy-MT3-1.8B` on GPU (`compact-gpu`, ~6.6 GB, faster MT), and down to 5.5–7.5 GB free it keeps `ASR + TTS` on GPU (~4.7 GB) with `Hy-MT3-1.8B` on CPU (`compact-cpu`).
- **Who may use it:** a token the Cortex gateway signs with `FORGE_TOKEN`. One person at a time.
- **Voice samples:** the last good sample per person, `D:\Forge\translate-voices\<user id>.pt`. It never leaves that PC.

Deploy: push to main, then Conduit `deploy { project: "carbon-forge", env: "prod-translate", ref: "<sha>" }`.
Tests: `python -m pytest tests/test_translate.py -q` (no model).
