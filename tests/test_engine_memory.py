"""Model memory in the cut-out engine: no ONNX memory arena, one heavy model loaded, and one
heavy run at a time. Forge was killed at its container memory cap in the middle of a
remove_background call on 2026-11-03 (BiRefNet Lite held 7.8 GB after one run, 12.4 GB after
two). No model downloads: new_session and the pipeline are stubbed."""
import asyncio
import time

from backend import processing
from backend.processing import PipelineOptions
from forge_mcp import engine


def test_sessions_open_without_the_cpu_memory_arena():
    assert processing.session_options().enable_cpu_mem_arena is False


def test_only_one_heavy_model_stays_loaded(monkeypatch):
    made = []

    def fake_new_session(model_id, sess_opts=None):
        made.append((model_id, sess_opts))
        return object()

    monkeypatch.setattr(processing, "new_session", fake_new_session)
    monkeypatch.setattr(processing, "sessions", {})

    processing.get_session("u2net")
    processing.get_session("birefnet-general-lite")
    processing.get_session("birefnet-general")
    assert sorted(processing.sessions) == ["birefnet-general", "u2net"]

    processing.get_session("isnet-general-use")  # a light model unloads nothing
    assert sorted(processing.sessions) == ["birefnet-general", "isnet-general-use", "u2net"]

    assert all(opts is not None and opts.enable_cpu_mem_arena is False for _, opts in made)


def test_heavy_runs_never_overlap_but_a_light_run_can(monkeypatch):
    running, peaks = set(), []

    def fake_run(data, opts):
        running.add((opts.model, data))
        peaks.append(sum(1 for m, _ in running if processing.is_heavy_model(m)))
        time.sleep(0.05)
        running.discard((opts.model, data))
        return data

    monkeypatch.setattr(engine, "_ensure_session", lambda model_id: None)
    monkeypatch.setattr(processing, "run_pipeline", fake_run)

    async def go():
        engine._heavy_gate = asyncio.Semaphore(1)
        engine._cpu_gate = asyncio.Semaphore(2)
        heavy = PipelineOptions(model="birefnet-general-lite")
        light = PipelineOptions(model="u2net")
        t0 = time.monotonic()
        await asyncio.gather(engine.run_pipeline(b"a", heavy), engine.run_pipeline(b"b", heavy),
                             engine.run_pipeline(b"c", light))
        return time.monotonic() - t0

    elapsed = asyncio.run(go())
    assert max(peaks) == 1           # never two BiRefNet runs at once
    assert elapsed < 0.14            # the light run shared a slot with a heavy one (2 x 0.05 s total)


def test_skip_bg_never_waits_on_the_heavy_gate():
    assert not isinstance(engine._model_gate(PipelineOptions(model="birefnet-general", skip_bg=True)),
                          asyncio.Semaphore)
