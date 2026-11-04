"""Async bridge to backend.processing. CPU-heavy work runs in threads behind a
small semaphore so concurrent MCP calls can't thrash the box."""
import asyncio
import contextlib
import os
import threading

from backend import pixel_art, processing
from backend.processing import PipelineOptions, AVAILABLE_MODELS, DEFAULT_MODEL  # noqa: F401 (re-export)

_cpu_gate = asyncio.Semaphore(2)
# One heavy (BiRefNet) cut-out at a time. Each needs ~6 GB at its peak, so two in the two
# _cpu_gate slots would not fit in the container's memory cap (docker-compose.yml). Taken
# BEFORE _cpu_gate, so a waiting heavy call does not hold a slot a light call could use.
_heavy_gate = asyncio.Semaphore(1)
_load_lock = threading.Lock()


def _ensure_session(model_id: str):
    with _load_lock:  # rembg new_session is not safe to race
        processing.get_session(model_id)


def _model_gate(opts: PipelineOptions):
    if not opts.skip_bg and processing.is_heavy_model(opts.model):
        return _heavy_gate
    return contextlib.nullcontext()


async def preload_default_model():
    await asyncio.to_thread(_ensure_session, DEFAULT_MODEL)
    print("MODEL_READY", flush=True)


async def run_pipeline(data: bytes, opts: PipelineOptions) -> bytes:
    async with _model_gate(opts), _cpu_gate:
        await asyncio.to_thread(_ensure_session, opts.model)
        return await asyncio.to_thread(processing.run_pipeline, data, opts)


async def run_split_pipeline(data: bytes, opts: PipelineOptions, min_area: int) -> list:
    async with _model_gate(opts), _cpu_gate:
        await asyncio.to_thread(_ensure_session, opts.model)
        return await asyncio.to_thread(processing.run_split_pipeline, data, opts, min_area)


async def split_only(data: bytes, min_area: int) -> list:
    async with _cpu_gate:
        return await asyncio.to_thread(processing.split_sprites, data, min_area)


async def pixel_refine(data: bytes, **kwargs) -> tuple:
    """PixelRefiner pipeline (backend.pixel_art) — pure NumPy, no model load."""
    async with _cpu_gate:
        return await asyncio.to_thread(
            lambda: pixel_art.refine_pixel_art(data, **kwargs))


def status() -> dict:
    return {
        "loaded_models": sorted(processing.sessions.keys()),
        "lama_model_present": os.path.exists(processing.LAMA_MODEL_PATH),
        "lama_loaded": processing.lama_session is not None,
    }
