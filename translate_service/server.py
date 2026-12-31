"""Live translation for Cortex Desktop: English speech in over a WebSocket, the same words out in another language and in
the speaker's own voice. Free and local.

The GPU is used only while somebody is translating. This process starts with no model and no CUDA. The first line loads
them; LINGER_S after the last line closes the process exits, which is the one sure way to give back every byte of GPU
memory, and Docker starts the light one again.

A line: `GET /translate?access_token=<token>` (the Cortex gateway mints it: src/assistant/translate.ts).
In:  binary, 16-bit mono 24 kHz, any size; or JSON {"ev":"lang","lang":"<code>"} to switch language live.
Out: {"ev":"loading"} · {"ev":"live"} · {"ev":"lang","lang"} · {"ev":"heard","text"} · {"ev":"said","text"} · {"ev":"trouble","why"}, and
     binary 16-bit mono 24 kHz, in order, to play one after the other.
"""
import asyncio
import base64
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
import hashlib
import hmac
import json
import os
from pathlib import Path
import re
import subprocess
import threading
import time

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
import numpy as np

from .languages import ACCENTS, LANGS
from .turns import FRAME_MS, Turns, cut

RATE = 24000
FRAME = RATE * FRAME_MS // 1000
MODELS = Path(os.environ.get("TRANSLATE_MODELS_DIR", "/models"))
DEVICE = os.environ.get("TRANSLATE_DEVICE", "cuda")
MT_FILE = os.environ.get("TRANSLATE_MT_FILE", "Hy-MT3-7B-Q4_K_M.gguf")
MT_SMALL_FILE = os.environ.get("TRANSLATE_MT_SMALL_FILE", "Hy-MT3-1.8B-Q8_0.gguf")
NEED_MB = int(os.environ.get("TRANSLATE_NEED_MB", "10500"))                   # 9.7 GB full 7B mode
NEED_COMPACT_GPU_MB = int(os.environ.get("TRANSLATE_NEED_COMPACT_GPU_MB", "7500"))  # ~6.5 GB 1.8B GPU mode
NEED_MIN_MB = int(os.environ.get("TRANSLATE_NEED_MIN_MB", "5500"))            # ~4.7 GB 1.8B CPU mode
LINGER_S = int(os.environ.get("TRANSLATE_LINGER_S", "300"))
VOICES = Path(os.environ.get("TRANSLATE_VOICES_DIR", "/voices"))


def pick_mt_plan(free_mb, has_small=True, device=DEVICE):
    """Choose the best MT model + GPU offload that fits free VRAM without starving a running game."""
    if device != "cuda":
        return MT_FILE, 0, "cpu"
    if free_mb is None or free_mb >= NEED_MB:
        return MT_FILE, 99, "full-gpu"
    if has_small and free_mb >= NEED_COMPACT_GPU_MB:
        return MT_SMALL_FILE, 99, "compact-gpu"
    if has_small:
        return MT_SMALL_FILE, 0, "compact-cpu"
    return MT_FILE, 0, "cpu-mt"


def _preimport():
    """Import heavy ML modules on CPU at container boot (0 MB GPU VRAM) to save 4-6 s on first press."""
    try:
        import torch  # noqa: F401
        import torchaudio  # noqa: F401
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor  # noqa: F401
        from omnivoice import OmniVoice, VoiceClonePrompt  # noqa: F401
        from silero_vad import load_silero_vad  # noqa: F401
    except Exception as e:
        print(f"preimport skipped: {type(e).__name__}: {e}", flush=True)


@asynccontextmanager
async def give_back(_app):
    gpu.submit(_preimport)
    async def watch():
        while True:
            await asyncio.sleep(5)
            if engine and line is None and idle_since and time.monotonic() - idle_since > LINGER_S:
                print("nobody is translating: giving the graphics card back", flush=True)
                os._exit(0)
    task = asyncio.create_task(watch())
    yield
    task.cancel()


app = FastAPI(title="forge-translate", docs_url=None, redoc_url=None, openapi_url=None, lifespan=give_back)
gpu = ThreadPoolExecutor(1, thread_name_prefix="gpu")
engine = None
loading = None
line = None              # the one open line; a newer one from the same person takes its place
idle_since = None


def open_token(token):
    """{sub, lang, exp} from the gateway's token, or None."""
    secret = os.environ.get("FORGE_TOKEN", "")
    try:
        body, mark = token.split(".")
        good = base64.urlsafe_b64encode(hmac.new(f"translate:{secret}".encode(), body.encode(), hashlib.sha256).digest()).rstrip(b"=").decode()
        said = json.loads(base64.urlsafe_b64decode(body + "=" * (-len(body) % 4)))
        if secret and hmac.compare_digest(mark, good) and said["exp"] > time.time() and said["lang"] in LANGS and re.fullmatch(r"[\w-]{1,80}", said["sub"]):
            return said
    except (ValueError, KeyError, TypeError):
        pass
    return None


def gpu_mem():
    """Return (free_mb, total_mb) on GPU 0, or None if nvidia-smi fails."""
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=memory.free,memory.total", "--format=csv,noheader,nounits", "--id=0"],
                           capture_output=True, text=True, timeout=5, check=True)
        free, total = (int(v) for v in r.stdout.split(","))
        return free, total
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def no_room():
    """Why this GPU cannot take the models now, in words for the person, or None."""
    mem = gpu_mem()
    if mem is None:
        return "its graphics card could not be checked"
    free, total = mem
    if free < NEED_MIN_MB:
        return f"its graphics card is in use ({(total - free) / 1024:.0f} of {total / 1024:.0f} GB taken, translating needs {NEED_MIN_MB / 1024:.1f})"
    return None


@app.get("/health")
async def health():
    mem = None if engine or loading else await asyncio.to_thread(gpu_mem)
    if engine or loading:
        why = None
    elif mem is None:
        why = "its graphics card could not be checked"
    elif mem[0] < NEED_MIN_MB:
        free, total = mem
        why = f"its graphics card is in use ({(total - free) / 1024:.0f} of {total / 1024:.0f} GB taken, translating needs {NEED_MIN_MB / 1024:.1f})"
    else:
        why = None
    mode = getattr(engine, "mt_mode", None)
    if mode is None and mem is not None and why is None:
        _, _, mode = pick_mt_plan(mem[0], has_small=(MODELS / "mt" / MT_SMALL_FILE).is_file())
    return {"ok": True, "ready": why is None, "reason": why, "loaded": engine is not None, "in_use": line is not None,
            "mode": mode, "languages": list(LANGS)}


async def ready_engine():
    global engine, loading
    if engine:
        return engine
    if not loading:
        def load():
            from .engine import Engine
            mem = gpu_mem()
            mt_file, ngl, mode = pick_mt_plan(mem[0] if mem else None, has_small=(MODELS / "mt" / MT_SMALL_FILE).is_file())
            return Engine(mt_file=mt_file, mt_ngl=ngl, mt_mode=mode)
        loading = asyncio.get_running_loop().run_in_executor(gpu, load)
    try:
        engine = await asyncio.shield(loading)
        return engine
    finally:
        if loading and loading.done():
            loading = None


class Line:
    """One person speaking. Audio comes in on the event loop; the models take their turns on the one GPU thread."""

    def __init__(self, ws, who, lang, eng, accent=""):
        from silero_vad import load_silero_vad
        import torch
        self.ws, self.who, self.lang, self.eng, self.torch = ws, who, lang, eng, torch
        self.accent = accent if accent in ACCENTS else ""
        self.vad = load_silero_vad(onnx=True)
        self.turns, self.rest = Turns(), np.zeros(0, np.float32)
        self.guess = None
        self.looking = False
        self.out = asyncio.Queue()
        self.recent = []              # (audio, words) of his last lines, until there is enough of them for a sample
        self.voice = None
        self.voice_at = 0.0
        kept = VOICES / f"{self.who}.pt"
        if kept.is_file():
            try:
                from omnivoice import VoiceClonePrompt
                self.voice = VoiceClonePrompt.load(str(kept))
                self.voice_at = time.monotonic()
            except Exception:
                self.voice = None

    def run(self, fn, *a):
        return asyncio.get_running_loop().run_in_executor(gpu, fn, *a)

    # ── on the GPU thread ──
    def sample(self, audio, text):
        """Reuse the cached voice prompt immediately (0 ms on the critical path); only encode synchronously when none exists yet."""
        if self.voice is not None:
            return self.voice
        if len(audio) >= self.eng.VOICE_MIN_S * RATE:
            self.voice = self.eng.voice(audio[-int(self.eng.VOICE_MAX_S * RATE):], text)
            self.voice_at = time.monotonic()
            if len(audio) >= 5 * RATE:
                self.keep_voice()
            return self.voice
        self.recent.append((audio, text))
        prompt = self.eng.voice(np.concatenate([a for a, _ in self.recent]), " ".join(t for _, t in self.recent))
        if sum(len(a) for a, _ in self.recent) >= self.eng.VOICE_MIN_S * RATE:
            self.voice = prompt
            self.voice_at = time.monotonic()
            self.keep_voice()
            self.recent.clear()
        return prompt

    def keep_voice(self):
        VOICES.mkdir(parents=True, exist_ok=True)
        self.voice.save(str(VOICES / f"{self.who}.pt"))

    def work(self, audio, text=None, off=None):
        """`off` is set when he went on talking after all: the rest of a guess would only be in the way."""
        lang, accent = self.lang, self.accent
        text = text if text is not None else self.eng.hear(audio)
        if not re.search(r"\w", text) or (off and off.is_set()):
            return None
        # Skip Hy-MT3 completely when outputting English (e.g. English with an accent): saves 200-450 ms.
        said = text if lang == "en" else self.eng.translate(text, lang)
        if off and off.is_set():
            return None
        instruct = ACCENTS.get(accent)
        if instruct is not None:
            return text, said, self.eng.speak(said, lang, voice=None, instruct=instruct)
        return text, said, self.eng.speak(said, lang, voice=self.sample(audio, text))

    def look(self, audio):
        """A run-on: what he has finished saying of it, as (text, frames), or None."""
        text, words = self.eng.hear(audio, True)
        n = cut(words, len(audio) * 1000 // RATE)
        if not n:
            return None
        end = (words[n - 1]["timestamp"][1] + words[n]["timestamp"][0]) / 2
        return " ".join(w["text"].strip() for w in words[:n]), max(1, round(end * 1000 / FRAME_MS))

    # ── on the event loop ──
    async def feed(self, data):
        self.rest = np.concatenate([self.rest, np.frombuffer(data, "<i2").astype(np.float32) / 32768])
        while len(self.rest) >= FRAME:
            frame, self.rest = self.rest[:FRAME], self.rest[FRAME:]
            # 24 to 16 kHz for the ear that only tells speech from quiet: linear is plenty.
            x = np.interp(np.arange(512) * 1.5, np.arange(FRAME), frame).astype(np.float32)
            loud = self.vad(self.torch.from_numpy(x), 16000).item() > 0.5
            do = self.turns.feed(frame, loud)
            if do == "guess":
                self.off = threading.Event()
                self.guess = self.run(self.work, np.concatenate(self.turns.frames), None, self.off)
            elif do == "resumed":
                self.off.set()
                self.guess = None
            elif do == "end":
                self.turns.take()
                self.out.put_nowait(self.guess)
                self.guess = None
            elif do == "drop":
                self.turns.take()
            elif do == "look" and not self.looking:      # a slow card must not pile them up in front of his words
                self.looking = True
                asyncio.ensure_future(self.run_on(np.concatenate(self.turns.frames)))

    async def run_on(self, audio):
        try:
            first = self.turns.frames[0] if self.turns.frames else None
            got = await self.run(self.look, audio)
        finally:
            self.looking = False
        # He may have paused meanwhile, and all of it is on its way already.
        if got and not self.guess and self.turns.frames and self.turns.frames[0] is first and got[1] < len(self.turns.frames):
            self.out.put_nowait(self.run(self.work, np.concatenate(self.turns.take(got[1])), got[0]))

    async def speak(self):
        while True:
            job = await self.out.get()
            try:
                got = await job
            except Exception as e:  # one bad line is not the end of the evening
                print(f"line failed: {type(e).__name__}: {e}", flush=True)
                continue
            if got:
                text, said, audio = got
                await self.ws.send_json({"ev": "heard", "text": text + " "})
                await self.ws.send_json({"ev": "said", "text": said + " "})
                await self.ws.send_bytes((np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes())


@app.websocket("/translate")
async def translate(ws: WebSocket, access_token: str = ""):
    global line, idle_since
    who = open_token(access_token)
    if not who:
        await ws.close(4401, "This line is not from Cortex.")
        return
    await ws.accept()
    if line and line.who != who["sub"]:
        await ws.close(4409, "Somebody else is translating on this PC.")
        return
    if not engine and not loading:
        why = await asyncio.to_thread(no_room)
        if why:
            await ws.close(4503, why)
            return
    mine, talk = None, None
    try:
        idle_since = None
        if not engine:
            await ws.send_json({"ev": "loading"})
        eng = await ready_engine()
        old, mine = line, Line(ws, who["sub"], who["lang"], eng)
        line = mine
        if old:
            await old.ws.close(4000, "Opened again.")
        talk = asyncio.create_task(mine.speak())
        await ws.send_json({"ev": "live"})
        while True:
            msg = await ws.receive()
            if msg["type"] == "websocket.disconnect":
                raise WebSocketDisconnect(msg.get("code", 1000))
            if msg.get("bytes") is not None:
                await mine.feed(msg["bytes"])
            elif msg.get("text"):
                try:
                    m = json.loads(msg["text"])
                except ValueError:
                    continue
                if isinstance(m, dict) and m.get("ev") == "lang" and m.get("lang") in LANGS:
                    mine.lang = m["lang"]
                    await ws.send_json({"ev": "lang", "lang": mine.lang})
                elif isinstance(m, dict) and m.get("ev") == "accent" and m.get("accent") in ACCENTS:
                    mine.accent = m["accent"]
                    await ws.send_json({"ev": "accent", "accent": mine.accent})
    except (WebSocketDisconnect, RuntimeError, KeyError) as e:
        if not isinstance(e, WebSocketDisconnect):
            print(f"line closed: {type(e).__name__}: {e}", flush=True)
            try:
                await ws.close(1011, str(e)[:100])
            except RuntimeError:
                pass
    finally:
        if talk:
            talk.cancel()
        if line is mine:
            line = None
        if line is None:
            idle_since = time.monotonic()
