"""The three models, on one GPU: his words (Cohere Transcribe 2 Nano), in another language (Hy-MT3), said in his own
voice (OmniVoice). All Apache-2.0, all local. Everything here runs on ONE thread (server.py)."""
import atexit
import json
import os
from pathlib import Path
import re
import subprocess
import time
import urllib.request

import numpy as np
import torch
import torchaudio

from .languages import LANGS
from .replay import replay

# Never fetch and run a stranger's GPU code while loading (transformers would, by default).
os.environ["USE_HUB_KERNELS"] = "NO"
MODELS = Path(os.environ.get("TRANSLATE_MODELS_DIR", "/models"))
DEVICE = os.environ.get("TRANSLATE_DEVICE", "cuda")
MT_FILE = os.environ.get("TRANSLATE_MT_FILE", "Hy-MT3-7B-Q4_K_M.gguf")
MT_SMALL_FILE = os.environ.get("TRANSLATE_MT_SMALL_FILE", "Hy-MT3-1.8B-Q8_0.gguf")
STEPS = int(os.environ.get("TRANSLATE_STEPS", "24"))   # 16 garbled 5 of 92 lines, 24 none, for 0.12 s more
LLAMA = os.environ.get("TRANSLATE_LLAMA", "/llama/llama-server")
RATE = 24000            # his mic in, and the voice out
MT_PORT = 18080


class Engine:
    VOICE_MIN_S, VOICE_MAX_S = 3.0, 10.0     # OmniVoice's own advice for a sample

    def __init__(self, mt_file=None, mt_ngl=None, mt_mode="full-gpu"):
        from omnivoice import OmniVoice
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
        dtype = torch.float16 if DEVICE == "cuda" else torch.float32
        mt_file = mt_file or MT_FILE
        ngl = (99 if DEVICE == "cuda" else 0) if mt_ngl is None else mt_ngl
        self.mt_file, self.mt_ngl, self.mt_mode = mt_file, ngl, mt_mode
        print(f"translate engine: mode={mt_mode} mt={mt_file} ngl={ngl}", flush=True)
        cmd = [LLAMA, "-m", str(MODELS / "mt" / mt_file), "--host", "127.0.0.1", "--port", str(MT_PORT), "-c", "2048",
               "-np", "1", "-ngl", str(ngl), "-fit", "off", "--no-webui"]
        if ngl == 0:
            cmd.extend(["-t", str(os.cpu_count() or 4)])
        self.mt = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        atexit.register(self.mt.kill)
        self.reader = AutoProcessor.from_pretrained(MODELS / "asr")
        self.asr = AutoModelForSpeechSeq2Seq.from_pretrained(MODELS / "asr", dtype=dtype).to(DEVICE).eval()
        if getattr(self.asr, "generation_config", None) is not None:
            self.asr.generation_config.max_length = None
        self.tts = OmniVoice.from_pretrained(str(MODELS / "tts"), device_map=DEVICE, dtype=dtype)
        if DEVICE == "cuda":
            replay(self.tts)
        self.to16 = torchaudio.transforms.Resample(RATE, 16000)
        until = time.monotonic() + 60
        while True:
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{MT_PORT}/health", timeout=2).read()
                break
            except OSError:
                if self.mt.poll() is not None or time.monotonic() > until:
                    raise RuntimeError("The translation model did not start.")
                time.sleep(0.2)
        # The first call of each compiles its kernels; better now than on his first word.
        hum = np.random.default_rng(0).normal(0, 0.05, RATE * 4).astype(np.float32)
        self.hear(hum)
        self.speak(self.translate("Hello there.", "es"), "es", self.voice(hum, "Hello there, this is a warm up."))

    @torch.inference_mode()
    def hear(self, audio, times=False):
        """The words in `audio`, without the ums. With `times`, also each word and when it was said."""
        x = self.reader.apply_transcription_request(self.to16(torch.from_numpy(audio)).numpy(), language="en",
                                                    transcript_mode="clean").to(DEVICE, dtype=self.asr.dtype)
        out = self.asr.generate(**x, max_new_tokens=200, **({"return_alignment_logits": True} if times else {}))
        if not times:
            return self.reader.decode(out, skip_special_tokens=True)[0].strip()
        text = self.reader.decode(out.sequences, skip_special_tokens=True)
        words = self.reader.align_word_timestamps(text, out.alignment_logits, x["attention_mask"], language="en",
                                                  audio_chunk_index=x["audio_chunk_index"])
        return text[0].strip(), words[0]["chunks"]

    def translate(self, text, lang):
        name = LANGS[lang][0]
        ask = (f"Translate the following text into {name}. Note that you should only output the translated result "
               f"without any additional explanation:\n\n{text}")
        chat = [{"role": "user", "content": ask}]
        body = json.dumps({"messages": chat, "temperature": 0, "repeat_penalty": 1.05, "max_tokens": 400,
                           "cache_prompt": True}).encode()
        r = urllib.request.Request(f"http://127.0.0.1:{MT_PORT}/v1/chat/completions", body,
                                   {"Content-Type": "application/json"})
        said = json.load(urllib.request.urlopen(r, timeout=20))["choices"][0]["message"]["content"]
        return re.sub(r"\s+", " ", said).strip()

    @torch.inference_mode()
    def voice(self, audio, text):
        """A sample of him, ready to speak with."""
        return self.tts.create_voice_clone_prompt((torch.from_numpy(audio), RATE), text)

    @torch.inference_mode()
    def speak(self, text, lang, voice=None, instruct=None):
        kw = {"voice_clone_prompt": voice} if voice is not None else {"instruct": instruct}
        return self.tts.generate(text=text, language=LANGS[lang][1], num_step=STEPS,
                                 pad_duration=0.0, **kw)[0].astype(np.float32)
