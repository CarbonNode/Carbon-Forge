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
STEPS = int(os.environ.get("TRANSLATE_STEPS", "16"))
LLAMA = os.environ.get("TRANSLATE_LLAMA", "/llama/llama-server")
RATE = 24000            # his mic in, and the voice out
MT_PORT = 18080


class Engine:
    VOICE_MIN_S, VOICE_MAX_S = 3.0, 10.0     # OmniVoice's own advice for a sample

    def __init__(self):
        from omnivoice import OmniVoice
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
        dtype = torch.float16 if DEVICE == "cuda" else torch.float32
        self.mt = subprocess.Popen(
            [LLAMA, "-m", str(MODELS / "mt" / MT_FILE), "--host", "127.0.0.1", "--port", str(MT_PORT), "-c", "2048",
             "-np", "1", "-ngl", "99" if DEVICE == "cuda" else "0", "-fit", "off", "--no-webui"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        atexit.register(self.mt.kill)
        self.reader = AutoProcessor.from_pretrained(MODELS / "asr")
        self.asr = AutoModelForSpeechSeq2Seq.from_pretrained(MODELS / "asr", dtype=dtype).to(DEVICE).eval()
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
        heard = self.asr.model.encoder(x["input_features"], attention_mask=x["attention_mask"], output_hidden_states=times)
        # The library's generate() gives these same words, and takes four times as long over it (150 ms for a sentence).
        ids, cache, out = x["decoder_input_ids"], None, []
        for _ in range(200):
            step = self.asr(attention_mask=x["attention_mask"], encoder_outputs=heard, decoder_input_ids=ids, cache=cache, use_cache=True)
            cache, ids = step.cache, step.logits[:, -1:].argmax(-1)
            if int(ids) == self.asr.config.eos_token_id:
                break
            out.append(int(ids))
        text = self.reader.tokenizer.decode(out, skip_special_tokens=True).strip()
        if not times:
            return text
        marks = self.asr.get_alignment_logits(heard, x["input_features"], x["attention_mask"])
        return text, self.reader.align_word_timestamps(text, marks, x["attention_mask"], language="en")["chunks"]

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
    def speak(self, text, lang, voice):
        return self.tts.generate(text=text, language=LANGS[lang][1], voice_clone_prompt=voice, num_step=STEPS,
                                 pad_duration=0.0)[0].astype(np.float32)
