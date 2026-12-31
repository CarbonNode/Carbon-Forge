"""Download the pinned, public weights. Loads nothing and never touches the GPU."""
import os

os.environ["HF_HUB_OFFLINE"] = "0"
from huggingface_hub import hf_hub_download, snapshot_download  # noqa: E402

from .engine import MODELS, MT_FILE, MT_SMALL_FILE  # noqa: E402

MT = {"Hy-MT3-7B-Q4_K_M.gguf": ("tencent/Hy-MT3-7B-GGUF", "4447cb3fa166b0a9b7219fe942a7fa979ac46423"),
      "Hy-MT3-1.8B-Q8_0.gguf": ("tencent/Hy-MT3-1.8B-GGUF", "02969629feae5b30a9c084179517a5de188f8862")}

if __name__ == "__main__":
    skip = ["*.md", "*.png", "*.jpg"]
    snapshot_download("k2-fsa/OmniVoice", revision="3fc979d1cd72492cd679c5ac2611e0d7ac047ba1", local_dir=MODELS / "tts", ignore_patterns=skip)
    snapshot_download("CohereLabs/cohere-transcribe-2.0-nano", revision="d99838e261282b5198596c33d7a106ca66230ff0", local_dir=MODELS / "asr", ignore_patterns=skip)
    for name in dict.fromkeys((MT_FILE, MT_SMALL_FILE)):
        if name in MT:
            repo, revision = MT[name]
            hf_hub_download(repo, name, revision=revision, local_dir=MODELS / "mt")
    print("TRANSLATE_MODELS_OK")
