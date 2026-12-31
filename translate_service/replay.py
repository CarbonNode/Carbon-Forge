"""OmniVoice's passes, recorded once and replayed.

A line takes 24 passes over the same 28 layers, and launching each one from Python inside Docker on Windows is half the
wait: at 16 passes a line took about 450 ms, and 250 ms replayed (laybackrig, 2026-12-30). So each size of input is recorded once as a CUDA
graph. The library's own code calls `forward` as before; read back by the speech recognizer, both ways score the same.
"""
import torch

SIZES = (192, 256, 320, 384, 512, 704)
EAGER = (192, 256)


def replay(model, eager=EAGER):
    plain, pads, made, pool = model.forward, model.config.audio_mask_id, {}, None
    model.llm.config.use_cache = False

    def make(size):
        nonlocal pool
        dev = model.device
        ids = torch.full((2, model.config.num_audio_codebook, size), pads, dtype=torch.long, device=dev)
        audio = torch.zeros((2, size), dtype=torch.bool, device=dev)
        # Every place may at least see itself: a row with nothing to look at is not a number.
        see = torch.eye(size, dtype=torch.bool, device=dev).expand(2, 1, size, size).clone()
        call = lambda: plain(input_ids=ids, audio_mask=audio, attention_mask={"full_attention": see}).logits
        call(), call()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=pool):
            out = call()
        pool = pool or graph.pool()
        made[size] = (graph, ids, audio, see, out, torch.eye(size, dtype=torch.bool, device=dev))

    def forward(input_ids, audio_mask, attention_mask=None, **more):
        n = input_ids.size(-1)
        size = next((s for s in SIZES if s >= n), None)
        if size is None or input_ids.size(0) != 2 or more:
            return plain(input_ids=input_ids, audio_mask=audio_mask, attention_mask=attention_mask, **more)
        if size not in made:
            make(size)
        graph, ids, audio, see, out, eye = made[size]
        ids.fill_(pads); ids[..., :n] = input_ids
        audio.zero_(); audio[:, :n] = audio_mask
        see.copy_(eye); see[..., :n, :n] = attention_mask
        graph.replay()
        return type("Out", (), {"logits": out[:, :, :n]})

    with torch.inference_mode():
        for s in eager:
            make(s)
    model.forward = forward
