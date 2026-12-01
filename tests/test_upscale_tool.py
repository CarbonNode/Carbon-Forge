"""upscale_image through the real FastMCP tool layer: a free GPU PC first, a reason per PC when
none is free, and Replicate only when the caller allowed it."""
import asyncio
import json
from types import SimpleNamespace

import pytest
from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError

from forge_mcp.tools import gen as tool

BUSY = ("laybackrig is in game mode and its ComfyUI is not running; "
        "maingamingrig is in use by a person (keyboard or mouse touched 0s ago)")


class _Harness:
    def __init__(self, monkeypatch, *, free=None, token="t"):
        self.local, self.cloud, self.saved = [], [], []

        async def resolve_input(ref, *, cfg, kind):
            return SimpleNamespace(data=b"SRC", mime="image/png", source="url")

        async def select_comfy(client, backends, **kw):
            return (free, "laybackrig") if free else (None, BUSY)

        async def call_comfy_upscale(client, url, data, **kw):
            self.local.append(url)
            return b"LOCAL"

        async def upscale(client, token, data, *, max_bytes, budget_s=150):
            self.cloud.append(max_bytes)
            return {"data": b"\x89PNG\r\n\x1a\n" + b"\x00" * 16, "url": "https://replicate.delivery/x/out",
                    "resized_to": (1980, 980)}

        async def save_result(data, *, project, subpath, filename, ext, cfg):
            self.saved.append((data[:5], filename, ext))
            return {"url": f"https://forge.test/{filename}.{ext}"}

        monkeypatch.setattr(tool.storage, "resolve_input", resolve_input)
        monkeypatch.setattr(tool.storage, "save_result", save_result)
        monkeypatch.setattr(tool.g, "select_comfy", select_comfy)
        monkeypatch.setattr(tool.g, "call_comfy_upscale", call_comfy_upscale)
        monkeypatch.setattr(tool.R, "upscale", upscale)
        self.mcp = FastMCP("test")
        cfg = SimpleNamespace(
            comfy_url="http://rig:8188", comfy_presence_url="http://rig:11435",
            comfy_overflow_url="http://main:8188", comfy_overflow_presence_url="http://main:11435",
            replicate_api_token=token, max_image_mb=50, gemini_api_keys=[])
        tool.register(self.mcp, SimpleNamespace(cfg=cfg, jobs=None, characters=None, http=object()))

    def run(self, **extra):
        args = {"image": "https://x/a.png", "project": "Game", **extra}
        result = asyncio.run(self.mcp.call_tool("upscale_image", args))
        if isinstance(result, tuple):           # newer FastMCP: (content, structured)
            return result[1]
        return json.loads(result[0].text)       # older FastMCP: the content blocks alone


def test_a_free_gpu_pc_is_used_even_when_cloud_is_allowed(monkeypatch):
    h = _Harness(monkeypatch, free="http://rig:8188")
    out = h.run(allow_cloud=True)
    assert h.local == ["http://rig:8188"] and h.cloud == []
    assert out["engine"] == "esrgan-4x@laybackrig" and "note" not in out
    assert h.saved == [(b"LOCAL", "upscaled", "png")]


def test_no_free_pc_fails_with_what_each_pc_is_doing_and_the_way_out(monkeypatch):
    h = _Harness(monkeypatch)
    with pytest.raises(ToolError) as e:
        h.run()
    msg = str(e.value)
    assert f"No GPU backend available to upscale ({BUSY})." in msg
    assert "works again as soon as one of them is free" in msg
    assert "allow_cloud=true" in msg and "leaves the LAN" in msg
    assert h.local == [] and h.cloud == [] and h.saved == []      # nothing ran, nothing billed


def test_allow_cloud_runs_on_replicate_and_says_so(monkeypatch):
    h = _Harness(monkeypatch)
    out = h.run(allow_cloud=True, filename="thumb")
    assert h.cloud == [50 * 1024 * 1024] and h.local == []
    assert out["engine"] == "real-esrgan-4x@replicate (nightmareai/real-esrgan)"
    assert out["note"] == (f"Ran on Replicate because no GPU PC was free ({BUSY}). "
                           "The input was first reduced to 1980x980 to fit the hosted model's size limit.")
    assert h.saved[0][1:] == ("thumb", "png")                     # type read from the bytes, not assumed


def test_allow_cloud_without_a_replicate_token_says_the_cloud_route_is_not_set_up(monkeypatch):
    h = _Harness(monkeypatch, token="")
    with pytest.raises(ToolError, match="cloud route is not set up"):
        h.run(allow_cloud=True)
    assert h.cloud == []
