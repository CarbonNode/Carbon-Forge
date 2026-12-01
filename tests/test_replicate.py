"""Replicate helpers: schema summarizing, output walking, extension picking."""
import asyncio
from types import SimpleNamespace

import pytest
from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError

from forge_mcp import replicate_api as R
from forge_mcp.jobs import JobStore
from forge_mcp.storage import sniff_mime
from forge_mcp.tools import replicate as tool


def test_summarize_inputs_orders_resolves_enums_and_flags_required():
    version = {"openapi_schema": {"components": {"schemas": {
        "Input": {
            "required": ["prompt"],
            "properties": {
                "output_format": {"allOf": [{"$ref": "#/components/schemas/output_format"}],
                                  "default": "webp", "x-order": 2,
                                  "description": "Format of the output images"},
                "prompt": {"type": "string", "x-order": 0, "description": "Prompt"},
                "num_outputs": {"type": "integer", "default": 1, "minimum": 1, "maximum": 4,
                                "x-order": 1},
            },
        },
        "output_format": {"type": "string", "enum": ["webp", "jpg", "png"]},
    }}}}
    rows = R.summarize_inputs(version)
    assert [r["name"] for r in rows] == ["prompt", "num_outputs", "output_format"]
    assert rows[0]["required"] is True and "required" not in rows[1]
    assert rows[1]["min"] == 1 and rows[1]["max"] == 4
    assert rows[2]["enum"] == ["webp", "jpg", "png"] and rows[2]["default"] == "webp"


def test_collect_urls_and_output_text():
    assert R.collect_file_urls("https://replicate.delivery/x/out.webp") == [
        "https://replicate.delivery/x/out.webp"]
    nested = {"images": ["https://a/1.png", "https://a/2.png"], "seed": 7,
              "extra": {"video": "https://a/v.mp4"}}
    assert R.collect_file_urls(nested) == ["https://a/1.png", "https://a/2.png",
                                           "https://a/v.mp4"]
    assert R.collect_file_urls({"n": 3}) == []
    # LLM token streams join to text; URL outputs are NOT text
    assert R.output_text(["Hel", "lo ", "world"]) == "Hello world"
    assert R.output_text("plain answer") == "plain answer"
    assert R.output_text(["https://a/1.png"]) is None
    assert R.output_text({"k": "v"}) is None


def test_ext_for_url_suffix_then_sniff():
    png = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16
    assert R.ext_for("https://x/y/out.webp?sig=abc", png, sniff_mime) == "webp"
    assert R.ext_for("https://x/y/out.JPEG", png, sniff_mime) == "jpg"
    assert R.ext_for("https://x/y/stream", png, sniff_mime) == "png"          # no suffix -> sniff
    assert R.ext_for("https://x/y/blob", b"\x00" * 20, sniff_mime) == "bin"   # unknown bytes


def test_model_brief():
    row = R.model_brief({"owner": "black-forest-labs", "name": "flux-schnell",
                         "description": "d" * 300, "run_count": 5, "is_official": True})
    assert row["model"] == "black-forest-labs/flux-schnell"
    assert row["official"] is True and len(row["description"]) == 201


class _Harness:
    """replicate_run through the real FastMCP tool layer, with Replicate itself faked."""

    def __init__(self, monkeypatch):
        self.uploads, self.inputs, self.resolved = [], [], []

        async def resolve_input(ref, *, cfg, kind):
            self.resolved.append(ref)
            return SimpleNamespace(data=ref.encode(), mime="image/png", source="url")

        async def upload_file(client, token, data, filename):
            self.uploads.append(filename)
            return f"https://replicate.test/{filename}"

        async def create_prediction(client, token, model, payload, wait=60):
            self.inputs.append(payload)
            return {"id": "p1", "status": "succeeded", "output": None}

        async def wait_prediction(client, token, pred, budget_s):
            return pred

        monkeypatch.setattr(tool.storage, "resolve_input", resolve_input)
        monkeypatch.setattr(tool.R, "upload_file", upload_file)
        monkeypatch.setattr(tool.R, "create_prediction", create_prediction)
        monkeypatch.setattr(tool.R, "wait_prediction", wait_prediction)
        self.mcp = FastMCP("test")
        tool.register(self.mcp, SimpleNamespace(
            cfg=SimpleNamespace(replicate_api_token="t", max_video_mb=1),
            jobs=None, http=object()))

    def run(self, files):
        args = {"model": "google/nano-banana-pro", "input": {"prompt": "x"},
                "project": "Game", "files": files}
        return asyncio.run(self.mcp.call_tool("replicate_run", args))


def test_files_field_takes_a_list_for_models_with_array_inputs(monkeypatch):
    """nano-banana-pro's image_input is an array: 'list' object has no attribute 'startswith'."""
    h = _Harness(monkeypatch)
    h.run({"image_input": ["https://a/one.png", "Game/art/two.png"]})
    assert h.resolved == ["https://a/one.png", "Game/art/two.png"]
    assert h.inputs == [{"prompt": "x", "image_input": ["https://replicate.test/one.png",
                                                        "https://replicate.test/two.png"]}]


def test_files_field_with_one_ref_still_injects_a_bare_url(monkeypatch):
    h = _Harness(monkeypatch)
    h.run({"image": "Game\\art\\one.png"})
    assert h.inputs == [{"prompt": "x", "image": "https://replicate.test/one.png"}]


def test_files_field_of_the_wrong_shape_is_refused_before_anything_is_billed(monkeypatch):
    h = _Harness(monkeypatch)
    with pytest.raises(ToolError, match="files"):
        h.run({"image": {"url": "https://a/one.png"}})
    assert h.uploads == [] and h.inputs == []


def test_interrupted_job_collects_its_prediction_from_replicate_after_a_restart(tmp_path, monkeypatch):
    """A restart must not lose a paid prediction: job_FahtDA6aw2o polled Google forever."""
    store = JobStore(str(tmp_path / "jobs.json"))
    job = store.create(kind="replicate", model="google/nano-banana-pro", prompt="p",
                       project="Game", subpath="art", filename="robot")
    store.update(job["id"], operation_name="pred-1")
    polled, saved = [], []

    async def get_prediction(client, token, pred):
        polled.append(pred["id"])
        return {"id": pred["id"], "status": "succeeded", "output": "https://replicate.test/out.png"}

    async def download_output(client, token, url, max_bytes):
        return b"png"

    async def save_result(data, *, project, subpath, filename, ext, cfg):
        saved.append((project, subpath, filename, ext))
        return {"url": "https://forge.test/robot.png"}

    async def no_wait(_):
        return None

    monkeypatch.setattr(tool.R, "get_prediction", get_prediction)
    monkeypatch.setattr(tool.R, "download_output", download_output)
    monkeypatch.setattr(tool.storage, "save_result", save_result)
    monkeypatch.setattr(tool.asyncio, "sleep", no_wait)
    ctx = SimpleNamespace(cfg=SimpleNamespace(replicate_api_token="t", max_video_mb=1),
                          jobs=store, http=object())
    tool.register(FastMCP("test"), ctx)

    asyncio.run(ctx.resume_replicate(store.get(job["id"])))

    got = store.get(job["id"])
    assert polled == ["pred-1"]
    assert saved == [("Game", "art", "robot", "png")]
    assert got["status"] == "done" and got["results"] == [{"url": "https://forge.test/robot.png"}]


# --- cloud upscale: the stand-in when no GPU PC is free ------------------------------------------

def _png(w, h):
    from io import BytesIO

    from PIL import Image
    out = BytesIO()
    Image.new("RGB", (w, h), (10, 120, 200)).save(out, format="PNG")
    return out.getvalue()


def test_fit_for_upscale_leaves_a_fitting_image_alone_and_shrinks_one_over_the_limit():
    from io import BytesIO

    from PIL import Image
    small = _png(640, 360)
    assert R.fit_for_upscale(small) == (small, None)
    big = _png(2068, 1024)                      # 2,117,632 px: just over the hosted model's limit
    data, size = R.fit_for_upscale(big)
    assert size is not None and size[0] * size[1] <= R.UPSCALE_MAX_INPUT_PX
    assert Image.open(BytesIO(data)).size == size
    assert abs(size[0] / size[1] - 2068 / 1024) < 0.01      # aspect kept
    with pytest.raises(R.GenerationError, match="Could not read the image"):
        R.fit_for_upscale(b"not an image")


def test_cloud_upscale_runs_real_esrgan_4x_and_names_replicate_when_it_fails(monkeypatch):
    seen = {}

    async def upload_file(client, token, data, filename):
        seen["uploaded"] = len(data)
        return "https://replicate.test/in.png"

    async def create_prediction(client, token, model, payload, wait=60):
        seen["model"], seen["input"] = model, payload
        return {"id": "p1", "status": "processing"}

    async def wait_prediction(client, token, pred, budget_s):
        return {**pred, "status": seen.get("end", "succeeded"), "error": seen.get("error"),
                "output": "https://replicate.delivery/x/out.png", "metrics": {"predict_time": 1.234}}

    async def download_output(client, token, url, max_bytes):
        return b"PNGBYTES"

    monkeypatch.setattr(R, "upload_file", upload_file)
    monkeypatch.setattr(R, "create_prediction", create_prediction)
    monkeypatch.setattr(R, "wait_prediction", wait_prediction)
    monkeypatch.setattr(R, "download_output", download_output)

    out = asyncio.run(R.upscale(object(), "t", _png(64, 64), max_bytes=1 << 20))
    assert out == {"data": b"PNGBYTES", "url": "https://replicate.delivery/x/out.png",
                   "resized_to": None, "predict_time_s": 1.23}
    assert seen["model"] == "nightmareai/real-esrgan"
    assert seen["input"] == {"image": "https://replicate.test/in.png", "scale": 4, "face_enhance": False}

    seen["end"], seen["error"] = "failed", "CUDA out of memory"
    with pytest.raises(R.GenerationError, match=r"Replicate \(nightmareai/real-esrgan\) did not finish: CUDA out of memory"):
        asyncio.run(R.upscale(object(), "t", _png(64, 64), max_bytes=1 << 20))
