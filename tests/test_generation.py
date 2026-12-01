import base64

import pytest

from forge_mcp import generation as g


def test_model_aliases():
    assert g.resolve_image_model("imagen-4") == "imagen-4.0-generate-001"
    assert g.resolve_image_model("imagen-4-fast") == "imagen-4.0-fast-generate-001"
    assert g.resolve_image_model("imagen-4-ultra") == "imagen-4.0-ultra-generate-001"
    assert g.resolve_video_model("veo-3") == "veo-3.0-generate-001"
    assert g.resolve_video_model("veo-3-fast") == "veo-3.0-fast-generate-001"
    assert g.resolve_video_model("veo-2") == "veo-2.0-generate-001"
    with pytest.raises(g.GenerationError):
        g.resolve_image_model("dalle-3")


def test_max_batch():
    assert g.imagen_max_batch("imagen-4.0-ultra-generate-001") == 1
    assert g.imagen_max_batch("imagen-4.0-generate-001") == 4


def test_parse_imagen_predictions():
    b64 = base64.b64encode(b"PNGDATA").decode()
    assert g.parse_imagen_predictions({"predictions": [{"bytesBase64Encoded": b64}]}) == [b"PNGDATA"]
    assert g.parse_imagen_predictions({"generatedImages": [{"image": {"imageBytes": b64}}]}) == [b"PNGDATA"]
    assert g.parse_imagen_predictions({}) == []


def test_parse_gemini_parts():
    b64 = base64.b64encode(b"IMG").decode()
    json_resp = {"candidates": [{"content": {"parts": [
        {"text": "here you go"},
        {"inlineData": {"mimeType": "image/png", "data": b64}},
    ]}}]}
    assert g.parse_gemini_parts(json_resp) == [b"IMG"]


def test_parse_veo_done_extracts_sample():
    done = {"done": True, "response": {"generateVideoResponse": {"generatedSamples": [
        {"video": {"uri": "https://dl/v.mp4"}}]}}}
    assert g.parse_veo_done(done) == {"uri": "https://dl/v.mp4", "inline_b64": None}


def test_parse_veo_done_safety_filtered():
    with pytest.raises(g.GenerationError, match="safety"):
        g.parse_veo_done({"done": True, "response": {}})


def test_veo_request_body_audio_only_for_veo3():
    b3 = g.build_veo_body("veo-3.0-generate-001", "a dog", None, "16:9", 8, True)
    assert b3["parameters"]["generateAudio"] is True
    b2 = g.build_veo_body("veo-2.0-generate-001", "a dog", None, "16:9", 8, True)
    assert "generateAudio" not in b2["parameters"]


# --- GPU pool: which box, and a reason a person can act on ---------------------------------------

def _pool_client(routes):
    """An httpx client whose answers come from `routes`: {url-prefix: (status, json) | Exception}."""
    import httpx

    def handle(request):
        for prefix, answer in routes.items():
            if str(request.url).startswith(prefix):
                if isinstance(answer, Exception):
                    raise answer
                return httpx.Response(answer[0], json=answer[1])
        raise httpx.ConnectError("refused", request=request)

    return httpx.AsyncClient(transport=httpx.MockTransport(handle))


_POOL = [
    {"url": "http://rig:8188", "presence_url": "http://rig:11435", "label": "laybackrig"},
    {"url": "http://main:8188", "presence_url": "http://main:11435", "label": "maingamingrig"},
]


def _select(routes, **kw):
    import asyncio

    async def go():
        async with _pool_client(routes) as client:
            return await g.select_comfy(client, _POOL, **kw)

    return asyncio.run(go())


def test_select_comfy_names_each_box_and_what_was_found_on_it():
    # Measured 2026-12-01: laybackrig in game mode with ComfyUI shut, maingamingrig up but being used.
    url, why = _select({
        "http://rig:11435": (200, {"present": True, "reason": "game-mode", "util": 41}),
        "http://main:8188/system_stats": (200, {"system": {}}),
        "http://main:11435": (200, {"present": True, "reason": "input", "idle_ms": 421, "util": 35}),
    })
    assert url is None
    assert why == ("laybackrig is in game mode and its ComfyUI is not running; "
                   "maingamingrig is in use by a person (keyboard or mouse touched 0s ago)")


def test_select_comfy_tells_off_from_idle_without_comfy():
    url, why = _select({"http://main:11435": (200, {"present": False, "util": 3})})
    assert url is None
    assert why == ("laybackrig is not answering at all (off, asleep or off the network); "
                   "maingamingrig is on and idle but its ComfyUI is not running")


def test_select_comfy_says_a_card_is_busy_and_a_model_is_missing():
    url, why = _select({
        "http://rig:8188/system_stats": (200, {}),
        "http://rig:11435": (200, {"util": 87}),
        "http://main:8188/system_stats": (200, {}),
        "http://main:11435": (200, {"present": False, "util": 2}),
        "http://main:8188/object_info/UNETLoader": (200, {"UNETLoader": {"input": {"required": {"unet_name": [["other.safetensors"]]}}}}),
    }, require_unets=["wan-high.safetensors"])
    assert url is None
    assert why == ("laybackrig is busy (its graphics card is at 87% load from other work); "
                   "maingamingrig is free but does not have the model this needs (wan-high.safetensors)")


def test_select_comfy_still_picks_the_free_box_and_overflows_past_a_gamed_one():
    url, label = _select({
        "http://rig:8188/system_stats": (200, {}),
        "http://rig:11435": (200, {"present": True, "reason": "game-mode"}),
        "http://main:8188/system_stats": (200, {}),
        "http://main:11435": (200, {"present": False, "util": 0}),
        "http://main:8188/queue": (200, {"queue_running": [], "queue_pending": []}),
    })
    assert (url, label) == ("http://main:8188", "maingamingrig")


def test_box_gaming_keeps_its_fail_open_contract():
    import asyncio

    async def go(routes, presence="http://rig:11435"):
        async with _pool_client(routes) as client:
            return await g.box_gaming(client, presence)

    assert asyncio.run(go({"http://rig:11435": (200, {"present": True})})) is True
    assert asyncio.run(go({"http://rig:11435": (200, {"util": 50})})) is True
    assert asyncio.run(go({"http://rig:11435": (200, {"util": 49})})) is False
    assert asyncio.run(go({})) is False                 # status agent unreachable: free
    assert asyncio.run(go({}, presence="")) is False    # none configured: free
