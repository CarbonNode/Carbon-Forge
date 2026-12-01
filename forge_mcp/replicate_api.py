"""Replicate — the whole api.replicate.com catalog through forge.

Thin async client (httpx, no SDK): catalog search (the documented HTTP QUERY
method), model + input-schema inspection, prediction create/poll, and the files
API for feeding local inputs to models. Predictions are created single-shot
(never auto-retried — a blind retry can double-charge a running prediction);
reads go through generation.fetch_json and keep its 429/5xx backoff.
"""
import asyncio

import httpx

from forge_mcp.generation import GenerationError, fetch_json

API = "https://api.replicate.com/v1"

MIME_EXT = {
    "image/png": "png", "image/jpeg": "jpg", "image/webp": "webp", "image/gif": "gif",
    "image/bmp": "bmp", "video/mp4": "mp4", "video/quicktime": "mov", "video/webm": "webm",
    "audio/mpeg": "mp3", "audio/wav": "wav", "audio/ogg": "ogg", "audio/flac": "flac",
    "audio/mp4": "m4a", "model/gltf-binary": "glb",
}


def _headers(token) -> dict:
    if not token:
        raise GenerationError("REPLICATE_API_TOKEN is not configured on the forge service")
    return {"Authorization": f"Bearer {token}"}


def model_brief(m: dict) -> dict:
    """Compact catalog row for search results."""
    desc = (m.get("description") or "").strip()
    out = {
        "model": f"{m.get('owner')}/{m.get('name')}",
        "description": desc[:200] + ("…" if len(desc) > 200 else ""),
        "run_count": m.get("run_count"),
    }
    if m.get("is_official"):
        out["official"] = True
    return out


def summarize_inputs(version: dict) -> list:
    """The model's input schema as a compact ordered list — enough to call it right."""
    schema = ((version or {}).get("openapi_schema") or {}).get("components", {}).get("schemas", {})
    inp = schema.get("Input") or {}
    required = set(inp.get("required") or [])
    props = inp.get("properties") or {}

    def resolve(prop):
        # enums arrive as allOf -> $ref to a components schema carrying the enum list
        for sub in prop.get("allOf") or []:
            ref = sub.get("$ref", "")
            name = ref.rsplit("/", 1)[-1]
            if name in schema:
                return {**schema[name], **{k: v for k, v in prop.items() if k != "allOf"}}
        return prop

    rows = []
    for name, raw in props.items():
        p = resolve(raw)
        row = {"name": name, "type": p.get("type") or ("array" if "items" in p else "string")}
        if name in required:
            row["required"] = True
        for k_src, k_out in (("description", "description"), ("default", "default"),
                             ("enum", "enum"), ("minimum", "min"), ("maximum", "max"),
                             ("format", "format")):
            if p.get(k_src) is not None:
                row[k_out] = p[k_src]
        if isinstance(row.get("description"), str) and len(row["description"]) > 220:
            row["description"] = row["description"][:220] + "…"
        rows.append((p.get("x-order", 999), row))
    rows.sort(key=lambda t: t[0])
    return [r for _, r in rows]


def collect_file_urls(output) -> list:
    """Every http(s) URL in a prediction's output, in traversal order — models return a
    bare URL, a list of URLs, or nested dicts; this walks them all."""
    urls = []

    def walk(node):
        if isinstance(node, str):
            if node.startswith("http://") or node.startswith("https://"):
                urls.append(node)
        elif isinstance(node, list):
            for item in node:
                walk(item)
        elif isinstance(node, dict):
            for item in node.values():
                walk(item)

    walk(output)
    return urls


def output_text(output) -> str | None:
    """Joined text for non-file outputs (LLMs stream token lists; some models return a
    plain string). None when the output is file URLs / structured data."""
    if isinstance(output, str) and not output.startswith(("http://", "https://")):
        return output
    if isinstance(output, list) and output and all(
            isinstance(s, str) and not s.startswith(("http://", "https://")) for s in output):
        return "".join(output)
    return None


def ext_for(url: str, data: bytes, sniff) -> str:
    """Output-file extension: the URL's own suffix when sane, else magic-byte sniff."""
    path = url.split("?", 1)[0].rsplit("/", 1)[-1]
    if "." in path:
        suffix = path.rsplit(".", 1)[-1].lower()
        if 1 <= len(suffix) <= 5 and suffix.isalnum():
            return "jpg" if suffix == "jpeg" else suffix
    return MIME_EXT.get(sniff(data) or "", "bin")


async def search_models(client, token, query: str, limit: int = 8) -> list:
    resp = await client.request("QUERY", f"{API}/models", content=query.encode(),
                                headers={**_headers(token), "Content-Type": "text/plain"},
                                timeout=30)
    if resp.status_code >= 400:
        raise GenerationError(f"Replicate search failed: HTTP {resp.status_code}: {resp.text[:300]}")
    return [model_brief(m) for m in (resp.json().get("results") or [])[:max(1, limit)]]


async def get_model(client, token, model: str) -> dict:
    if model.count("/") != 1:
        raise GenerationError("model must be 'owner/name' (e.g. 'black-forest-labs/flux-schnell')")
    return await fetch_json(client, f"{API}/models/{model}", method="GET", headers=_headers(token))


async def upload_file(client, token, data: bytes, filename: str) -> str:
    """Push bytes to Replicate's files API; the returned URL is usable as a model input."""
    resp = await client.post(f"{API}/files", headers=_headers(token),
                             files={"content": (filename, data)}, timeout=120)
    if resp.status_code >= 400:
        raise GenerationError(f"Replicate file upload failed: HTTP {resp.status_code}: {resp.text[:300]}")
    url = ((resp.json().get("urls") or {}).get("get"))
    if not url:
        raise GenerationError("Replicate file upload returned no serving URL")
    return url


async def create_prediction(client, token, model: str, input: dict, wait: int = 60) -> dict:
    """Start a prediction — 'owner/name' runs the latest version, 'owner/name:version'
    pins one. Single-shot on purpose (no retry). Prefer:wait holds the connection up to
    60s so fast models come back completed in one call."""
    headers = _headers(token)
    if wait > 0:
        headers["Prefer"] = f"wait={min(60, wait)}"
    if ":" in model:
        name, _, version = model.partition(":")
        if name.count("/") != 1 or not version:
            raise GenerationError("model must be 'owner/name' or 'owner/name:version'")
        url, body = f"{API}/predictions", {"version": version, "input": input}
    else:
        if model.count("/") != 1:
            raise GenerationError("model must be 'owner/name' or 'owner/name:version'")
        url, body = f"{API}/models/{model}/predictions", {"input": input}
    try:
        resp = await client.post(url, json=body, headers=headers, timeout=90)
        if resp.status_code in (404, 422) and ":" not in model:
            # a few models reject the latest-version endpoint — resolve the latest
            # version and pin it explicitly (404/422 = rejected before running, so
            # this can't double-charge)
            version = ((await get_model(client, token, model)).get("latest_version") or {}).get("id")
            if version:
                resp = await client.post(f"{API}/predictions",
                                         json={"version": version, "input": input},
                                         headers=headers, timeout=90)
    except httpx.HTTPError as e:
        raise GenerationError(f"Replicate request failed: {e}") from e
    if resp.status_code >= 400:
        raise GenerationError(f"Replicate: HTTP {resp.status_code}: {resp.text[:500]}")
    return resp.json()


async def get_prediction(client, token, prediction: dict) -> dict:
    url = (prediction.get("urls") or {}).get("get") or f"{API}/predictions/{prediction['id']}"
    return await fetch_json(client, url, method="GET", headers=_headers(token))


async def wait_prediction(client, token, prediction: dict, budget_s: float,
                          poll_s: float = 3.0) -> dict:
    """Poll until the prediction settles or the time budget runs out."""
    elapsed = 0.0
    while prediction.get("status") in ("starting", "processing") and elapsed < budget_s:
        await asyncio.sleep(poll_s)
        elapsed += poll_s
        prediction = await get_prediction(client, token, prediction)
    return prediction


async def download_output(client, token, url: str, max_bytes: int) -> bytes:
    """Fetch one output file. replicate.delivery URLs are public-signed; files served
    from the API host need the bearer."""
    headers = _headers(token) if url.startswith(API) else {}
    try:
        resp = await client.get(url, headers=headers, follow_redirects=True, timeout=300)
        resp.raise_for_status()
    except httpx.HTTPError as e:
        raise GenerationError(f"Could not download Replicate output {url}: {e}") from e
    if len(resp.content) > max_bytes:
        raise GenerationError(
            f"Replicate output too large: {len(resp.content) // (1024 * 1024)} MB "
            f"(limit {max_bytes // (1024 * 1024)} MB)")
    return resp.content


# --- cloud upscale ---------------------------------------------------------------------------
# Real-ESRGAN on Replicate: the stand-in for the local ESRGAN upscale (tools/gen.py upscale_image
# with allow_cloud=true) when no GPU PC is free. Same 4x model family; the picture leaves the LAN,
# so the tool only comes here when the caller asked for it.
UPSCALE_MODEL = "nightmareai/real-esrgan"
# The hosted model refuses an input over 2,096,704 pixels ("greater than the max size that fits
# in GPU memory on this hardware"). An input over this is shrunk to fit before it is uploaded.
UPSCALE_MAX_INPUT_PX = 2_000_000


def fit_for_upscale(data: bytes, max_px: int = UPSCALE_MAX_INPUT_PX) -> tuple[bytes, tuple[int, int] | None]:
    """An image the hosted model will accept: `data` untouched with None when it already fits,
    else a PNG shrunk to at most `max_px` pixels (aspect kept) with its new (width, height)."""
    from io import BytesIO

    from PIL import Image
    try:
        img = Image.open(BytesIO(data))
        w, h = img.size
    except Exception as e:  # not an image Pillow can read: let the caller say so
        raise GenerationError(f"Could not read the image to upscale: {e}") from e
    if w * h <= max_px:
        return data, None
    scale = (max_px / (w * h)) ** 0.5
    nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
    out = BytesIO()
    img.convert("RGBA" if img.mode in ("RGBA", "LA", "P") else "RGB").resize((nw, nh), Image.LANCZOS).save(out, format="PNG")
    return out.getvalue(), (nw, nh)


async def upscale(client, token, data: bytes, *, max_bytes: int, budget_s: float = 150) -> dict:
    """4x-upscale image bytes on Replicate. Returns {data, url, resized_to, predict_time_s}; raises
    GenerationError naming Replicate, so a failure here is never read as a GPU-PC problem."""
    data, resized = fit_for_upscale(data)
    url = await upload_file(client, token, data, "upscale-input.png")
    pred = await create_prediction(client, token, UPSCALE_MODEL,
                                   {"image": url, "scale": 4, "face_enhance": False}, wait=60)
    pred = await wait_prediction(client, token, pred, budget_s)
    if pred.get("status") != "succeeded":
        raise GenerationError(
            f"Cloud upscale on Replicate ({UPSCALE_MODEL}) did not finish: "
            f"{pred.get('error') or pred.get('status') or 'no status'}")
    urls = collect_file_urls(pred.get("output"))
    if not urls:
        raise GenerationError(f"Cloud upscale on Replicate ({UPSCALE_MODEL}) returned no image")
    out = {"data": await download_output(client, token, urls[0], max_bytes), "url": urls[0],
           "resized_to": resized}
    t = (pred.get("metrics") or {}).get("predict_time")
    if t:
        out["predict_time_s"] = round(t, 2)
    return out
