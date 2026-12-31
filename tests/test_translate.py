"""The live translator's rules, with no model: when a line is let go, where a run-on is cut, whose token opens a line."""
import base64
import hashlib
import hmac
import json
import time

import pytest

pytest.importorskip("fastapi")
from translate_service import server
from translate_service.languages import LANGS
from translate_service.turns import FRAME_MS, GUESS_MS, PAUSE_MS, Turns, cut


def say(turns, pattern):
    """'s' = 10 frames of speech, 'q' = 1 frame of quiet; returns what it answered, in order."""
    out = []
    for c in pattern:
        for _ in range(10 if c == "s" else 1):
            out.append(turns.feed(c, c == "s"))
    return [o for o in out if o]


def test_a_pause_is_guessed_at_first_and_ends_the_line_only_when_he_stays_quiet():
    t = Turns()
    assert say(t, "s" + "q" * (GUESS_MS // FRAME_MS)) == ["guess"]
    assert say(t, "s") == ["resumed"]                       # he only took a breath: nothing was let go
    assert say(t, "q" * (PAUSE_MS // FRAME_MS)) == ["guess", "end"]
    assert len(t.take()) == 20 + GUESS_MS // FRAME_MS + PAUSE_MS // FRAME_MS
    assert say(t, "q" * 50) == []


def test_a_cough_is_dropped_and_the_start_of_a_word_is_kept():
    t = Turns()
    say(t, "q" * 40)
    t.feed("s", True)
    assert len(t.frames) == 10                              # with the 0.3 s before it
    assert say(t, "q" * 11) == ["drop"]


def words(text):
    return [{"text": w, "timestamp": (i, i + 1)} for i, w in enumerate(text.split())]


def test_a_run_on_is_cut_after_a_sentence_he_has_moved_past():
    w = words("We push left now. Then you two hold")
    assert cut(w, 3000) == 4
    assert cut(words("We push left now. Then"), 3000) == 0  # one word later: the full stop may still go
    assert cut(words("if they come, then you two hold"), 3000) == 0
    assert cut(words("if they come, then you two hold"), 8000) == 3
    assert cut(words("and then we all went over there again"), 8000) == 6


def token(secret="s", **over):
    body = base64.urlsafe_b64encode(json.dumps({"sub": "u-1", "lang": "es", "exp": time.time() + 60, **over}).encode()).rstrip(b"=")
    return (body + b"." + base64.urlsafe_b64encode(hmac.new(f"translate:{secret}".encode(), body, hashlib.sha256).digest()).rstrip(b"=")).decode()


def test_only_the_gateways_own_fresh_token_opens_a_line(monkeypatch):
    monkeypatch.setenv("FORGE_TOKEN", "s")
    assert server.open_token(token())["sub"] == "u-1"
    for bad in ("", "a.b", token("other"), token(exp=time.time() - 1), token(lang="xx"), token(sub="../x")):
        assert server.open_token(bad) is None, bad
    monkeypatch.setenv("FORGE_TOKEN", "")
    assert server.open_token(token("")) is None


def test_every_language_has_a_name_and_a_voice():
    assert len(LANGS) == 73 and all(name and code for name, code in LANGS.values())


def test_a_look_that_finds_his_turn_over_does_not_stop_the_next_one():
    import asyncio
    from types import SimpleNamespace
    from translate_service.server import Line

    async def look(_fn, _audio):
        return "Hello.", 1
    line = SimpleNamespace(turns=SimpleNamespace(frames=[]), looking=True, guess=None, run=look, look=None, out=asyncio.Queue())
    asyncio.run(Line.run_on(line, None))
    assert line.looking is False and line.out.empty()


def test_linger_and_live_lang_switch_protocol():
    from translate_service.languages import ACCENTS
    assert server.LINGER_S >= 300
    assert "sv" in LANGS and "xx" not in LANGS
    assert ACCENTS[""] is None and ACCENTS["native"] == "male" and ACCENTS["british"] == "male, british accent"
    assert PAUSE_MS <= 288


def test_adaptive_vram_plan_fits_shared_gpu(monkeypatch):
    assert server.pick_mt_plan(14000, has_small=True, device="cuda") == (server.MT_FILE, 99, "full-gpu")
    assert server.pick_mt_plan(8000, has_small=True, device="cuda") == (server.MT_SMALL_FILE, 99, "compact-gpu")
    assert server.pick_mt_plan(6000, has_small=True, device="cuda") == (server.MT_SMALL_FILE, 0, "compact-cpu")
    assert server.pick_mt_plan(6000, has_small=False, device="cuda") == (server.MT_FILE, 0, "cpu-mt")
    monkeypatch.setattr(server, "gpu_mem", lambda: (8000, 24564))
    assert server.no_room() is None
    monkeypatch.setattr(server, "gpu_mem", lambda: (4000, 24564))
    assert server.no_room() is not None
