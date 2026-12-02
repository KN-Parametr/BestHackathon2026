"""Testy dzielenia strumienia JPEG/JSON i parowania klatek (bez GStreamera)."""

import os
import random
import threading

import pytest

from detection.api import (
    FramePairer,
    JpegSplitter,
    LineSplitter,
    _SRC_ROOT,
    _pump,
    _subprocess_env,
    parse_result_line,
)
from detection.errors import PipelineRuntimeError


def test_subprocess_env_puts_src_first_and_keeps_existing(monkeypatch):
    # gvapython w gst-launch-1.0 musi widziec ``detection``/``tracking``, a sciezki gi/gstgva zostac.
    monkeypatch.setenv("PYTHONPATH", "/opt/intel/dlstreamer/python:/other")
    parts = _subprocess_env()["PYTHONPATH"].split(os.pathsep)
    assert parts[0] == str(_SRC_ROOT)
    assert parts[1:] == ["/opt/intel/dlstreamer/python", "/other"]
    assert (_SRC_ROOT / "detection" / "strobe_node.py").is_file()


def test_subprocess_env_without_existing_pythonpath(monkeypatch):
    monkeypatch.delenv("PYTHONPATH", raising=False)
    assert _subprocess_env()["PYTHONPATH"] == str(_SRC_ROOT)


def fake_jpeg(n: int, size: int = 200) -> bytes:
    body = bytes([(n + i) % 250 for i in range(size)])  # bez 0xFF: brak falszywych znacznikow
    return b"\xff\xd8\xff\xe0" + body + b"\xff\xd9"


def chunked(data: bytes, rng: random.Random):
    pos = 0
    while pos < len(data):
        step = rng.randint(1, 97)
        yield data[pos : pos + step]
        pos += step


def test_splitter_any_chunking():
    frames = [fake_jpeg(i, size=50 + i * 13) for i in range(12)]
    stream = b"".join(frames)
    for seed in range(20):
        sp = JpegSplitter()
        out = []
        for ch in chunked(stream, random.Random(seed)):
            out += sp.feed(ch)
        assert out == frames
        assert sp.pending == 0


def test_splitter_marker_split_across_chunks():
    f = fake_jpeg(1)
    sp = JpegSplitter()
    assert sp.feed(f[:-1]) == []  # EOI rozciety
    assert sp.feed(f[-1:]) == [f]
    sp2 = JpegSplitter()
    assert sp2.feed(b"\xff") == []  # SOI rozciety
    assert sp2.feed(f[1:]) == [f]


def test_splitter_skips_garbage_and_reports_truncated():
    f = fake_jpeg(2)
    sp = JpegSplitter()
    assert sp.feed(b"\x00\x01junk" + f + f[:10]) == [f]
    assert sp.pending == 10


def test_line_splitter():
    sp = LineSplitter()
    assert sp.feed(b'{"a":1}\n{"b"') == [b'{"a":1}']
    assert sp.feed(b':2}\n\n') == [b'{"b":2}']
    assert sp.pending == 0


def test_pairer_in_order_with_json_ahead_and_empty_results():
    empty = {"emergency_active": False, "vehicles": []}
    active = {"emergency_active": True, "vehicles": [{"confidence": 0.9, "box_2d": [1, 2, 3, 4]}]}
    results = [empty, active, empty, active]
    jpegs = [fake_jpeg(i) for i in range(4)]
    p = FramePairer()
    out = []
    # JSON zwykle wyprzedza JPEG
    for r in results[:3]:
        p.add_result(r)
    assert p.pop_ready() == []
    for i, j in enumerate(jpegs):
        p.add_jpeg(j)
        if i == 2:
            p.add_result(results[3])
        out += p.pop_ready()
    assert [(f[0], f[1], f[2], f[3]) for f in out] == [(i, jpegs[i], results[i], None) for i in range(4)]
    assert p.unmatched == (0, 0)


def test_parse_result_line_validation():
    assert parse_result_line(b'{"emergency_active": false, "vehicles": []}')["vehicles"] == []
    for bad in (b"not json", b"[]", b'{"vehicles": []}'):
        with pytest.raises(PipelineRuntimeError):
            parse_result_line(bad)


def test_pump_over_real_fifo(tmp_path):
    path = tmp_path / "f"
    os.mkfifo(path)
    rd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
    wr = os.open(path, os.O_WRONLY | os.O_NONBLOCK)
    frames = [fake_jpeg(i) for i in range(5)]
    sp, got = JpegSplitter(), []
    done = threading.Event()
    t = threading.Thread(
        target=_pump, args=(rd, lambda c: got.extend(sp.feed(c)), done.is_set, threading.Event())
    )
    t.start()
    for f in frames:
        os.write(wr, f)
    done.set()  # "proces zakonczony" -> pump konczy po oproznieniu FIFO
    t.join(timeout=5)
    os.close(rd)
    os.close(wr)
    assert not t.is_alive()
    assert got == frames
