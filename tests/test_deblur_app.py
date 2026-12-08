"""The deblur web app: real HTTP requests against a server on a free port."""

from __future__ import annotations

import io
import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest

PIL = pytest.importorskip("PIL")
from PIL import Image  # noqa: E402

from deblur import app as app_mod  # noqa: E402

PRETRAINED = Path(__file__).resolve().parents[1] / "deblur" / "pretrained"


@pytest.fixture(scope="module")
def server():
    app = app_mod.App(str(PRETRAINED))
    srv = ThreadingHTTPServer(("127.0.0.1", 0), app_mod.make_handler(app))
    srv.RequestHandlerClass.log_message = lambda *a: None  # quiet test output
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()
    srv.server_close()


def png_bytes(w=40, h=30, mode="RGB"):
    rng = np.random.default_rng(0)
    arr = (rng.random((h, w, 3) if mode == "RGB" else (h, w)) * 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode).save(buf, "PNG")
    return buf.getvalue()


def post(url, data, ctype="image/png"):
    req = urllib.request.Request(url, data=data, method="POST",
                                 headers={"Content-Type": ctype})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_page_and_info(server):
    with urllib.request.urlopen(server + "/") as r:
        assert r.status == 200 and b"nabla" in r.read()
    with urllib.request.urlopen(server + "/api/info") as r:
        info = json.loads(r.read())
    assert info["parameters"] == 47138


def test_restore_returns_three_images_at_input_size(server):
    code, body = post(server + "/api/restore?max_side=768", png_bytes(40, 30))
    assert code == 200
    assert (body["width"], body["height"]) == (40, 30)
    for key in ("input", "restored", "confidence"):
        assert body[key].startswith("data:image/png;base64,")
    assert 0.0 <= body["flagged_fraction"] <= 1.0


def test_greyscale_upload_is_accepted(server):
    code, _ = post(server + "/api/restore", png_bytes(32, 32, "L"))
    assert code == 200


def test_large_image_is_downscaled_to_max_side(server):
    code, body = post(server + "/api/restore?max_side=512", png_bytes(1000, 400))
    assert code == 200
    assert max(body["width"], body["height"]) == 512


def test_garbage_is_rejected_cleanly(server):
    code, body = post(server + "/api/restore", b"definitely not a png")
    assert code == 400 and "image" in body["error"]


def test_empty_upload_rejected(server):
    code, _ = post(server + "/api/restore", b"")
    assert code == 400


def test_oversized_upload_rejected_without_reading(server, monkeypatch):
    monkeypatch.setattr(app_mod, "MAX_BODY", 100)
    code, body = post(server + "/api/restore", b"x" * 1000)
    assert code == 413


def test_unknown_routes_404(server):
    with pytest.raises(urllib.error.HTTPError) as e:
        urllib.request.urlopen(server + "/../../etc/passwd")
    assert e.value.code == 404
