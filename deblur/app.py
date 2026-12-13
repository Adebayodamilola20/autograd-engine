"""A local web page for the deblurrer: drop a photo in, compare before/after.

    python3 -m deblur.app              # then open http://127.0.0.1:8001
    python3 -m deblur.app --port 9000

Same choices as ``web/server.py``, for the same reasons: standard library
only (plus Pillow, which deblur already needs to read images), bound to
localhost, request size capped. Every sharpened pixel comes from nabla's own
forward pass, the same code path as ``python -m deblur.restore``.

Security notes
--------------
* **Localhost only** unless ``--host`` is passed, which prints a warning.
* **Uploads capped** at ``MAX_BODY`` before anything is read into memory.
* **Decompression bombs refused.** A tiny PNG can declare a 100,000 x 100,000
  canvas; Pillow's pixel limit is lowered so decoding one raises instead of
  allocating 40 GB.
* **Nothing touches the filesystem.** Uploads are decoded in memory and the
  results go back as data URLs; no file is written, so no path is ever built
  from user input.
* **One restoration at a time.** Inference is CPU-bound NumPy; running two in
  parallel would just halve the speed of both and double peak memory.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from .train import load_model

HERE = Path(__file__).resolve().parent
PAGE = HERE / "web" / "index.html"
MAX_BODY = 25 * 1024 * 1024          # 25 MB: any phone photo
MAX_PIXELS = 60_000_000              # ~60 MP decoded; above that, refuse
SIDE_CHOICES = (512, 768, 1024, 1536)


def _png_data_url(image: Any) -> str:
    buf = io.BytesIO()
    image.save(buf, format="PNG", optimize=False)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


class App:
    """Holds the model and serialises access to it."""

    def __init__(self, run: str) -> None:
        self.model = load_model(run)
        self.run = run
        self.lock = threading.Lock()

    def info(self) -> dict[str, Any]:
        cfg = json.loads((Path(self.run) / "config.json").read_text())
        return {
            "parameters": self.model.num_parameters(),
            "depth": self.model.depth,
            "channels": self.model.channels,
            "trained_steps": cfg.get("steps"),
            "sizes": list(SIDE_CHOICES),
        }

    def restore(self, data: bytes, max_side: int) -> dict[str, Any]:
        from PIL import Image, UnidentifiedImageError

        from .restore import restore_photo

        Image.MAX_IMAGE_PIXELS = MAX_PIXELS
        try:
            with Image.open(io.BytesIO(data)) as im:
                im.load()
                with self.lock:
                    r = restore_photo(self.model, im, max_side)
        except (UnidentifiedImageError, Image.DecompressionBombError, OSError) as e:
            raise BadRequest(f"could not read that as an image ({type(e).__name__})") from e
        w, h = r["input"].size
        return {
            "width": w,
            "height": h,
            "seconds": round(r["seconds"], 2),
            "flagged_fraction": r["flagged_fraction"],
            "mean_sigma": r["mean_sigma"],
            "input": _png_data_url(r["input"]),
            "restored": _png_data_url(r["restored"]),
            "confidence": _png_data_url(r["confidence"]),
        }


class BadRequest(Exception):
    pass


def make_handler(app: App) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        server_version = "nabla-deblur/1.0"

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code: int, payload: Any) -> None:
            self._send(code, json.dumps(payload).encode(), "application/json")

        def do_GET(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            if path in ("/", "/index.html"):
                self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            elif path == "/api/info":
                self._json(200, app.info())
            else:
                self._json(404, {"error": "not found"})

        def do_POST(self) -> None:  # noqa: N802
            url = urlparse(self.path)
            if url.path != "/api/restore":
                self._json(404, {"error": "not found"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                length = -1
            if length <= 0:
                self._json(400, {"error": "empty upload"})
                return
            if length > MAX_BODY:
                self.close_connection = True
                self._json(413, {"error": f"image over {MAX_BODY // 2**20} MB"})
                return
            data = self.rfile.read(length)
            try:
                side = int(parse_qs(url.query).get("max_side", ["768"])[0])
            except ValueError:
                side = 768
            side = min(SIDE_CHOICES, key=lambda s: abs(s - side))
            try:
                self._json(200, app.restore(data, side))
            except BadRequest as e:
                self._json(400, {"error": str(e)})

        def log_message(self, fmt: str, *args: Any) -> None:
            print(f"  {self.address_string()}  {fmt % args}")

    return Handler


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", type=int, default=8001)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--run", default="deblur/pretrained")
    args = ap.parse_args(argv)
    if args.host not in ("127.0.0.1", "localhost"):
        print("WARNING: http.server is not hardened for public exposure.")

    app = App(args.run)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(app))
    print(f"\n  nabla deblur  ->  \033[1mhttp://{args.host}:{args.port}\033[0m"
          f"   ({app.model.num_parameters():,} parameters)\n  Ctrl+C to stop\n")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
