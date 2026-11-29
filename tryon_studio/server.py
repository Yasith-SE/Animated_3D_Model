"""Try-On Studio server. Standard library only (no pip install needed).

  python server.py              -> http://127.0.0.1:8001
  python server.py --port 9000

Serves the browser app from ./static and a small JSON API under /api/.
The Gemini key is read from the GEMINI_API_KEY environment variable and never leaves this process.
"""

import argparse
import base64
import binascii
import hashlib
import json
import re
import sys
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import ai
import gemini
from gemini import GeminiError

ROOT = Path(__file__).resolve().parent
STATIC_DIR = (ROOT / "static").resolve()

MAX_REQUEST_BYTES = 24 * 1024 * 1024     # whole JSON body, including base64 images
MAX_IMAGE_BYTES = 8 * 1024 * 1024        # each decoded image
ALLOWED_MIME = ("image/jpeg", "image/png", "image/webp")
DATA_URL = re.compile(r"^data:(image/(?:jpeg|png|webp));base64,([A-Za-z0-9+/=]+)$")
GARMENT_TYPES = {"top", "bottom", "outfit"}
STATIC_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".svg": "image/svg+xml",
    ".glb": "model/gltf-binary",
}
IMPORTMAP_RE = re.compile(r'<script type="importmap">(.*?)</script>', re.S)


def build_csp():
    """Strict CSP. The import map is an inline script, so allow exactly its hash (no 'unsafe-inline')."""
    script_src = "'self' https://cdn.jsdelivr.net"
    index = STATIC_DIR / "index.html"
    if index.is_file():
        match = IMPORTMAP_RE.search(index.read_text(encoding="utf-8"))
        if match:
            digest = hashlib.sha256(match.group(1).encode("utf-8")).digest()
            script_src += f" 'sha256-{base64.b64encode(digest).decode()}'"
    return (
        f"default-src 'self'; script-src {script_src}; "
        "style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; "
        "connect-src 'self' blob: https://cdn.jsdelivr.net; media-src blob:; object-src 'none'; base-uri 'none'"
    )


CSP = build_csp()


class BadRequest(Exception):
    pass


def parse_image(value, field):
    """Validate a data: URL and return (raw_bytes, mime)."""
    if not isinstance(value, str):
        raise BadRequest(f"'{field}' must be an image data URL.")
    match = DATA_URL.match(value)
    if not match:
        raise BadRequest(f"'{field}' must be a JPEG, PNG or WebP image.")
    mime, data = match.group(1), match.group(2)
    if mime not in ALLOWED_MIME:
        raise BadRequest(f"'{field}' has an unsupported type.")
    try:
        raw = base64.b64decode(data, validate=True)
    except binascii.Error:
        raise BadRequest(f"'{field}' is not valid base64.") from None
    if not raw:
        raise BadRequest(f"'{field}' is empty.")
    if len(raw) > MAX_IMAGE_BYTES:
        raise BadRequest(f"'{field}' is larger than 8 MB. Please use a smaller image.")
    return raw, mime


def optional_image(body, field):
    return parse_image(body[field], field) if body.get(field) else None


# ------------------------------------------------------------------ routes

def route_status(_body):
    return {
        "configured": gemini.is_configured(),
        "analyzeModel": gemini.ANALYZE_MODEL,
        "imageModel": gemini.IMAGE_MODEL,
    }


def route_character(body):
    photo, mime = parse_image(body.get("image"), "image")
    return {"blueprint": ai.analyze_person(photo, mime)}


def route_portrait(body):
    blueprint = body.get("blueprint")
    if not isinstance(blueprint, dict):
        raise BadRequest("'blueprint' is required.")
    return ai.make_portrait(blueprint, optional_image(body, "photo"))


def route_tryon(body):
    person = parse_image(body.get("person"), "person")
    garment = parse_image(body.get("garment"), "garment")
    garment_type = body.get("garmentType", "top")
    if garment_type not in GARMENT_TYPES:
        raise BadRequest("'garmentType' must be top, bottom or outfit.")
    return ai.virtual_tryon(person, garment, garment_type, body.get("note", ""))


POST_ROUTES = {
    "/api/character": route_character,
    "/api/portrait": route_portrait,
    "/api/tryon": route_tryon,
}


class Handler(BaseHTTPRequestHandler):
    server_version = "TryOnStudio/1.0"

    # Do not log request paths or bodies: they can contain photos.
    def log_message(self, fmt, *args):
        sys.stderr.write(f"{self.address_string()} {fmt % args}\n")

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/api/status":
            return self._json(200, route_status({}))
        if path.startswith("/api/"):
            return self._json(404, {"error": "Not found."})
        self._static(path)

    def do_POST(self):
        path = urlparse(self.path).path
        route = POST_ROUTES.get(path)
        if route is None:
            return self._json(404, {"error": "Not found."})
        try:
            body = self._read_json()
            return self._json(200, route(body))
        except BadRequest as err:
            return self._json(400, {"error": str(err)})
        except GeminiError as err:
            return self._json(err.status, {"error": str(err)})
        except Exception:
            traceback.print_exc()
            return self._json(500, {"error": "Something went wrong on the server. Please try again."})

    # ---------------------------------------------------------- helpers

    def _read_json(self):
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0:
            raise BadRequest("Request body is empty.")
        if length > MAX_REQUEST_BYTES:
            raise BadRequest("Request is too large. Please use a smaller photo.")
        try:
            body = json.loads(self.rfile.read(length).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise BadRequest("Request body must be JSON.") from None
        if not isinstance(body, dict):
            raise BadRequest("Request body must be a JSON object.")
        return body

    def _json(self, status, payload):
        data = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self._common_headers()
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _static(self, url_path):
        relative = url_path.lstrip("/") or "index.html"
        target = (STATIC_DIR / relative).resolve()
        if not target.is_relative_to(STATIC_DIR) or not target.is_file():
            return self._json(404, {"error": "Not found."})
        content_type = STATIC_TYPES.get(target.suffix.lower(), "application/octet-stream")
        data = target.read_bytes()
        self.send_response(200)
        self._common_headers()
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(data)

    def _common_headers(self):
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy", CSP)


def main():
    parser = argparse.ArgumentParser(description="Try-On Studio server")
    parser.add_argument("--host", default="127.0.0.1",
                        help="Address to listen on. Keep 127.0.0.1 unless you understand the risk.")
    parser.add_argument("--port", type=int, default=8001)
    args = parser.parse_args()

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    state = "ready" if gemini.is_configured() else "GEMINI_API_KEY NOT SET (AI features disabled)"
    print(f"Try-On Studio on http://{args.host}:{args.port}  [{state}]")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
