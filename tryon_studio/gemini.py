"""Minimal Gemini REST client. Standard library only.

The API key is read from the GEMINI_API_KEY environment variable on the server.
It is sent only in the X-goog-api-key header to generativelanguage.googleapis.com
and is never returned to the browser.
"""

import base64
import json
import os
import urllib.error
import urllib.request

API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"
ANALYZE_MODEL = os.environ.get("GEMINI_ANALYZE_MODEL", "gemini-3.5-flash")
IMAGE_MODEL = os.environ.get("GEMINI_IMAGE_MODEL", "gemini-2.5-flash-image")
TIMEOUT_SECONDS = 150


class GeminiError(Exception):
    """An error that can be shown to the user. `status` is the HTTP code to return."""

    def __init__(self, message, status=502):
        super().__init__(message)
        self.status = status


def api_key():
    return os.environ.get("GEMINI_API_KEY", "").strip()


def is_configured():
    return bool(api_key())


# ----------------------------------------------------------------- HTTP call

def generate(model, parts, generation_config):
    """Call models.generateContent and return the parsed JSON response."""
    key = api_key()
    if not key:
        raise GeminiError("GEMINI_API_KEY is not set on the server.", 503)

    body = json.dumps({
        "contents": [{"role": "user", "parts": parts}],
        "generationConfig": generation_config,
    }).encode("utf-8")
    url = f"{API_BASE}/{model}:generateContent"
    request = urllib.request.Request(
        url,
        data=body,
        method="POST",
        headers={"Content-Type": "application/json", "X-goog-api-key": key},
    )
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        raise GeminiError(f"Gemini returned HTTP {err.code}: {_error_detail(err)}", 502) from None
    except urllib.error.URLError as err:
        raise GeminiError(f"Could not reach Gemini: {err.reason}", 502) from None
    except (TimeoutError, json.JSONDecodeError) as err:
        raise GeminiError(f"Gemini request failed: {err}", 502) from None


def _error_detail(err):
    try:
        raw = err.read().decode("utf-8", "replace")
        message = json.loads(raw).get("error", {}).get("message", raw)
    except Exception:
        message = str(err.reason)
    return str(message)[:300]


# ------------------------------------------------------- response helpers

def _parts(data):
    candidates = data.get("candidates") or []
    if not candidates:
        reason = (data.get("promptFeedback") or {}).get("blockReason", "unknown")
        raise GeminiError(f"Gemini returned no result (blocked: {reason}). Try another photo.", 422)
    content = candidates[0].get("content") or {}
    return content.get("parts") or []


def first_text(data):
    text = "".join(part.get("text", "") for part in _parts(data) if "text" in part)
    return text.strip()


def first_image(data):
    """Return (mime_type, base64_data) for the first image part, or None."""
    for part in _parts(data):
        inline = part.get("inlineData") or part.get("inline_data")
        if inline and inline.get("data"):
            mime = inline.get("mimeType") or inline.get("mime_type") or "image/png"
            return mime, inline["data"]
    return None


def b64(raw_bytes):
    return base64.b64encode(raw_bytes).decode("ascii")


def inline_image_part(raw_bytes, mime):
    return {"inlineData": {"mimeType": mime, "data": b64(raw_bytes)}}
