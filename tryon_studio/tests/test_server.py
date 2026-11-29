"""Offline tests for Try-On Studio. No network and no real API key needed.

Run:  python tryon_studio/tests/test_server.py
"""

import base64
import http.client
import json
import os
import sys
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import ai  # noqa: E402
import gemini  # noqa: E402
import server  # noqa: E402
from gemini import GeminiError  # noqa: E402

PNG_1PX = base64.b64encode(
    bytes.fromhex(
        "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c489"
        "0000000d49444154789c6360f8ffff3f0005fe02fea7d5c4f40000000049454e44ae426082"
    )
).decode()
DATA_PNG = f"data:image/png;base64,{PNG_1PX}"


class NormalizeTests(unittest.TestCase):
    def test_unknown_enum_values_fall_back_to_defaults(self):
        bp = ai.normalize_blueprint({
            "body_build": "giant", "hair_style": "mohawk", "top_type": "tuxedo",
            "bottom_type": "skirt", "gender_presentation": "", "height_category": "tall",
        })
        self.assertEqual(bp["body_build"], "average")
        self.assertEqual(bp["hair_style"], "short")
        self.assertEqual(bp["top_type"], "t-shirt")
        self.assertEqual(bp["bottom_type"], "jeans")
        self.assertEqual(bp["gender_presentation"], "neutral")
        self.assertEqual(bp["height_category"], "tall")

    def test_bad_hex_colours_are_replaced(self):
        bp = ai.normalize_blueprint({"skin_tone_hex": "red", "hair_color_hex": "#ABCDEF", "top_color_hex": "#12345"})
        self.assertEqual(bp["skin_tone_hex"], ai.COLOR_FIELDS["skin_tone_hex"])
        self.assertEqual(bp["hair_color_hex"], "#abcdef")
        self.assertEqual(bp["top_color_hex"], ai.COLOR_FIELDS["top_color_hex"])

    def test_glasses_must_be_true_boolean(self):
        self.assertIs(ai.normalize_blueprint({"glasses": "yes"})["glasses"], False)
        self.assertIs(ai.normalize_blueprint({"glasses": True})["glasses"], True)

    def test_non_object_is_rejected(self):
        with self.assertRaises(GeminiError):
            ai.normalize_blueprint(["not", "an", "object"])

    def test_summary_is_capped(self):
        self.assertEqual(len(ai.normalize_blueprint({"summary": "x" * 999})["summary"]), 200)


class ImageValidationTests(unittest.TestCase):
    def test_accepts_png(self):
        raw, mime = server.parse_image(DATA_PNG, "image")
        self.assertEqual(mime, "image/png")
        self.assertTrue(raw.startswith(b"\x89PNG"))

    def test_rejects_non_data_url(self):
        with self.assertRaises(server.BadRequest):
            server.parse_image("https://example.com/a.png", "image")

    def test_rejects_svg_and_gif(self):
        for mime in ("image/svg+xml", "image/gif"):
            with self.assertRaises(server.BadRequest):
                server.parse_image(f"data:{mime};base64,AAAA", "image")

    def test_rejects_bad_base64(self):
        with self.assertRaises(server.BadRequest):
            server.parse_image("data:image/png;base64,@@@@", "image")

    def test_rejects_oversize_image(self):
        big = "data:image/png;base64," + base64.b64encode(b"\0" * (server.MAX_IMAGE_BYTES + 1)).decode()
        with self.assertRaises(server.BadRequest):
            server.parse_image(big, "image")


class HttpTests(unittest.TestCase):
    """Runs the real HTTP server on a random port. Gemini is replaced by a fake."""

    @classmethod
    def setUpClass(cls):
        cls.httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        cls.port = cls.httpd.server_address[1]
        threading.Thread(target=cls.httpd.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def request(self, method, path, body=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        payload = json.dumps(body).encode() if body is not None else None
        headers = {"Content-Type": "application/json"} if payload else {}
        conn.request(method, path, body=payload, headers=headers)
        resp = conn.getresponse()
        data = resp.read()
        headers_out = dict(resp.getheaders())
        conn.close()
        return resp.status, data, headers_out

    def test_status_reports_missing_key(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            status, data, _ = self.request("GET", "/api/status")
        self.assertEqual(status, 200)
        body = json.loads(data)
        self.assertFalse(body["configured"])
        self.assertNotIn("key", json.dumps(body).lower())

    def test_ai_routes_return_503_without_key(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            status, data, _ = self.request("POST", "/api/character", {"image": DATA_PNG})
        self.assertEqual(status, 503)
        self.assertIn("GEMINI_API_KEY", json.loads(data)["error"])

    def test_character_route_uses_model_output(self):
        fake = {"candidates": [{"content": {"parts": [{"text": json.dumps({
            "gender_presentation": "feminine", "body_build": "slim", "height_category": "tall",
            "skin_tone_hex": "#8D5524", "hair_style": "long", "hair_color_hex": "#101010",
            "glasses": True, "top_type": "hoodie", "top_color_hex": "#ff0000",
            "bottom_type": "shorts", "bottom_color_hex": "#00ff00", "summary": "Test person.",
        })}]}}]}
        with mock.patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}), \
             mock.patch.object(gemini, "generate", return_value=fake) as gen:
            status, data, _ = self.request("POST", "/api/character", {"image": DATA_PNG})
        self.assertEqual(status, 200)
        bp = json.loads(data)["blueprint"]
        self.assertEqual(bp["hair_style"], "long")
        self.assertEqual(bp["skin_tone_hex"], "#8d5524")
        self.assertTrue(bp["glasses"])
        # The request must ask for JSON matching the schema, and carry the photo as inline data.
        args = gen.call_args[0]
        parts = args[1]
        self.assertIn("inlineData", parts[0])
        self.assertEqual(args[2]["responseMimeType"], "application/json")
        self.assertIn("responseSchema", args[2])

    def test_tryon_route_sends_two_images_and_returns_data_url(self):
        out_png = base64.b64encode(b"\x89PNG\r\n\x1a\nfake").decode()
        fake = {"candidates": [{"content": {"parts": [
            {"text": "done"}, {"inlineData": {"mimeType": "image/png", "data": out_png}}]}}]}
        with mock.patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}), \
             mock.patch.object(gemini, "generate", return_value=fake) as gen:
            status, data, _ = self.request("POST", "/api/tryon", {
                "person": DATA_PNG, "garment": DATA_PNG, "garmentType": "top", "note": "tuck it in",
            })
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(data)["image"], f"data:image/png;base64,{out_png}")
        args = gen.call_args[0]
        self.assertEqual(args[0], gemini.IMAGE_MODEL)
        self.assertEqual(sum("inlineData" in p for p in args[1]), 2)
        self.assertIn("TEXT", args[2]["responseModalities"])
        self.assertIn("tuck it in", args[1][-1]["text"])

    def test_tryon_rejects_unknown_garment_type(self):
        status, data, _ = self.request("POST", "/api/tryon", {
            "person": DATA_PNG, "garment": DATA_PNG, "garmentType": "<script>",
        })
        self.assertEqual(status, 400)

    def test_gemini_no_image_is_reported(self):
        with mock.patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}), \
             mock.patch.object(gemini, "generate", return_value={"candidates": [{"content": {"parts": [{"text": "I cannot"}]}}]}):
            status, data, _ = self.request("POST", "/api/portrait", {"blueprint": {}})
        self.assertEqual(status, 422)
        self.assertIn("did not produce an image", json.loads(data)["error"])

    def test_static_index_has_security_headers(self):
        status, data, headers = self.request("GET", "/")
        self.assertEqual(status, 200)
        self.assertIn(b"Try-On Studio", data)
        self.assertIn("Content-Security-Policy", headers)
        self.assertIn("'sha256-", headers["Content-Security-Policy"])  # import map allowed by hash
        self.assertNotIn("unsafe-inline'; img", headers["Content-Security-Policy"].split("script-src")[1].split(";")[0])
        self.assertEqual(headers["X-Content-Type-Options"], "nosniff")

    def test_path_traversal_is_blocked(self):
        status, _, _ = self.request("GET", "/../server.py")
        self.assertEqual(status, 404)
        status, _, _ = self.request("GET", "/%2e%2e/server.py")
        self.assertEqual(status, 404)

    def test_unknown_api_route(self):
        status, _, _ = self.request("POST", "/api/nope", {})
        self.assertEqual(status, 404)

    def test_non_json_body(self):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        conn.request("POST", "/api/character", body=b"not json", headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        self.assertEqual(resp.status, 400)
        conn.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
