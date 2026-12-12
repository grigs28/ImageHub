"""中心「预热」与模型可用性接口测试（0.39.43 抽屉逐项补齐）。"""
import json
import os
import tempfile
import time
import unittest
from unittest import mock

TMP = tempfile.mkdtemp(prefix="imagehub-preload-")
os.environ.setdefault("IMAGEHUB_SETTINGS", os.path.join(TMP, "settings.json"))
os.environ.setdefault("IMAGEHUB_DB", os.path.join(TMP, "imagehub.db"))
os.environ.setdefault("IMAGEHUB_THUMBS", os.path.join(TMP, "thumbs"))
os.environ.setdefault("IMAGEHUB_RUN", os.path.join(TMP, "run"))
os.environ.setdefault("IMAGEHUB_OUTPUT", os.path.join(TMP, "output"))
os.environ["IMAGEHUB_ADMIN_TOKEN"] = "test-admin-token"

import app as imagehub  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

ADMIN = {"X-Admin-Token": "test-admin-token"}


def _server(sid):
    return {"id": sid, "label": sid, "address": "192.168.0.99",
            "enabled": True, "drain": False, "domains": {},
            "agent_token_hash": imagehub._agent_hash("tok-a"),
            "managed_gpus_cached": [0], "gpus_cached": [0],
            "gpus_cached_at": time.time(), "config_revision": 0}


class _Resp:
    def __init__(self, raw=b"{}"):
        self.raw = raw
        self.status = 200

    def read(self, n=None):
        return self.raw

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class ServerPreloadTests(unittest.TestCase):
    def setUp(self):
        self._old_servers = imagehub._settings.get("servers")
        self._old_file = imagehub.SETTINGS_FILE
        self.dir = tempfile.mkdtemp(prefix="imagehub-preload-case-")
        imagehub.SETTINGS_FILE = os.path.join(self.dir, "settings.json")
        imagehub._settings["servers"] = [_server("srv-a")]
        self.c = TestClient(imagehub.app)

    def tearDown(self):
        imagehub.SETTINGS_FILE = self._old_file
        imagehub._settings["servers"] = self._old_servers or []

    def test_local_dispatch_img(self):
        with mock.patch.object(imagehub, "_do_preload_model",
                               return_value={"ok": True, "model": "qwen"}) as fn:
            r = self.c.post("/api/servers/local/preload",
                            json={"domain": "IMG", "model": "qwen"},
                            headers=ADMIN)
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["model"], "qwen")
        fn.assert_called_once_with("qwen")

    def test_local_dispatch_asr(self):
        with mock.patch.object(imagehub, "_do_preload_asr",
                               return_value={"ok": True, "model": "paraformer-zh"}) as fn:
            r = self.c.post("/api/servers/local/preload",
                            json={"domain": "ASR", "model": "paraformer-zh"},
                            headers=ADMIN)
        self.assertEqual(r.status_code, 200)
        fn.assert_called_once_with("paraformer-zh")

    def test_bad_domain(self):
        r = self.c.post("/api/servers/local/preload",
                        json={"domain": "OCR", "model": "x"}, headers=ADMIN)
        self.assertEqual(r.status_code, 400)

    def test_remote_proxy_headers_and_body(self):
        seen = {}

        def fake_urlopen(req, timeout=None):
            seen["url"] = req.full_url
            seen["headers"] = dict(req.header_items())
            seen["body"] = json.loads(req.data.decode())
            return _Resp(b'{"ok": true, "model": "qwen"}')

        with mock.patch.object(imagehub, "_agent_plain_tokens",
                               return_value={"srv-a": "tok-a"}), \
                mock.patch.object(imagehub, "_agent_host",
                                  return_value="127.0.0.1"), \
                mock.patch.object(imagehub, "_agent_port",
                                  return_value=5578), \
                mock.patch.object(imagehub._AGENT_OPENER, "open",
                                  side_effect=fake_urlopen):
            r = self.c.post("/api/servers/srv-a/preload",
                            json={"domain": "TTS", "model": "cosyvoice3"},
                            headers=ADMIN)
        self.assertEqual(r.status_code, 200)
        self.assertTrue(seen["url"].endswith(
            "/agent/proxy/5569/api/internal/preload"))
        self.assertEqual(seen["body"], {"domain": "TTS", "model": "cosyvoice3"})
        self.assertEqual(seen["headers"].get("X-agent-token"), "tok-a")

    def test_availability_remote(self):
        with mock.patch.object(imagehub, "_agent_plain_tokens",
                               return_value={"srv-a": "tok-a"}), \
                mock.patch.object(imagehub, "_agent_host",
                                  return_value="127.0.0.1"), \
                mock.patch.object(imagehub, "_agent_port",
                                  return_value=5578), \
                mock.patch.object(imagehub, "_agent_get_json",
                                  return_value={"models": {
                                      "paraformer-zh": {"available": True},
                                      "x": {"available": False}}}):
            r = self.c.get("/api/servers/srv-a/availability", headers=ADMIN)
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["asr"],
                         {"paraformer-zh": True, "x": False})

    def test_node_allowlist_has_preload(self):
        self.assertTrue(imagehub._node_allowed("/api/internal/preload"))
        self.assertFalse(imagehub._node_allowed("/api/internal/other"))

    def test_agent_opener_rejects_redirect(self):
        """预热代理用 _AGENT_OPENER，重定向必须被拒绝（防止 Agent token 外泄）。"""
        h = imagehub._NoRedirect()
        self.assertIsNone(h.redirect_request(
            None, None, 302, "Found", {}, "http://evil.example/"))
