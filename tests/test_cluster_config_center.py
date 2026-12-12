import os
import tempfile
import time
import unittest
from unittest import mock

TMP = tempfile.mkdtemp(prefix="imagehub-cluster-cfg-")
os.environ.setdefault("IMAGEHUB_SETTINGS", os.path.join(TMP, "settings.json"))
os.environ.setdefault("IMAGEHUB_DB", os.path.join(TMP, "imagehub.db"))
os.environ.setdefault("IMAGEHUB_THUMBS", os.path.join(TMP, "thumbs"))
os.environ.setdefault("IMAGEHUB_RUN", os.path.join(TMP, "run"))
os.environ.setdefault("IMAGEHUB_OUTPUT", os.path.join(TMP, "output"))
os.environ["IMAGEHUB_ADMIN_TOKEN"] = "test-admin-token"

import app as imagehub  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

ADMIN = {"X-Admin-Token": "test-admin-token"}


def _server(sid, token, mg=(0,), domains=None, enabled=True):
    return {"id": sid, "label": sid, "address": "192.168.0.99",
            "enabled": enabled, "drain": False,
            "domains": domains or {},
            "agent_token_hash": imagehub._agent_hash(token),
            "managed_gpus_cached": list(mg),
            "gpus_cached": list(mg),
            "gpus_cached_at": time.time(),
            "config_epoch": "ep-" + sid, "config_revision": 0}


class ClusterConfigCenterTests(unittest.TestCase):
    def setUp(self):
        self._old_servers = imagehub._settings.get("servers")
        self._old_local_hash = imagehub._settings.get("local_agent_token_hash")
        self._old_settings_file = imagehub.SETTINGS_FILE
        self._dir = tempfile.mkdtemp(prefix="imagehub-cluster-center-")
        imagehub.SETTINGS_FILE = os.path.join(self._dir, "settings.json")
        imagehub._settings["servers"] = [
            _server("srv-a", "tok-a"),
            _server("srv-b", "tok-b"),
        ]
        imagehub._settings["local_agent_token_hash"] = ""
        self.c = TestClient(imagehub.app)

    def tearDown(self):
        imagehub.SETTINGS_FILE = self._old_settings_file
        imagehub._settings["servers"] = self._old_servers or []
        imagehub._settings["local_agent_token_hash"] = self._old_local_hash or ""

    def _patch(self, sid, body):
        return self.c.patch(f"/api/servers/{sid}", json=body, headers=ADMIN)

    def test_token_isolated_and_only_managed(self):
        imagehub._settings["servers"][0]["domains"] = {
            "IMG": {"enabled": True, "managed": True,
                    "models": {"qwen": {"gpus": [0], "workers": 1}}},
            "ASR": {"enabled": True, "managed": False,
                    "models": {"paraformer-zh": {"gpus": [0], "workers": 1}}},
        }
        r = self.c.get("/api/cluster/config",
                       headers={"X-Agent-Token": "tok-a"})
        self.assertEqual(r.status_code, 200)
        d = r.json()
        self.assertEqual(d["server_id"], "srv-a")
        self.assertEqual(set(d["domains"]), {"IMG"})
        self.assertEqual(d["domains"]["IMG"]["models"]["qwen"]["gpus"], [0])
        self.assertNotIn("srv-b", r.text)
        # 无 token / 错误 token 一律 401
        self.assertEqual(self.c.get("/api/cluster/config").status_code, 401)
        self.assertEqual(self.c.get(
            "/api/cluster/config",
            headers={"X-Agent-Token": "nope"}).status_code, 401)

    def test_disabled_server_token_rejected(self):
        imagehub._settings["servers"][0]["enabled"] = False
        r = self.c.get("/api/cluster/config",
                       headers={"X-Agent-Token": "tok-a"})
        self.assertEqual(r.status_code, 401)

    def test_disabled_managed_domain_still_returned(self):
        imagehub._settings["servers"][0]["domains"] = {
            "TTS": {"enabled": False, "managed": True,
                    "models": {"cosyvoice3": {"gpus": [0], "cards": 1,
                                              "workers": 2,
                                              "concurrency": 2}},
                    "tts_gpu_workers": {"0": 1}},
        }
        d = self.c.get("/api/cluster/config",
                       headers={"X-Agent-Token": "tok-a"}).json()
        self.assertFalse(d["domains"]["TTS"]["enabled"])
        self.assertEqual(d["domains"]["TTS"]["tts_gpu_workers"], {"0": 1})

    def test_patch_models_bumps_revision_keeps_epoch(self):
        r = self._patch("srv-a", {"domains": {"IMG": {
            "enabled": True,
            "models": {"qwen": {"gpus": [0], "workers": 2}}}}})
        self.assertEqual(r.status_code, 200, r.text)
        s = imagehub._server_cfg_by_id("srv-a")
        assert s is not None
        self.assertEqual(s["config_revision"], 1)
        self.assertEqual(s["config_epoch"], "ep-srv-a")
        d = self.c.get("/api/cluster/config",
                       headers={"X-Agent-Token": "tok-a"}).json()
        self.assertEqual(d["revision"], 1)
        self.assertEqual(d["domains"]["IMG"]["models"]["qwen"]["workers"], 2)

    def test_accepts_actual_gpu_outside_managed_list(self):
        # 简化口径：调度范围 = 节点实际 GPU，不受历史 managed_gpus 限制
        imagehub._settings["servers"][0]["managed_gpus_cached"] = [0]
        imagehub._settings["servers"][0]["gpus_cached"] = [0, 1, 2, 3]
        r = self._patch("srv-a", {"domains": {"IMG": {
            "models": {"qwen": {"gpus": [2], "workers": 1}}}}})
        self.assertEqual(r.status_code, 200, r.text)
        d = self.c.get("/api/cluster/config",
                       headers={"X-Agent-Token": "tok-a"}).json()
        self.assertEqual(d["domains"]["IMG"]["models"]["qwen"]["gpus"], [2])

    def test_api_store_roundtrip(self):
        r = self._patch("srv-a", {"domains": {"IMG": {
            "models": {"qwen": {"gpus": [0], "workers": 1}},
            "api_store": False}}})
        self.assertEqual(r.status_code, 200, r.text)
        d = self.c.get("/api/cluster/config",
                       headers={"X-Agent-Token": "tok-a"}).json()
        self.assertIs(d["domains"]["IMG"]["api_store"], False)

    def test_vid_timeout_roundtrip(self):
        r = self._patch("srv-a", {"domains": {"VID": {
            "models": {"h3v": {"gpus": [0], "workers": 1}},
            "video_timeout_s": 0}}})
        self.assertEqual(r.status_code, 200, r.text)
        d = self.c.get("/api/cluster/config",
                       headers={"X-Agent-Token": "tok-a"}).json()
        self.assertEqual(d["domains"]["VID"]["video_timeout_s"], 0)

    def test_ocr_domain_api_store_and_timeout(self):
        r = self._patch("srv-a", {"domains": {"OCR": {
            "enabled": True, "api_store": False, "timeout_s": 120}}})
        self.assertEqual(r.status_code, 200, r.text)
        d = self.c.get("/api/cluster/config",
                       headers={"X-Agent-Token": "tok-a"}).json()
        self.assertEqual(d["domains"]["OCR"]["api_store"], False)
        self.assertEqual(d["domains"]["OCR"]["timeout_s"], 120)

    def test_img_model_enabled_roundtrip(self):
        r = self._patch("srv-a", {"domains": {"IMG": {
            "models": {"qwen": {"gpus": [0], "workers": 1}},
            "model_enabled": {"qwen": False, "flux2klein": False}}}})
        self.assertEqual(r.status_code, 200, r.text)
        d = self.c.get("/api/cluster/config",
                       headers={"X-Agent-Token": "tok-a"}).json()
        self.assertIs(d["domains"]["IMG"]["model_enabled"]["qwen"], False)
        self.assertIs(d["domains"]["IMG"]["model_enabled"]["flux2klein"], False)

    def test_reject_gpu_outside_managed(self):
        r = self._patch("srv-a", {"domains": {"IMG": {
            "models": {"qwen": {"gpus": [3], "workers": 1}}}}})
        self.assertEqual(r.status_code, 400)

    def test_reject_model_in_wrong_domain(self):
        r = self._patch("srv-a", {"domains": {"VID": {
            "models": {"qwen": {"gpus": [0], "workers": 1}}}}})
        self.assertEqual(r.status_code, 400)

    def test_tts_requires_gpu_workers(self):
        r = self._patch("srv-a", {"domains": {"TTS": {
            "models": {"cosyvoice3": {"gpus": [0], "workers": 1}}}}})
        self.assertEqual(r.status_code, 400)

    def test_tts_ok_with_gpu_workers(self):
        r = self._patch("srv-a", {"domains": {"TTS": {
            "models": {"cosyvoice3": {"gpus": [0], "workers": 2}},
            "tts_gpu_workers": {"0": 1}}}})
        self.assertEqual(r.status_code, 200, r.text)
        d = self.c.get("/api/cluster/config",
                       headers={"X-Agent-Token": "tok-a"}).json()
        self.assertEqual(d["domains"]["TTS"]["tts_gpu_workers"], {"0": 1})

    def test_token_collision_prefers_registered_server(self):
        # 历史状态：70 令牌与中心 local 令牌相同；应归属已注册服务器而不是 local
        imagehub._settings["local_agent_token_hash"] = imagehub._agent_hash(
            "tok-a")
        r = self.c.get("/api/cluster/config",
                       headers={"X-Agent-Token": "tok-a"})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["server_id"], "srv-a")

    def test_local_token_maps_to_local_and_empty_domains(self):
        imagehub._settings["local_agent_token_hash"] = imagehub._agent_hash(
            "tok-local")
        r = self.c.get("/api/cluster/config",
                       headers={"X-Agent-Token": "tok-local"})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["server_id"], "local")
        self.assertEqual(r.json()["domains"], {})


if __name__ == "__main__":
    unittest.main()


class ClusterGpuCacheTests(unittest.TestCase):
    def setUp(self):
        self._old = imagehub._settings.get("servers")
        imagehub._settings["servers"] = [_server("srv-a", "tok-a")]
        self.c = TestClient(imagehub.app)

    def tearDown(self):
        imagehub._settings["servers"] = self._old or []
        with imagehub._agent_status_lock:
            imagehub._agent_status.pop("srv-a", None)

    def test_stale_cache_not_authorized(self):
        imagehub._settings["servers"][0]["gpus_cached_at"] = 0
        r = self.c.patch("/api/servers/srv-a", headers=ADMIN, json={
            "domains": {"IMG": {"models": {
                "qwen": {"gpus": [0], "workers": 1}}}}})
        self.assertEqual(r.status_code, 400)

    def test_reserved_gpus_rejected(self):
        imagehub._settings["servers"][0]["gpus_cached"] = [0, 1, 2]
        imagehub._settings["servers"][0]["gpus_cached_at"] = time.time()
        imagehub._settings["servers"][0]["reserved_gpus"] = [2]
        r = self.c.patch("/api/servers/srv-a", headers=ADMIN, json={
            "domains": {"IMG": {"models": {
                "qwen": {"gpus": [2], "workers": 1}}}}})
        self.assertEqual(r.status_code, 400)
        r = self.c.patch("/api/servers/srv-a", headers=ADMIN, json={
            "domains": {"IMG": {"models": {
                "qwen": {"gpus": [1], "workers": 1}}}}})
        self.assertEqual(r.status_code, 200, r.text)

    def test_online_empty_gpus_ignores_cache(self):
        srv = imagehub._settings["servers"][0]
        srv["gpus_cached"] = [0]
        srv["gpus_cached_at"] = time.time()
        with imagehub._agent_status_lock:
            imagehub._agent_status["srv-a"] = {
                "online": True, "gpus": [], "managed_gpus": [],
                "checked": time.time()}
        self.assertEqual(imagehub._server_managed_gpus(srv), [])

    def test_lease_managed_requires_live_agent(self):
        # 缓存再新也不能给租约；只有实时 Agent 上报才算
        imagehub._settings["servers"][0]["gpus_cached"] = [0, 1, 2, 3]
        imagehub._settings["servers"][0]["gpus_cached_at"] = time.time()
        self.assertEqual(imagehub._cluster_managed("srv-a"), [])


if __name__ == "__main__":
    unittest.main()


class ClusterFallbackTests(unittest.TestCase):
    def setUp(self):
        self._old = imagehub._settings.get("servers")
        imagehub._settings["servers"] = [_server("srv-a", "tok-a", mg=(0,))]
        self.c = TestClient(imagehub.app)

    def tearDown(self):
        imagehub._settings["servers"] = self._old or []
        with imagehub._agent_status_lock:
            imagehub._agent_status.pop("srv-a", None)

    def test_fallback_accepts_known_model(self):
        r = self.c.patch("/api/servers/srv-a", headers=ADMIN, json={
            "domains": {"IMG": {"models": {
                "qwen": {"gpus": [0], "workers": 1}}, "fallback": "zimage"}}})
        self.assertEqual(r.status_code, 200, r.text)

    def test_fallback_rejects_model_outside_domain(self):
        r = self.c.patch("/api/servers/srv-a", headers=ADMIN, json={
            "domains": {"IMG": {"models": {
                "qwen": {"gpus": [0], "workers": 1}},
                "fallback": "cosyvoice3"}}})
        self.assertEqual(r.status_code, 400)


class ServerConfigEndpointTests(unittest.TestCase):
    """GET /api/servers/{sid}/config：中心预填节点当前生效配置。"""

    def setUp(self):
        self._old_servers = imagehub._settings.get("servers")
        self._saved = {k: imagehub._settings.get(k)
                       for k in imagehub._EFFECTIVE_CFG_KEYS}
        imagehub._settings["servers"] = [_server("srv-a", "tok-a")]
        self.c = TestClient(imagehub.app)

    def tearDown(self):
        imagehub._settings["servers"] = self._old_servers or []
        for k, v in self._saved.items():
            if v is None:
                imagehub._settings.pop(k, None)
            else:
                imagehub._settings[k] = v

    def test_local_returns_effective(self):
        imagehub._settings["img_models"] = {
            "qwen": {"gpus": [0], "workers": 2}}
        imagehub._settings["tts_models"] = {
            "qwen3-tts": {"gpus": [0], "workers": 1}}
        imagehub._settings["tts_gpu_workers"] = {"0": 1}
        imagehub._settings["asr_models"] = {}
        imagehub._settings["img_fallback"] = "zimage"
        imagehub._settings["tts_fallback"] = ""
        imagehub._settings["asr_fallback"] = "paraformer-zh"
        r = self.c.get("/api/servers/local/config", headers=ADMIN)
        self.assertEqual(r.status_code, 200, r.text)
        d = r.json()
        self.assertTrue(d["ok"])
        eff = d["effective"]
        self.assertEqual(set(eff), set(imagehub._EFFECTIVE_CFG_KEYS))
        self.assertEqual(eff["img_models"]["qwen"]["workers"], 2)
        self.assertEqual(eff["tts_gpu_workers"], {"0": 1})
        self.assertEqual(eff["img_fallback"], "zimage")
        self.assertIn("applied", d)
        self.assertNotIn("servers", r.text)

    def test_remote_proxies_to_agent_and_normalizes(self):
        sample = {
            "ok": True,
            "pull_enabled": True,
            "effective": {
                "img_models": {"qwen": {"gpus": [0, 1], "workers": 1}},
                "tts_models": {}, "tts_gpu_workers": {"0": 2},
                "asr_models": {}, "img_fallback": "",
                "tts_fallback": "", "asr_fallback": "paraformer-zh"},
            "epoch": "ep-70", "revision": 7, "applied_at": 123.0,
            "pending_restart": ["IMG/VID"], "last_error": ""}
        calls = {}

        def fake_get(url, tok, timeout=3):
            calls["url"] = url
            calls["tok"] = tok
            return sample

        with mock.patch.object(
                imagehub, "_agent_plain_tokens",
                return_value={"srv-a": "tok-a"}), \
                mock.patch.object(imagehub, "_agent_get_json",
                                  side_effect=fake_get):
            r = self.c.get("/api/servers/srv-a/config", headers=ADMIN)
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(
            calls["url"],
            "http://192.168.0.99:5578/agent/proxy/5569/api/config/status")
        self.assertEqual(calls["tok"], "tok-a")
        d = r.json()
        self.assertTrue(d["ok"])
        self.assertEqual(d["effective"], sample["effective"])
        self.assertEqual(d["applied"]["epoch"], "ep-70")
        self.assertEqual(d["applied"]["revision"], 7)
        self.assertEqual(d["applied"]["pending_restart"], ["IMG/VID"])
        self.assertNotIn("tok-a", r.text)

    def test_remote_agent_failure_returns_502(self):
        with mock.patch.object(
                imagehub, "_agent_plain_tokens",
                return_value={"srv-a": "tok-a"}), \
                mock.patch.object(imagehub, "_agent_get_json",
                                  side_effect=OSError("connection refused")):
            r = self.c.get("/api/servers/srv-a/config", headers=ADMIN)
        self.assertEqual(r.status_code, 502)
        self.assertNotIn("tok-a", r.text)

    def test_missing_server_404(self):
        r = self.c.get("/api/servers/nope/config", headers=ADMIN)
        self.assertEqual(r.status_code, 404)

    def test_missing_token_503(self):
        with mock.patch.object(imagehub, "_agent_plain_tokens",
                               return_value={}):
            r = self.c.get("/api/servers/srv-a/config", headers=ADMIN)
        self.assertEqual(r.status_code, 503)
        self.assertNotIn("tok-a", r.text)

    def test_requires_admin(self):
        r = self.c.get("/api/servers/local/config")
        self.assertEqual(r.status_code, 403)
