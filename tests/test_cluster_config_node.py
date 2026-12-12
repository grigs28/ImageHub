import json
import os
import stat
import tempfile
import unittest
from unittest import mock

TMP = tempfile.mkdtemp(prefix="imagehub-cluster-node-")
os.environ.setdefault("IMAGEHUB_SETTINGS", os.path.join(TMP, "settings.json"))
os.environ.setdefault("IMAGEHUB_DB", os.path.join(TMP, "imagehub.db"))
os.environ.setdefault("IMAGEHUB_RUN", os.path.join(TMP, "run"))
os.environ.setdefault("IMAGEHUB_OUTPUT", os.path.join(TMP, "output"))

import app as imagehub  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402


def _snap(rev, epoch="e1", domains=None):
    return {"ok": True, "schema_version": 1, "server_id": "srv-a",
            "epoch": epoch, "revision": rev,
            "domains": domains or {}}


class ClusterConfigNodeTests(unittest.TestCase):
    def setUp(self):
        self._old_settings = imagehub._settings
        self._old_settings_file = imagehub.SETTINGS_FILE
        self._old_cache = imagehub.CLUSTER_CONFIG_CACHE
        self._old_cfg = dict(imagehub._CLUSTER_CFG)
        self.dir = tempfile.mkdtemp(prefix="imagehub-cluster-node-case-")
        imagehub.SETTINGS_FILE = os.path.join(self.dir, "settings.json")
        imagehub.CLUSTER_CONFIG_CACHE = os.path.join(
            self.dir, "cluster-config.json")
        imagehub._settings = imagehub._load_settings()
        imagehub._settings["managed_gpus"] = [0]
        imagehub._settings["img_models"] = {}
        imagehub._settings["tts_models"] = {}
        imagehub._settings["tts_gpu_workers"] = {"0": 1}
        imagehub._settings["asr_models"] = {}
        imagehub._CLUSTER_CFG.update({
            "epoch": "", "revision": 0, "applied_at": 0.0,
            "last_try": 0.0, "last_error": "", "pending_restart": [],
            "loaded": True})
        self.p = mock.patch.object(imagehub, "_gpu_indices", return_value=[0])
        self.p.start()

    def tearDown(self):
        self.p.stop()
        imagehub._settings = self._old_settings
        imagehub.SETTINGS_FILE = self._old_settings_file
        imagehub.CLUSTER_CONFIG_CACHE = self._old_cache
        imagehub._CLUSTER_CFG.clear()
        imagehub._CLUSTER_CFG.update(self._old_cfg)

    def test_apply_img_and_cache_permissions(self):
        d = _snap(2, domains={"IMG": {"enabled": True, "models": {
            "qwen": {"gpus": [0], "workers": 2}}}})
        self.assertEqual(imagehub._cluster_cfg_apply(d), "applied")
        self.assertEqual(imagehub._settings["img_models"]["qwen"]["gpus"], [0])
        self.assertEqual(imagehub._settings["img_models"]["qwen"]["workers"], 2)
        self.assertEqual(imagehub._CLUSTER_CFG["revision"], 2)
        self.assertIn("IMG/VID", imagehub._CLUSTER_CFG["pending_restart"])
        mode = stat.S_IMODE(os.stat(imagehub.CLUSTER_CONFIG_CACHE).st_mode)
        self.assertEqual(mode, 0o600)
        with open(imagehub.CLUSTER_CONFIG_CACHE, encoding="utf-8") as f:
            self.assertEqual(json.load(f)["applied"]["revision"], 2)

    def test_same_revision_unchanged(self):
        d = _snap(2, domains={"IMG": {"enabled": True, "models": {
            "qwen": {"gpus": [0], "workers": 1}}}})
        imagehub._cluster_cfg_apply(d)
        self.assertEqual(imagehub._cluster_cfg_apply(d), "unchanged")

    def test_epoch_change_allows_lower_revision(self):
        imagehub._cluster_cfg_apply(_snap(5, epoch="e1", domains={}))
        d = _snap(1, epoch="e2", domains={"ASR": {"enabled": True, "models": {
            "paraformer-zh": {"gpus": [0], "workers": 1}}}})
        self.assertEqual(imagehub._cluster_cfg_apply(d), "applied")
        self.assertEqual(imagehub._CLUSTER_CFG["epoch"], "e2")
        self.assertEqual(imagehub._settings["asr_models"]["paraformer-zh"],
                         {"gpus": [0], "cards": 1, "workers": 1,
                          "concurrency": 1})

    def test_reject_gpu_outside_managed_keeps_settings(self):
        before = json.dumps(imagehub._settings, sort_keys=True)
        d = _snap(3, domains={"IMG": {"enabled": True, "models": {
            "qwen": {"gpus": [3], "workers": 1}}}})
        with self.assertRaises(ValueError):
            imagehub._cluster_cfg_apply(d)
        self.assertEqual(json.dumps(imagehub._settings, sort_keys=True), before)
        self.assertEqual(imagehub._CLUSTER_CFG["revision"], 0)

    def test_tts_busy_keeps_pending(self):
        with mock.patch.object(imagehub, "_apply_tts_worker_specs",
                               side_effect=Exception("busy")):
            d = _snap(4, domains={"TTS": {
                "enabled": True,
                "models": {"cosyvoice3": {"gpus": [0], "workers": 2}},
                "tts_gpu_workers": {"0": 1}}})
            self.assertEqual(imagehub._cluster_cfg_apply(d), "applied")
        self.assertIn("TTS", imagehub._CLUSTER_CFG["pending_restart"])
        self.assertEqual(imagehub._CLUSTER_CFG["last_error"], "busy")
        self.assertEqual(imagehub._settings["tts_gpu_workers"], {"0": 1})
        self.assertEqual(
            imagehub._settings["tts_models"]["cosyvoice3"]["workers"], 2)

    def test_save_preserves_settings_mode(self):
        imagehub._settings["backend"] = "direct"
        self.assertTrue(imagehub._save_settings())
        os.chmod(imagehub.SETTINGS_FILE, 0o640)
        self.assertTrue(imagehub._save_settings())
        mode = stat.S_IMODE(os.stat(imagehub.SETTINGS_FILE).st_mode)
        self.assertEqual(mode, 0o640)

    def test_tts_apply_uses_worker_specs(self):
        d = _snap(4, domains={"TTS": {
            "enabled": True,
            "models": {"qwen3-tts": {"gpus": [0], "workers": 1}},
            "tts_gpu_workers": {"0": 1}}})
        with mock.patch.object(imagehub, "_tts_config_busy",
                               return_value=False), \
                mock.patch.object(imagehub, "_tts_stop"):
            self.assertEqual(imagehub._cluster_cfg_apply(d), "applied")
        self.assertEqual(imagehub.TTS_WORKERS,
                         [{"port": imagehub.TTS_PORT, "gpu": 0}])
        self.assertFalse(imagehub._CLUSTER_CFG["retry_pending"])

    def test_tts_failure_retries_same_revision(self):
        d = _snap(5, domains={"TTS": {
            "enabled": True,
            "models": {"qwen3-tts": {"gpus": [0], "workers": 1}},
            "tts_gpu_workers": {"0": 1}}})
        with mock.patch.object(imagehub, "_apply_tts_worker_specs",
                               side_effect=Exception("busy")):
            imagehub._cluster_cfg_apply(d)
        self.assertTrue(imagehub._CLUSTER_CFG["retry_pending"])
        with mock.patch.object(imagehub, "_tts_config_busy",
                               return_value=False), \
                mock.patch.object(imagehub, "_tts_stop"):
            self.assertEqual(imagehub._cluster_cfg_apply(d), "applied")
        self.assertFalse(imagehub._CLUSTER_CFG["retry_pending"])
        self.assertEqual(imagehub._CLUSTER_CFG["last_error"], "")

    def test_apply_api_store_per_domain(self):
        imagehub._settings["api_store"] = {"image": True, "video": True,
                                           "voice": True, "asr": True}
        d = _snap(8, domains={"IMG": {"enabled": True, "api_store": False,
                                      "models": {}}})
        self.assertEqual(imagehub._cluster_cfg_apply(d), "applied")
        self.assertFalse(imagehub._settings["api_store"]["image"])
        self.assertTrue(imagehub._settings["api_store"]["video"])

    def test_apply_vid_timeout(self):
        imagehub._settings["video_timeout_s"] = 600
        d = _snap(9, domains={"VID": {"enabled": True, "video_timeout_s": 0,
                                      "models": {"h3v": {"gpus": [0]}}}})
        self.assertEqual(imagehub._cluster_cfg_apply(d), "applied")
        self.assertEqual(imagehub._settings["video_timeout_s"], 0)

    def test_apply_model_enabled_and_tts_enabled(self):
        imagehub._settings["model_enabled"] = {"zimage": True}
        imagehub._settings["tts_enabled"] = True
        d = _snap(10, domains={
            "IMG": {"enabled": True, "model_enabled": {"qwen": False}},
            "TTS": {"enabled": False, "models": {},
                    "tts_gpu_workers": {"0": 1}}})
        self.assertEqual(imagehub._cluster_cfg_apply(d), "applied")
        self.assertFalse(imagehub._settings["model_enabled"]["qwen"])
        self.assertTrue(imagehub._settings["model_enabled"]["zimage"])
        self.assertFalse(imagehub._settings["tts_enabled"])

    def test_apply_local_domains_enabled(self):
        """抽屉的域启用必须落到节点 local_domains（不只是中心路由）。"""
        imagehub._settings["local_domains"] = {"IMG": True}
        d = _snap(11, domains={
            "TTS": {"enabled": False, "models": {},
                    "tts_gpu_workers": {"0": 1}},
            "ASR": {"enabled": True, "models": {}}})
        self.assertEqual(imagehub._cluster_cfg_apply(d), "applied")
        self.assertFalse(imagehub._settings["local_domains"]["TTS"])
        self.assertTrue(imagehub._settings["local_domains"]["ASR"])
        self.assertTrue(imagehub._settings["local_domains"]["IMG"])

    def test_save_failure_rolls_back(self):
        imagehub._settings["img_models"] = {
            "zimage": {"gpus": [0], "workers": 1}}
        with mock.patch.object(imagehub, "_save_settings", return_value=False):
            d = _snap(6, domains={"IMG": {"enabled": True, "models": {
                "qwen": {"gpus": [0], "workers": 1}}}})
            with self.assertRaises(RuntimeError):
                imagehub._cluster_cfg_apply(d)
        self.assertEqual(imagehub._settings["img_models"],
                         {"zimage": {"gpus": [0], "workers": 1}})
        self.assertEqual(imagehub._CLUSTER_CFG["revision"], 0)


class RefreshTests(unittest.TestCase):
    def setUp(self):
        self._old_cfg = dict(imagehub._CLUSTER_CFG)
        self._old_role = imagehub.APP_ROLE
        self._old_pull = imagehub.CLUSTER_CONFIG_PULL
        self._old_mg = imagehub._settings.get("managed_gpus")
        imagehub._CLUSTER_CFG.update({
            "epoch": "", "revision": 0, "applied_at": 0.0,
            "last_try": 0.0, "last_error": "", "pending_restart": [],
            "loaded": True})
        self.p = mock.patch.object(imagehub, "_gpu_indices", return_value=[0])
        self.p.start()
        imagehub._settings["managed_gpus"] = [0]

    def tearDown(self):
        self.p.stop()
        imagehub.APP_ROLE = self._old_role
        imagehub.CLUSTER_CONFIG_PULL = self._old_pull
        imagehub._settings["managed_gpus"] = self._old_mg
        imagehub._CLUSTER_CFG.clear()
        imagehub._CLUSTER_CFG.update(self._old_cfg)

    def test_refresh_disabled_by_default(self):
        imagehub.APP_ROLE = "node"
        imagehub.CLUSTER_CONFIG_PULL = False
        with mock.patch.object(imagehub, "_center_get_json") as g:
            imagehub._cluster_config_refresh(force=True)
            g.assert_not_called()

    def test_refresh_applies_and_never_raises(self):
        imagehub.APP_ROLE = "node"
        imagehub.CLUSTER_CONFIG_PULL = True
        d = _snap(7, domains={"IMG": {"enabled": True, "models": {
            "qwen": {"gpus": [0], "workers": 1}}}})
        with mock.patch.object(imagehub, "_center_get_json", return_value=d):
            imagehub._cluster_config_refresh(force=True)
        self.assertEqual(imagehub._settings["img_models"]["qwen"]["gpus"], [0])
        with mock.patch.object(imagehub, "_center_get_json",
                               side_effect=OSError("down")):
            imagehub._cluster_config_refresh(force=True)
        self.assertIn("down", imagehub._CLUSTER_CFG["last_error"])


class NodeConfigStatusTests(unittest.TestCase):
    """节点 GET /api/config/status 暴露 effective，且不泄漏敏感字段。"""

    def setUp(self):
        self._old_settings = imagehub._settings
        self._old_settings_file = imagehub.SETTINGS_FILE
        self._old_cfg = dict(imagehub._CLUSTER_CFG)
        self._old_role = imagehub.APP_ROLE
        imagehub.APP_ROLE = "node"
        self.dir = tempfile.mkdtemp(prefix="imagehub-cluster-status-")
        imagehub.SETTINGS_FILE = os.path.join(self.dir, "settings.json")
        imagehub._settings = imagehub._load_settings()
        imagehub._settings.update({
            "img_models": {"qwen": {"gpus": [0, 1], "workers": 1}},
            "tts_models": {"qwen3-tts": {"gpus": [0], "workers": 1}},
            "tts_gpu_workers": {"0": 2},
            "asr_models": {"paraformer-zh": {"gpus": [0], "workers": 1}},
            "img_fallback": "zimage", "tts_fallback": "",
            "asr_fallback": "paraformer-zh",
            "servers": [{"id": "srv-a",
                         "agent_token_hash": "SECRET-TOKEN-HASH"}],
        })
        imagehub._CLUSTER_CFG.update({
            "epoch": "ep-70", "revision": 9, "applied_at": 456.0,
            "last_try": 0.0, "last_error": "", "pending_restart": ["IMG/VID"],
            "loaded": True})
        self.c = TestClient(imagehub.app)

    def tearDown(self):
        imagehub._settings = self._old_settings
        imagehub.SETTINGS_FILE = self._old_settings_file
        imagehub._CLUSTER_CFG.clear()
        imagehub._CLUSTER_CFG.update(self._old_cfg)
        imagehub.APP_ROLE = self._old_role

    def test_status_includes_effective_without_secrets(self):
        r = self.c.get("/api/config/status")
        self.assertEqual(r.status_code, 200, r.text)
        d = r.json()
        self.assertEqual(d["revision"], 9)
        eff = d["effective"]
        self.assertEqual(set(eff), set(imagehub._EFFECTIVE_CFG_KEYS))
        self.assertEqual(eff["img_models"]["qwen"]["gpus"], [0, 1])
        self.assertEqual(eff["tts_gpu_workers"], {"0": 2})
        self.assertEqual(eff["img_fallback"], "zimage")
        self.assertEqual(eff["asr_fallback"], "paraformer-zh")
        self.assertNotIn("servers", eff)
        self.assertNotIn("agent_token_hash", r.text)
        self.assertNotIn("SECRET-TOKEN-HASH", r.text)


if __name__ == "__main__":
    unittest.main()
