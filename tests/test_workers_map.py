import os
import tempfile
import unittest

TMP = tempfile.mkdtemp(prefix="imagehub-wm-")
os.environ.setdefault("IMAGEHUB_SETTINGS", os.path.join(TMP, "settings.json"))
os.environ.setdefault("IMAGEHUB_RUN", os.path.join(TMP, "run"))

import app as imagehub  # noqa: E402
import tts_multi.gateway as tg  # noqa: E402
import asr_multi.gateway as ag  # noqa: E402


class CleanWorkersMapTests(unittest.TestCase):
    def test_img_keeps_per_gpu_workers(self):
        out = imagehub._clean_img_models(
            {"moss": {"gpus": [0, 1], "workers": 1,
                      "workers_map": {"0": 2, "1": 3}}},
            allowed_gpus=[0, 1])
        self.assertEqual(out["moss"]["workers_map"], {"0": 2, "1": 3})
        self.assertEqual(out["moss"]["workers"], 3)

    def test_img_dual_card_concurrency_stays_one(self):
        out = imagehub._clean_img_models(
            {"qwen": {"gpus": [0, 1], "workers": 1,
                      "workers_map": {"0": 1, "1": 1}, "concurrency": 1}},
            allowed_gpus=[0, 1])
        self.assertEqual(out["qwen"]["concurrency"], 1)
        self.assertEqual(len(out["qwen"]["gpus"]), 2)

    def test_k6_multi_instance_configurable(self):
        out = imagehub._clean_img_models(
            {"k6": {"gpus": [0, 1], "workers": 1, "cards": 2,
                    "concurrency": 2}}, allowed_gpus=[0, 1])
        self.assertEqual(out["k6"]["gpus"], [0, 1])
        with self.assertRaises(Exception):
            imagehub._clean_img_models(
                {"k6": {"gpus": [0, 1, 2, 3, 4], "workers": 1}},
                allowed_gpus=[0, 1, 2, 3, 4])

    def test_img_rejects_map_gpu_outside(self):
        with self.assertRaises(Exception):
            imagehub._clean_img_models(
                {"moss": {"gpus": [0], "workers_map": {"1": 2}}},
                allowed_gpus=[0, 1])

    def test_tts_map_sets_concurrency_sum(self):
        out = imagehub._clean_tts_models(
            {"cosyvoice3": {"gpus": [0, 1], "workers": 1,
                            "workers_map": {"0": 2, "1": 1}}},
            allowed_gpus=[0, 1], base={})
        self.assertEqual(out["cosyvoice3"]["workers_map"], {"0": 2, "1": 1})
        self.assertEqual(out["cosyvoice3"]["concurrency"], 3)
        self.assertEqual(out["cosyvoice3"]["workers"], 2)

    def test_asr_cards_fixed_one(self):
        out = imagehub._clean_asr_models(
            {"paraformer-zh": {"gpus": [0, 1], "cards": 2, "workers": 1}},
            allowed_gpus=[0, 1], base={})
        self.assertEqual(out["paraformer-zh"]["cards"], 1)

    def test_asr_map(self):
        out = imagehub._clean_asr_models(
            {"paraformer-zh": {"gpus": [0, 1], "workers": 1,
                               "workers_map": {"0": 2, "1": 1}}},
            allowed_gpus=[0, 1], base={})
        self.assertEqual(out["paraformer-zh"]["workers_map"],
                         {"0": 2, "1": 1})
        self.assertEqual(out["paraformer-zh"]["concurrency"], 3)


class VidPoolTests(unittest.TestCase):
    def setUp(self):
        self._old = imagehub._settings.get("img_models")

    def tearDown(self):
        imagehub._settings["img_models"] = self._old

    def test_h3v_pool_follows_gpus(self):
        imagehub._settings["img_models"] = {"h3v": {"gpus": [0, 1]}}
        self.assertEqual(imagehub._tela_pool_size(), 2)
        self.assertEqual(imagehub._tela_pool_services(), ["h3v", "h3v2"])

    def test_k6_pool_follows_gpus(self):
        imagehub._settings["img_models"] = {"k6": {"gpus": [0, 1, 2, 3]}}
        self.assertEqual(imagehub._k6_pool_size(), 4)
        self.assertEqual(imagehub._k6_pool_services(),
                         ["k6", "k6b", "k6c", "k6d"])

    def test_h3v_k6_multi_card_clean(self):
        out = imagehub._clean_img_models(
            {"h3v": {"gpus": [0, 1]}, "k6": {"gpus": [0, 1, 2]}},
            allowed_gpus=[0, 1, 2, 3])
        self.assertEqual(out["h3v"]["gpus"], [0, 1])
        self.assertEqual(out["k6"]["gpus"], [0, 1, 2])


class K6VerifyTests(unittest.TestCase):
    def test_k6_sibling_instances_are_verified(self):
        with unittest.mock.patch.object(imagehub, "_k6_loopback_ok",
                                        return_value=False), \
                unittest.mock.patch.object(imagehub, "_k6_health_ok",
                                           return_value=True), \
                unittest.mock.patch.object(imagehub, "stop_service") as stop:
            with self.assertRaises(RuntimeError):
                imagehub._k6_verify_or_stop("k6b", 5579)
            stop.assert_called_once_with("k6b")


class PoolWorkersMapTests(unittest.TestCase):
    def test_tts_pool_per_gpu(self):
        cfg = {"cosyvoice3": {"gpus": [0, 1], "workers": 1,
                              "workers_map": {"0": 2, "1": 1}}}
        with unittest.mock.patch.object(tg, "_tts_models_cfg",
                                        return_value=cfg):
            pool = tg._pool("cosyvoice3")
        self.assertEqual([w["gpus"][0] for w in pool], [0, 0, 1])
        self.assertEqual(len({w["port"] for w in pool}), 3)

    def test_asr_pool_per_gpu(self):
        cfg = {"asr_models": {"paraformer-zh": {
            "gpus": [0, 1], "workers": 1,
            "workers_map": {"0": 2, "1": 1}}}}
        with unittest.mock.patch.object(ag, "_settings", return_value=cfg):
            pool = ag._pool("paraformer-zh")
        self.assertEqual([w["gpus"][0] for w in pool], [0, 0, 1])
        self.assertEqual(len({w["port"] for w in pool}), 3)


import unittest.mock  # noqa: E402

if __name__ == "__main__":
    unittest.main()
