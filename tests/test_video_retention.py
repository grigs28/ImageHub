import os
import tempfile
import time
import unittest

TMP = tempfile.mkdtemp(prefix="imagehub-vret-")
os.environ.setdefault("IMAGEHUB_SETTINGS", os.path.join(TMP, "settings.json"))
os.environ.setdefault("IMAGEHUB_RUN", os.path.join(TMP, "run"))

import app as imagehub  # noqa: E402


class VideoRetentionTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="imagehub-videos-")
        self._old = imagehub.VIDEO_DIR
        imagehub.VIDEO_DIR = self.dir
        imagehub._settings["video_ttl_days"] = 7

    def tearDown(self):
        imagehub.VIDEO_DIR = self._old

    def _touch(self, name, age_days):
        p = os.path.join(self.dir, name)
        with open(p, "w") as f:
            f.write("x")
        ts = time.time() - age_days * 86400
        os.utime(p, (ts, ts))

    def test_removes_older_than_ttl_only(self):
        self._touch("vid_old.mp4", 8)
        self._touch("vid_old.json", 8)
        self._touch("vid_new.mp4", 1)
        self._touch("vid_new.json", 1)
        self.assertEqual(imagehub._video_retention_once(), 2)
        self.assertFalse(os.path.exists(os.path.join(self.dir, "vid_old.mp4")))
        self.assertFalse(os.path.exists(os.path.join(self.dir, "vid_old.json")))
        self.assertTrue(os.path.exists(os.path.join(self.dir, "vid_new.mp4")))

    def test_zero_disables(self):
        imagehub._settings["video_ttl_days"] = 0
        self._touch("vid_old.mp4", 99)
        self.assertEqual(imagehub._video_retention_once(), 0)
        self.assertTrue(os.path.exists(os.path.join(self.dir, "vid_old.mp4")))


if __name__ == "__main__":
    unittest.main()
