"""网关 → 节点 BFF 的鉴权与释放路径测试。

覆盖 2026-12-13 并发测试暴露的问题：节点角色下网关未带 X-Node-Token，
/api/status 返回 401 被误判为“图像空闲”，释放请求 401/404，导致
ComfyUI 与 TTS worker 共卡 OOM。
"""
from unittest import mock

import asr_multi.gateway as ag
import tts_multi.gateway as tg


class Resp:
    def __init__(self, status_code=200, data=None):
        self.status_code = status_code
        self._data = data if data is not None else {}

    def json(self):
        return self._data


def test_headers_add_node_token(monkeypatch):
    monkeypatch.setattr(tg, "NODE_TOKEN", "node-tok")
    assert tg._bff_headers({"A": "b"}) == {"A": "b", "X-Node-Token": "node-tok"}
    monkeypatch.setattr(ag, "NODE_TOKEN", "node-tok")
    assert ag._bff_headers() == {"X-Node-Token": "node-tok"}


def test_headers_without_token(monkeypatch):
    monkeypatch.setattr(tg, "NODE_TOKEN", "")
    assert tg._bff_headers({"A": "b"}) == {"A": "b"}


def test_image_busy_401_is_unknown(monkeypatch):
    """401 不能当作空闲（旧实现把错误 JSON 解析成 busy=False）。"""
    monkeypatch.setattr(tg.requests, "get",
                        lambda *a, **k: Resp(401, {"error": "unauthorized"}))
    assert tg._bff_image_busy() is None
    monkeypatch.setattr(ag.requests, "get",
                        lambda *a, **k: Resp(401, {"error": "unauthorized"}))
    assert ag._bff_image_busy() is None


def test_image_busy_ok(monkeypatch):
    monkeypatch.setattr(tg.requests, "get", lambda *a, **k: Resp(200, {"busy": True}))
    assert tg._bff_image_busy() is True
    monkeypatch.setattr(tg.requests, "get",
                        lambda *a, **k: Resp(200, {"active": 0, "busy": False}))
    assert tg._bff_image_busy() is False


def test_release_uses_internal_path_and_token(monkeypatch):
    seen = {}

    def fake_post(url, **kw):
        seen["url"] = url
        seen["headers"] = kw.get("headers") or {}
        return Resp(200, {"ok": True})

    monkeypatch.setattr(tg, "NODE_TOKEN", "node-tok")
    monkeypatch.setattr(tg.requests, "post", fake_post)
    tg._bff_release_image_backends()
    assert seen["url"].endswith("/api/internal/image/release")
    assert seen["headers"].get("X-Node-Token") == "node-tok"

    seen.clear()
    monkeypatch.setattr(ag, "NODE_TOKEN", "node-tok")
    monkeypatch.setattr(ag.requests, "post", fake_post)
    assert ag._bff_release_image_backends() is True
    assert seen["url"].endswith("/api/internal/image/release")
    assert seen["headers"].get("X-Node-Token") == "node-tok"


def test_node_allowlist_has_internal_release(monkeypatch):
    import app as imagehub
    assert imagehub._node_allowed("/api/internal/image/release") is True
    # 旧路径只给管理员，不暴露到节点白名单
    assert imagehub._node_allowed("/api/image/release") is False
