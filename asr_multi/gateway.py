"""ASR 网关：管理 ASR worker 池，提供转写 API。

运行：
  /opt/conda3/envs/imagegen/bin/python -m asr_multi.gateway --port 5577

模型来自 settings.json 的 asr_models：
  {"qwen3-asr-1.7b": {"gpus": [0, 1], "cards": 1, "workers": 1}}
"""
import argparse
import json
import logging
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
import uvicorn

import queue_sched
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse, PlainTextResponse

BASE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(BASE)
if REPO not in sys.path:
    sys.path.insert(0, REPO)

PY_ASR = "/opt/vLLM/asr/.venv/bin/python"
logger = logging.getLogger("asr_gateway")
SETTINGS_FILE = os.environ.get("IMAGEHUB_SETTINGS", "/opt/vLLM/imagehub/settings.json")
TTS_GATEWAY_URL = os.environ.get("TTS_GATEWAY_URL", "http://127.0.0.1:5576")
TTS_GATEWAY_KEY = os.environ.get("TTS_GATEWAY_KEY", "")
ASR_GATEWAY_KEY = os.environ.get("ASR_GATEWAY_KEY", "")
BFF_BASE = os.environ.get("IMAGEHUB_BFF", "https://127.0.0.1:5569")
BFF_STATUS = BFF_BASE + "/api/status"
BFF_CA = os.environ.get("IMAGEHUB_CA", "/etc/imagehub/tls/imagehub.crt")
BFF_ADMIN_KEY = os.environ.get("IMAGEHUB_ADMIN_KEY", "")   # ASR 专用，勿回退其它服务凭据
NODE_TOKEN = os.environ.get("IMAGEHUB_NODE_TOKEN", "").strip()


def _bff_headers(extra=None):
    """节点 BFF 要求 X-Node-Token；与 BFF 同机，从 systemd 环境读取。"""
    h = dict(extra or {})
    if NODE_TOKEN:
        h["X-Node-Token"] = NODE_TOKEN
    return h

# 已实现 available=True；其余模型先占位，下载/适配后打开。
WORKERS = {
    "qwen3-asr-1.7b": {
        "port": 5750, "py": PY_ASR,
        "mod": "asr_multi.workers.qwen3_asr_worker",
        "model_dir": "/opt/models/Qwen/Qwen3-ASR-1.7B",
        "desc": "Qwen3-ASR 1.7B：30 语言 + 22 中文方言，Apache-2.0",
        "mem": 8600, "per_card_max": 4, "available": True,
        "capabilities": {"streaming": False, "timestamps": False, "language_id": True},
    },
    "paraformer-zh": {
        "port": 5760, "py": PY_ASR,
        "mod": "asr_multi.workers.funasr_worker",
        "model_dir": "/opt/models/iic/paraformer-zh",
        "desc": "Paraformer-zh 220M：中文流式/长音频，FunASR",
        "mem": 1400, "per_card_max": 16, "available": True,
        "capabilities": {"streaming": True, "timestamps": True, "language_id": False},
    },
    "sensevoice-small": {
        "port": 5810, "py": PY_ASR,
        "mod": "asr_multi.workers.funasr_worker",
        "model_dir": "/opt/models/iic/SenseVoiceSmall",
        "desc": "SenseVoice-Small 234M：短音频、情绪/事件检测",
        "mem": 1400, "per_card_max": 16, "available": True,
        "capabilities": {"streaming": False, "timestamps": True, "language_id": True},
    },
    "whisper-large-v3-turbo": {
        "port": 5850, "py": PY_ASR,
        "mod": "asr_multi.workers.whisper_worker",
        "model_dir": "/opt/models/openai/whisper-large-v3-turbo",
        "desc": "Whisper large-v3-turbo：99 语言，MIT",
        "mem": 2200, "per_card_max": 10, "available": True,
        "capabilities": {"streaming": False, "timestamps": True, "language_id": True},
    },
    "granite-speech-4.1-2b": {
        "port": 5880, "py": PY_ASR,
        "mod": "asr_multi.workers.granite_worker",
        "model_dir": "/opt/models/ibm-granite/granite-speech-4.1-2b",
        "desc": "Granite Speech 4.1 2B：英语高精度/翻译，Apache-2.0",
        "mem": 5000, "per_card_max": 4, "available": True,
        "capabilities": {"streaming": False, "timestamps": False, "language_id": True},
    },
}

app = FastAPI(title="ASR Multi Gateway")
_pool_lock = threading.Lock()
_procs = {}
_proc_gpus = {}      # (model, port) -> tuple(gpus)，用于发现同端口换卡
_draining = {}       # (model, port) -> {"since", "pid", "warned"}，缩池待回收
# 端口复用等待旧进程退出的上限（秒），避免把旧配置进程直接当新池实例复用。
REUSE_WAIT_S = 120.0
LOAD_PARALLEL = max(1, int(os.environ.get("ASR_LOAD_PARALLEL", "2")))
_ensure_locks = {}
_ensure_locks_guard = threading.Lock()
_gpu_load_locks = {}
_gpu_load_guard = threading.Lock()
_rr = {}
_rr_lock = threading.Lock()
_last_used = {}
_last_lock = threading.Lock()
ASR_SWITCH_WAIT = 600


def _settings():
    try:
        with open(SETTINGS_FILE, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def _settings_readable():
    """settings.json 是否可完整解析；读失败时不要做缩池对账。"""
    try:
        with open(SETTINGS_FILE, encoding="utf-8") as f:
            json.load(f)
        return True
    except Exception:
        return False


def _next_base(model):
    base = WORKERS[model]["port"]
    higher = [w["port"] for m, w in WORKERS.items()
              if m != model and w["port"] > base]
    return min(higher) if higher else 65535


def _pool(model):
    cfg = (_settings().get("asr_models") or {}).get(model) or {}
    info = WORKERS[model]
    wm = cfg.get("workers_map")
    if isinstance(wm, dict) and wm:
        out = []
        permax = info.get("per_card_max", 64)
        base = info["port"]
        for k in sorted(wm, key=lambda x: int(x)):
            try:
                g = int(k)
                n = int(wm[k])
            except (TypeError, ValueError):
                continue
            n = min(max(0, n), permax)
            for _ in range(n):
                out.append({"port": base + len(out), "gpus": [g]})
        total = len(out)
        if not out or total > 64 or base + total > _next_base(model):
            return []
        return out
    gpus = sorted({int(g) for g in (cfg.get("gpus") or [])})
    try:
        per = int(cfg.get("workers") or 0)
    except (TypeError, ValueError):
        per = 0
    if not gpus or per <= 0:
        return []
    per = min(per, info.get("per_card_max", per))
    total = per * len(gpus)
    base = info["port"]
    if total > 64 or base + total > _next_base(model):
        return []
    out = []
    for i in range(total):
        out.append({"port": base + i, "gpus": [gpus[i // per]]})
    return out


def _url(port, path):
    return f"http://127.0.0.1:{port}{path}"


def _health(port, model=None):
    try:
        r = requests.get(_url(port, "/health"), timeout=5)
        if r.status_code != 200:
            return None
        d = r.json()
        if not d.get("ok"):
            return None
        if model and d.get("model") != model:
            return None
        return d
    except Exception:
        return None


def _is_draining(model, port):
    with _pool_lock:
        return (model, port) in _draining


def _alive_workers(model):
    return [w for w in _pool(model)
            if not _is_draining(model, w["port"])
            and _health(w["port"], model)]


def _loaded_workers(model):
    return [w for w in _pool(model)
            if not _is_draining(model, w["port"])
            and (_health(w["port"], model) or {}).get("loaded")]


def _free_mem(gpu):
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "-i", str(gpu), "--query-gpu=memory.free",
             "--format=csv,noheader,nounits"], text=True)
        return int(out.strip())
    except Exception:
        return None


def _bff_image_busy():
    """BFF 图像侧状态：True=忙，False=空闲，None=不可达/鉴权失败。"""
    try:
        r = requests.get(BFF_STATUS, headers=_bff_headers(), verify=BFF_CA,
                         timeout=5)
        if r.status_code != 200:
            return None
        d = r.json()
        if not isinstance(d, dict):
            return None
        return bool(d.get("busy") or d.get("switching")
                    or int(d.get("active") or 0) > 0)
    except Exception:
        return None


def _bff_release_image_backends():
    """请 BFF 停掉图像后端（ComfyUI/直连），释放常驻显存。"""
    if not BFF_ADMIN_KEY and not NODE_TOKEN:
        return False
    hdrs = _bff_headers({"Authorization": f"Bearer {BFF_ADMIN_KEY}"}
                        if BFF_ADMIN_KEY else {})
    try:
        r = requests.post(BFF_BASE + "/api/internal/image/release", json={},
                          timeout=120, verify=BFF_CA, headers=hdrs)
        return r.status_code == 200
    except Exception:
        return False


def _gpu_total(idx):
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "-i", str(idx), "--query-gpu=memory.total",
             "--format=csv,noheader,nounits"], text=True).strip()
        return int(out)
    except Exception:
        return None


def _ensure_image_free(model, pool, wait_s=300):
    """加载 ASR worker 前确保图像后端让路。

    图像（ComfyUI/直连）常驻时会把卡占满，`_start` 的显存检查会拒绝启动
    （实测 qwen3-asr 5752 CUDA OOM，GPU0 只剩 4MB，只有 GPU1 的 2 个 worker
    起来）。跨域互斥：无论显存是否充足，都先等图像空闲并请 BFF 释放，
    不再以“显存不足”作为释放条件。
    """
    info = WORKERS[model]
    need = {}
    for w in pool:
        g = w["gpus"][0]
        need[g] = need.get(g, 0) + int(info.get("mem") or 0) + 1024

    def ok():
        for g, n in need.items():
            free = _free_mem(g)
            if free is None or free < n:
                return False
        return True

    # 容量守卫：需求本身放不下时直接失败，不做无意义的驱逐
    for g, n in need.items():
        total = _gpu_total(g)
        if total is not None and n > total:
            print(f"[sched] {model} GPU{g} 需求 {n}MB 超过总显存 {total}MB", flush=True)
            return
    # 等图像空闲后再释放，避免打断在途图像；一直忙则放弃（加载交给 503）
    image_idle = False
    deadline = time.time() + wait_s
    while time.time() < deadline:
        busy = _bff_image_busy()
        if busy is None:                 # BFF 不可达：按原逻辑直接尝试
            return
        if not busy:
            image_idle = True
            break
        time.sleep(2)
    if not image_idle:
        return
    _bff_release_image_backends()
    t2 = time.time() + 90
    while time.time() < t2:
        if ok():
            return
        time.sleep(2)


def _evict_idle_asr(exclude):
    """ASR 模型之间按需让位：只卸载 active=0 的其它 ASR 实例，不动 TTS/IMG。"""
    for other in WORKERS:
        if other == exclude or not WORKERS[other].get("available"):
            continue
        for w in _pool(other):
            h = _health(w["port"], other) or {}
            if not h.get("loaded"):
                continue
            try:
                if int(h.get("active") or 0) > 0:
                    continue
            except (TypeError, ValueError):
                continue
            try:
                requests.post(_url(w["port"], "/unload"), timeout=30)
            except Exception:
                pass


def _ensure_lock(model):
    with _ensure_locks_guard:
        return _ensure_locks.setdefault(model, threading.Lock())


def _gpu_load_lock(gpu):
    with _gpu_load_guard:
        return _gpu_load_locks.setdefault(int(gpu), threading.Lock())


def _model_active(model):
    total = 0
    for w in _loaded_workers(model):
        h = _health(w["port"], model) or {}
        try:
            total += max(0, int(h.get("active") or 0))
        except (TypeError, ValueError):
            pass
    return total


def _unload_model(model):
    """卸载一个 ASR 模型；调用方必须确认 active=0。"""
    for w in _pool(model):
        try:
            requests.post(_url(w["port"], "/unload"), timeout=30)
        except Exception:
            pass
    with _last_lock:
        _last_used.pop(model, None)


def _proc_owned(p):
    """确认 pid 仍是本网关拉起的 ASR worker，避免 PID 复用误杀。"""
    try:
        with open(f"/proc/{p.pid}/cmdline", "rb") as f:
            cmd = f.read().decode("utf-8", "ignore")
        if "asr_multi.workers" not in cmd:
            return False
        return os.stat(f"/proc/{p.pid}").st_uid == os.getuid()
    except OSError:
        return False


def _worker_active(h):
    """健康探针的 active；探针失败/字段异常返回 None（视为“不确定=忙”）。"""
    if not isinstance(h, dict) or "active" not in h:
        return None
    try:
        return max(0, int(h.get("active") or 0))
    except (TypeError, ValueError):
        return None


def _tracked_ports(model):
    """当前池 + 跟踪表里该模型的全部端口（设置改动后仍能清理旧 worker）。"""
    with _pool_lock:
        ports = {k[1] for k in _procs if k[0] == model}
    ports.update(w["port"] for w in _pool(model))
    return sorted(ports)


def _stop_workers(model, force=False, ports=None):
    """显式卸载时连 worker 进程一起停：模型卸载后每个 worker 仍占约 4.7GB
    CUDA 上下文，只有退出进程才能把显存还给图像/TTS。

    默认只停“健康探针明确 active=0”且 cmdline/uid 校验通过的进程；
    探针失败按忙处理。force=True 仅用于网关退出（在途请求已无法完成）。
    ports 指定时只处理这些端口（draining 对账单端口回收复用）。
    """
    import signal
    to_kill = []
    targets = (_tracked_ports(model) if ports is None
               else sorted({int(p) for p in ports}))
    for port in targets:
        key = (model, port)
        with _pool_lock:
            p = _procs.get(key)
        if p is None or p.poll() is not None:
            if p is not None:
                with _pool_lock:
                    if _procs.get(key) is p:
                        _procs.pop(key, None)
                        _proc_gpus.pop(key, None)
            continue
        if not force:
            act = _worker_active(_health(port, model))
            if act is None or act > 0:
                continue          # 不确定或在途，保留
        if not _proc_owned(p):
            logger.warning("worker pid=%s 校验失败，保留跟踪不杀", p.pid)
            continue
        to_kill.append((key, p))
    for _key, p in to_kill:
        try:
            os.killpg(os.getpgid(p.pid), signal.SIGTERM)
        except Exception:
            try:
                p.terminate()
            except Exception:
                pass
    deadline = time.time() + 10
    for _key, p in to_kill:
        while p.poll() is None and time.time() < deadline:
            time.sleep(0.2)
        if p.poll() is None and _proc_owned(p):
            try:
                os.killpg(os.getpgid(p.pid), signal.SIGKILL)
            except Exception:
                try:
                    p.kill()
                except Exception:
                    pass
    # 只在确认退出后移除跟踪；按对象身份删，避免误删同 key 的新进程
    with _pool_lock:
        for key, p in to_kill:
            if p.poll() is not None and _procs.get(key) is p:
                _procs.pop(key, None)
                _proc_gpus.pop(key, None)
                _draining.pop(key, None)
            elif p.poll() is None:
                logger.warning("worker %s 未能停止，保留跟踪", key)


def _drain_timeout_s():
    """draining 超时（仅告警，不强制 kill），可用 ASR_DRAIN_TIMEOUT_S 覆盖。"""
    try:
        return max(1.0, float(os.environ.get("ASR_DRAIN_TIMEOUT_S", "3600")))
    except (TypeError, ValueError):
        return 3600.0


def _reconcile_draining(model):
    """按模型对账：跟踪表里不属于当前 pool 的端口标记 draining，空闲即回收。

    - 配置不变时 stale 为空，不探测、不停止（行为与旧版一致）；
    - settings.json 读失败时跳过本轮，避免瞬时读错把整池误判为缩池；
    - 探针失败或 active>0 视为忙，保留到下次；
    - 端口重新进入新 pool 时仍保留 draining，旧进程退出前不复用；
    - 超时只告警一次，不强制 kill。
    """
    if not _settings_readable():
        return
    try:
        pool = _pool(model)
    except Exception:
        return
    cur = {w["port"]: tuple(w["gpus"]) for w in pool}
    now = time.time()
    timeout = _drain_timeout_s()
    with _pool_lock:
        for key in list(_draining):
            if key[0] != model:
                continue
            ent = _draining[key]
            p = _procs.get(key)
            if p is None or p.poll() is not None:
                _draining.pop(key, None)
                if p is not None and _procs.get(key) is p:
                    _procs.pop(key, None)
                    _proc_gpus.pop(key, None)
                continue
            if ent.get("pid") is not None and p.pid != ent["pid"]:
                _draining.pop(key, None)
        tracked = {k[1] for k in _procs if k[0] == model}
        for port in tracked - set(cur):
            key = (model, port)
            if key not in _draining:
                p = _procs.get(key)
                _draining[key] = {"since": now,
                                  "pid": p.pid if p is not None else None,
                                  "warned": False}
                logger.warning("[drain] %s:%s 已移出池 -> draining", model, port)
        # 同端口换卡：旧进程也不能复用
        for port, gpus in cur.items():
            key = (model, port)
            old = _proc_gpus.get(key)
            p = _procs.get(key)
            if (p is not None and p.poll() is None and old is not None
                    and tuple(old) != gpus and key not in _draining):
                _draining[key] = {"since": now, "pid": p.pid, "warned": False}
                logger.warning("[drain] %s:%s 卡配置变化 -> draining",
                               model, port)
        pending = [(k, dict(_draining[k])) for k in _draining if k[0] == model]

    for key, ent in pending:
        model_, port = key
        with _pool_lock:
            ent = _draining.get(key)
            p = _procs.get(key)
        if ent is None:
            continue
        if p is None or p.poll() is not None:
            with _pool_lock:
                if _procs.get(key) is p:
                    _procs.pop(key, None)
                    _proc_gpus.pop(key, None)
                _draining.pop(key, None)
            logger.info("[drain] %s:%s 旧进程已退出，回收跟踪", model_, port)
            continue
        act = _worker_active(_health(port, model_))
        if act is None or act > 0:
            if (not ent.get("warned")
                    and time.time() - float(ent.get("since") or now) >= timeout):
                with _pool_lock:
                    cur_ent = _draining.get(key)
                    if cur_ent is not None:
                        cur_ent["warned"] = True
                logger.warning("[drain] %s:%s 超过 %.0fs 仍未空闲(active=%s)，"
                               "仅告警保留", model_, port, timeout, act)
            continue
        # 复用 _stop_workers 的安全校验（active=0、cmdline/uid、身份比对）
        _stop_workers(model_, force=False, ports=[port])
        with _pool_lock:
            p2 = _procs.get(key)
            done = p2 is None or p2.poll() is not None
            if done and (p2 is p or p2 is None):
                _draining.pop(key, None)
        logger.info("[drain] %s:%s 已空闲 -> 停止并回收", model_, port)


def _workers_alive(model):
    """模型是否仍有存活 worker（跟踪表 ∪ 当前池端口）。"""
    with _pool_lock:
        for (m, _port), p in _procs.items():
            if m == model and p is not None and p.poll() is None:
                return True
    for port in _tracked_ports(model):
        h = _health(port, model)
        if h and h.get("ok"):
            return True
    return False


def _switch_to(model):
    """ASR 同类一次只驻留一个模型：等其它模型任务结束后卸载。"""
    deadline = time.time() + ASR_SWITCH_WAIT
    for other in WORKERS:
        if other == model or not WORKERS[other].get("available"):
            continue
        if not _loaded_workers(other):
            continue
        while _model_active(other) > 0:
            if time.time() >= deadline:
                return False
            time.sleep(1)
        _unload_model(other)
    return True


def _ttl_loop():
    while True:
        time.sleep(15)
        try:
            ttl = int(_settings().get("asr_idle_ttl_s", 300))
        except (TypeError, ValueError):
            ttl = 300
        if ttl <= 0:
            continue
        for model in list(WORKERS):
            if not _loaded_workers(model):
                continue
            with _last_lock:
                last = _last_used.get(model, 0)
            # last 为 0 = 本次启动后还没服务过请求，刚加载完的 worker 不能
            # 按「空闲 300s」回收（实测网关重启后首批请求加载到一半就被 TTL
            # 全卸，其中一条请求卡 242s）。
            if not last:
                continue
            if time.time() - last >= ttl and _model_active(model) == 0:
                _unload_model(model)


def _proc_reusable_locked(key, w):
    """锁内判断跟踪的进程能否直接作为当前池实例复用。"""
    p = _procs.get(key)
    if p is None or p.poll() is not None:
        return False
    if key in _draining:
        return False
    old = _proc_gpus.get(key)
    if old is not None and tuple(old) != tuple(w["gpus"]):
        _draining.setdefault(key, {"since": time.time(), "pid": p.pid,
                                   "warned": False})
        logger.warning("[drain] %s:%s 卡配置变化 -> 等旧进程退出后重启",
                       key[0], key[1])
        return False
    _proc_gpus.setdefault(key, tuple(w["gpus"]))
    return True


def _start(model, w):
    key = (model, w["port"])
    info = WORKERS[model]
    if not info.get("available"):
        return False
    # draining/换卡旧进程仍在：立即失败，由后台对账在任务结束后停；
    # 不在请求线程里同步等待，避免长任务阻塞加载。
    with _pool_lock:
        p = _procs.get(key)
        if p is not None and p.poll() is not None:
            _procs.pop(key, None)
            _proc_gpus.pop(key, None)
            _draining.pop(key, None)
            p = None
        if p is not None:
            return _proc_reusable_locked(key, w)
    with _pool_lock:
        free = _free_mem(w["gpus"][0])
        if free is None or free < info["mem"] + 1024:
            return False
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = ",".join(str(g) for g in w["gpus"])
        env["ASR_MODEL_NAME"] = model
        env["ASR_MODEL_DIR"] = info["model_dir"]
        log = open(f"/tmp/asr_{model}_{w['port']}.log", "ab")
        p = subprocess.Popen(
            [info["py"], "-m", info["mod"], "--port", str(w["port"])],
            cwd=REPO, env=env, stdout=log, stderr=log, start_new_session=True)
        _procs[key] = p
        _proc_gpus[key] = tuple(w["gpus"])
        _draining.pop(key, None)
    t0 = time.time()
    while time.time() - t0 < 120:
        if _health(w["port"], model):
            return True
        if p.poll() is not None:
            return False
        time.sleep(1)
    return False


def _unload_tts():
    """ASR 加载前释放 TTS；TTS 有在途任务时网关会跳过，不强杀。

    TTS 明确空闲（无驻留、无存活 worker、无加载）时直接跳过，避免每次
    冷加载都在网关日志里打一条 /api/unload。状态查不到时仍按原逻辑调用。
    """
    try:
        h = requests.get(TTS_GATEWAY_URL + "/health", timeout=3).json()
        # fail-closed：payload 完整且明确空闲才跳过，其余一律走卸载
        if not isinstance(h, dict) or h.get("ok") is not True:
            raise ValueError("health 不完整")
        for k in ("resident", "workers", "loading_total"):
            if k not in h:
                raise ValueError(f"health 缺字段 {k}")
        workers = h.get("workers")
        if not isinstance(workers, dict) or not workers:
            raise ValueError("workers 不完整")
        counts = [int(v) for v in workers.values()]
        if (not h.get("resident")
                and int(h.get("loading_total") or 0) == 0
                and all(c == 0 for c in counts)):
            return
    except Exception:
        pass
    try:
        requests.post(TTS_GATEWAY_URL + "/api/unload", json={},
                      headers={"X-Api-Key": TTS_GATEWAY_KEY}, timeout=60)
    except Exception:
        pass


def _sched_params():
    s = _settings()
    try:
        limit = int(s.get("queue_limit") or 500)
    except (TypeError, ValueError):
        limit = 500
    try:
        dt = (s.get("domain_timeouts") or {}).get("ASR")
        if dt is not None:
            timeout = float(int(dt) if int(dt) > 0 else 14400)
        else:
            timeout = float(s.get("queue_timeout") or 600)
    except (TypeError, ValueError):
        timeout = 600.0
    try:
        debounce = float(s.get("switch_debounce_ms") or 300)
    except (TypeError, ValueError):
        debounce = 300.0
    return limit, timeout, debounce


_hot_cache: dict = {"model": None}


@app.on_event("startup")
def _start_hot_loop():
    threading.Thread(target=_hot_loop, daemon=True,
                     name="asr-hot-loop").start()


def _hot_target():
    """已加载的 ASR 模型优先；与 IMG/VID/TTS 的 queue_sched 语义一致。

    只读后台校正的缓存：本函数在调度器持锁路径里调用，探测 /health 会把
    阻塞 I/O 带进调度锁（worker 卡住时最长 N模型 × Nworker × 5s）。
    真实状态由 `_hot_loop` 在锁外每 2s 刷新。
    """
    return _hot_cache["model"]


def _hot_loop():
    """锁外刷新已加载模型快照。"""
    while True:
        try:
            found = None
            for name in WORKERS:
                if WORKERS[name].get("available") and _loaded_workers(name):
                    found = "asr:" + name
                    break
            _hot_cache["model"] = found
            # 缩池对账：配置不变时 stale 为空，不产生探测/停止
            for name in WORKERS:
                try:
                    _reconcile_draining(name)
                except Exception:
                    pass
        except Exception:
            pass
        time.sleep(2)


def _target_concurrency(target):
    model = target.split(":", 1)[1] if ":" in target else target
    try:
        return max(1, len(_pool(model)))
    except Exception:
        return 1


_sched = queue_sched.Scheduler(
    limit_fn=lambda: _sched_params()[0],
    timeout_fn=lambda: _sched_params()[1],
    debounce_fn=lambda: _sched_params()[2] / 1000.0,
    hot_fn=_hot_target,
    concurrency_fn=_target_concurrency,
)


@app.exception_handler(queue_sched.QueueFull)
async def _qfull(request, exc):
    return JSONResponse({"detail": str(exc)}, status_code=429)


@app.exception_handler(queue_sched.QueueTimeout)
async def _qtimeout(request, exc):
    return JSONResponse({"detail": str(exc)}, status_code=504)


def _ensure(model):
    """确保 worker 加载；整池已就绪时直接返回（热路径不拿锁、不重载）。"""
    if not WORKERS[model].get("available"):
        return False
    _reconcile_draining(model)      # 缩池/换卡：先把旧配置端口对账出去
    pool = _pool(model)
    if not pool:
        return False
    if len(_loaded_workers(model)) >= len(pool):
        return True                      # 热路径：整池已加载
    lock = _ensure_lock(model)
    with lock:
        if len(_loaded_workers(model)) >= len(pool):
            return True                  # 等锁期间别人已加载好
        _unload_tts()
        pool = _pool(model)
        if not pool:
            return False
        if not WORKERS[model].get("available"):
            return False
        if not _switch_to(model):
            return False
        # 跨域互斥：加载前无条件让图像后端让路（等空闲→释放）。
        # 池已就绪的请求在上面的快速路径已返回，这里只在需要加载 worker 时执行。
        _ensure_image_free(model, pool)

        def load_one(w):
            with _gpu_load_lock(w["gpus"][0]):
                h = _health(w["port"], model)
                # draining 端口即使还活着也不能复用（旧配置进程），由 _start
                # 等旧进程退出后按新配置重启。
                if _is_draining(model, w["port"]):
                    if not _start(model, w):
                        return False
                elif (h or {}).get("loaded"):
                    return True          # 已加载：不要重复 POST /load（会串行拖慢）
                elif not h:
                    if not _start(model, w):
                        return False
                try:
                    r = requests.post(_url(w["port"], "/load"), timeout=900)
                    return r.status_code == 200
                except Exception:
                    return False

        ok = False
        with ThreadPoolExecutor(max_workers=min(LOAD_PARALLEL, len(pool))) as ex:
            futs = [ex.submit(load_one, w) for w in pool]
            for f in as_completed(futs):
                try:
                    ok = f.result() or ok
                except Exception:
                    pass
        if ok:
            # 从加载完成开始计空闲时间，TTL 才能正常回收预加载但没请求的池
            with _last_lock:
                _last_used[model] = time.time()
        return ok


_pending = {}          # model -> {port: 已派活但 /health 还没反映的预留数}
_pending_lock = threading.Lock()


def _release_worker(model, port):
    with _pending_lock:
        d = _pending.get(model)
        if not d:
            return
        n = d.get(port, 0) - 1
        if n > 0:
            d[port] = n
        else:
            d.pop(port, None)
        if not d:
            _pending.pop(model, None)


def _pick(model):
    """谁空谁接 + 轮询；选择与预留在同一把锁里，避免并发请求同一瞬间
    都看到 active=0 而把多条派给同一个 worker（快照有滞后）。"""
    workers = _loaded_workers(model)
    if not workers:
        return None
    states = []
    for w in workers:
        h = _health(w["port"], model) or {}
        try:
            active = max(0, int(h.get("active") or 0))
        except (TypeError, ValueError):
            active = 0
        states.append((w, active))
    with _pending_lock:
        pend = _pending.get(model) or {}
        adj = [(w, a + pend.get(w["port"], 0)) for w, a in states]
        low = min(a for _w, a in adj)
        cand = [w for w, a in adj if a == low]
        with _rr_lock:
            i = _rr.get(model, 0)
            _rr[model] = i + 1
        w = cand[i % len(cand)]
        d = _pending.setdefault(model, {})
        d[w["port"]] = d.get(w["port"], 0) + 1
    return w


@app.get("/health")
def health():
    return {"ok": True, "models": {m: bool(_loaded_workers(m)) for m in WORKERS}}


@app.get("/api/models")
def models():
    out = {}
    for m, info in WORKERS.items():
        pool = _pool(m)
        out[m] = {
            "desc": info["desc"],
            "available": bool(info.get("available")),
            "capabilities": info.get("capabilities", {}),
            "configured": len(pool),
            "running": len(_alive_workers(m)),
            "loaded": len(_loaded_workers(m)),
            "workers": [{"port": w["port"], "gpus": w["gpus"],
                         "alive": bool(_health(w["port"], m))} for w in pool],
        }
    return {"ok": True, "models": out}


def _check_key(request):
    if ASR_GATEWAY_KEY and (request is None or
                            request.headers.get("x-api-key") != ASR_GATEWAY_KEY):
        raise HTTPException(403, "需要 ASR 管理 Key")


@app.post("/api/load")
def load(req: dict, request: Request = None):
    _check_key(request)
    model = (req.get("model") or "").strip()
    if model not in WORKERS:
        raise HTTPException(400, f"model 必须是 {list(WORKERS)}")
    if not WORKERS[model].get("available"):
        raise HTTPException(501, f"{model} 尚未接入")
    if not _pool(model):
        raise HTTPException(409, f"{model} 未在 settings.json 的 asr_models 中配置")
    with _last_lock:
        _last_used[model] = time.time()
    if not _ensure(model):
        raise HTTPException(503, f"{model} 加载失败（显存不足或服务异常）")
    with _last_lock:
        _last_used[model] = time.time()
    return {"ok": True, "running": len(_alive_workers(model))}


@app.post("/api/unload")
def unload(req: dict | None = None, request: Request = None):
    _check_key(request)
    model = (req or {}).get("model") or ""
    if model and model not in WORKERS:
        raise HTTPException(400, "未知模型")
    targets = [model] if model else list(WORKERS)
    busy = [m for m in targets if _model_active(m) > 0]
    if busy:
        raise HTTPException(409, f"{busy} 仍有在途转写，完成后再卸载")
    for m in targets:
        _unload_model(m)
    # 卸载模型可能耗时数秒，期间可能有新请求进入；逐个复核后再停进程
    still = [m for m in targets if _model_active(m) > 0]
    for m in targets:
        if m not in still:
            _stop_workers(m)
    alive = [m for m in targets if m not in still and _workers_alive(m)]
    if still or alive:
        raise HTTPException(409, f"{still + alive} 仍有在途请求或 worker 未退出")
    return {"ok": True}


@app.get("/api/status/detail")
def status_detail():
    out = {}
    for m in WORKERS:
        out[m] = []
        for w in _loaded_workers(m):
            h = _health(w["port"], m) or {}
            out[m].append({"port": w["port"], "gpus": w["gpus"],
                           "active": h.get("active", 0),
                           "mem": h.get("mem")})
    return {"ok": True, "models": out}


def _do_transcribe(file: UploadFile, model: str, language: str,
                   prompt: str, response_format: str):
    """同步执行：端点用 def 让 FastAPI 放到线程池。

    调度等待（`_sched.admit` 最长 queue_timeout）、加载 worker、转发
    `requests.post`（最长 1800s）都是阻塞调用；放在 async 端点里会把事件
    循环占死，转写期间 /health、/api/status 全部无法响应，BFF 会误判网关死亡。
    """
    if model not in WORKERS:
        raise HTTPException(400, f"model 必须是 {list(WORKERS)}")
    requested = model
    data = file.file.read()
    files = {"file": (file.filename or "audio.wav", data,
                      file.content_type or "audio/wav")}
    form = {"language": language or "auto",
            "prompt": prompt or "",
            "response_format": response_format or "json"}
    candidates = [model]
    _st = _settings()
    _raw_fb = _st.get("asr_fallback")
    fb = "paraformer-zh" if _raw_fb is None else str(_raw_fb).strip()
    if fb and fb in WORKERS and fb != model:
        candidates.append(fb)
    for cand in candidates:
        if not WORKERS[cand].get("available"):
            continue
        # 与 IMG/VID/TTS 共用 queue_sched：已加载模型优先，租约持有到转写返回
        with _sched.admit("asr:" + cand):
            if not _ensure(cand):
                continue
            with _last_lock:
                _last_used[cand] = time.time()
            w = _pick(cand)
            if not w:
                continue
            try:
                r = requests.post(_url(w["port"], "/transcribe"), data=form,
                                  files=files, timeout=1800)
            except Exception:
                raise HTTPException(503, "ASR worker 不可达")
            finally:
                _release_worker(cand, w["port"])
            if r.status_code != 200:
                raise HTTPException(r.status_code, r.text[:300])
            if response_format == "text":
                return PlainTextResponse(r.text)
            out = r.json()
            if requested != cand:
                out["fallback_from"] = requested
            return out
    raise HTTPException(501 if not WORKERS[requested].get("available") else 503,
                        f"{requested} 不可用，且没有可用兜底模型")


@app.post("/api/transcribe")
def api_transcribe(file: UploadFile = File(...),
                   model: str = Form("qwen3-asr-1.7b"),
                   language: str = Form("auto"),
                   prompt: str = Form(""),
                   response_format: str = Form("json"),
                   request: Request = None):
    _check_key(request)
    return _do_transcribe(file, model, language, prompt, response_format)


@app.post("/v1/audio/transcriptions")
def openai_transcribe(file: UploadFile = File(...),
                      model: str = Form("qwen3-asr-1.7b"),
                      language: str = Form("auto"),
                      prompt: str = Form(""),
                      response_format: str = Form("json"),
                      temperature: float = Form(0.0),
                      request: Request = None):
    _check_key(request)
    return _do_transcribe(file, model, language, prompt, response_format)


@app.on_event("shutdown")
def _shutdown_stop_workers():
    """网关退出时一并停掉 worker，避免孤儿进程一直占着显存。"""
    for m in WORKERS:
        try:
            _stop_workers(m, force=True)
        except Exception:
            pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5577)
    args = ap.parse_args()
    threading.Thread(target=_ttl_loop, daemon=True).start()
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
