"""统一 TTS 网关：管理 CosyVoice3 / IndexTTS2 / MOSS-TTS worker 池。

每个模型按 settings.json 的 tts_models 配置（{gpu: worker数}）启动多个 worker，
每个 worker 绑定一张 GPU，请求在模型池内轮询。

运行：
  /opt/conda3/envs/imagegen/bin/python -m tts_multi.gateway --port 5576
"""
import argparse
try:
    from tts_multi.common import safe_kill
except Exception:                      # 兼容非包方式运行
    safe_kill = None
import contextlib
import hashlib
import hmac
import json
import os
import re
import shutil
import signal
import sqlite3
import subprocess
import sys
import threading
import uuid
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
import uvicorn
from fastapi import (Depends, FastAPI, HTTPException, Request,
                      UploadFile, File, Form)
from fastapi.responses import JSONResponse, Response

BASE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(BASE)
if REPO not in sys.path:
    sys.path.insert(0, REPO)
import queue_sched  # ImageHub 统一入队调度器（号牌 + 多数派 + 防抖可取消）
PY_COSY = "/opt/conda3/envs/cosyvoice/bin/python"
PY_IDX = "/opt/vLLM/indextts-test/.venv/bin/python"
PY_MOSS = "/opt/conda3/envs/moss-tts/bin/python"
PY_BREEZE = "/opt/conda3/envs/qwen-tts/bin/python"
PY_FISH = "/opt/vLLM/fish-speech/.venv/bin/python"
PY_GSV = "/opt/vLLM/GPT-SoVITS/.venv/bin/python"
PY_VOX = "/opt/vLLM/VoxCPM2/.venv/bin/python"
SETTINGS_FILE = os.environ.get("IMAGEHUB_SETTINGS", "/opt/vLLM/imagehub/settings.json")

WORKERS = {
    "cosyvoice3": {
        "port": 5580, "py": PY_COSY,
        "mod": "tts_multi.workers.cosyvoice3_worker",
        "desc": "Fun-CosyVoice3-0.5B（阿里）：最快、最省显存，支持克隆+文字设计",
    },
    "indextts2": {
        "port": 5650, "py": PY_IDX,
        "mod": "tts_multi.workers.indextts2_worker",
        "desc": "IndexTTS2 1.5B（B站）：情绪/时长控制强，支持克隆",
    },
    "indextts2-5": {
        "port": 5660, "py": PY_IDX,
        "mod": "tts_multi.workers.indextts25_worker",
        "desc": "IndexTTS-2.5 0.8B（B站）：中英日西阿、情绪/语速控制、RTF 约 0.2",
    },
    "breeze-tts": {
        "port": 5680, "py": PY_BREEZE,
        "mod": "tts_multi.workers.breeze_worker",
        "desc": "Breeze TTS 2 3B：中英，音色设计/克隆/方向（情绪语速），流式低延迟；权重非商用",
    },
    "fish-s2-pro": {
        "port": 5690, "py": PY_FISH,
        "mod": "tts_multi.workers.fish_s2_worker",
        "desc": "Fish Audio S2 Pro 4.56B：80+ 语言，克隆 + 行内 tag 情绪控制；权重非商用",
        "srv_port": True,
    },
    "gpt-sovits": {
        "port": 5700, "py": PY_GSV,
        "mod": "tts_multi.workers.gpt_sovits_worker",
        "desc": "GPT-SoVITS V5：5 秒零样本克隆，中英日韩粤，语速控制；MIT 许可",
        "srv_port": True,
    },
    "voxcpm2": {
        "port": 5740, "py": PY_VOX,
        "mod": "tts_multi.workers.voxcpm_worker",
        "desc": "VoxCPM2 2B（OpenBMB）：48kHz、30 语言+9 方言，音色设计/克隆/风格；Apache-2.0",
    },
    "moss": {
        "port": 5720, "py": PY_MOSS,
        "mod": "tts_multi.workers.moss_worker",
        "desc": "MOSS-TTS-Local 1.7B（OpenMOSS）：长文本稳定，支持克隆",
    },
    "moss-vg": {
        "port": 5800, "py": PY_MOSS,
        "mod": "tts_multi.workers.moss_voicegen_worker",
        "desc": "MOSS-VoiceGenerator 1.7B：文字描述生成音色（设计层），显存约 22G",
    },
    "moss15": {
        "port": 5900, "py": PY_MOSS,
        "mod": "tts_multi.workers.moss_local_worker",
        "desc": "MOSS-TTS-Local v1.5 4B GGUF bf16（audio.cpp）：48kHz、31 语言、[pause] 停顿控制",
        "srv_port": True,
        "args": ["--model-id", "moss15",
                 "--gguf", "/opt/models/OpenMOSS/MOSS-TTS-Local-Transformer-v1.5-GGUF/moss-tts-local-v1.5-bf16.gguf"],
    },
    "moss15-8b": {
        "port": 5920, "py": PY_MOSS,
        "mod": "tts_multi.workers.moss15_8b_worker",
        "desc": "MOSS-TTS-v1.5 8B GGUF q8_0（audio.cpp）：中英克隆，RTF 约 0.4",
        "srv_port": True,
    },
    "qwen3-tts": {
        "port": 5940, "py": PY_MOSS,
        "mod": "tts_multi.workers.qwen3_tts_proxy_worker",
        "desc": "Qwen3-TTS 1.7B 三合一（预设/设计/克隆），BFF 自管生命周期，代理转发",
    },
}

# 能力表：各模型现有能力，决定入口是否可用（不改变原有 speaker 调用）
PRESET_CAPABLE = {"qwen3-tts"}                 # 内置预置音色（CustomVoice）
CLONE_CAPABLE = set(WORKERS)                   # 参考音频克隆（voice_id）
STYLE_CAPABLE = {"cosyvoice3", "indextts2", "indextts2-5", "breeze-tts",
                 "fish-s2-pro", "voxcpm2"}    # instruct 作为情绪/风格指令
LORA_CAPABLE = {"voxcpm2", "qwen3-tts"}      # 支持 LoRA adapter 的模型
LORA_ROOT = os.environ.get("VOXCPM_LORA_DIR", "/opt/models/VoxCPM2-lora")
QWEN_LORA_ROOT = os.environ.get("QWEN_TTS_LORA_DIR",
                                "/opt/models/Qwen3-TTS-lora")
LORA_ROOTS = {"voxcpm2": LORA_ROOT, "qwen3-tts": QWEN_LORA_ROOT}
LORA_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
BUILTIN_ADAPTERS = {"fdspeech"}
LORA_MAX_BYTES = 512 * 1024 * 1024
LORA_MAIN_FILE = {"voxcpm2": "lora_weights.safetensors",
                  "qwen3-tts": "adapter_model.safetensors"}
LORA_WRITE_KEY = os.environ.get("LORA_WRITE_KEY", "")

app = FastAPI(title="TTS Multi Gateway")


@app.on_event("startup")
def _adopt_bff_state():
    """网关重启后接管仍由 BFF 托管的 qwen3-tts，避免显存被“看不见”的模型占用。"""
    try:
        bff = os.environ.get("IMAGEHUB_BFF", "https://127.0.0.1:5569")
        ca = os.environ.get("IMAGEHUB_CA", "/etc/imagehub/tls/imagehub.crt")
        r = requests.get(bff + "/api/tts/status", headers=_bff_headers(),
                         verify=ca, timeout=5)
        if r.status_code == 200 and r.json().get("loaded"):
            _resident["model"] = "qwen3-tts"
    except Exception:
        pass
    try:
        threading.Thread(target=_reconcile_loop, name="tts-resident-reconcile",
                         daemon=True).start()
    except Exception:
        pass
GATEWAY_KEY = os.environ.get("TTS_GATEWAY_KEY", "").strip()
IMAGEHUB_DB = os.environ.get("IMAGEHUB_DB", "/opt/vLLM/imagehub/imagehub.db")


@app.exception_handler(queue_sched.QueueBlocked)
async def _queue_blocked_handler(request, exc):
    return JSONResponse(status_code=503,
                        content={"error": "resetting",
                                 "message": str(exc),
                                 "target": exc.target})


@app.exception_handler(queue_sched.QueueTimeout)
async def _queue_timeout_handler(request, exc):
    return JSONResponse(
        status_code=504,
        content={"error": "timeout", "message": str(exc),
                 "target": exc.target, "waited_s": exc.waited_s,
                 "position": exc.position},
    )


@app.exception_handler(queue_sched.QueueFull)
async def _queue_full_handler(request, exc):
    return JSONResponse(
        status_code=429,
        content={"error": "queue_full", "message": str(exc),
                 "limit": exc.limit, "waiting": exc.waiting},
        headers={"Retry-After": "5"},
    )

_procs = {}          # (model, port) -> Popen（实际存活进程表）
_proc_gpus = {}      # (model, port) -> tuple(gpus)，用于发现同端口换卡
_draining = {}       # (model, port) -> {"since", "pid", "warned"}，缩池待回收
_rr = {}             # model -> round-robin 计数
_rr_lock = threading.Lock()
_pool_lock = threading.RLock()
# 端口复用等待旧进程退出的上限（秒）。旧进程忙时会由对账在任务结束后停止，
# 加载线程在此上限内等待，避免把旧配置进程直接当新池实例复用。
REUSE_WAIT_S = 120.0
LOAD_PARALLEL = max(1, int(os.environ.get("TTS_LOAD_PARALLEL", "2")))
_ensure_locks = {}
_ensure_locks_guard = threading.Lock()
_gpu_load_locks = {}
_gpu_load_guard = threading.Lock()


def _ensure_lock(model):
    with _ensure_locks_guard:
        return _ensure_locks.setdefault(model, threading.Lock())


def _gpu_load_lock(gpu):
    with _gpu_load_guard:
        return _gpu_load_locks.setdefault(int(gpu), threading.Lock())


def _sched_params():
    """排队上限 / 排队超时 / 切换防抖（与 ImageHub settings 一致）。"""
    try:
        with open(SETTINGS_FILE, encoding="utf-8") as f:
            d = json.load(f)
        return (max(1, int(d.get("queue_limit") or 500)),
                max(1, int(d.get("queue_timeout") or 600)),
                max(0, int(d.get("switch_debounce_ms") or 300)))
    except Exception:
        return 500, 600, 300


GATEWAY_VERSION = "1.0.1"     # 网关自身版本（与 ImageHub 版本独立）
_BOOT_TS = time.time()        # 进程启动时间（面板显示运行时长）

_resident: dict = {"model": None}   # 当前驻留模型（内存快照，hot_fn 只读这里，不做网络探测）
_drain_until = [0.0]
_dbg_last = {}
_loading = {}                  # model -> {"n": 计数, "since": 起始时间}
_loading_lock = threading.Lock()


def _loading_inc(model):
    with _loading_lock:
        cur = _loading.get(model)
        if cur:
            cur["n"] += 1
        else:
            _loading[model] = {"n": 1, "since": time.time()}


def _loading_dec(model):
    with _loading_lock:
        cur = _loading.get(model)
        if cur:
            cur["n"] -= 1
            if cur["n"] <= 0:
                _loading.pop(model, None)          # 图像优先窗口：期间等待中的 TTS 请求立即 503，避免环等待
BFF_STATUS = os.environ.get("IMAGEHUB_BFF", "https://127.0.0.1:5569") + "/api/status"
BFF_CA = os.environ.get("IMAGEHUB_CA", "/etc/imagehub/tls/imagehub.crt")
NODE_TOKEN = os.environ.get("IMAGEHUB_NODE_TOKEN", "").strip()


def _bff_headers(extra=None):
    """节点 BFF 要求 X-Node-Token；与 BFF 同机，从 systemd 环境读取。"""
    h = dict(extra or {})
    if NODE_TOKEN:
        h["X-Node-Token"] = NODE_TOKEN
    return h


def _bff_image_busy():
    """BFF 图像侧状态：True=忙，False=空闲，None=不可达/鉴权失败（调用方须 fail-closed）。"""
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


def _gpu_total(idx):
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "-i", str(idx), "--query-gpu=memory.total",
             "--format=csv,noheader,nounits"], text=True).strip()
        return int(out)
    except Exception:
        return None


_switch_locks_guard = threading.Lock()
_switch_locks = {}


def _gpu_switch_lock(g):
    with _switch_locks_guard:
        return _switch_locks.setdefault(int(g), threading.Lock())

TIMEOUT = {"health": 5, "load": 900, "speak": 3600, "voices": 120, "train": 600}

# 每个 worker 的显存需求（MiB 估算，含余量）
MODEL_MEM = {"cosyvoice3": 6000, "indextts2": 11000, "indextts2-5": 9000,
             "breeze-tts": 10000, "fish-s2-pro": 22000, "gpt-sovits": 9000,
             "moss": 16000, "moss-vg": 17000, "moss15": 21000,
             "moss15-8b": 14000, "qwen3-tts": 18000, "voxcpm2": 9000}
# 每卡 worker 上限（settings 的 workers 是每卡 worker 数；超出按上限截断）
PER_CARD_MAX = {"cosyvoice3": 5, "indextts2": 2, "indextts2-5": 2,
                "breeze-tts": 2, "fish-s2-pro": 1, "gpt-sovits": 3, "moss": 1,
                "moss-vg": 1, "moss15": 1, "moss15-8b": 1,
                "qwen3-tts": 1, "voxcpm2": 2}
# 单个 worker 的实测占用估算（用于多 worker 池的显存门控）
WORKER_MEM = {"cosyvoice3": 4000, "indextts2": 8500, "indextts2-5": 8000,
              "breeze-tts": 8000, "fish-s2-pro": 20000, "gpt-sovits": 7000,
              "moss": 14500, "moss-vg": 16000, "moss15": 20000,
              "moss15-8b": 14000, "qwen3-tts": 18000, "voxcpm2": 9000}
# 输出采样率（moss15 原生 48kHz 立体声，其余 24kHz；IndexTTS-2.5 为 22.05kHz）
MODEL_SR = {"moss15": 48000, "indextts2-5": 22050, "fish-s2-pro": 44100,
            "gpt-sovits": 48000, "voxcpm2": 48000}
API_PORT = 5576          # 对外统一入口（main 启动参数覆盖）
ASR_GATEWAY_URL = os.environ.get("ASR_GATEWAY_URL", "http://127.0.0.1:5577")
ASR_GATEWAY_KEY = os.environ.get("ASR_GATEWAY_KEY", "")


def _free_mem(idx=0):
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "-i", str(idx), "--query-gpu=memory.free",
             "--format=csv,noheader,nounits"], text=True)
        return int(out.strip())
    except Exception:
        return None


def _free_mem_for(gpus):
    vals = [_free_mem(g) for g in gpus]
    if any(v is None for v in vals):
        return None
    return min(vals)


def _wait_free_for(gpus, need, timeout=120):
    deadline = time.time() + timeout
    while time.time() < deadline:
        free = _free_mem_for(gpus)
        if free is None or free >= need:
            return free is not None
        time.sleep(1)
    free = _free_mem_for(gpus)
    return free is not None and free >= need


@contextlib.contextmanager
def _with_switch_locks(model):
    """获取该模型切换涉及的全部 GPU 锁（目标 + 可能被驱逐模型），排序获取防死锁。"""
    gpus = set()
    for w in _pool(model):
        gpus.update(w["gpus"])
    for other in WORKERS:
        if other != model:
            for w in _pool(other):
                gpus.update(w["gpus"])
    locks = [_gpu_switch_lock(g) for g in sorted(gpus)]
    acquired = []
    try:
        for lk in locks:
            if not lk.acquire(timeout=180):
                raise TimeoutError("switch lock busy")
            acquired.append(lk)
        yield
    finally:
        for lk in reversed(acquired):
            lk.release()


def _ensure_worker(model):
    """只确保 worker 进程存活（不加载模型），用于 clone 这类不需要推理的操作。"""
    _reconcile_draining(model)
    workers = _alive_workers(model)
    if workers:
        return workers[0]
    pool = _pool(model)
    if not pool:
        return None
    if not _start(model, pool[0]):
        return None
    return pool[0]


# 由 BFF 托管的模型：显存/进程由 BFF 负责（它会停图像后端腾卡），网关不做显存门控
BFF_MANAGED = {"qwen3-tts"}


def _bff_release_image_backends():
    """让 BFF 停掉图像后端（ComfyUI/直连），释放其常驻显存。"""
    key = os.environ.get("QWEN_TTS_ADMIN_KEY", "")
    if not key and not NODE_TOKEN:
        return
    bff = os.environ.get("IMAGEHUB_BFF", "https://127.0.0.1:5569")
    ca = os.environ.get("IMAGEHUB_CA", "/etc/imagehub/tls/imagehub.crt")
    hdrs = _bff_headers({"Authorization": f"Bearer {key}"} if key else {})
    try:
        requests.post(bff + "/api/internal/image/release", json={}, timeout=120,
                      headers=hdrs, verify=ca)
    except Exception:
        pass


def _wait_pool_loaded(model, cap=120):
    """部分就绪且整池仍在加载时，最多等 cap 秒到加载结束再派活。

    若在加载中途放行，_pick_worker 只能看到第一个就绪的 worker，并发会
    全压给它：实测 9 条并发全进 5683，其余 worker 全程 active=0。
    """
    loaded = _loaded_workers(model)
    if not loaded or len(loaded) >= len(_pool(model)):
        return
    deadline = time.time() + cap
    while time.time() < deadline:
        with _loading_lock:
            n = int((_loading.get(model) or {}).get("n") or 0)
        if n == 0:
            return
        time.sleep(0.5)


def _service_ready(model):
    """admit 放行后调用：确保目标模型已加载。

    切换时机由 queue_sched 统一决策（当前目标 active=0 且 waiting=0、
    多数派选目标、防抖可取消），这里只做资源确保：
    已加载直接复用；未加载则拿 GPU 锁串行加载（同目标并发 admit 时
    靠锁 + 二次检查避免重复加载）。返回是否可用。
    """
    _reconcile_draining(model)      # 请求派活前对账，缩池端口不再参与派活
    if _loaded_workers(model):
        # 整池还在加载（如网关重启后 4 个 worker 并行加载）：等加载结束再派活。
        # 否则并发请求会全部压到第一个就绪的 worker（实测 4 个并发全进
        # GPU1 的 5683，GPU0 两个 worker 空闲），单卡串行、排队不动。
        _wait_pool_loaded(model)
        _resident["model"] = model
        return True
    pool = _pool(model)
    if not pool:
        return False
    need = MODEL_MEM.get(model)
    if need is None:                 # 新增模型必须显式登记显存需求，避免按 8G 误放行
        print(f"[sched] {model} 未登记 MODEL_MEM，拒绝加载", flush=True)
        return False
    try:
        # 图像互斥等待放在 GPU 锁之外：避免长时间持锁阻塞其他模型加载
        deadline = time.time() + 600
        while True:
            busy = _bff_image_busy()
            if busy is None:
                print(f"[sched] {model} BFF 不可达 -> 503", flush=True)
                return False             # BFF 不可达：不冒险驱逐图像后端
            if not busy and time.time() >= _drain_until[0]:
                break                    # 图像空闲且 drain 窗口已过
            if busy and time.time() - _dbg_last.get(model, 0) > 10:
                _dbg_last[model] = time.time()
                print(f"[sched] {model} 等图像 busy={busy} drain={_drain_until[0]-time.time():.0f}s", flush=True)
            if time.time() > deadline:
                print(f"[sched] {model} 等图像超时 -> 503", flush=True)
                return False
            time.sleep(2)
        with _with_switch_locks(model):
            if _loaded_workers(model):       # 二次检查（等锁期间别人已加载好）
                _wait_pool_loaded(model)
                _resident["model"] = model
                return True
            if model in BFF_MANAGED:
                # BFF 托管：/load 会停图像后端（ComfyUI/直连）腾显存并加载。
                # 网关仍需先卸载自己的其他模型（否则与 BFF 加载互相挤爆显存）；
                # 但不等显存 gate——ComfyUI 的占用只有 BFF 能释放，等了会死锁。
                for other in WORKERS:
                    if other != model and (
                            _alive_workers(other)
                            or (other in BFF_MANAGED
                                and _resident["model"] == other)):
                        _unload_model(other, hard=True)
                _resident["model"] = None
                _loading_inc(model)
                try:
                    ok = _ensure_model(model)
                finally:
                    _loading_dec(model)
                if ok:
                    _resident["model"] = model
                return ok
            # 逐卡显存门控（所有 TTS 统一）：
            # 每卡 k 个实例，需求 = k × 每实例 WORKER_MEM + 2G 余量；
            # 同一张卡上的多个实例需求先相加，再与该卡空闲/总量比较。
            per = WORKER_MEM.get(model, need)
            agg = {}
            for w in pool:
                g = w["gpus"][0]
                agg[g] = agg.get(g, 0) + per
            checks = [([g], nd + 2000) for g, nd in sorted(agg.items())]
            for cg, _nd in checks:
                if _free_mem_for(cg) is None:
                    return False             # 显存未知，不清 GPU
            for other in WORKERS:
                if other != model and (
                        _alive_workers(other)
                        or (other in BFF_MANAGED
                            and _resident["model"] == other)):
                    _unload_model(other, hard=True)
            _resident["model"] = None
            for cg, nd in checks:
                total = _gpu_total(cg[0])
                if total is not None and nd > total:
                    # 需求本身超出单卡容量（如 worker 数配多了）：直接失败，不驱逐图像后端
                    return False
            # 跨域互斥：TTS 加载前必须让图像后端让路，不再以“显存是否不足”为条件。
            # 到这里时已经等过图像空闲（上面的 _bff_image_busy 循环），释放不会打断在途图像。
            print(f"[sched] {model} 请求 BFF 释放图像后端 "
                  f"need={[nd for _g, nd in checks]} "
                  f"free={[_free_mem_for(cg) for cg, _ in checks]}", flush=True)
            _bff_release_image_backends()
            if not _alive_workers(model):
                # 目标完全无 worker：清残留后等显存再全新加载（总等待上限 120s）
                _unload_model(model, hard=True)
                deadline_wait = time.time() + 120
                for cg, nd in checks:
                    left = max(1.0, deadline_wait - time.time())
                    if not _wait_free_for(cg, nd, left):
                        print(f"[sched] {model} 等显存超时 need={nd} "
                              f"free={_free_mem_for(cg)} -> 503", flush=True)
                        return False
            # worker 已 alive（可能正在加载）：跳过显存等待，直接确保加载完成
            _loading_inc(model)
            try:
                ok = _ensure_model(model)
            finally:
                _loading_dec(model)
            if ok:
                _resident["model"] = model
            return ok
    except TimeoutError:
        loaded = bool(_loaded_workers(model))
        if loaded:
            _resident["model"] = model
        return loaded


# ── TTS 任务记录（重启标中断） ────────────────────────────────
TTS_JOBS_DB = os.environ.get("TTS_JOBS_DB", "/opt/vLLM/imagehub/tts_jobs.db")


def _tts_db():
    con = sqlite3.connect(TTS_JOBS_DB, timeout=5)
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("""CREATE TABLE IF NOT EXISTS tts_jobs(
        id TEXT PRIMARY KEY, model TEXT, kind TEXT, status TEXT,
        created REAL, finished REAL, chars INTEGER, detail TEXT)""")
    return con


_tts_start_count = {"n": 0}


def _tts_prune(keep=5000, max_age_days=7):
    """保留策略：最多 keep 行、且不早于 max_age_days 天。"""
    try:
        cutoff = time.time() - max_age_days * 86400
        with _tts_db() as con:
            con.execute("DELETE FROM tts_jobs WHERE created < ?", (cutoff,))
            con.execute(
                "DELETE FROM tts_jobs WHERE id NOT IN "
                "(SELECT id FROM tts_jobs ORDER BY created DESC LIMIT ?)", (keep,))
    except Exception:
        pass


def _tts_job_start(model, kind, chars):
    _tts_start_count["n"] += 1
    if _tts_start_count["n"] % 200 == 0:
        _tts_prune()
    jid = uuid.uuid4().hex[:12]
    try:
        with _tts_db() as con:
            con.execute("INSERT INTO tts_jobs(id,model,kind,status,created,chars) "
                        "VALUES(?,?,?,?,?,?)",
                        (jid, model, kind, "queued", time.time(), chars))
    except Exception:
        return None
    return jid


def _tts_job_status(jid, status, detail=""):
    if not jid:
        return
    try:
        with _tts_db() as con:
            con.execute("UPDATE tts_jobs SET status=?, finished=CASE WHEN ? IN "
                        "('done','interrupted') THEN ? ELSE finished END, detail=? "
                        "WHERE id=?", (status, status, time.time(), detail[:200], jid))
    except Exception:
        pass


def _tts_mark_interrupted():
    """网关启动：上一次进程遗留的排队/运行任务全部标中断。"""
    try:
        with _tts_db() as con:
            n = con.execute("UPDATE tts_jobs SET status='interrupted', finished=? "
                            "WHERE status IN ('queued','running')",
                            (time.time(),)).rowcount
        if n:
            print(f"[tts-jobs] 启动标记 {n} 个遗留任务为 interrupted", flush=True)
    except Exception as e:
        print(f"[tts-jobs] 启动标记失败: {e}", flush=True)


_tts_mark_interrupted()
_tts_prune()


# ── 鉴权 ──────────────────────────────────────────────────────

def _key_role(raw):
    """返回 ImageHub API Key 的角色（enabled=1 才有效），否则 None。"""
    if not raw:
        return None
    h = hashlib.sha256(raw.encode()).hexdigest()
    try:
        con = sqlite3.connect(f"file:{IMAGEHUB_DB}?mode=ro", uri=True, timeout=2)
        try:
            row = con.execute(
                "SELECT enabled, role FROM api_keys WHERE key_hash=?", (h,)).fetchone()
        finally:
            con.close()
        if row and row[0]:
            return (row[1] or "user").lower()
    except Exception:
        pass
    return None


def _request_key(request: Request):
    key = (request.headers.get("x-api-key")
           or request.query_params.get("apikey") or "")
    if not key:
        auth = request.headers.get("authorization", "")
        if auth.lower().startswith("bearer "):
            key = auth[7:].strip()
    return key


def require_key(request: Request):
    lk = (request.headers.get("x-lora-key") or "").strip()
    if LORA_WRITE_KEY and lk and hmac.compare_digest(lk, LORA_WRITE_KEY):
        return
    key = _request_key(request)
    if GATEWAY_KEY and key == GATEWAY_KEY:
        return
    if _key_role(key):
        return
    raise HTTPException(401, "API Key 无效")




def require_admin(request: Request):
    key = _request_key(request)
    if GATEWAY_KEY and key == GATEWAY_KEY:
        return
    role = _key_role(key)
    if not role:
        raise HTTPException(401, "API Key 无效")
    if role != "admin":
        raise HTTPException(403, "需要 admin 权限")


def _key_identity(request: Request):
    """调用者身份：服务 Key / API Key 名称 / 角色。"""
    lk = (request.headers.get("x-lora-key") or "").strip()
    if LORA_WRITE_KEY and lk and hmac.compare_digest(lk, LORA_WRITE_KEY):
        principal = (request.headers.get("x-principal")
                     or "service:voicehub").strip()
        if not re.fullmatch(r"[A-Za-z0-9:_.@-]{1,128}", principal):
            return None
        return {"id": principal, "name": principal, "role": "service"}
    key = _request_key(request)
    if GATEWAY_KEY and key == GATEWAY_KEY:
        return {"id": "service:gateway", "name": "gateway", "role": "admin"}
    if not key:
        return None
    h = hashlib.sha256(key.encode()).hexdigest()
    try:
        con = sqlite3.connect(f"file:{IMAGEHUB_DB}?mode=ro", uri=True, timeout=2)
        try:
            row = con.execute(
                "SELECT enabled, role, name FROM api_keys WHERE key_hash=?",
                (h,)).fetchone()
        finally:
            con.close()
    except Exception:
        return None
    if not row or not row[0]:
        return None
    return {"id": "k:" + h[:16], "name": row[2] or "",
            "role": (row[1] or "user").lower()}


def require_lora_write(request: Request):
    key = (request.headers.get("x-lora-key") or "").strip()
    if not LORA_WRITE_KEY:
        raise HTTPException(503, "未配置 LORA_WRITE_KEY")
    if not key or not hmac.compare_digest(key, LORA_WRITE_KEY):
        raise HTTPException(403, "需要 LoRA 写 Key")
    return {"id": "service:lora", "name": "lora", "role": "admin"}


# ── 配置与 worker 池 ──────────────────────────────────────────

def _tts_models_cfg():
    try:
        with open(SETTINGS_FILE, encoding="utf-8") as f:
            d = json.load(f)
        tm = d.get("tts_models") or {}
        return {m: tm.get(m) or {} for m in WORKERS}
    except Exception:
        return {m: {} for m in WORKERS}


def _settings_readable():
    """settings.json 是否可完整解析；读失败时不要做缩池对账。"""
    try:
        with open(SETTINGS_FILE, encoding="utf-8") as f:
            json.load(f)
        return True
    except Exception:
        return False


def _next_base(model):
    """本模型 worker 端口的可用上界：取所有其它模型中比它大的最小端口（不依赖
    WORKERS 的书写顺序；此前按 dict 顺序取下一个端口，模型乱序时会把端口池判空）。"""
    base = WORKERS[model]["port"]
    higher = [w["port"] for m, w in WORKERS.items()
              if m != model and w["port"] > base]
    return min(higher) if higher else 65535


def _lora_reserve(model):
    cfg = _tts_models_cfg().get(model) or {}
    try:
        n = int(cfg.get("lora_reserve_base", 1))
    except (TypeError, ValueError):
        n = 1
    return max(0, n)


def _pool(model):
    """[{port, gpus}]，来自 settings 的 {gpus: [...], workers: 每卡 worker 数}。

    TTS 每个实例只占一张卡（cards 固定 1）；总实例 = 勾选卡数 × 每卡 worker，
    按卡均分：前 per 个落第一张卡，再 per 个落第二张卡……
    audio.cpp（srv_port）每卡最多 1 个实例。
    兼容旧格式 {gpu: n}（每卡 n 个 worker，取第一个非零项）。
    """
    cfg = _tts_models_cfg().get(model) or {}
    info = WORKERS[model]
    base = info["port"]
    # audio.cpp 模型：每个实例固定占 1 张卡，且需要连续两个端口
    # （worker API = base+2i，内置 server = base+2i+1）
    stride = 2 if info.get("srv_port") else 1
    wm = cfg.get("workers_map")
    if isinstance(wm, dict) and wm:
        # 每卡独立 worker 数（UI 直接编辑的 workers_map）
        out = []
        permax = PER_CARD_MAX.get(model, 64)
        for k in sorted(wm, key=lambda x: int(x)):
            try:
                g = int(k)
                n = int(wm[k])
            except (TypeError, ValueError):
                continue
            n = min(max(0, n), permax)
            if info.get("srv_port"):
                n = min(n, 1)
            for _ in range(n):
                port = base + len(out) * stride
                item = {"port": port, "gpus": [g]}
                if stride == 2:
                    item["aux"] = (port + 1,)
                out.append(item)
        total = len(out)
        if not out or total > 64 or base + total * stride > _next_base(model):
            return []
        return out
    if "gpus" in cfg or "cards" in cfg or "instances" in cfg:
        gpus = sorted({int(g) for g in (cfg.get("gpus") or [])})
        per = int(cfg.get("workers") or 0)      # 每卡 worker 数
        if not gpus or per <= 0:
            return []
        per = min(per, PER_CARD_MAX.get(model, per))
        if info.get("srv_port") and per > 1:
            per = 1            # audio.cpp：一卡只能一个实例（旧配置静默纠正）
        total = per * len(gpus)                  # 总实例 = 卡数 × 每卡 worker
        if total > 64 or base + total * stride > _next_base(model):
            return []
        out = []
        for i in range(total):
            g = gpus[i // per]                   # 每卡正好 per 个
            port = base + i * stride
            item = {"port": port, "gpus": [g]}
            if stride == 2:
                item["aux"] = (port + 1,)
            out.append(item)
        return out
    items = []
    for k, v in cfg.items():
        try:
            items.append((int(k), int(v)))
        except (TypeError, ValueError):
            continue
    items = [(g, n) for g, n in sorted(items) if n > 0]
    if not items:
        return []
    return [{"port": base + i, "gpus": [items[0][0]]}
            for i in range(items[0][1])]


def _url(port, path):
    return f"http://127.0.0.1:{port}{path}"


def _alive_port(port, model=None):
    try:
        r = requests.get(_url(port, "/health"), timeout=TIMEOUT["health"])
        if r.status_code != 200:
            return False
        data = r.json()
        if not data.get("ok"):
            return False
        if model is not None and data.get("model") != model:
            return False
        return True
    except Exception:
        return False


def _is_draining(model, port):
    """该端口是否处于 draining（缩池/换卡后待旧进程退出）。"""
    with _pool_lock:
        return (model, port) in _draining


def _alive_workers(model):
    return [w for w in _pool(model)
            if not _is_draining(model, w["port"])
            and _alive_port(w["port"], model)]


def _is_loaded(port, model):
    try:
        r = requests.get(_url(port, "/health"), timeout=5)
        d = r.json()
        return bool(d.get("ok") and d.get("model") == model and d.get("loaded"))
    except Exception:
        return False


def _loaded_workers(model):
    return [w for w in _pool(model)
            if not _is_draining(model, w["port"])
            and _is_loaded(w["port"], model)]


def _loaded_states(model):
    """已加载 worker 及其 active 数（含在 worker 锁里排队的请求）。
    一次 /health 取回；供 _pick_worker 做「谁空谁接」派活。"""
    out = []
    for w in _pool(model):
        if _is_draining(model, w["port"]):
            continue
        try:
            r = requests.get(_url(w["port"], "/health"),
                             timeout=TIMEOUT["health"])
            if r.status_code != 200:
                continue
            d = r.json()
            if not (d.get("ok") and d.get("model") == model
                    and d.get("loaded")):
                continue
            try:
                active = max(0, int(d.get("active") or 0))
            except (TypeError, ValueError):
                active = 0
            out.append((w, active))
        except Exception:
            continue
    return out


def _proc_reusable_locked(key, w):
    """锁内判断跟踪的进程能否直接作为当前池实例复用。

    缩池后重新扩回同一端口、或同端口换了卡时，旧进程属于旧配置，
    必须等它退出后重新拉起，不能当作新池实例。
    """
    p = _procs.get(key)
    if p is None or p.poll() is not None:
        return False
    if key in _draining:
        return False
    old = _proc_gpus.get(key)
    if old is not None and tuple(old) != tuple(w["gpus"]):
        _draining.setdefault(key, {"since": time.time(), "pid": p.pid,
                                   "warned": False})
        print(f"[drain] {key[0]}:{key[1]} 卡配置变化 -> 等旧进程退出后重启",
              flush=True)
        return False
    _proc_gpus.setdefault(key, tuple(w["gpus"]))
    return True


def _start(model, w):
    key = (model, w["port"])
    info = WORKERS[model]
    # 检查与 Popen 必须原子，避免并行 load 重复拉起同一 worker。
    # draining/换卡的旧进程仍在时立即返回失败（由后台对账在任务结束后停），
    # 不在请求线程里同步等待，避免长任务把加载线程卡住 120s。
    with _pool_lock:
        p = _procs.get(key)
        if p is not None and p.poll() is not None:
            _procs.pop(key, None)
            _proc_gpus.pop(key, None)
            _draining.pop(key, None)
            p = None
        if p is not None:
            return _proc_reusable_locked(key, w)
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = ",".join(str(g) for g in w["gpus"])
        log = open(f"/tmp/tts_{model}_{w['port']}.log", "ab")
        extra = [str(x) for x in info.get("args", [])]
        if info.get("srv_port"):
            extra += ["--srv-port", str(w["port"] + 1)]
        p = subprocess.Popen(
            [info["py"], "-m", info["mod"], "--port", str(w["port"])] + extra,
            cwd=REPO, env=env, stdout=log, stderr=log, start_new_session=True)
        _procs[key] = p
        _proc_gpus[key] = tuple(w["gpus"])
        _draining.pop(key, None)
    t0 = time.time()
    while time.time() - t0 < 120:
        if _alive_port(w["port"], model):
            return True
        if p.poll() is not None:
            return False
        time.sleep(1)
    return False


def _unload_asr():
    """TTS 加载前释放 ASR；ASR 有活动任务时它会返回 409，不强行卸载。

    ASR 明确空闲（无 loaded/running）时直接跳过，避免每次冷加载都在
    网关日志里打一条 /api/unload。状态查不到时仍按原逻辑调用。
    """
    try:
        d = requests.get(ASR_GATEWAY_URL + "/api/models", timeout=5).json()
        models = d.get("models") or {}
        if models and not any(
                int(m.get("running") or 0) or int(m.get("loaded") or 0)
                for m in models.values() if isinstance(m, dict)):
            return
    except Exception:
        pass
    try:
        requests.post(ASR_GATEWAY_URL + "/api/unload", json={},
                          headers={"X-Api-Key": ASR_GATEWAY_KEY}, timeout=30)
    except Exception:
        pass


def _ensure_model(model):
    """确保该模型的池中 worker 全部启动并加载模型。
    最多 TTS_LOAD_PARALLEL（默认 2）个 worker 并行加载；返回是否至少一个可用。"""
    lock = _ensure_lock(model)
    with lock:
        _reconcile_draining(model)      # 缩池/换卡：先把旧配置端口对账出去
        if not _loaded_workers(model):
            _unload_asr()
        pool = _pool(model)
        if not pool:
            return False

        def load_one(w):
            # 同一张卡串行启动+加载，跨卡才并行；避免同卡并发抢占显存
            with _gpu_load_lock(w["gpus"][0]):
                # draining 端口即使还活着也不能复用（旧配置进程），由 _start
                # 等旧进程退出后按新配置重启。
                if _is_draining(model, w["port"]) or not _alive_port(w["port"]):
                    if not _start(model, w):
                        return False
                try:
                    r = requests.post(_url(w["port"], "/load"),
                                      timeout=TIMEOUT["load"])
                    return r.status_code == 200
                except Exception:
                    return False

        # 按卡轮转提交，保证双卡同时开始加载。
        # _pool 是「先是 GPU0 的全部 worker，再是 GPU1 的全部」；若直接按池顺序
        # 提交、并发数=卡数，前两个任务会都落在 GPU0，第二个等同卡锁（_gpu_load_lock），
        # GPU1 要等 GPU0 跑完才开始，切换后看着像“卡住不动”。
        by_gpu = {}
        for w in pool:
            by_gpu.setdefault(w["gpus"][0], []).append(w)
        order = []
        while any(by_gpu.values()):
            for g in sorted(by_gpu):
                if by_gpu[g]:
                    order.append(by_gpu[g].pop(0))
        ok = False
        with ThreadPoolExecutor(max_workers=min(LOAD_PARALLEL, len(pool))) as ex:
            futs = [ex.submit(load_one, w) for w in order]
            for f in as_completed(futs):
                try:
                    ok = f.result() or ok
                except Exception:
                    pass
        return ok


def _kill_port(port):
    """按端口杀 tts_multi worker 进程（校验 cmdline 与 UID，避免误杀）。"""
    try:
        out = subprocess.check_output(
            ["ss", "-H", "-lntp"], text=True, stderr=subprocess.DEVNULL)
    except Exception:
        return
    uid = os.getuid()
    for line in out.splitlines():
        parts = line.split()
        if len(parts) < 4:
            continue
        try:
            if int(parts[3].rsplit(":", 1)[1]) != int(port):
                continue
        except (ValueError, IndexError):
            continue
        m = re.search(r"pid=(\d+)", line)
        if not m:
            continue
        pid = int(m.group(1))
        try:
            pidfd = os.pidfd_open(pid)
        except (AttributeError, OSError):
            continue
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as f:
                cmd = f.read().decode("utf-8", "ignore")
            if "tts_multi.workers" not in cmd and "audiocpp_server" not in cmd:
                continue
            if os.stat(f"/proc/{pid}").st_uid != uid:
                continue
            signal.pidfd_send_signal(pidfd, signal.SIGTERM)
        except Exception:
            continue
        finally:
            try:
                os.close(pidfd)
            except Exception:
                pass


def _drain_timeout_s():
    """draining 超时（仅告警，不强制 kill），可用 TTS_DRAIN_TIMEOUT_S 覆盖。"""
    try:
        return max(1.0, float(os.environ.get("TTS_DRAIN_TIMEOUT_S", "3600")))
    except (TypeError, ValueError):
        return 3600.0


def _probe_active(port, model):
    """健康探针：明确返回 active 数才可信；失败/字段缺失返回 None（视为忙）。"""
    try:
        r = requests.get(_url(port, "/health"), timeout=TIMEOUT["health"])
        if r.status_code != 200:
            return None
        d = r.json()
        if not (d.get("ok") and d.get("model") == model):
            return None
        if "active" not in d:
            return None
        return max(0, int(d.get("active") or 0))
    except Exception:
        return None


def _proc_owned_tts(p):
    """确认 pid 仍是本网关拉起的 TTS worker / audio.cpp server。"""
    try:
        with open(f"/proc/{p.pid}/cmdline", "rb") as f:
            cmd = f.read().decode("utf-8", "ignore")
        if "tts_multi.workers" not in cmd and "audiocpp_server" not in cmd:
            return False
        return os.stat(f"/proc/{p.pid}").st_uid == os.getuid()
    except OSError:
        return False


def _drain_stop_worker(model, port):
    """停止一个已确认 active==0 的 draining worker（含 aux server）。"""
    key = (model, port)
    with _pool_lock:
        p = _procs.get(key)
    if p is None:
        return True                    # 已被其它路径回收
    if p.poll() is not None:
        with _pool_lock:
            if _procs.get(key) is p:
                _procs.pop(key, None)
                _proc_gpus.pop(key, None)
        return True
    if not _proc_owned_tts(p):
        print(f"[drain] {model}:{port} pid={p.pid} 校验失败，保留跟踪不杀",
              flush=True)
        return False
    try:
        # worker 以 start_new_session 启动，pgid=pid；按组终止可一并清掉
        # gpt-sovits/fish 等 worker 派生的官方 API 子进程，避免孤儿占卡。
        os.killpg(os.getpgid(p.pid), signal.SIGTERM)
    except Exception:
        try:
            p.terminate()
        except Exception:
            pass
    deadline = time.time() + 20
    while p.poll() is None and time.time() < deadline:
        time.sleep(0.2)
    if p.poll() is None and _proc_owned_tts(p):
        try:
            os.killpg(os.getpgid(p.pid), signal.SIGKILL)
        except Exception:
            try:
                p.kill()
            except Exception:
                pass
        try:
            p.wait(timeout=5)
        except Exception:
            pass
    # 只在旧进程身份仍被跟踪时清理辅助进程 / 端口兜底，避免误杀同端口新实例。
    with _pool_lock:
        still_old = _procs.get(key) is p
    if still_old:
        info = WORKERS[model]
        if info.get("srv_port"):
            _kill_port(port + 1)      # audio.cpp 内置 server
        for ap in info.get("aux", ()):
            _kill_port(ap)
        if p.poll() is None:
            _kill_port(port)          # 仍未退出：_kill_port 自带 cmdline/UID 校验
    with _pool_lock:
        if _procs.get(key) is p and p.poll() is not None:
            _procs.pop(key, None)
            _proc_gpus.pop(key, None)
    return p.poll() is not None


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
        # 清理已退出或已被新进程替换的 draining 记录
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
                print(f"[drain] {model}:{port} 已移出池 -> draining",
                      flush=True)
        # 同端口换卡：旧进程也不能复用
        for port, gpus in cur.items():
            key = (model, port)
            old = _proc_gpus.get(key)
            p = _procs.get(key)
            if (p is not None and p.poll() is None and old is not None
                    and tuple(old) != gpus and key not in _draining):
                _draining[key] = {"since": now, "pid": p.pid, "warned": False}
                print(f"[drain] {model}:{port} 卡配置变化 -> draining", flush=True)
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
            print(f"[drain] {model_}:{port} 旧进程已退出，回收跟踪", flush=True)
            continue
        act = _probe_active(port, model_)
        if act is None or act > 0:
            if (not ent.get("warned")
                    and time.time() - float(ent.get("since") or now) >= timeout):
                with _pool_lock:
                    cur_ent = _draining.get(key)
                    if cur_ent is not None:
                        cur_ent["warned"] = True
                print(f"[drain] {model_}:{port} 超过 {timeout:.0f}s 仍未空闲"
                      f"(active={act})，仅告警保留", flush=True)
            continue
        if _drain_stop_worker(model_, port):
            with _pool_lock:
                if _procs.get(key) is None or p.poll() is not None:
                    _draining.pop(key, None)
            print(f"[drain] {model_}:{port} 已空闲 -> 已停止并回收", flush=True)



def _bff_tts_unload():
    """让 BFF 停掉其自管的 Qwen3-TTS 服务（释放在 GPU0 的显存）。"""
    key = os.environ.get("QWEN_TTS_ADMIN_KEY", "")
    if not key:
        return
    bff = os.environ.get("IMAGEHUB_BFF", "https://127.0.0.1:5569")
    ca = os.environ.get("IMAGEHUB_CA", "/etc/imagehub/tls/imagehub.crt")
    # 只有「明确确认全部 worker stopped 且未加载」才跳过回调；
    # 状态未知、异常、字段缺失、部分加载一律按原逻辑卸载（fail-closed，
    # 否则可能漏停仍在占显存的 TTS，破坏图像/视频的显存互斥）。
    try:
        r = requests.get(bff + "/api/tts/status", headers=_bff_headers(),
                         verify=ca, timeout=3)
        r.raise_for_status()
        st = r.json()
    except Exception:
        st = None
    definitely_stopped = False
    if isinstance(st, dict):
        workers = st.get("workers")
        if (isinstance(workers, list) and workers
                and all(isinstance(w, dict) and w.get("state") == "stopped"
                        for w in workers)
                and not st.get("loaded")):
            definitely_stopped = True
    if definitely_stopped:
        return
    try:
        requests.post(bff + "/api/tts/unload", json={}, timeout=120,
                      headers=_bff_headers(
                          {"Authorization": f"Bearer {key}"}), verify=ca)
    except Exception:
        pass


def _unload_model(model, hard=False):
    if model == "qwen3-tts":
        _bff_tts_unload()            # BFF 自管的 tts_service 必须先停，否则显存不释放
    for w in _pool(model):
        if _alive_port(w["port"]):
            try:
                requests.post(_url(w["port"], "/unload"), timeout=120)
            except Exception:
                pass
    if hard:
        # 进程退出才能保证 CUDA 上下文释放（模型对象残留时 empty_cache 不够）
        with _pool_lock:
            procs = [(k, _procs.pop(k)) for k in list(_procs) if k[0] == model]
            for k in list(_draining):
                if k[0] == model:
                    _draining.pop(k, None)
            for k in list(_proc_gpus):
                if k[0] == model:
                    _proc_gpus.pop(k, None)
        for _, p in procs:
            if p is not None and p.poll() is None:
                try:
                    p.terminate()
                    p.wait(timeout=20)
                except Exception:
                    try:
                        p.kill()
                    except Exception:
                        pass
        # 兜底：按端口找 PID（gateway 重启后 _procs 可能不含旧进程）
        for w in _pool(model):
            _kill_port(w["port"])
        for w in _pool(model):
            for ap in (w.get("aux") or ()):        # audio.cpp server 等辅助进程
                _kill_port(ap)
        for ap in WORKERS[model].get("aux", ()):   # 兼容旧的静态 aux 定义
            _kill_port(ap)


_pending = {}          # model -> {port: 已派活但 worker /health 还没反映的预留数}
_pending_lock = threading.Lock()


def _reserve_worker_locked(model, port):
    d = _pending.setdefault(model, {})
    d[port] = d.get(port, 0) + 1


def _release_worker(model, port):
    """请求结束（成功/失败）后归还派活预留。"""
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


def _pick_worker(model):
    """谁空谁接：优先 active=0 的已加载 worker；全忙时选 active 最少的，
    平票再轮询。worker 的 active 含「已派进来、在锁里排队」的请求，
    因此不会把新请求继续塞给正在跑长任务的 worker。

    选择 + 预留在同一把锁里完成：快照读取有滞后，多个请求同一瞬间派活时
    会都看到 active=0，把 4 条并发都派给同一个 worker（实测 15 条并发首波
    5682=2、5681=0）。预留数计入有效 active，派完立刻生效，请求结束归还。
    """
    states = _loaded_states(model)
    if not states:
        return None
    with _pending_lock:
        pend = _pending.get(model) or {}
        adj = [(w, a + pend.get(w["port"], 0)) for w, a in states]
        low = min(a for _w, a in adj)
        cand = [w for w, a in adj if a == low]
        with _rr_lock:
            i = _rr.get(model, 0)
            _rr[model] = i + 1
        w = cand[i % len(cand)]
        _reserve_worker_locked(model, w["port"])
    return w


def _pick_worker_for(model, adapter_id=""):
    """adapter 亲和 + base worker 预留。
    - base 请求优先 reserved base worker；
    - adapter 请求不碰 reserved worker；
    - 没有匹配 adapter 时只选非 reserved 的 base worker。
    qwen3-tts 的 adapter 状态在 BFF 内部（所有代理等价），按普通 worker 轮询。"""
    if model == "qwen3-tts":
        return _pick_worker(model)
    want = (adapter_id or "").strip()
    pool = _pool(model)
    reserve = _lora_reserve(model)
    reserved = {w["port"] for w in pool[-reserve:]} if reserve else set()
    states = []
    for w in _loaded_workers(model):
        try:
            h = requests.get(_url(w["port"], "/health"),
                             timeout=TIMEOUT["health"]).json()
        except Exception:
            continue
        try:
            active = max(0, int(h.get("active") or 0))
        except (TypeError, ValueError):
            active = 0
        states.append((w, active, (h.get("adapter") or ""),
                       w["port"] in reserved))
    if want:
        # adapter 请求不碰 reserved base worker
        cand = [x for x in states if x[3] is False and x[2] == want]
        if not cand:
            cand = [x for x in states if x[3] is False and x[2] == ""]
    else:
        # base 请求：所有没挂 adapter 的 worker 都参与分摊（谁空谁接 + 轮询）。
        # 不能只选 reserved worker——那样 4 个并发全钉在一个 worker 上，
        # 其余 worker 空闲，单卡串行（实测 5683 吃满、5680/5681/5682 为 0）。
        # reserved 仍由 adapter 分支排除，保证 base 至少有一个 worker 不被占。
        cand = [x for x in states if x[2] == ""]
    if not cand:
        return None
    with _pending_lock:
        pend = _pending.get(model) or {}
        adj = [(x[0], x[1] + pend.get(x[0]["port"], 0)) for x in cand]
        low = min(a for _w, a in adj)
        cand = [w for w, a in adj if a == low]
        with _rr_lock:
            i = _rr.get(model, 0)
            _rr[model] = i + 1
        w = cand[i % len(cand)]
        _reserve_worker_locked(model, w["port"])
    return w




@app.get("/health")
def health():
    now = time.time()
    with _loading_lock:
        loading = {m: {"n": v["n"], "age_s": round(now - v["since"], 1)}
                   for m, v in _loading.items() if v.get("n", 0) > 0}
    return {"ok": True, "resident": _resident["model"], "loading_format": 2,
            "loading": loading, "loading_total": sum(v["n"] for v in loading.values()),
            "workers": {m: len(_alive_workers(m)) for m in WORKERS}}


@app.get("/api/tts/jobs", dependencies=[Depends(require_key)])
def tts_jobs(limit: int = 20):
    """最近的 TTS 任务记录（含重启后被标中断的任务）。"""
    limit = max(1, min(200, int(limit or 20)))
    try:
        with _tts_db() as con:
            rows = con.execute(
                "SELECT id,model,kind,status,created,finished,chars,detail "
                "FROM tts_jobs ORDER BY created DESC LIMIT ?", (limit,)).fetchall()
    except Exception as e:
        raise HTTPException(503, f"任务库不可用: {e}")
    keys = ["id", "model", "kind", "status", "created", "finished", "chars", "detail"]
    return {"ok": True, "jobs": [dict(zip(keys, r)) for r in rows]}


@app.get("/api/queue", dependencies=[Depends(require_key)])
def queue():
    """队列观测：当前目标、各目标 active/waiting、防抖剩余（与 ImageHub 一致）。
    附 loading/loading_total，供 UI 区分「加载中 / 等图像 / 排队」——模型加载
    期间 hot 仍为空，只看 hot 会把正在加载的请求误显示成排队。"""
    snap = _sched.snapshot()
    with _loading_lock:
        loading = {m: v["n"] for m, v in _loading.items() if v.get("n", 0) > 0}
    snap["loading"] = loading
    snap["loading_total"] = sum(loading.values())
    return snap


@app.get("/v1/models", dependencies=[Depends(require_key)])
def v1_models():
    """OpenAI 兼容模型列表（model-status 面板用 /v1/models 探活）。

    鉴权口径与 /api/models 一致：一律要求有效 Key（不按来源 IP 放行）。
    """
    return {"object": "list",
            "data": [{"id": m, "object": "model", "owned_by": "tts-multi"}
                     for m in WORKERS]}


_tts_stats_cache = {"ts": 0.0, "data": None}
_tts_stats_lock = threading.Lock()


def _tts_stats():
    """任务统计（30s 缓存，面板轮询不打表）。"""
    now = time.time()
    with _tts_stats_lock:
        c = _tts_stats_cache
        if c["data"] is not None and now - c["ts"] < 30:
            return c["data"]
    st = {"total": 0, "done": 0, "interrupted": 0, "chars": 0}
    try:
        with _tts_db() as con:
            row = con.execute(
                "SELECT COUNT(*), "
                "SUM(CASE WHEN status='done' THEN 1 ELSE 0 END), "
                "SUM(CASE WHEN status='interrupted' THEN 1 ELSE 0 END), "
                "SUM(chars) FROM tts_jobs").fetchone()
        st = {"total": int(row[0] or 0), "done": int(row[1] or 0),
              "interrupted": int(row[2] or 0), "chars": int(row[3] or 0)}
    except Exception:
        pass
    with _tts_stats_lock:
        _tts_stats_cache.update(ts=now, data=st)
    return st


@app.get("/api/status/detail", dependencies=[Depends(require_key)])
def status_detail():
    """供 /opt/vLLM/model-status 面板的详情抽屉使用（字段与 ImageHub 一致）。

    一律要求有效 Key（不按来源 IP 放行）；面板在服务配置里带 api_key。
    """
    now = time.time()
    snap = _sched.snapshot()
    targets = snap.get("targets") or {}
    running = sum(int(v.get("active") or 0) for v in targets.values())
    waiting = sum(int(v.get("waiting") or 0) for v in targets.values())
    st = _tts_stats()
    hot = _resident["model"]
    kv = 0.0
    try:
        gpus = _pool(hot)[0]["gpus"] if hot and _pool(hot) else []
        if not gpus:
            for m in WORKERS:
                if _pool(m):
                    gpus = _pool(m)[0]["gpus"]
                    break
        if gpus:
            free = _free_mem_for(gpus)
            total = _gpu_total(gpus[0])
            if free is not None and total:
                kv = (total - free) / total
    except Exception:
        kv = 0.0
    return {
        "model": "TTS 网关" + (f" · {hot}" if hot else ""),
        "version": GATEWAY_VERSION,
        "boot": _BOOT_TS,
        "time": now,
        "max_model_len": 20000,          # 单请求最大字符数
        "live": {"running": running, "waiting": waiting,
                 "decode": 0, "prefill": 0, "kv": round(kv, 3),
                 "acceptance": 0},
        "counters": {"finished": {"stop": st.get("done", 0),
                                  "length": st.get("interrupted", 0)},
                     "generated": st.get("chars", 0),
                     "prompt": st.get("total", 0),
                     "ttft_s": 0, "queue_s": 0, "itl_s": 0},
        "settings": {"max_seqs": sum(len(_pool(m)) for m in WORKERS)},
        "resident": hot,
        "workers": {m: len(_alive_workers(m)) for m in WORKERS},
        "queue": snap,
    }


@app.get("/api/models", dependencies=[Depends(require_key)])
def models():
    out = {}
    for m, info in WORKERS.items():
        pool = _pool(m)
        if not pool:
            continue          # 设置页未启用（没有可启动实例）的模型不对外提供
        alive = _alive_workers(m)
        out[m] = {
            "desc": info["desc"],
            "design": m in DESIGN_CAPABLE,                 # 兼容旧字段
            "capabilities": {"preset": m in PRESET_CAPABLE,
                             "clone": m in CLONE_CAPABLE,
                             "design": m in DESIGN_CAPABLE,
                             "style": m in STYLE_CAPABLE,
                             # lora 保持原生单文件格式（VoiceHub 现有上传流程）；
                             # Qwen3-TTS 走 lora_peft（需额外 speaker_embedding）
                             "lora": m == "voxcpm2",
                             "lora_peft": m == "qwen3-tts"},
            "sample_rate": MODEL_SR.get(m, 24000),         # 输出采样率
            "configured": len(pool),
            "running": len(alive),
            "workers": [{"port": w["port"], "gpus": w["gpus"],
                         "alive": w["port"] in [a["port"] for a in alive]}
                        for w in pool],
        }
    return {"ok": True, "api_port": API_PORT, "models": out}


def _lora_root(model):
    root = LORA_ROOTS.get(model)
    if not root:
        raise HTTPException(400, f"{model} 不支持 LoRA")
    return os.path.realpath(root)


def _lora_dir(adapter_id, model="voxcpm2"):
    if not LORA_ID_RE.fullmatch(adapter_id or ""):
        raise HTTPException(400, "adapter_id 非法")
    root = _lora_root(model)
    d = os.path.realpath(os.path.join(root, adapter_id))
    if not d.startswith(root + os.sep):
        raise HTTPException(400, "adapter_id 非法")
    return d


def _lora_meta(adapter_id, model="voxcpm2"):
    d = _lora_dir(adapter_id, model)
    meta = {}
    try:
        with open(os.path.join(d, "meta.json"), encoding="utf-8") as f:
            meta = json.load(f)
    except Exception:
        pass
    meta.setdefault("id", adapter_id)
    meta.setdefault("base", model)
    if model == "voxcpm2" and adapter_id in BUILTIN_ADAPTERS and not meta.get("owner"):
        meta["owner"] = "builtin"
        meta["visibility"] = "public"
    else:
        meta.setdefault("owner", "")
        meta.setdefault("visibility", "private")
    if meta.get("visibility") not in ("private", "public"):
        meta["visibility"] = "private"
    if not meta.get("owner"):
        meta["visibility"] = "private"
    meta.setdefault("project", "")
    return meta


def _can_use_adapter(ident, meta):
    if not ident:
        return False
    if ident.get("role") == "admin":
        return True
    vis = meta.get("visibility") or "private"
    if vis == "public":
        return True
    owner = meta.get("owner") or ""
    return bool(owner) and owner == ident.get("id")


def _lora_scan(model="voxcpm2"):
    root = _lora_root(model)
    main = LORA_MAIN_FILE.get(model, "lora_weights.safetensors")
    out = []
    try:
        names = sorted(os.listdir(root))
    except OSError:
        names = []
    for name in names:
        if name.startswith(".") or not LORA_ID_RE.fullmatch(name):
            continue
        d = os.path.join(root, name)
        w = os.path.join(d, main)
        if not os.path.isfile(w):
            continue
        meta = _lora_meta(name, model)
        out.append({"id": name, "base": meta.get("base") or model,
                    "size": os.path.getsize(w),
                    "sha256": meta.get("sha256", ""),
                    "created": meta.get("created"),
                    "owner": meta.get("owner"),
                    "visibility": meta.get("visibility"),
                    "project": meta.get("project", "")})
    return out


@app.get("/api/lora", dependencies=[Depends(require_key)])
def lora_list(model: str = "voxcpm2", request: Request = None):
    if model not in LORA_CAPABLE:
        return {"ok": True, "adapters": []}
    ident = _key_identity(request) if request is not None else None
    out = []
    for a in _lora_scan(model):
        meta = _lora_meta(a["id"], model)
        if _can_use_adapter(ident, meta):
            a["owned"] = bool(ident and meta.get("owner") == ident.get("id"))
            out.append(a)
    return {"ok": True, "adapters": out}


@app.get("/api/lora/status", dependencies=[Depends(require_key)])
def lora_status(model: str = "voxcpm2", request: Request = None):
    if model not in LORA_CAPABLE:
        return {"ok": True, "workers": []}
    ident = _key_identity(request) if request is not None else None
    pool = _pool(model)
    reserve = _lora_reserve(model)
    reserved = {w["port"] for w in pool[-reserve:]} if reserve else set()
    out = []
    for w in pool:
        try:
            h = requests.get(_url(w["port"], "/health"), timeout=5).json()
        except Exception:
            h = {}
        ad = h.get("adapter") or ""
        if ad and not _can_use_adapter(ident, _lora_meta(ad, model)):
            ad = ""
        out.append({"port": w["port"], "gpus": w["gpus"],
                    "reserved_base": w["port"] in reserved,
                    "loaded": bool(h.get("loaded")),
                    "adapter": ad,
                    "busy": bool(h.get("active")),
                    "active": h.get("active", 0)})
    return {"ok": True, "reserve_base": reserve, "workers": out}


@app.post("/api/lora/preload", dependencies=[Depends(require_lora_write)])
def lora_preload(req: dict):
    adapter_id = (req.get("adapter_id") or "").strip()
    model = (req.get("model") or "voxcpm2").strip()
    if model not in LORA_CAPABLE:
        raise HTTPException(400, f"{model} 不支持 LoRA")
    if not LORA_ID_RE.fullmatch(adapter_id):
        raise HTTPException(400, "adapter_id 非法")
    _lora_meta(adapter_id, model)  # 校验存在
    if not os.path.isdir(_lora_dir(adapter_id, model)):
        raise HTTPException(404, "adapter 不存在")
    if model == "qwen3-tts":
        # adapter 状态在 BFF TTS 服务内，所有代理 worker 等价
        workers = _alive_workers(model)
        if not workers:
            w0 = _ensure_worker(model)
            workers = [w0] if w0 else []
        if not workers:
            raise HTTPException(409, "没有可用的 qwen3-tts worker")
        w = workers[0]
        r = requests.post(_url(w["port"], "/adapter/load"),
                          json={"adapter_id": adapter_id}, timeout=900)
        if r.status_code != 200:
            raise HTTPException(503, r.text[:200])
        return {"ok": True, "adapter_id": adapter_id, "model": model,
                "port": w["port"]}
    reserve = _lora_reserve(model)
    reserved = {w["port"] for w in _pool(model)[-reserve:]} if reserve else set()
    candidates = [w for w in _loaded_workers(model) if w["port"] not in reserved]
    if not candidates:
        raise HTTPException(409, "没有 adapter-capable worker")
    w = candidates[0]
    r = requests.post(_url(w["port"], "/adapter/load"),
                      json={"adapter_id": adapter_id}, timeout=900)
    if r.status_code != 200:
        raise HTTPException(503, r.text[:200])
    return {"ok": True, "adapter_id": adapter_id, "port": w["port"]}


@app.post("/api/lora/unload", dependencies=[Depends(require_lora_write)])
def lora_unload(req: dict):
    adapter_id = (req.get("adapter_id") or "").strip()
    model = (req.get("model") or "voxcpm2").strip()
    if model not in LORA_CAPABLE:
        raise HTTPException(400, f"{model} 不支持 LoRA")
    if model == "qwen3-tts":
        workers = _alive_workers(model)
        if not workers or not adapter_id:
            return {"ok": True, "unloaded": 0}
        r = requests.post(_url(workers[0]["port"], "/adapter/unload"),
                          timeout=900)
        if r.status_code != 200:
            raise HTTPException(r.status_code, r.text[:300])
        return {"ok": True, "unloaded": 1}
    n = 0
    for w in _alive_workers(model):
        try:
            h = requests.get(_url(w["port"], "/health"), timeout=5).json()
        except Exception:
            continue
        if adapter_id and h.get("adapter") != adapter_id:
            continue
        if not h.get("adapter"):
            continue
        r = requests.post(_url(w["port"], "/adapter/unload"), timeout=900)
        if r.status_code == 200:
            n += 1
    return {"ok": True, "unloaded": n}


_NATIVE_LORA_RE = re.compile(
    r"^(?:(?:base_lm|residual_lm)\.layers\.\d+\.self_attn\."
    r"(?:q|k|v|o)_proj|feat_decoder\.estimator\.decoder\.layers\.\d+\."
    r"self_attn\.(?:q|k|v|o)_proj|(?:enc_to_lm_proj|lm_to_dit_proj|"
    r"res_to_dit_proj|fusion_concat_proj))\.lora_[AB]$")


def _normalize_lora_keys(d):
    out = {}
    for k, v in d.items():
        nk = k
        for pref in ("base_model.model.", "model.model.", "module."):
            if nk.startswith(pref):
                nk = nk[len(pref):]
        nk = nk.replace(".default", "")
        if nk.endswith(".weight"):
            nk = nk[:-7]
        out[nk] = v
    return out


def _validate_lora_keys(d):
    keys = list(d.keys())
    bad = [k for k in keys if not _NATIVE_LORA_RE.fullmatch(k)]
    if bad:
        raise HTTPException(
            400, "adapter 含不支持的 key: " + ", ".join(bad[:5]))
    if not keys:
        raise HTTPException(400, "adapter 没有 LoRA 参数")
    return keys


def _native_lora_config(keys, r, alpha, dropout):
    lm = any(k.startswith(("base_lm.", "residual_lm.")) for k in keys)
    dit = any(k.startswith("feat_decoder.") for k in keys)
    proj = any(k.startswith(("enc_to_lm_proj.", "lm_to_dit_proj.",
                            "res_to_dit_proj.", "fusion_concat_proj."))
               for k in keys)
    return {"enable_lm": lm, "enable_dit": dit, "enable_proj": proj,
            "r": r, "alpha": alpha, "dropout": dropout,
            "target_modules_lm": ["q_proj", "v_proj", "k_proj", "o_proj"],
            "target_modules_dit": ["q_proj", "v_proj", "k_proj", "o_proj"],
            "target_proj_modules": ["enc_to_lm_proj", "lm_to_dit_proj",
                                    "res_to_dit_proj", "fusion_concat_proj"]}


def _qwen_bff_adapter():
    """Qwen adapter 状态以 BFF 为准；代理 health 有 5s 缓存，删除/覆盖不能依赖它。"""
    try:
        bff = os.environ.get("IMAGEHUB_BFF", "https://127.0.0.1:5569")
        ca = os.environ.get("IMAGEHUB_CA", "/etc/imagehub/tls/imagehub.crt")
        r = requests.get(bff + "/api/tts/status", headers=_bff_headers(),
                         verify=ca, timeout=5)
        if r.status_code == 200:
            return ((r.json().get("adapter") or {}).get("id") or "")
    except Exception:
        pass
    return ""


def _qwen_wrap_guess(keys):
    """PEFT adapter 的 key 前缀决定要把 PEFT 包在整模型还是 talker 上。"""
    if any(k.startswith("base_model.model.talker.") for k in keys):
        return "model"
    return "talker"


async def _upload_qwen(adapter_id, overwrite, owner, visibility, project,
                       file, config, speaker_embedding, tts_config,
                       speaker, speaker_id, lora_scale, wrap):
    if not LORA_ID_RE.fullmatch(adapter_id or ""):
        raise HTTPException(400, "adapter_id 只能包含字母数字._-，1~64 字符")
    d = _lora_dir(adapter_id, "qwen3-tts")
    if os.path.exists(d) and not overwrite:
        raise HTTPException(409, f"adapter 已存在: {adapter_id}")
    data = await file.read(LORA_MAX_BYTES + 1)
    if len(data) > LORA_MAX_BYTES:
        raise HTTPException(400, "adapter 不能超过 512MB")
    cdata = await config.read(1024 * 1024 + 1)
    if len(cdata) > 1024 * 1024:
        raise HTTPException(400, "adapter_config.json 不能超过 1MB")
    if speaker_embedding is None:
        raise HTTPException(400, "Qwen3-TTS adapter 需要 speaker_embedding.safetensors")
    edata = await speaker_embedding.read(4 * 1024 * 1024 + 1)
    if len(edata) > 4 * 1024 * 1024:
        raise HTTPException(400, "speaker_embedding 不能超过 4MB")
    tdata = b""
    if tts_config is not None:
        tdata = await tts_config.read(2 * 1024 * 1024 + 1)
        if len(tdata) > 2 * 1024 * 1024:
            raise HTTPException(400, "tts_config 不能超过 2MB")

    try:
        cfg_obj = json.loads(cdata.decode("utf-8"))
        if not isinstance(cfg_obj, dict):
            raise ValueError
    except Exception:
        raise HTTPException(400, "adapter_config.json 不是有效 JSON")
    if str(cfg_obj.get("peft_type") or "").upper() != "LORA":
        raise HTTPException(400, "只接受 PEFT LORA adapter")
    if cfg_obj.get("modules_to_save"):
        raise HTTPException(400, "不支持 modules_to_save 的 adapter")
    try:
        r = int(cfg_obj.get("r") or 0)
        alpha = int(cfg_obj.get("lora_alpha") or r)
    except Exception:
        raise HTTPException(400, "adapter rank/alpha 无效")
    if r <= 0 or r > 256 or alpha <= 0:
        raise HTTPException(400, "adapter rank/alpha 无效")
    base_name = str(cfg_obj.get("base_model_name_or_path") or "")
    if base_name and "qwen3-tts" not in base_name.lower() \
            and "qwen3_tts" not in base_name.lower():
        raise HTTPException(400, "adapter 的 base_model 不是 Qwen3-TTS")
    if visibility not in ("private", "public"):
        raise HTTPException(400, "visibility 只能是 private/public")
    owner = (owner or "service").strip()
    if not re.fullmatch(r"[A-Za-z0-9:_.@-]{1,128}", owner):
        raise HTTPException(400, "owner 非法")
    if len(project) > 64:
        raise HTTPException(400, "project 太长")

    root = _lora_root("qwen3-tts")
    os.makedirs(root, exist_ok=True)
    tmp = os.path.join(root, ".upload-" + uuid.uuid4().hex)
    os.makedirs(tmp, mode=0o700)
    try:
        wp = os.path.join(tmp, "adapter_model.safetensors")
        with open(wp, "wb") as f:
            f.write(data)
        try:
            from safetensors import safe_open
            with safe_open(wp, framework="pt") as f:
                keys = list(f.keys())
        except Exception:
            raise HTTPException(400, "adapter safetensors 无法解析")
        if not keys:
            raise HTTPException(400, "adapter 没有参数")
        bad = [k for k in keys if ".lora_A." not in k and ".lora_B." not in k]
        if bad:
            raise HTTPException(400, "adapter 含非 LoRA key: " + ", ".join(bad[:3]))
        wrap = (wrap or "").strip() or _qwen_wrap_guess(keys)
        if wrap not in ("talker", "model"):
            raise HTTPException(400, "wrap 只能是 talker/model")
        with open(os.path.join(tmp, "adapter_config.json"), "wb") as f:
            f.write(cdata)

        ep = os.path.join(tmp, "speaker_embedding.safetensors")
        with open(ep, "wb") as f:
            f.write(edata)
        try:
            from safetensors.torch import load_file
            emb = load_file(ep)
        except Exception:
            raise HTTPException(400, "speaker_embedding.safetensors 无法解析")
        vec = emb.get("target_speaker_embedding")
        if vec is None:
            vec = emb.get("speaker_embedding")
        if vec is None:
            raise HTTPException(400, "speaker_embedding 缺少 speaker_embedding")
        if vec.dim() != 1 or vec.numel() not in (1024, 2048):
            raise HTTPException(400, "speaker_embedding 维度不支持")

        spk_map = {}
        if tdata:
            try:
                tc_obj = json.loads(tdata.decode("utf-8"))
                tc = (tc_obj.get("talker_config") or {}) if isinstance(tc_obj, dict) else {}
                if isinstance(tc.get("spk_id"), dict):
                    spk_map = {str(k): int(v) for k, v in tc["spk_id"].items()}
            except Exception:
                raise HTTPException(400, "tts_config.json 不是有效 JSON")
            with open(os.path.join(tmp, "tts_config.json"), "wb") as f:
                f.write(tdata)
        speaker = (speaker or "").strip()
        if not speaker:
            speaker = next(iter(spk_map), "speaker")
        if not re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", speaker):
            raise HTTPException(400, "speaker 非法")
        try:
            sid = int(speaker_id) if speaker_id else 0
            if sid <= 0:
                sid = spk_map.get(speaker, 3000)
        except Exception:
            raise HTTPException(400, "speaker_id 无效")
        if not (0 <= sid < 3072):
            raise HTTPException(400, "speaker_id 必须在 0~3071")
        scale = max(0.05, min(1.0, float(lora_scale or 0.3)))
        sha = hashlib.sha256(data).hexdigest()
        with open(os.path.join(tmp, "meta.json"), "w", encoding="utf-8") as f:
            json.dump({"id": adapter_id, "base": "qwen3-tts",
                       "size": os.path.getsize(wp), "sha256": sha,
                       "created": time.time(), "owner": owner,
                       "visibility": visibility, "project": project,
                       "source": "peft", "speaker": speaker,
                       "speaker_id": sid, "lora_scale": scale,
                       "wrap": wrap}, f, ensure_ascii=False, indent=2)
        if os.path.exists(d):
            if _qwen_bff_adapter() == adapter_id:
                raise HTTPException(
                    409, "adapter 正被 worker 使用，先卸载再覆盖")
            shutil.rmtree(d)
        os.replace(tmp, d)
    finally:
        if os.path.exists(tmp):
            shutil.rmtree(tmp, ignore_errors=True)
    return {"ok": True, "id": adapter_id, "base": "qwen3-tts",
            "size": os.path.getsize(os.path.join(d, "adapter_model.safetensors")),
            "sha256": sha, "source": "peft", "speaker": speaker,
            "speaker_id": sid, "lora_scale": scale, "wrap": wrap}


@app.post("/api/lora/upload", dependencies=[Depends(require_lora_write)])
async def lora_upload(model: str = Form("voxcpm2"),
                      adapter_id: str = Form(...),
                      overwrite: bool = Form(False),
                      owner: str = Form(""),
                      visibility: str = Form("private"),
                      project: str = Form(""),
                      file: UploadFile = File(...),
                      config: UploadFile = File(...),
                      speaker_embedding: UploadFile | None = File(None),
                      tts_config: UploadFile | None = File(None),
                      speaker: str = Form(""),
                      speaker_id: int = Form(0),
                      lora_scale: float = Form(0.3),
                      wrap: str = Form("")):
    """上传 LoRA：VoxCPM2（原生/PEFT）或 Qwen3-TTS（PEFT + speaker embedding）。"""
    if model not in LORA_CAPABLE:
        raise HTTPException(400, f"{model} 不支持 LoRA")
    if model == "qwen3-tts":
        return await _upload_qwen(adapter_id, overwrite, owner, visibility,
                                  project, file, config, speaker_embedding,
                                  tts_config, speaker, speaker_id,
                                  lora_scale, wrap)
    if not LORA_ID_RE.fullmatch(adapter_id or ""):
        raise HTTPException(400, "adapter_id 只能包含字母数字._-，1~64 字符")
    d = _lora_dir(adapter_id)
    if os.path.exists(d) and not overwrite:
        raise HTTPException(409, f"adapter 已存在: {adapter_id}")
    data = await file.read(LORA_MAX_BYTES + 1)
    if len(data) > LORA_MAX_BYTES:
        raise HTTPException(400, "adapter 不能超过 512MB")
    cdata = await config.read(1024 * 1024 + 1)
    if len(cdata) > 1024 * 1024:
        raise HTTPException(400, "config 不能超过 1MB")
    try:
        cfg_obj = json.loads(cdata.decode("utf-8"))
        if not isinstance(cfg_obj, dict):
            raise ValueError
    except Exception:
        raise HTTPException(400, "config 不是有效 JSON")
    peft = "lora_config" not in cfg_obj
    if peft:
        if cfg_obj.get("modules_to_save"):
            raise HTTPException(400, "不支持 modules_to_save 的 PEFT adapter")
        try:
            r = int(cfg_obj.get("r") or 0)
            alpha = int(cfg_obj.get("lora_alpha") or r)
            dropout = float(cfg_obj.get("lora_dropout") or 0.0)
        except Exception:
            raise HTTPException(400, "PEFT adapter_config.json 参数无效")
        if r <= 0 or r > 128 or alpha <= 0:
            raise HTTPException(400, "PEFT rank/alpha 无效")
        base = str(cfg_obj.get("base_model_name_or_path") or "")
    else:
        lc = cfg_obj.get("lora_config") or {}
        if not isinstance(lc, dict):
            raise HTTPException(400, "lora_config.json 无效")
        try:
            r = int(lc.get("r") or 0)
            alpha = int(lc.get("alpha") or r)
            dropout = float(lc.get("dropout") or 0.0)
        except Exception:
            raise HTTPException(400, "lora_config.json 参数无效")
        if r <= 0 or r > 128:
            raise HTTPException(400, "lora rank 无效")
        base = str(cfg_obj.get("base_model") or "voxcpm2")
    if "voxcpm" not in base.lower():
        raise HTTPException(400, "adapter 的 base_model 不是 VoxCPM")
    if visibility not in ("private", "public"):
        raise HTTPException(400, "visibility 只能是 private/public")
    owner = (owner or "service").strip()
    if not re.fullmatch(r"[A-Za-z0-9:_.@-]{1,128}", owner):
        raise HTTPException(400, "owner 非法")
    if len(project) > 64:
        raise HTTPException(400, "project 太长")
    root = os.path.realpath(LORA_ROOT)
    os.makedirs(root, exist_ok=True)
    tmp = os.path.join(root, ".upload-" + uuid.uuid4().hex)
    os.makedirs(tmp, mode=0o700)
    try:
        wp = os.path.join(tmp, "lora_weights.safetensors")
        with open(wp, "wb") as f:
            f.write(data)
        try:
            from safetensors.torch import load_file, save_file
            tensors = load_file(wp)
        except Exception:
            raise HTTPException(400, "adapter safetensors 无法解析")
        if peft:
            tensors = _normalize_lora_keys(tensors)
        keys = _validate_lora_keys(tensors)
        if peft:
            save_file(tensors, wp)
            native_cfg = {"base_model": "voxcpm2",
                          "lora_config": _native_lora_config(
                              keys, r, alpha, dropout)}
            with open(os.path.join(tmp, "lora_config.json"), "w",
                      encoding="utf-8") as f:
                json.dump(native_cfg, f, ensure_ascii=False, indent=2)
        else:
            cp = os.path.join(tmp, "lora_config.json")
            with open(cp, "wb") as f:
                f.write(cdata)
        sha = hashlib.sha256(data).hexdigest()
        with open(os.path.join(tmp, "meta.json"), "w", encoding="utf-8") as f:
            json.dump({"id": adapter_id, "base": "voxcpm2",
                       "size": os.path.getsize(wp), "sha256": sha,
                       "created": time.time(), "owner": owner,
                       "visibility": visibility, "project": project,
                       "source": "peft" if peft else "native"},
                      f, ensure_ascii=False, indent=2)
        if os.path.exists(d):
            for w in _alive_workers(model):
                try:
                    h = requests.get(_url(w["port"], "/health"),
                                     timeout=5).json()
                except Exception:
                    continue
                if h.get("adapter") == adapter_id:
                    raise HTTPException(
                        409, "adapter 正被 worker 使用，先切回 base 再覆盖")
            shutil.rmtree(d)
        os.replace(tmp, d)
    finally:
        if os.path.exists(tmp):
            shutil.rmtree(tmp, ignore_errors=True)
    return {"ok": True, "id": adapter_id, "base": "voxcpm2",
            "size": os.path.getsize(d + "/lora_weights.safetensors"),
            "sha256": sha, "source": "peft" if peft else "native"}


@app.delete("/api/lora/{adapter_id}", dependencies=[Depends(require_lora_write)])
def lora_delete(adapter_id: str, model: str = ""):
    model = (model or "").strip()
    if model and model not in LORA_CAPABLE:
        raise HTTPException(400, f"{model} 不支持 LoRA")
    hits = []
    for m in ([model] if model else list(LORA_CAPABLE)):
        d = _lora_dir(adapter_id, m)
        if os.path.isdir(d):
            hits.append((m, d))
    if not hits:
        raise HTTPException(404, "adapter 不存在")
    if len(hits) > 1:
        raise HTTPException(409, "同名 adapter 存在于多个模型，请指定 model")
    m, d = hits[0]
    if m == "qwen3-tts":
        if _qwen_bff_adapter() == adapter_id:
            raise HTTPException(409, "adapter 正被 worker 使用，先卸载再删除")
    else:
        for w in _alive_workers(m):
            try:
                h = requests.get(_url(w["port"], "/health"), timeout=5).json()
            except Exception:
                continue
            if h.get("adapter") == adapter_id:
                raise HTTPException(409, "adapter 正被 worker 使用，先卸载再删除")
    shutil.rmtree(d)
    return {"ok": True, "base": m}


@app.post("/api/drain", dependencies=[Depends(require_admin)])
def drain(req: dict | None = None):
    """图像优先：窗口期内等待中的 TTS 请求保持等待（不失败），由图像先跑。
    窗口只做几秒兜底，真正的互斥靠 BFF 的 busy（图像进门即忙）。"""
    secs = int((req or {}).get("seconds") or 5)
    _drain_until[0] = time.time() + max(1, min(3600, secs))
    return {"ok": True, "until": _drain_until[0]}


@app.post("/api/load", dependencies=[Depends(require_admin)])
def load(req: dict):
    model = (req.get("model") or "").strip()
    if model not in WORKERS:
        raise HTTPException(400, f"model 必须是 {list(WORKERS)}")
    if not _pool(model):
        raise HTTPException(409, f"{model} 未在 settings.json 的 tts_models 中配置并发数")
    with _sched.admit(model):              # 预热同样拿票排队
        if not _service_ready(model):
            raise HTTPException(503, f"{model} 加载失败（显存不足或服务异常），见 /tmp/tts_{model}_*.log")
    return {"ok": True, "workers": len(_alive_workers(model))}


def _wait_idle(models, timeout=300):
    """等待目标 active=0 且无等待请求（原子判断），避免卸载打断在途生成。
    调用前应先 _sched.block(target) 阻止新请求进入。返回仍忙的模型列表。"""
    deadline = time.monotonic() + timeout
    busy = []
    for m in models:
        while not _sched.target_idle(m):
            if time.monotonic() >= deadline:
                busy.append(m)
                break
            time.sleep(0.2)
    return busy


@app.post("/api/unload", dependencies=[Depends(require_admin)])
def unload(req: dict | None = None):
    model = (req or {}).get("model") or ""
    if model and model in WORKERS:
        _sched.block(model)                # 原子：先拒绝新请求，再 drain 后卸载
        try:
            if _wait_idle([model]):
                raise HTTPException(409, f"{model} 仍有在途请求，稍后再试")
            with _with_switch_locks(model):
                _unload_model(model)
                if _resident["model"] == model:
                    _resident["model"] = None
        except TimeoutError:
            raise HTTPException(503, "切换锁繁忙，请重试")
        finally:
            _sched.unblock(model)
        return {"ok": True}
    for m in WORKERS:
        _sched.block(m)
    try:
        busy = _wait_idle(list(WORKERS))
        for m in WORKERS:
            if m in busy:
                continue                   # 有在途请求的模型保留，避免 503
            _unload_model(m)
        if not busy:
            _resident["model"] = None
    finally:
        for m in WORKERS:
            _sched.unblock(m)
    return {"ok": True, "skipped": busy}


@app.post("/api/speak", dependencies=[Depends(require_key)])
def speak(req: dict, request: Request = None):
    model = (req.get("model") or "").strip()
    if model not in WORKERS:
        raise HTTPException(400, f"model 必须是 {list(WORKERS)}")
    if not _pool(model):
        raise HTTPException(409, f"{model} 未配置并发数（settings.json tts_models）")
    # Qwen 的 instruct 是 VoiceDesign（造新音色），与 voice_id 克隆互斥；
    # 其他模型（cosyvoice3/indextts2）的 instruct 是情绪/风格，允许与 voice_id 同时使用。
    adapter_id = (req.get("adapter_id") or "").strip()
    if adapter_id and model not in LORA_CAPABLE:
        raise HTTPException(400, f"{model} 不支持 LoRA adapter")
    if len(adapter_id) > 64:
        raise HTTPException(400, "adapter_id 不能超过 64 字符")
    if adapter_id:
        meta = _lora_meta(adapter_id, model)
        if not os.path.isdir(_lora_dir(adapter_id, model)) or \
                not _can_use_adapter(_key_identity(request), meta):
            raise HTTPException(404, "adapter 不存在或无权使用")
        if model == "qwen3-tts" and (
                (req.get("voice_id") or "").strip()
                or (req.get("instruct") or "").strip()):
            raise HTTPException(
                400, "qwen3-tts: adapter 与 voice_id/instruct 不能同时使用")
    if model == "qwen3-tts" and (req.get("voice_id") or "").strip() \
            and (req.get("instruct") or "").strip():
        raise HTTPException(
            400, "qwen3-tts: voice_id（克隆）与 instruct（VoiceDesign 造音色）"
                 "不能同时使用；要克隆请去掉 instruct，要设计请去掉 voice_id")
    text = req.get("text")
    if not isinstance(text, str):
        raise HTTPException(400, "text 必须是字符串")   # 校验在拿号牌之前
    if len(text) > 20000:
        raise HTTPException(400, "text 不能超过 20000 字")
    pron_mode, pron_applied = "homophone_only", 0
    ticket = _sched.submit(model)          # 先拿号牌（满则 429，不落库）
    jid = None
    ok = False
    try:
        jid = _tts_job_start(model, "speak", len(text))
        ticket.wait()                      # 排队（超时 504，调度器已回收该票）
        _tts_job_status(jid, "running")
        if not _service_ready(model):
            raise HTTPException(503, f"{model} 加载失败（显存不足或服务异常）")
        w = _pick_worker_for(model, adapter_id)
        if w is None:
            raise HTTPException(503, f"{model} 无可用 worker")
        try:
            # 发音转换放在准入之后，避免用号牌前做可被放大的工作
            pron_text, pron_mode, pron_applied = _pronounce(model, text, req)
            if len(pron_text) > 20000:
                raise HTTPException(400, "发音转换后的文本超过 20000 字")
            body = dict(req)
            body["store"] = (request.headers.get("x-store-library") or "1") != "0"
            body["text"] = pron_text
            body.pop("tts_text", None)
            body.pop("pronunciations", None)
            try:
                r = requests.post(_url(w["port"], "/speak"), json=body,
                                  timeout=TIMEOUT["speak"])
            except requests.Timeout:
                raise HTTPException(504, "推理超时")
            if r.status_code != 200:
                raise HTTPException(r.status_code, r.text)
            ok = True
            headers = {k: v for k, v in r.headers.items() if k.lower().startswith("x-")}
            headers["X-Pronunciation-Mode"] = pron_mode
            headers["X-Pronunciation-Applied"] = str(pron_applied)
            return Response(content=r.content, media_type="audio/wav", headers=headers)
        finally:
            _release_worker(model, w["port"])
    finally:
        # submit 之后的任何异常都不许让票悬空（未 ADMITTED 时 release 为 no-op）
        ticket.release()
        _tts_job_status(jid, "done" if ok else "interrupted")


@app.post("/api/voices/clone", dependencies=[Depends(require_key)])
def clone(file: UploadFile = File(...),
          name: str = Form("", max_length=256),
          ref_text: str = Form("", max_length=2000),
          model: str = Form("", max_length=64)):
    m = (model or "").strip()
    if m not in WORKERS:
        raise HTTPException(400, f"model 必须是 {list(WORKERS)}")
    w = _ensure_worker(m)
    if w is None:
        raise HTTPException(503, f"{m} worker 不可用")
    MAX = 20 * 1024 * 1024
    if getattr(file, "size", None) is not None and file.size > MAX:
        raise HTTPException(400, "音频文件超过 20MB")     # 读取前拒绝
    data = file.file.read(MAX + 1)   # 同步端点：120s 转发不能占事件循环
    if len(data) > MAX:
        raise HTTPException(400, "音频文件超过 20MB")
    r = requests.post(_url(w["port"], "/voices/clone"),
                      files={"file": (file.filename or "ref.wav", data)},
                      data={"name": name, "ref_text": ref_text}, timeout=120)
    return JSONResponse(r.json(), status_code=r.status_code)


def _tts_fallback():
    try:
        with open(SETTINGS_FILE, encoding="utf-8") as f:
            return (json.load(f).get("tts_fallback") or "").strip()
    except Exception:
        return ""


DESIGN_CAPABLE = {"cosyvoice3", "moss-vg", "qwen3-tts", "breeze-tts", "voxcpm2"}

# 发音控制能力（网关只做协议转换，不维护词库）
PRON_MODES = {
    "indextts2-5": "inline_annotation",   # <字|PINYIN>
    "indextts2": "mixed_pinyin",          # 拼音 token 替换
    "moss15": "mixed_pinyin",             # 带声调拼音，小写+空格
    "moss15-8b": "mixed_pinyin",
    "cosyvoice3": "homophone_only",
    "qwen3-tts": "homophone_only",
    "breeze-tts": "homophone_only",
    "fish-s2-pro": "fish_phoneme",       # <|phoneme_start|>hang2<|phoneme_end|>
    "gpt-sovits": "homophone_only",
    "moss": "homophone_only",
    "moss-vg": "homophone_only",
    "voxcpm2": "brace_pinyin",           # {hang2}（替换原字）
}


def _pinyin_tokens(raw):
    """把 'hang2 zhang3' / 'HANG2' 拆成合法拼音 token；非法/超长返回 []。"""
    v = str(raw or "").strip()
    if not v or len(v) > 64:
        return []
    out = []
    for tok in re.split(r"\s+", v):
        tok = tok.strip().upper()
        if len(tok) > 12 or not re.fullmatch(r"[A-Z]+[1-5]?", tok):
            return []
        out.append(tok)
    return out if len(out) <= 64 else []


def _pron_positions(text, needle, occurrence):
    """返回 needle 在 text 中的起始位置；occurrence 为 1 基，0 表示全部。"""
    pos = []
    start = 0
    while True:
        i = text.find(needle, start)
        if i < 0:
            break
        pos.append(i)
        start = i + max(1, len(needle))
    if occurrence:
        return [pos[occurrence - 1]] if 0 < occurrence <= len(pos) else []
    return pos


def _pronounce(model, text, req):
    """按模型能力把 pronunciations / tts_text 转成实际送 TTS 的文本。"""
    mapping = req.get("tts_text")
    if isinstance(mapping, dict):
        v = mapping.get(model)
        if isinstance(v, str) and v.strip():
            return v, "tts_text", 0
    mode = PRON_MODES.get(model, "homophone_only")
    entries = req.get("pronunciations")
    if not isinstance(entries, list) or not entries or mode == "homophone_only":
        return text, mode, 0
    ann = {}
    repl = []
    used = bytearray(len(text))
    applied = 0
    for e in entries[:512]:
        if applied >= 2000:
            break
        if not isinstance(e, dict):
            continue
        needle = str(e.get("text") or "")
        if not needle or len(needle) > 32:
            continue
        toks = _pinyin_tokens(e.get("pinyin"))
        if not toks:
            continue
        if mode != "inline_annotation" and \
                sum(len(t) for t in toks) > max(64, len(needle) * 10):
            continue
        if mode in ("fish_phoneme", "brace_pinyin") and len(toks) != len(needle):
            continue                    # 逐字替换，音节数必须与字数一致
        try:
            occ = int(e.get("occurrence") or 0)
        except (TypeError, ValueError):
            occ = 0
        if occ < 0 or occ > 10000:
            continue
        for pos in _pron_positions(text, needle, occ):
            end = pos + len(needle)
            if mode == "inline_annotation":
                if len(toks) != len(needle):
                    continue              # 仅支持逐字注音
                if any((pos + i) in ann for i in range(len(needle))):
                    continue
                for i, tok in enumerate(toks):
                    ann[pos + i] = tok
            else:
                if any(used[pos:end]):
                    continue
                used[pos:end] = b"\x01" * (end - pos)
                if model == "indextts2":
                    joined = "".join(toks)
                elif mode == "fish_phoneme":
                    joined = "".join(
                        f"<|phoneme_start|>{t.lower()}<|phoneme_end|>"
                        for t in toks)
                elif mode == "brace_pinyin":
                    joined = "".join("{" + t.lower() + "}" for t in toks)
                else:
                    joined = " ".join(t.lower() for t in toks) + " "
                repl.append((pos, end, joined))
            applied += 1
            if applied >= 2000:
                break
    if applied == 0:
        return text, mode, 0
    if mode == "inline_annotation":
        out = []
        for i, ch in enumerate(text):
            out.append(f"<{ch}|{ann[i]}>" if i in ann else ch)
        return "".join(out), mode, applied
    out = []
    i = 0
    for pos, end, rep in sorted(repl):
        if pos < i:
            continue
        out.append(text[i:pos])
        out.append(rep)
        i = end
    out.append(text[i:])
    return "".join(out), mode, applied


@app.get("/api/pronunciation/capabilities",
         dependencies=[Depends(require_key)])
def pronunciation_capabilities():
    """各启用模型的发音控制方式；VoiceHub 据此生成 tts_text。"""
    return {m: PRON_MODES.get(m, "homophone_only")
            for m in WORKERS if _pool(m)}



def _do_design(target, req, requested):
    """在归一化后的目标上拿票排队并执行设计。X-Model-Used=实际模型。"""
    if not _pool(target):
        raise HTTPException(409, f"{target} 未配置并发数（settings.json tts_models）")
    text = req.get("text")
    if not isinstance(text, str):
        raise HTTPException(400, "text 必须是字符串")   # 校验在拿号牌之前
    ticket = _sched.submit(target)         # 先拿号牌（满则 429，不落库）
    jid = None
    ok = False
    try:
        jid = _tts_job_start(target, "design", len(text))
        ticket.wait()
        _tts_job_status(jid, "running")
        if not _service_ready(target):
            raise HTTPException(503, f"{target} 加载失败（显存不足或服务异常）")
        w = _pick_worker(target)
        if w is None:
            raise HTTPException(503, f"{target} 无可用 worker")
        try:
            req2 = dict(req)
            req2["model"] = target
            r = requests.post(_url(w["port"], "/voices/design"), json=req2,
                              timeout=1800)
            ok = r.status_code == 200
        finally:
            _release_worker(target, w["port"])
    finally:
        # submit 之后的任何异常都不许让票悬空（未 ADMITTED 时 release 为 no-op）
        ticket.release()
        _tts_job_status(jid, "done" if ok else "interrupted")
    resp = JSONResponse(r.json(), status_code=r.status_code)
    resp.headers["X-Model-Used"] = target
    resp.headers["X-Model-Requested"] = requested
    return resp


@app.post("/api/voices/design", dependencies=[Depends(require_key)])
def design(req: dict):
    m = (req.get("model") or "").strip()
    if m not in WORKERS:
        raise HTTPException(400, f"model 必须是 {list(WORKERS)}")
    if m not in DESIGN_CAPABLE:
        # 无设计能力的模型（indextts2/moss）：进队列之前目标直接改写为兜底模型，
        # 不加载自身；该请求与兜底模型的其他请求同队攒批。
        fb = _tts_fallback()
        if not fb or fb not in DESIGN_CAPABLE or fb == m:
            raise HTTPException(
                501, f"{m} 不支持音色设计；请在 settings.json 配置 tts_fallback 为 "
                     f"{sorted(DESIGN_CAPABLE)} 之一")
        return _do_design(fb, req, requested=m)
    resp = _do_design(m, req, requested=m)
    if resp.status_code == 200:
        return resp
    # 白名单模型自身失败：兜底为另一个设计模型（重新拿票，原票已释放）
    fb = _tts_fallback()
    if fb and fb in DESIGN_CAPABLE and fb != m:
        return _do_design(fb, req, requested=m)
    return resp


@app.get("/api/voices", dependencies=[Depends(require_key)])
def voices():
    for m in WORKERS:
        if _alive_workers(m):
            w = _pick_worker(m)
            if w is None:
                continue
            try:
                r = requests.get(_url(w["port"], "/voices"), timeout=60)
            finally:
                _release_worker(m, w["port"])
            return JSONResponse(r.json(), status_code=r.status_code)
    raise HTTPException(503, "没有运行中的 worker")


@app.post("/api/train", dependencies=[Depends(require_admin)])
def train(req: dict):
    m = (req.get("model") or "").strip()
    if m not in WORKERS:
        raise HTTPException(400, f"model 必须是 {list(WORKERS)}")
    with _sched.admit(m):
        if not _service_ready(m):
            raise HTTPException(503, f"{m} 加载失败")
        w = _pick_worker(m)
        if w is None:
            raise HTTPException(503, f"{m} 无可用 worker")
        try:
            r = requests.post(_url(w["port"], "/train"), json=req,
                              timeout=TIMEOUT["train"])
        finally:
            _release_worker(m, w["port"])
    return JSONResponse(r.json(), status_code=r.status_code)


# ── 入队调度器（与 ImageHub 同一 queue_sched：严格优先 + 人多优先） ──
# 规则：当前已加载目标优先可插队；当前目标 active=0 且 waiting=0 后，
# 选等待人数最多的目标（平票取最早）；切换前防抖，窗口内当前目标来请求则取消切换。
# QueueFull -> 429，QueueTimeout -> 504（见上方异常处理器）。

def _scan_loaded_resident():
    """阻塞探测真实已加载的 TTS 模型（只能在调度锁之外调用）。"""
    for name in WORKERS:
        try:
            if _loaded_workers(name):
                return name
        except Exception:
            continue
    return None


def _hot_target():
    """当前已加载目标：只读内存快照，禁止任何网络探测。

    调度器在持锁路径（dispatch / admit / snapshot）调用本函数，探测会把
    阻塞 I/O 带进调度锁——worker 的 /health 卡住时，单次最长
    N模型 × Nworker × TIMEOUT["health"]，期间所有入队/释放都被堵住。
    快照丢失（网关重启、卸载未真正生效）由 `_reconcile_loop` 后台线程
    在锁外校正回真实驻留模型。
    """
    return _resident["model"]


def _reconcile_loop():
    """后台校正 _resident：快照为空时扫 worker 健康，每 2s 至多一轮。

    与原先 hot 回退语义一致（v1.29.23）：快照丢失时把真实驻留模型找回来，
    避免调度器误以为没有已加载目标去切换，和 BFF 的 busy 互相等待。
    扫描在调度器锁外执行；加载进行中跳过，避免无谓探测。
    """
    while True:
        try:
            if _resident["model"] is None and not _loading:
                found = _scan_loaded_resident()
                if found and _resident["model"] is None:
                    _resident["model"] = found
                    print(f"[sched] 校正驻留模型 -> {found}", flush=True)
            # 缩池对账：配置不变时 stale 为空，不产生探测/停止
            for m in WORKERS:
                try:
                    _reconcile_draining(m)
                except Exception:
                    pass
        except Exception:
            pass
        time.sleep(2)


def _target_concurrency(target):
    # TTS 并发 = worker 数（与 ImageHub 的 TTS 语义一致）
    return max(1, len(_pool(target)))


_sched = queue_sched.Scheduler(
    limit_fn=lambda: _sched_params()[0],
    timeout_fn=lambda: _sched_params()[1],
    debounce_fn=lambda: _sched_params()[2] / 1000.0,
    hot_fn=_hot_target,
    concurrency_fn=_target_concurrency,
)


def _proc_cmdline(pid):
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            parts = f.read().split(b"\0")
        return [p.decode("utf-8", "ignore") for p in parts if p]
    except Exception:
        return []


def _is_our_worker(argv, mods, ports):
    """精确匹配网关拉起的 worker：argv 里 '<python> -m <mod> ... --port <登记端口>'。"""
    if not any(argv[i] == "-m" and i + 1 < len(argv) and argv[i + 1] in mods
               for i in range(len(argv))):
        return False
    for i, a in enumerate(argv):
        if a == "--port" and i + 1 < len(argv) and argv[i + 1] in ports:
            return True
        if a.startswith("--port=") and a.split("=", 1)[1] in ports:
            return True
    return False


def _is_our_audiocpp(argv):
    """精确匹配本部署的 audio.cpp server：--config 指向 ~/.cache/tts_multi/audiocpp_*.json。"""
    if not argv or os.path.basename(argv[0]) != "audiocpp_server":
        return False
    for i, a in enumerate(argv):
        if a == "--config" and i + 1 < len(argv):
            cfg = argv[i + 1]
            return ("/.cache/tts_multi/" in cfg
                    and os.path.basename(cfg).startswith("audiocpp_")
                    and cfg.endswith(".json"))
    return False


def _cleanup_orphans():
    """启动时清扫上一次网关遗留的 worker / audiocpp_server 进程。

    先打开 pidfd（让 PID 不被复用）再校验精确 argv 与 uid；TERM 5 秒后对同一
    pidfd 发 KILL。无 pidfd 的运行时回退 os.kill（日志会注明）。
    """
    mods = {w["mod"] for w in WORKERS.values()}
    ports = {str(w["port"]) for w in WORKERS.values()}
    ports |= {str(p) for w in WORKERS.values() for p in (w.get("aux") or ())}
    for m in WORKERS:
        try:
            ports |= {str(w["port"]) for w in _pool(m)}
        except Exception:
            pass
    me = os.getpid()
    uid = os.getuid()
    targets = []            # [(pid, pidfd_or_None)]
    try:
        pids = [int(x) for x in os.listdir("/proc") if x.isdigit()]
    except OSError:
        return
    for pid in pids:
        if pid == me:
            continue
        fd = None
        try:
            fd = os.pidfd_open(pid)      # 先打开：之后的校验都指向同一进程
        except (AttributeError, OSError):
            fd = None
        try:
            if os.stat(f"/proc/{pid}").st_uid != uid:
                raise PermissionError
            argv = _proc_cmdline(pid)
            kind = None
            if _is_our_audiocpp(argv):
                kind = "audio"
            elif _is_our_worker(argv, mods, ports):
                kind = "worker"
            if kind:
                targets.append((pid, fd, kind))
                fd = None                # 交给 targets 持有，最后关闭
        except Exception:
            pass
        finally:
            if fd is not None:
                try:
                    os.close(fd)
                except Exception:
                    pass
    if not targets:
        return
    if safe_kill is None:
        print("[startup] safe_kill 不可用，跳过清扫（fail-closed）", flush=True)
        for _, fd, _k in targets:
            if fd is not None:
                try:
                    os.close(fd)
                except Exception:
                    pass
        return
    print(f"[startup] 清理遗留进程: {[p for p, _f, _k in targets]}", flush=True)
    if sys.version_info >= (3, 9) and hasattr(os, "pidfd_open"):
        print("[startup] 使用 pidfd 发送信号", flush=True)
    else:
        print("[startup] 无 pidfd，回退 os.kill（已复验 cmdline/uid）", flush=True)
    sent_fail = []

    def _send(pids_and_fds, sig):
        for pid, fd, kind in pids_and_fds:
            ok = safe_kill(pid, sig,
                           expect_argv0="audiocpp_server" if kind == "audio" else None,
                           expect_substr=None if kind == "audio" else "tts_multi.workers.",
                           expect_uid=uid, pidfd=fd)
            if not ok and os.path.exists(f"/proc/{pid}"):
                sent_fail.append(pid)

    _send(targets, signal.SIGTERM)
    deadline = time.time() + 5
    while time.time() < deadline:
        if not any(os.path.exists(f"/proc/{p}") for p, _f, _k in targets):
            break
        time.sleep(0.2)
    _send(targets, signal.SIGKILL)
    for _p, fd, _k in targets:
        if fd is not None:
            try:
                os.close(fd)
            except Exception:
                pass
    left = [p for p, _f, _k in targets if os.path.exists(f"/proc/{p}")]
    if left:
        print(f"[startup] 仍未退出（需人工处理）: {left}", flush=True)
    elif sent_fail:
        print(f"[startup] 部分信号失败（进程已退出）: {sorted(set(sent_fail))}", flush=True)
    else:
        print("[startup] 遗留进程已清理", flush=True)


def main():
    global API_PORT
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=5576)
    args = ap.parse_args()
    API_PORT = args.port
    _cleanup_orphans()          # 清扫上次遗留的 worker / audiocpp_server（释放显存）
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
