#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ImageHub BFF：直连 diffusers 图像服务（不再经过 ComfyUI）
  POST /api/compare  {prompt, models:[...], width?, height?, seed?}
  GET  /api/jobs/{id}
  GET  /api/models
  GET  /api/history
  GET  /image/{filename}

后端服务（同一时间只驻留一个，共享 GPU2/3）：
  qwen   5566  Qwen-Image-2.1-Turbo   (CUDA 2,3)
  zimage 5565  Z-Image-Turbo          (CUDA 2)
  moss   5567  MOSS-Image-SFT         (CUDA 2,3 split)
  edit   5560  Qwen-Image-Edit-2511   (CUDA 2,3 split)
"""
import base64
import asyncio
import collections
import copy
import contextlib
import io
import hashlib
import hmac
import json
import logging
import math
import os
import queue
import queue_sched
try:
    import pgdb
except Exception:            # psycopg2 未安装时保持本地 SQLite
    pgdb = None
import random
import secrets
import re
import shlex
import shutil
import signal
import socket
import sqlite3
import stat
import subprocess
import tempfile
import threading
import time
import uuid
import ssl
import urllib.error
import urllib.request
import wave
import zipfile
from typing import List, Optional

from fastapi import FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.responses import FileResponse, JSONResponse, HTMLResponse, RedirectResponse
from starlette.middleware.sessions import SessionMiddleware
from starlette.concurrency import run_in_threadpool
from urllib.parse import quote
from pydantic import BaseModel

APP_VERSION = "0.39.45"        # 版本规则：主.次.修订，每段 0-99，0.99.99→1.0.0
APP_BUILD = "2026-12-12"
_BOOT_TS = time.time()          # 进程启动时间（面板显示运行时长）

logger = logging.getLogger("imagehub")
logging.basicConfig(level=logging.INFO)

OUTPUT_DIR = os.environ.get("IMAGEHUB_OUTPUT", "/opt/vLLM/imagehub/output")
os.makedirs(OUTPUT_DIR, exist_ok=True)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.environ.get("IMAGEHUB_DB", os.path.join(BASE_DIR, "imagehub.db"))
RUN_DIR = os.environ.get("IMAGEHUB_RUN", os.path.join(BASE_DIR, "run"))
os.makedirs(RUN_DIR, exist_ok=True)


def _k6_token():
    """k6 内部令牌：持久化到 run/k6_token（仅本人、0600、普通文件）。

    读取时用 O_NOFOLLOW + fstat 校验实际打开的 fd；不安全的文件删除重建。
    """
    path = os.path.join(RUN_DIR, "k6_token")

    def _safe_read():
        import stat
        try:
            fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
        except OSError:
            return None
        try:
            st = os.fstat(fd)
            if (not stat.S_ISREG(st.st_mode) or st.st_uid != os.getuid()
                    or (st.st_mode & 0o777) != 0o600 or st.st_size > 128):
                return None
            data = os.read(fd, 128)
            return data.decode("utf-8").strip() or None
        except (OSError, UnicodeDecodeError):
            return None
        finally:
            os.close(fd)

    tok = _safe_read()
    if tok:
        return tok
    try:
        os.unlink(path)
    except OSError:
        pass
    tok = uuid.uuid4().hex
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(tok)
    except OSError:
        # 并发创建：重新读一次安全文件
        return _safe_read() or tok
    return tok


def _k6_loopback_ok(port=5574):
    """已运行的 k6 是否只监听回环；探针失败/无结果按不安全处理。"""
    try:
        import shutil
        import subprocess
        ss = ("/usr/sbin/ss" if os.path.exists("/usr/sbin/ss")
              else (shutil.which("ss") or "/usr/bin/ss"))
        r = subprocess.run([ss, "-ltnH", f"sport = :{port}"],
                           capture_output=True, text=True, timeout=4)
        if r.returncode != 0:
            return False
        out = r.stdout or ""
    except Exception:
        return False
    lines = [x for x in out.splitlines() if x.strip()]
    if not lines:
        return False
    return all(("127.0.0.1:%d" % port) in x or ("[::1]:%d" % port) in x
               for x in lines)


def _k6_health_sig(nonce):
    import hashlib
    import hmac
    return hmac.new(K6_TOKEN.encode(), b"k6-health:" + nonce.encode(),
                    hashlib.sha256).hexdigest()


def _k6_health_ok(port=5574):
    """挑战-响应：/health 必须对本次随机 nonce 返回正确 HMAC。"""
    import hmac
    import secrets
    nonce = secrets.token_hex(16)
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/health",
            headers={"X-K6-Nonce": nonce})
        with urllib.request.urlopen(req, timeout=3) as r:
            body = r.read(4097)
        if len(body) > 4096:
            return False
        d = json.loads(body)
        sig = str(d.get("auth") or "")
        return bool(d.get("ok") and sig
                    and hmac.compare_digest(sig, _k6_health_sig(nonce)))
    except Exception:
        return False


def _k6_proc_ok(svc_key, port):
    """确认监听端口的进程就是本 BFF 启动的那个 k6 实例（pidfile+uid）。"""
    pid = _pid_on_port(port)
    want = _read_pid(svc_key)
    if not pid or not want or int(pid) != int(want):
        return False
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            cmd = f.read().decode("utf-8", "ignore")
        if "kandinsky" not in cmd.lower():
            return False
        return os.stat(f"/proc/{pid}").st_uid == os.getuid()
    except OSError:
        return False


def _k6_verify_or_stop(svc_key, port):
    """k6 启动/复用后确认：监听回环、进程归属正确且健康接口持有令牌。"""
    if not str(svc_key).startswith("k6"):
        return True
    if (_k6_loopback_ok(port) and _k6_proc_ok(svc_key, port)
            and _k6_health_ok(port)):
        return True
    logger.warning("k6 监听/令牌校验失败，停止实例")
    stop_service(svc_key)
    _svc_health_set(svc_key, False)
    raise RuntimeError("k6 监听或令牌校验失败，已停止")


K6_TOKEN = _k6_token()
LEGACY_DIRS = ["/opt/ComfyUI/output"]
THUMB_DIR = os.environ.get("IMAGEHUB_THUMBS", os.path.join(BASE_DIR, "thumbs"))
os.makedirs(THUMB_DIR, exist_ok=True)
PY_BIN = os.environ.get("IMAGEHUB_PY", "/opt/conda3/envs/imagegen/bin/python")

# ComfyUI 后端（可切换）
COMFY = "http://127.0.0.1:5568"
COMFY_OUTPUT = "/opt/ComfyUI/output"
COMFY_INPUT = "/opt/ComfyUI/input"

# TTS 服务（Qwen3-TTS 1.7B 三变体；2 个 worker，各绑一张 GPU）
TTS_PORT = int(os.environ.get("IMAGEHUB_TTS_PORT", "5570"))
ASR_GATEWAY_URL = os.environ.get("ASR_GATEWAY_URL", "http://127.0.0.1:5577")
ASR_GATEWAY_KEY = os.environ.get("ASR_GATEWAY_KEY", "")
TTS_WORKER_PORTS = [int(x) for x in os.environ.get(
    "IMAGEHUB_TTS_PORTS", f"{TTS_PORT},{TTS_PORT + 1}").split(",") if x.strip()]
if not TTS_WORKER_PORTS:
    TTS_WORKER_PORTS = [TTS_PORT]
TTS_WORKERS = [{"port": p, "gpu": i} for i, p in enumerate(TTS_WORKER_PORTS)]
_tts_default_gpus = sorted({int(w["gpu"]) for w in TTS_WORKERS}) or [0, 1]
_tts_default_per_gpu = 1
_tts_gpu_counts = {}
for _w in TTS_WORKERS:
    _tts_gpu_counts[int(_w["gpu"])] = _tts_gpu_counts.get(int(_w["gpu"]), 0) + 1
if _tts_gpu_counts:
    _tts_default_per_gpu = max(_tts_gpu_counts.values())
TTS_PY = os.environ.get("IMAGEHUB_TTS_PY", "/opt/conda3/envs/qwen-tts/bin/python")
TTS_LORA_DIR = os.path.realpath(os.environ.get(
    "IMAGEHUB_TTS_LORA_DIR", "/opt/models/Qwen3-TTS-lora"))
TTS_MODELS = {
    "custom": os.environ.get("IMAGEHUB_TTS_CUSTOM", "/opt/models/Qwen3-TTS/CustomVoice"),
    "design": os.environ.get("IMAGEHUB_TTS_DESIGN", "/opt/models/Qwen3-TTS/VoiceDesign"),
    "clone": os.environ.get("IMAGEHUB_TTS_CLONE", "/opt/models/Qwen3-TTS/Base"),
}
_tts = {"proc": None, "state": "stopped", "error": None, "active": 0,
        "pending": 0, "workers": {}}
_tts_lock = threading.RLock()
_tts_rr = {"i": 0}
_tts_rr_lock = threading.Lock()
_arbiter_q = collections.deque()
_arbiter_lock = threading.Lock()
_asr_active = 0   # 在途 ASR 请求（不含加载）
TTS_MAX_UPLOAD = int(os.environ.get("IMAGEHUB_TTS_MAX_UPLOAD",
                                    str(20 * 1024 * 1024)))
TTS_OUT_DIR = os.environ.get("IMAGEHUB_TTS_OUT", os.path.join(OUTPUT_DIR, "tts"))
TTS_BATCH_ROOT = os.environ.get(
    "IMAGEHUB_TTS_BATCH_ROOT", os.path.join(TTS_OUT_DIR, "jobs"))
TTS_VOICES_DIR = os.environ.get(
    "IMAGEHUB_TTS_VOICES", os.path.join(TTS_OUT_DIR, "voices"))
os.makedirs(TTS_OUT_DIR, exist_ok=True)
os.makedirs(TTS_BATCH_ROOT, exist_ok=True)
os.makedirs(TTS_VOICES_DIR, exist_ok=True)

SETTINGS_FILE = (os.environ.get("IMAGEHUB_SETTINGS")
                 or os.path.join(BASE_DIR, "settings.json"))
_DEF_SETTINGS = {"backend": "direct", "gate": False, "clocks": False,
                 "domain_targets": {},
                 "queue_limit": 500, "queue_timeout": 600,
                 "switch_debounce_ms": 300, "model_concurrency": {},
                 "model_enabled": {},
                 "tts_gpu_workers": {str(g): int(_tts_default_per_gpu)
                                     for g in _tts_default_gpus},
                 "tts_models": {"qwen3-tts": {}, "cosyvoice3": {},
                                "indextts2": {}, "moss": {}},
                 "tts_enabled": True, "img_models": {},
                 "asr_models": {},
                 "asr_idle_ttl_s": 300, "asr_fallback": "paraformer-zh",
                 "tts_fallback": "", "img_fallback": "",
                 "api_store": {"image": True, "video": True, "voice": True,
                               "asr": True, "ocr": True, "paddleocr": True},
                 "domain_timeouts": {}, "domain_retention_days": {},
                 "video_ttl_days": 7,
                 "api_temp_ttl_h": 24, "asr_ttl_h": 168,
                 "vid_tela_instances": 1, "video_timeout_s": 0,
                 "servers": [], "managed_gpus": [],
                 "local_agent_token_hash": ""}

TTS_MULTI_MODELS = ("cosyvoice3", "indextts2", "indextts2-5", "breeze-tts",
                    "fish-s2-pro", "gpt-sovits", "moss", "moss15",
                    "moss15-8b", "voxcpm2")
# audio.cpp 运行时只能用单卡：每个实例固定 1 卡，多卡 = 多实例（worker 数）
AUDIO_CPP_MODELS = ("moss15", "moss15-8b")
TTS_CFG_MODELS = ("qwen3-tts", "moss-vg") + TTS_MULTI_MODELS
# TTS 每卡 worker 上限（worker 数按「每卡」存储；audio.cpp 固定 1）
TTS_PER_CARD_MAX = {"qwen3-tts": 1, "cosyvoice3": 5, "indextts2": 2,
                    "indextts2-5": 2, "breeze-tts": 2, "fish-s2-pro": 1, "gpt-sovits": 3,
                    "moss": 1, "moss-vg": 1, "moss15": 1,
                    "moss15-8b": 1, "voxcpm2": 2}
# ASR 模型（轻量，可与 IMG/TTS 共卡；cards 固定 1）
ASR_CFG_MODELS = ("qwen3-asr-1.7b", "paraformer-zh", "sensevoice-small",
                  "whisper-large-v3-turbo", "granite-speech-4.1-2b")
ASR_PER_CARD_MAX = {"qwen3-asr-1.7b": 4, "paraformer-zh": 16,
                    "sensevoice-small": 16, "whisper-large-v3-turbo": 10,
                    "granite-speech-4.1-2b": 4}
IMG_MODELS = ("qwen", "zimage", "moss", "edit", "h3", "h3t", "h3v", "h3ray")


def _load_settings():
    try:
        with open(SETTINGS_FILE, encoding="utf-8") as f:
            d = json.load(f)
        out = dict(_DEF_SETTINGS)
        for k in _DEF_SETTINGS:
            if k in d:
                out[k] = d[k]
        # 兼容旧字段 tts_gpus / tts_per_gpu
        if "tts_gpu_workers" not in d and ("tts_gpus" in d or "tts_per_gpu" in d):
            gpus = d.get("tts_gpus") or _tts_default_gpus
            try:
                per = max(0, int(d.get("tts_per_gpu") or 1))
            except (TypeError, ValueError):
                per = 1
            out["tts_gpu_workers"] = {str(int(g)): per for g in gpus}
        return out
    except Exception:
        return dict(_DEF_SETTINGS)


_SETTINGS_LOCK = threading.RLock()


def _settings_file_meta():
    """沿用现有 settings.json 的权限/属主；新文件默认 0640（显式，不靠 umask）。"""
    try:
        st = os.stat(SETTINGS_FILE)
        return stat.S_IMODE(st.st_mode), st.st_uid, st.st_gid
    except OSError:
        return 0o640, os.geteuid(), os.getegid()


def _save_settings():
    """原子写 settings.json；返回是否成功（pull 需要知道失败）。"""
    tmp = ""
    try:
        with _SETTINGS_LOCK:
            mode, uid, gid = _settings_file_meta()
            # 唯一临时名：避免并发写者互相覆盖同一个 .tmp
            tmp = (f"{SETTINGS_FILE}.{os.getpid()}."
                   f"{threading.get_ident()}.{uuid.uuid4().hex[:8]}.tmp")
            # 保留上一版，供 pull 应用失败/人工回滚
            if os.path.exists(SETTINGS_FILE):
                try:
                    shutil.copy2(SETTINGS_FILE, SETTINGS_FILE + ".prev")
                except OSError:
                    pass
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode)
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                os.fchmod(f.fileno(), mode)
                try:
                    os.fchown(f.fileno(), uid, gid)
                except OSError:
                    pass
                json.dump(_settings, f, ensure_ascii=False)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, SETTINGS_FILE)
            try:
                os.chmod(SETTINGS_FILE, mode)
            except OSError:
                pass
            try:
                dfd = os.open(os.path.dirname(SETTINGS_FILE), os.O_RDONLY)
                try:
                    os.fsync(dfd)
                finally:
                    os.close(dfd)
            except OSError:
                pass
        return True
    except Exception as e:
        logger.error(f"保存 settings.json 失败：{e}")
        try:
            if tmp and os.path.exists(tmp):
                os.remove(tmp)
        except OSError:
            pass
        return False


def _api_store(kind):
    return bool((_settings.get("api_store") or {}).get(kind, True))


API_TEMP_JSON = os.path.join(RUN_DIR, "api_temp.json")
_api_temp_lock = threading.Lock()


def _api_temp_add(path):
    """记录 API 调用的临时文件，供 24h 清理。"""
    try:
        p = os.path.realpath(path)
        now = time.time()
        with _api_temp_lock:
            items = []
            try:
                with open(API_TEMP_JSON, encoding="utf-8") as f:
                    items = json.load(f)
            except Exception:
                items = []
            items = [x for x in items if isinstance(x, dict) and x.get("p")]
            items.append({"p": p, "t": now})
            with open(API_TEMP_JSON, "w", encoding="utf-8") as f:
                json.dump(items[-5000:], f)
    except Exception:
        logger.warning("API 临时文件记录失败", exc_info=True)


def _api_temp_cleanup():
    ttl = max(1, int(_settings.get("api_temp_ttl_h") or 24)) * 3600
    now = time.time()
    try:
        with _api_temp_lock:
            try:
                with open(API_TEMP_JSON, encoding="utf-8") as f:
                    items = json.load(f)
            except Exception:
                return 0
            keep, removed = [], 0
            for x in items:
                p = x.get("p") if isinstance(x, dict) else None
                t = float(x.get("t") or 0) if isinstance(x, dict) else 0
                if not p:
                    continue
                if now - t < ttl:
                    keep.append({"p": p, "t": t})
                    continue
                try:
                    if os.path.isfile(p):
                        os.unlink(p)
                    removed += 1
                except OSError:
                    pass
            with open(API_TEMP_JSON, "w", encoding="utf-8") as f:
                json.dump(keep, f)
        if removed:
            logger.info("API 临时文件清理: %d 个", removed)
        return removed
    except Exception:
        logger.warning("API 临时文件清理失败", exc_info=True)
        return 0


def _asr_prune():
    days = (_settings.get("domain_retention_days") or {}).get("ASR")
    if days is not None:
        try:
            days = int(days)
        except (TypeError, ValueError):
            days = 0
        if days <= 0:
            return
        ttl = days * 86400
    else:
        ttl = max(1, int(_settings.get("asr_ttl_h") or 168)) * 3600
    conn = db()
    try:
        cur = conn.execute("DELETE FROM asr_results WHERE created < ?",
                           (time.time() - ttl,))
        n = cur.rowcount
        # 每个 owner 各留最近 10000 条，避免一个租户把其他人的记录挤掉
        conn.execute(
            "DELETE FROM asr_results WHERE id IN ("
            "SELECT id FROM ("
            "SELECT id, ROW_NUMBER() OVER (PARTITION BY owner "
            "ORDER BY created DESC) AS rn FROM asr_results) WHERE rn > 10000)")
        # 全局兜底上限，远大于单租户配额，只防磁盘失控
        conn.execute(
            "DELETE FROM asr_results WHERE id NOT IN ("
            "SELECT id FROM asr_results ORDER BY created DESC LIMIT 200000)")
        conn.commit()
        if n:
            logger.info("ASR 历史清理: %d 条", n)
        return n
    except Exception:
        logger.warning("ASR 历史清理失败", exc_info=True)
        return 0
    finally:
        conn.close()


def _api_temp_loop():
    while True:
        try:
            _api_temp_cleanup()
        except Exception:
            pass
        try:
            _asr_prune()
        except Exception:
            pass
        time.sleep(3600)



def _clocks_set(on):
    """锁定/恢复 GPU 频率（约基础频率 1410MHz），平滑电流阶跃"""
    for i in range(4):
        cmd = (["nvidia-smi", "-i", str(i), "-lgc", "1410"] if on
               else ["nvidia-smi", "-i", str(i), "-rgc"])
        try:
            subprocess.run(cmd, capture_output=True, timeout=10)
        except Exception:
            pass


_settings = _load_settings()

_gpu_idx_cache = {"t": 0.0, "idx": []}
_gpu_idx_lock = threading.Lock()


def _gpu_indices():
    """探测本机 GPU 编号；无 GPU/探测失败返回空列表。缓存 60s，单飞刷新。"""
    now = time.time()
    with _gpu_idx_lock:
        if now - _gpu_idx_cache["t"] < 60 and _gpu_idx_cache["idx"]:
            return list(_gpu_idx_cache["idx"])
        # 无论成功失败都记录时间，避免失败时被并发请求反复打爆
        _gpu_idx_cache["t"] = now
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5).stdout
            idx = [int(x.strip()) for x in out.splitlines() if x.strip().isdigit()]
            if idx:
                _gpu_idx_cache["idx"] = idx
                return idx
        except Exception:
            pass
        return list(_gpu_idx_cache["idx"])


def _clean_tts_gpu_workers(raw, allowed_gpus=None):
    """{gpu: worker数}；0 表示不用该 GPU，正数为并发 worker 数（不设单卡上限）。"""
    allowed = set(allowed_gpus if allowed_gpus is not None
                  else _gpu_indices())
    out = {}
    for k, v in (raw or {}).items():
        try:
            gpu = int(k)
        except (TypeError, ValueError):
            continue
        if gpu not in allowed:
            continue
        try:
            n = int(v)
        except (TypeError, ValueError):
            n = 0
        n = max(0, n)
        if n > 0:
            out[str(gpu)] = n
    if not out:
        raise HTTPException(
            400, f"至少为一个 GPU 设置 worker 数（可用 {sorted(allowed)}）")
    if sum(out.values()) > 64:
        raise HTTPException(400, "TTS worker 总数不能超过 64（防误操作）")
    return {k: out[k] for k in sorted(out, key=int)}


def _clean_img_models(raw, allowed_gpus=None):
    """图像模型 GPU 配置：{model: {gpus: [卡...]}}，空 = 用 SERVICES 默认。"""
    allowed = set(allowed_gpus if allowed_gpus is not None
                  else _gpu_indices())
    out = {}
    for m, cfg in (raw or {}).items():
        if m not in IMG_MODELS and m != "k6":
            continue
        gpus = []
        for g in (cfg or {}).get("gpus") or []:
            try:
                g = int(g)
            except (TypeError, ValueError):
                continue
            if g in allowed and g not in gpus:
                gpus.append(g)
        if gpus:
            if m == "h3v" and not (1 <= len(gpus) <= 2):
                raise HTTPException(400, "Tela 视频可选 1~2 张 GPU")
            if m == "k6" and not (1 <= len(gpus) <= 4):
                raise HTTPException(400, "k6 可选 1~4 张 GPU")
            if m == "h3ray" and len(gpus) != 2:
                raise HTTPException(400, "Raylight 双卡必须是正好 2 张 GPU")
            try:
                workers = int((cfg or {}).get("workers") or 1)
            except (TypeError, ValueError):
                workers = 1
            workers = max(1, min(16, workers))
            per = {}
            raw_per = (cfg or {}).get("workers_map")
            if isinstance(raw_per, dict):
                for g, n in raw_per.items():
                    try:
                        gi, ni = int(g), int(n)
                    except (TypeError, ValueError):
                        raise HTTPException(400, f"{m}: workers_map 非法")
                    if gi not in gpus or ni < 1 or ni > 16:
                        raise HTTPException(
                            400, f"{m}: workers_map 的 GPU/worker 数非法")
                    per[str(gi)] = ni
                if per:
                    workers = max(per.values())
            try:
                conc = int((cfg or {}).get("concurrency") or 1)
            except (TypeError, ValueError):
                conc = 1
            conc = max(1, min(16, conc))
            try:
                cards = int((cfg or {}).get("cards") or len(gpus) or 1)
            except (TypeError, ValueError):
                cards = len(gpus) or 1
            cards = max(1, min(16, cards))
            item = {"gpus": sorted(gpus), "workers": workers,
                    "cards": cards, "concurrency": conc}
            if per:
                item["workers_map"] = {k: per[k] for k in sorted(per, key=int)}
            out[m] = item
    return out


def _clean_tts_models(raw, allowed_gpus=None, base=None):
    """多模型 TTS 配置：{model: {gpus: [卡...], workers: 每卡 worker 数}}。

    TTS 每个实例只占一张卡（cards 固定 1）；网关按
    总实例 = 勾选卡数 × 每卡 worker 启动 worker。
    audio.cpp 系列每卡固定 1 个实例；兼容旧格式 {gpu: worker 数}。
    base 传 {} 表示不合并本机旧配置（中心校验/整表快照用）。
    """
    allowed = set(allowed_gpus if allowed_gpus is not None
                  else _gpu_indices())
    # 以现有配置为底，避免部分更新时清空其他模型
    if base is None:
        base = dict(_settings.get("tts_models") or {})
    out = {}
    for m in TTS_CFG_MODELS:
        cfg = base.get(m) or {}
        if cfg:
            out[m] = dict(cfg)
    for m, cfg in (raw or {}).items():
        if m not in TTS_CFG_MODELS:
            continue
        cfg = cfg or {}
        if "gpus" in cfg or "cards" in cfg or "instances" in cfg:
            gpus = []
            for g in (cfg.get("gpus") or []):
                try:
                    g = int(g)
                except (TypeError, ValueError):
                    continue
                if g in allowed and g not in gpus:
                    gpus.append(g)
            try:
                workers = int(cfg.get("workers") or 0)
            except (TypeError, ValueError):
                workers = 0
            workers = max(0, min(64, workers))
            workers = min(workers, TTS_PER_CARD_MAX.get(m, 64))
            permax = TTS_PER_CARD_MAX.get(m, 64)
            per = {}
            raw_per = cfg.get("workers_map")
            if isinstance(raw_per, dict):
                for g, n in raw_per.items():
                    try:
                        gi, ni = int(g), int(n)
                    except (TypeError, ValueError):
                        raise HTTPException(400, f"{m}: workers_map 非法")
                    if gi not in gpus or ni < 1 or ni > permax:
                        raise HTTPException(
                            400, f"{m}: workers_map 的 GPU/worker 数非法")
                    per[str(gi)] = ni
                if per:
                    workers = max(per.values())
            try:
                conc = int(cfg.get("concurrency") or 0)
            except (TypeError, ValueError):
                conc = 0
            conc = max(0, min(64, conc))
            if per and conc <= 0:
                conc = min(64, sum(per.values()))
            try:
                cards = int(cfg.get("cards") or 1)
            except (TypeError, ValueError):
                cards = 1
            cards = max(1, min(16, cards))
            if not gpus or workers <= 0:
                out[m] = {"gpus": [], "cards": cards, "workers": 0,
                          "concurrency": conc}
            else:
                item = {"gpus": sorted(gpus), "cards": cards,
                        "workers": workers, "concurrency": conc}
                if per:
                    item["workers_map"] = {
                        k: per[k] for k in sorted(per, key=int)}
                out[m] = item
        else:
            # 旧格式 {gpu: worker数}：等价于「每卡 worker 数」
            items = []
            for k, v in cfg.items():
                try:
                    gpu = int(k)
                    n = int(v)
                except (TypeError, ValueError):
                    continue
                if gpu in allowed and n > 0:
                    items.append((gpu, n))
            items.sort()
            if items:
                workers = min(items[0][1], TTS_PER_CARD_MAX.get(m, 64))
                out[m] = {"gpus": [items[0][0]], "cards": 1,
                          "workers": workers, "concurrency": workers}
            else:
                out[m] = {"gpus": [], "cards": 1, "workers": 0,
                          "concurrency": 0}
    for m in TTS_CFG_MODELS:
        out.setdefault(m, {"gpus": [], "cards": 1, "workers": 0,
                           "concurrency": 0})
    for m in TTS_CFG_MODELS:
        if "lora_reserve_base" in (base.get(m) or {}):
            out[m].setdefault("lora_reserve_base",
                              base[m]["lora_reserve_base"])
    for m, c in out.items():
        wm = c.get("workers_map")
        total = (sum(int(v) for v in wm.values())
                 if isinstance(wm, dict) else
                 int(c.get("workers") or 0) * len(c.get("gpus") or []))
        if total > 64:
            raise HTTPException(
                400, f"{m}: 总实例数 {total}（卡数×每卡 worker）超过 64")
    return out


def _clean_asr_models(raw, allowed_gpus=None, base=None):
    """ASR 配置：{model: {gpus: [卡...], workers: 每卡 worker 数}}。
    每实例只占一张卡；总实例 = 卡数 × 每卡 worker；cards 固定 1。"""
    allowed = set(allowed_gpus if allowed_gpus is not None
                  else _gpu_indices())
    if base is None:
        base = dict(_settings.get("asr_models") or {})
    out = {}
    for m in ASR_CFG_MODELS:
        cfg = base.get(m) or {}
        if cfg:
            out[m] = dict(cfg)
    for m, cfg in (raw or {}).items():
        if m not in ASR_CFG_MODELS:
            continue
        cfg = cfg or {}
        gpus = []
        for g in (cfg.get("gpus") or []):
            try:
                g = int(g)
            except (TypeError, ValueError):
                continue
            if g in allowed and g not in gpus:
                gpus.append(g)
        try:
            workers = int(cfg.get("workers") or 0)
        except (TypeError, ValueError):
            workers = 0
        workers = min(max(0, workers), ASR_PER_CARD_MAX.get(m, 64))
        permax = ASR_PER_CARD_MAX.get(m, 64)
        per = {}
        raw_per = cfg.get("workers_map")
        if isinstance(raw_per, dict):
            for g, n in raw_per.items():
                try:
                    gi, ni = int(g), int(n)
                except (TypeError, ValueError):
                    raise HTTPException(400, f"{m}: workers_map 非法")
                if gi not in gpus or ni < 1 or ni > permax:
                    raise HTTPException(
                        400, f"{m}: workers_map 的 GPU/worker 数非法")
                per[str(gi)] = ni
            if per:
                workers = max(per.values())
        try:
            conc = int(cfg.get("concurrency") or 0)
        except (TypeError, ValueError):
            conc = 0
        conc = max(0, min(64, conc))
        if conc <= 0:
            conc = (sum(per.values()) if per else workers * len(gpus))
        try:
            cards = int(cfg.get("cards") or 1)
        except (TypeError, ValueError):
            cards = 1
        cards = 1
        item = {"gpus": sorted(gpus), "cards": cards, "workers": workers,
                "concurrency": conc}
        if per:
            item["workers_map"] = {k: per[k] for k in sorted(per, key=int)}
        out[m] = item
    for m in ASR_CFG_MODELS:
        out.setdefault(m, {"gpus": [], "cards": 1, "workers": 0,
                           "concurrency": 0})
    for m, c in out.items():
        wm = c.get("workers_map")
        total = (sum(int(v) for v in wm.values())
                 if isinstance(wm, dict) else
                 int(c.get("workers") or 0) * len(c.get("gpus") or []))
        if total > 64:
            raise HTTPException(
                400, f"{m}: 总实例数 {total}（卡数×每卡 worker）超过 64")
    return out


def _tts_worker_specs(gpu_workers):
    specs = []
    port = TTS_PORT
    for key in sorted(gpu_workers, key=int):
        n = max(0, int(gpu_workers[key]))
        for _ in range(n):
            specs.append({"port": port, "gpu": int(key)})
            port += 1
    return specs


def _rebuild_tts_workers():
    cfg = _settings.get("tts_gpu_workers") or {}
    if not cfg:
        cfg = {str(g): int(_tts_default_per_gpu) for g in _tts_default_gpus}
    specs = _tts_worker_specs(cfg)
    if not specs:
        specs = [{"port": TTS_PORT + i, "gpu": g}
                 for i, g in enumerate(_tts_default_gpus)]
    if specs != TTS_WORKERS:
        TTS_WORKERS[:] = specs
    with _tts_lock:
        _tts["workers"] = {
            w["port"]: {"proc": None, "state": "stopped", "error": None}
            for w in TTS_WORKERS
        }


_rebuild_tts_workers()


def _queue_limit():
    try:
        return max(1, min(2000, int(_settings.get("queue_limit", 500))))
    except Exception:
        return 500


def _domain_for_target(target):
    t = str(target or "")
    if t.startswith("direct:"):
        m = t.split(":", 1)[1]
        return "VID" if m in ("h3v", "h3v2", "h3ray", "k6") else "IMG"
    if t == "tts" or t.startswith("tts"):
        return "TTS"
    if "asr" in t:
        return "ASR"
    return "IMG"


def _queue_timeout(target=None):
    """队列等待上限；0 视为不限时，排队仍用 14400s 安全上限。"""
    t = str(target or "")
    if t.startswith(("direct:h3v", "direct:h3ray", "direct:k6")):
        v = _video_timeout_s()
        return float(v if v > 0 else 14400)
    try:
        dom = _domain_for_target(target)
        to = (_settings.get("domain_timeouts") or {}).get(dom)
        if to is not None:
            to = int(to)
            return float(to if to > 0 else 14400)
    except (TypeError, ValueError):
        pass
    try:
        return max(1.0, float(_settings.get("queue_timeout", 600)))
    except Exception:
        return 600.0


def _switch_debounce_s():
    try:
        ms = float(_settings.get("switch_debounce_ms", 300))
    except Exception:
        ms = 300.0
    return max(0.0, min(5.0, ms / 1000.0))


def _model_enabled(model_key):
    """未配置的模型默认启用；设置页可按模型关闭。"""
    m = _settings.get("model_enabled") or {}
    return bool(m.get(model_key, True))


def _first_enabled_model():
    for k, spec in MODELS.items():
        if not spec.get("hidden") and _model_enabled(k):
            return k
    return None


_MAIN_LOOP = None


async def _apply_thread_limit_async():
    """让同步接口的线程池能容纳大队列（默认 500 个等待 + 64 个机动）。"""
    try:
        from anyio.to_thread import current_default_thread_limiter
        lim = current_default_thread_limiter()
        limit = _queue_limit()
        lim.total_tokens = max(64, (limit if limit > 0 else 500) + 64)
    except Exception as e:
        logger.warning(f"调整线程池上限失败: {e}")


def _schedule_thread_limit():
    loop = _MAIN_LOOP
    if loop is None or not loop.is_running():
        return
    try:
        asyncio.run_coroutine_threadsafe(_apply_thread_limit_async(), loop)
    except Exception as e:
        logger.warning(f"调度线程池上限更新失败: {e}")

# ---- 读取 /opt/vLLM/imagehub/.env（不打印密钥）----
def _load_env():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
    if not os.path.isfile(path):
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())


_load_env()
YZ_LOGIN_URL = os.environ.get("YZ_LOGIN_URL", "http://192.168.0.8")
YZ_APP_ID = os.environ.get("YZ_APP_ID", "125")
YZ_APP_SECRET = os.environ.get("YZ_APP_SECRET", "")
SESSION_SECRET = os.environ.get("SESSION_SECRET", "imagehub-dev-secret-change-me")
SSO_ENABLED = bool(YZ_APP_SECRET)


def _tls_enabled():
    cert = os.environ.get("IMAGEHUB_TLS_CERT")
    key = os.environ.get("IMAGEHUB_TLS_KEY")
    return bool(cert and key and os.path.isfile(cert) and os.path.isfile(key))


# ==================== 中心/节点角色 ====================
# standalone：单机（默认，行为不变）
# center：Web/API 中心，把域请求转发给节点域 API（经 Agent 单端口）
# node：节点域服务（当前与 standalone 相同，保留给后续拆分）
APP_ROLE = os.environ.get("IMAGEHUB_ROLE", "standalone").strip().lower()
DOMAIN_URL = os.environ.get("IMAGEHUB_DOMAIN_URL", "").strip().rstrip("/")
DOMAIN_TOKEN = os.environ.get("IMAGEHUB_DOMAIN_TOKEN", "").strip()
class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


_AGENT_OPENER = urllib.request.build_opener(_NoRedirect)

NODE_TOKEN = os.environ.get("IMAGEHUB_NODE_TOKEN", "").strip()
if APP_ROLE not in ("standalone", "center", "node"):
    raise RuntimeError(f"未知 IMAGEHUB_ROLE: {APP_ROLE}")
if APP_ROLE == "node":
    if not NODE_TOKEN:
        raise RuntimeError("IMAGEHUB_ROLE=node 需要 IMAGEHUB_NODE_TOKEN")
    if os.environ.get("IMAGEHUB_HOST", "") != "127.0.0.1":
        raise RuntimeError("IMAGEHUB_ROLE=node 必须设置 IMAGEHUB_HOST=127.0.0.1")
_INSECURE_SECRETS = {"", "imagehub-dev-secret-change-me", "changeme", "secret"}
if len(SESSION_SECRET) < 32 or SESSION_SECRET in _INSECURE_SECRETS:
    if APP_ROLE == "center":
        raise RuntimeError("IMAGEHUB_ROLE=center 需要至少 32 字节的 SESSION_SECRET")
    SESSION_SECRET = secrets.token_urlsafe(48)
    logger.warning("SESSION_SECRET 未配置或过弱，已生成随机值（重启后会话失效）")
_FORWARD_PREFIXES = (
    "/v1/", "/api/compare", "/api/edit", "/api/design/", "/api/video/",
    "/api/tts/", "/api/asr/", "/api/status", "/api/models", "/api/queue",
    "/api/gpu", "/api/history", "/api/jobs/", "/image/", "/thumb/",
)

app = FastAPI(title="Aster")
_FORWARD_READ_ONLY = ("/api/status", "/api/models", "/api/queue", "/api/gpu")

# 路径 -> 域；domain_targets（settings）可显式指定域落到哪台服务器
_FORWARD_DOMAIN_RULES = (
    # 先精确分类 /v1/audio/*，再收窄图像前缀，避免 /v1/ 一刀切把 TTS/ASR 送到 IMG
    ("/v1/audio/speech", "TTS"),
    ("/v1/audio/transcriptions", "ASR"),
    ("/api/tts/", "TTS"),
    ("/api/asr/", "ASR"),
    ("/api/video/", "VID"),
    ("/api/design/", "IMG"),
    ("/v1/design/", "IMG"),
    ("/v1/images/", "IMG"),
    ("/api/compare", "IMG"),
    ("/api/edit", "IMG"),
    ("/api/history", "IMG"),
    ("/api/jobs/", "IMG"),
    ("/image/", "IMG"),
    ("/thumb/", "IMG"),
)


def _path_domain(path):
    for pre, dom in _FORWARD_DOMAIN_RULES:
        if path == pre or path.startswith(pre.rstrip("/") + "/") or \
                (pre.endswith("/") and path.startswith(pre)):
            return dom
    return ""


_FWD_TOKEN_CACHE = {"at": 0.0, "tokens": {}}


def _fwd_tokens():
    """Agent 明文令牌缓存（5s），避免每个转发请求同步读盘。"""
    now = time.time()
    if now - _FWD_TOKEN_CACHE["at"] > 5:
        _FWD_TOKEN_CACHE["tokens"] = _agent_plain_tokens()
        _FWD_TOKEN_CACHE["at"] = now
    return _FWD_TOKEN_CACHE["tokens"]


def _forward_target(path):
    """按 (server_id, domain) 选目标；返回 (url_prefix, token, sid)。

    - 没有 domain_targets 配置：返回 (None, None, "")，走全局 DOMAIN_URL；
    - 配置了但服务器/域/token 不可用：返回 ("ERR", 原因, sid)，由调用方 503。
    """
    dom = _path_domain(path)
    if not dom:
        return None, None, ""
    targets = _settings.get("domain_targets")
    sid = str((targets or {}).get(dom) or "") if isinstance(targets, dict) else ""
    if not sid:
        return None, None, ""
    s = next((x for x in _servers_cfg()
              if isinstance(x, dict) and str(x.get("id") or "") == sid), None)
    if not s or not s.get("enabled", True):
        return "ERR", "no_server", sid
    dcfg = (s.get("domains") or {}).get(dom)
    if not isinstance(dcfg, dict) or not dcfg.get("enabled"):
        return "ERR", "domain_disabled", sid
    host = _agent_host(s)
    if not host:
        return "ERR", "no_address", sid
    try:
        from urllib.parse import urlsplit as _us
        if DOMAIN_URL and _us(DOMAIN_URL).hostname == host:
            return DOMAIN_URL, DOMAIN_TOKEN, sid
    except Exception:
        pass
    tok = str(_fwd_tokens().get(sid) or "")
    if not tok:
        return "ERR", "no_agent_token", sid
    port = _agent_port(s)
    return f"http://{host}:{port}/agent/proxy/5569", tok, sid


def _forward_is_read_only(path, method):
    if method not in ("GET", "HEAD"):
        return False
    return any(path == p or path.startswith(p.rstrip("/") + "/")
               or (p.endswith("/") and path.startswith(p))
               for p in _FORWARD_READ_ONLY)


def _forward_auth_ok(request, body):
    # 中心侧先鉴权，避免成为匿名请求的“替身”
    if request.session.get("user"):
        return True
    if _api_key_user(request):
        return True
    q = request.query_params.get("apikey")
    if q:
        ok, _ = _key_valid(q)
        if ok:
            return True
    try:
        d = json.loads(body or b"{}")
    except Exception:
        d = {}
    if isinstance(d, dict) and d.get("apikey"):
        ok, _ = _key_valid(str(d["apikey"]))
        if ok:
            return True
    return False


_NODE_ALLOW_EXACT = ("/api/status", "/api/models", "/api/queue", "/api/gpu",
                     "/api/version", "/api/compare", "/api/edit",
                     "/api/config/status", "/api/internal/image/release",
                     "/api/internal/preload")
_NODE_ALLOW_PREFIX = ("/v1/", "/api/design/", "/api/video/", "/api/tts/",
                      "/api/asr/", "/api/history", "/api/jobs/", "/image/",
                      "/thumb/", "/api/internal/video/")


def _node_allowed(path):
    return (path in _NODE_ALLOW_EXACT
            or any(path.startswith(p) for p in _NODE_ALLOW_PREFIX))


@app.middleware("http")
async def _node_gate(request: Request, call_next):
    if APP_ROLE != "node":
        return await call_next(request)
    if NODE_TOKEN:
        got = (request.headers.get("x-node-token") or "").strip()
        if not hmac.compare_digest(got, NODE_TOKEN):
            return JSONResponse({"error": "unauthorized"}, status_code=401)
    path = request.url.path
    if not _node_allowed(path):
        return JSONResponse({"error": "not found"}, status_code=404)
    return await call_next(request)


@app.middleware("http")
async def _center_forward(request: Request, call_next):
    if APP_ROLE != "center":
        return await call_next(request)
    path = request.url.path
    if not any(path == p or path.startswith(p.rstrip("/") + "/") or
               (p.endswith("/") and path.startswith(p))
               for p in _FORWARD_PREFIXES):
        return await call_next(request)
    body = await request.body()
    if (not _forward_is_read_only(path, request.method)
            and not _forward_auth_ok(request, body)):
        return JSONResponse({"error": "需要登录或 API Key"}, status_code=401)
    target, token, tsid = _forward_target(path)
    if target == "ERR":
        return JSONResponse({"error": "域目标不可用",
                             "reason": token, "server_id": tsid},
                            status_code=503)
    if not target:
        if not DOMAIN_URL:
            return await call_next(request)
        target, token = DOMAIN_URL, DOMAIN_TOKEN
    headers = {}
    for k, v in request.headers.items():
        if k.lower() in ("host", "content-length", "connection",
                         "x-agent-token", "cookie"):
            continue
        headers[k] = v
    if token:
        headers["X-Agent-Token"] = token
    url = target + path
    if request.url.query:
        url += "?" + request.url.query

    def _do():
        req = urllib.request.Request(
            url, data=body if body else None, headers=headers,
            method=request.method)
        try:
            with _AGENT_OPENER.open(req, timeout=900) as r:
                return r.status, list(r.headers.items()), r.read()
        except urllib.error.HTTPError as e:
            return e.code, list(e.headers.items()) if e.headers else [], e.read()

    try:
        status, hdrs, data = await run_in_threadpool(_do)
    except Exception:
        return JSONResponse({"error": "域 API 不可达", "reason": "domain_unreachable"},
                            status_code=503)
    skip = {"content-length", "transfer-encoding", "connection", "set-cookie"}
    out_headers = {k: v for k, v in hdrs if k.lower() not in skip}
    ctype = next((v for k, v in hdrs if k.lower() == "content-type"), None)
    return Response(content=data, status_code=status, headers=out_headers,
                    media_type=ctype)


app.add_middleware(SessionMiddleware, secret_key=SESSION_SECRET,
                   session_cookie="imagehub_session", max_age=8 * 3600,
                   https_only=_tls_enabled())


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
_jobs = {}
_lock = threading.Lock()
_STATE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "state.json")


def _load_state():
    try:
        with open(_STATE_FILE, encoding="utf-8") as f:
            d = json.load(f)
        if d.get("loaded") in MODELS:
            return d["loaded"]
    except Exception:
        pass
    return None


def _save_state(model_key):
    try:
        with open(_STATE_FILE, "w", encoding="utf-8") as f:
            json.dump({"loaded": model_key, "ts": time.time()}, f)
    except Exception:
        pass


_state = {"loaded": None, "comfy_loaded": None, "active": 0, "switching": False,
          "target": None, "image_pending": 0}
_cond = threading.Condition()

# ---- 健康快照（小黑板）：后台刷新，状态/调度只读内存，不再实时探测 ----
_svc_health = {}
_svc_health_ts = {}
_svc_health_lock = threading.Lock()


def _svc_health_set(svc_key, ok):
    with _svc_health_lock:
        _svc_health[svc_key] = bool(ok)
        _svc_health_ts[svc_key] = time.monotonic()


def _svc_alive_cached(svc_key):
    with _svc_health_lock:
        return bool(_svc_health.get(svc_key))


def _health_refresh_once():
    for k in SERVICES:
        try:
            ok = svc_alive(k)
            if ok and str(k).startswith("k6"):
                ok = (_k6_loopback_ok(SERVICES[k]["port"])
                      and _k6_proc_ok(k, SERVICES[k]["port"])
                      and _k6_health_ok(SERVICES[k]["port"]))
        except Exception:
            ok = False
        _svc_health_set(k, ok)


def _health_loop():
    while True:
        try:
            _health_refresh_once()
        except Exception:
            pass
        time.sleep(5)


# ==================== 直连后端服务 ====================
# 每个服务是一个独立 uvicorn 进程（FastAPI + diffusers），端口固定。
# GPU2/3 显存有限，同一时间只驻留一个服务，切换 = 停旧进程 + 起新进程。
SERVICES = {
    "qwen": {
        "port": 5566, "cwd": "/opt/models/Qwen/Qwen-Image-2.1-Turbo",
        "app": "qwenimage_server:app",
        "env": {"CUDA_VISIBLE_DEVICES": "0,1", "QIMAGE_VAE_TILING": "1"},
        "needs": ["/opt/models/Qwen/Qwen-Image-2.1-Turbo/model_index.json"],
    },
    "zimage": {
        "port": 5565, "cwd": "/opt/models/Tongyi-MAI/Z-Image-Turbo",
        "app": "zimage_server:app", "env": {"CUDA_VISIBLE_DEVICES": "0,1", "ZIMAGE_BALANCED": "1"},
        "needs": ["/opt/models/Tongyi-MAI/Z-Image-Turbo/model_index.json"],
    },
    "moss": {
        "port": 5567, "cwd": "/opt/models/OpenMOSS/MOSS-Image-SFT",
        "app": "moss_server:app", "env": {"CUDA_VISIBLE_DEVICES": "0,1", "MOSS_SPLIT": "1"},
        "needs": ["/opt/models/OpenMOSS/MOSS-Image-SFT/model_index.json"],
    },
    "edit": {
        "port": 5560, "cwd": "/opt/models/Qwen/Qwen-Image-Edit-2511",
        "app": "qwen_edit_server:app",
        "env": {"CUDA_VISIBLE_DEVICES": "0,1", "EDIT_MODE": "split"},
        "needs": [
            "/opt/models/Qwen/Qwen-Image-Edit-2511/model_index.json",
            "/opt/models/Comfy-Org/Qwen-Image-Edit-2511-gguf/qwen-image-edit-2511-Q6_K.gguf",
        ],
    },
    "h3": {
        "port": 5568, "cwd": "/opt/sd.cpp",
        "cmd": ["/opt/sd.cpp/build/bin/sd-server", "--listen-ip", "127.0.0.1",
                "--listen-port", "5568",
                "--diffusion-model", "/opt/models/Unsloth/MiniMax-H3-Image-GGUF/h3_ud_q6k_xl.gguf",
                "--llm", "/opt/models/Unsloth/MiniMax-H3-GGUF/qwen3vl_32b_minimax_h3-Q4_K_M.gguf",
                "--vae", "/opt/models/MiniMax/MiniMax-H3-Image/vae/diffusion_pytorch_model.safetensors",
                "--backend", "diffusion=CUDA0,llm=CUDA1,vae=CUDA1"],
        "env": {"CUDA_VISIBLE_DEVICES": "0,1"}, "health_path": "/v1/models", "api": "sdcpp",
        "needs": ["/opt/models/Unsloth/MiniMax-H3-Image-GGUF/h3_ud_q6k_xl.gguf",
                  "/opt/models/Unsloth/MiniMax-H3-GGUF/qwen3vl_32b_minimax_h3-Q4_K_M.gguf",
                  "/opt/models/MiniMax/MiniMax-H3-Image/vae/diffusion_pytorch_model.safetensors"],
    },
    "h3t": {
        "port": 5572, "cwd": BASE_DIR,
        "cmd": [os.path.join(BASE_DIR, "tools", "tela_h3.sh")],
        "health_path": "/health", "api": "tela",
        "container": "imagehub-h3t",
        "needs": ["/opt/tela-models/diffusion_models/minimax-h3-image-int4.safetensors",
                  "/opt/tela-models/text_encoders/qwen3vl_32b_minimax_h3_int4.safetensors",
                  "/opt/tela-models/vae/ostris_h3_image_vae_fp16.safetensors"],
    },
    "h3v": {
        "port": 5573, "cwd": BASE_DIR,
        "cmd": [os.path.join(BASE_DIR, "tools", "tela_h3v.sh")],
        "health_path": "/health", "api": "tela",
        "container": "imagehub-h3v",
        "needs": ["/opt/tela-models/diffusion_models/minimax-h3-fl2va-int4.safetensors",
                  "/opt/tela-models/text_encoders/qwen3vl_32b_minimax_h3_int4.safetensors",
                  "/opt/tela-models/vae/minimax_h3_video_vae_int8_convrot.safetensors",
                  "/opt/tela-models/vae/minimax_h3_audio_vae_fp32.safetensors"],
    },
    "h3v2": {
        "port": 5575, "cwd": BASE_DIR,
        "cmd": [os.path.join(BASE_DIR, "tools", "tela_h3v2.sh")],
        "health_path": "/health", "api": "tela",
        "container": "imagehub-h3v2",
        "needs": ["/opt/tela-models/diffusion_models/minimax-h3-fl2va-int4.safetensors",
                  "/opt/tela-models/text_encoders/qwen3vl_32b_minimax_h3_int4.safetensors",
                  "/opt/tela-models/vae/minimax_h3_video_vae_int8_convrot.safetensors",
                  "/opt/tela-models/vae/minimax_h3_audio_vae_fp32.safetensors"],
    },
    "h3ray": {
        "port": 8190, "cwd": BASE_DIR,
        "cmd": [os.path.join(BASE_DIR, "tools", "raylight_h3.sh")],
        "health_path": "/system_stats", "api": "raylight",
        "container": "raylight-h3",
        "needs": ["/opt/raylight-models/diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors",
                  "/opt/raylight-models/text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
                  "/opt/raylight-models/vae/minimax_h3_video_vae_fp16.safetensors",
                  "/opt/raylight-models/vae/minimax_h3_audio_vae_fp32.safetensors"],
    },
    "k6": {
        "port": 5574, "cwd": "/opt/kandinsky6-service",
        "app": "kandinsky6_service:app",
        "health_path": "/health",
        "env": {"KANDINSKY_MODEL_DIR": "/opt/kandinsky6-lite",
                "CUDA_VISIBLE_DEVICES": "1"},
        "needs": ["/opt/kandinsky6-lite/model_index.json"],
    },
    # k6 多实例：每张卡一个进程（端口依次 5579/5581/5583）
    "k6b": {
        "port": 5579, "cwd": "/opt/kandinsky6-service",
        "app": "kandinsky6_service:app",
        "health_path": "/health",
        "env": {"KANDINSKY_MODEL_DIR": "/opt/kandinsky6-lite",
                "CUDA_VISIBLE_DEVICES": "0"},
        "needs": ["/opt/kandinsky6-lite/model_index.json"],
    },
    "k6c": {
        "port": 5581, "cwd": "/opt/kandinsky6-service",
        "app": "kandinsky6_service:app",
        "health_path": "/health",
        "env": {"KANDINSKY_MODEL_DIR": "/opt/kandinsky6-lite",
                "CUDA_VISIBLE_DEVICES": "0"},
        "needs": ["/opt/kandinsky6-lite/model_index.json"],
    },
    "k6d": {
        "port": 5583, "cwd": "/opt/kandinsky6-service",
        "app": "kandinsky6_service:app",
        "health_path": "/health",
        "env": {"KANDINSKY_MODEL_DIR": "/opt/kandinsky6-lite",
                "CUDA_VISIBLE_DEVICES": "0"},
        "needs": ["/opt/kandinsky6-lite/model_index.json"],
    },
}

# k6 内部令牌在 SERVICES 定义后注入（持久化，BFF 重启后仍可复用已驻留实例）
SERVICES["k6"]["env"]["K6_TOKEN"] = K6_TOKEN
for _k6x in ("k6b", "k6c", "k6d"):
    SERVICES[_k6x]["env"]["K6_TOKEN"] = K6_TOKEN

def _model_ready(model_key):
    """模型是否可用：服务已接入且权重文件存在"""
    spec = MODELS.get(model_key)
    if not spec:
        return False
    if spec.get("comfy_only"):
        return all(os.path.exists(p) for p in spec.get("needs", []))
    svc = SERVICES.get(spec["svc"], {})
    if svc.get("pending") or not (svc.get("app") or svc.get("cmd")):
        return False
    return all(os.path.exists(p) for p in svc.get("needs", []))


MODELS = {
    "h3": {"name": "h3", "svc": "h3", "label": "MiniMax H3-Image",
           "size": (1024, 1024), "max_size": 2048, "warm": (768, 768),
           "note": "sd.cpp GGUF UD-Q6，6步，中文文字最强",
           "gpus": "GPU2+GPU3 · DiT@2 编码器@3"},
    "h3t": {"name": "h3t", "svc": "h3t", "label": "MiniMax H3-Image (Tela)",
            "size": (1024, 1024), "max_size": 2048, "warm": (1024, 1024),
            "note": "Tela INT4 W4A8，单卡，速度/显存优化；用于与 h3 对比",
            "gpus": "GPU1 · 单卡", "direct_only": True},
    "h3v": {"name": "h3v", "svc": "h3v", "label": "MiniMax H3 Video (Tela)",
            "size": (736, 1024), "max_size": 2048, "warm": (736, 1024),
            "note": "Tela FL2VA INT4，文生视频 + 32kHz 音频",
            "gpus": "GPU0 · 单卡", "hidden": True, "direct_only": True},
    "h3ray": {"name": "h3ray", "svc": "h3ray", "label": "MiniMax H3 Video (Raylight)",
              "size": (768, 1024), "max_size": 2048, "warm": (768, 1024),
              "note": "Raylight 双卡 USP，ComfyUI 后端",
              "gpus": "GPU0+GPU1", "hidden": True, "direct_only": True},
    "k6": {"name": "k6", "svc": "k6", "label": "Kandinsky 6 Lite",
           "size": (480, 864), "max_size": 1024, "warm": (480, 864),
           "note": "Kandinsky 6.0 Lite 3B（MIT），10 步蒸馏，5 秒 + 44kHz 音频",
           "gpus": "GPU1 · 单卡", "hidden": True, "direct_only": True},
    "qwen": {"name": "qwen", "svc": "qwen", "label": "Qwen-Image-2.1-Turbo",
             "size": (1024, 1024), "max_size": 2048, "warm": (640, 640),
             "note": "Elo1047，8步，中文排版强",
             "gpus": "GPU2+GPU3 · DiT@2 编码器@3"},
    "zimage": {"name": "zimage", "svc": "zimage", "label": "Z-Image-Turbo",
               "size": (1024, 1024), "max_size": 2048, "warm": (640, 640),
               "note": "6B 极速模型，8步",
               "gpus": "GPU2 · 单卡全驻留"},
    "moss": {"name": "moss", "svc": "moss", "label": "MOSS-Image-SFT",
             "size": (1024, 1024), "max_size": 2048, "warm": (640, 640),
             "note": "布局/海报专精，25步",
             "gpus": "GPU2+GPU3 · 编码器@2 DiT@3"},
    "flux2klein": {
        "name": "flux2klein", "svc": "comfy", "label": "FLUX.2 Klein 4B",
        "size": (1024, 1024), "max_size": 2048, "warm": (1024, 1024),
        "note": "4 步蒸馏，速度最快，英文/写实强",
        "gpus": "ComfyUI · GPU0/1",
        "comfy_only": True,
        "needs": [
            "/opt/ComfyUI/models/diffusion_models/flux-2-klein-4b-fp8.safetensors",
            "/opt/ComfyUI/models/text_encoders/qwen_3_4b.safetensors",
            "/opt/ComfyUI/models/vae/flux2-vae.safetensors",
        ],
    },
    "nemotron": {
        "name": "nemotron", "svc": "comfy", "label": "Nemotron-30B-A3B",
        "size": (1024, 1024), "max_size": 2048, "warm": (1024, 1024),
        "note": "自回归 30B/3B W4A8，写实/长提示词强",
        "gpus": "ComfyUI · GPU0/1",
        "comfy_only": True,
        "needs": [
            "/opt/ComfyUI/models/diffusion_models/nemotron-image/"
            "nemotron_labs_image_30b_a3b_w4a8.safetensors",
            "/opt/ComfyUI/models/vae/nemotron-image/"
            "nemotron_labs_image_tokenizer_bf16.safetensors",
            "/opt/ComfyUI/models/text_encoders/qwen_3_4b.safetensors",
        ],
    },
}


# 恢复上次驻留模型（BFF 重启后 auto 仍可用）
try:
    _state["loaded"] = _load_state()
    if _state["loaded"]:
        logger.info(f"恢复驻留模型状态: {_state['loaded']}")
except Exception:
    pass


# ==================== 工具函数 ====================
_schema_lock = threading.Lock()
_schema_ready = False


def _pg_enabled():
    """是否使用 openGauss；配置了 PG 但驱动不可用时拒绝回退（fail-closed）。"""
    configured = bool(os.environ.get("IMAGEHUB_PG_DSN") or os.environ.get("IMAGEHUB_PG_HOST"))
    if not configured:
        return False
    if pgdb is None:
        raise RuntimeError("已配置 IMAGEHUB_PG_*，但 psycopg2/pgdb 不可用；拒绝回退 SQLite")
    return True


def _ensure_schema():
    """建表、WAL、迁移、索引、启动中断标记，只执行一次。"""
    global _schema_ready
    if _schema_ready:
        return
    if _pg_enabled():
        pgdb.ensure_schema()
        _schema_ready = True
        return
    with _schema_lock:
        if _schema_ready:
            return
        conn = sqlite3.connect(DB_PATH, timeout=5)
        try:
            conn.execute("""CREATE TABLE IF NOT EXISTS jobs(
                id TEXT PRIMARY KEY, prompt TEXT, models TEXT, created REAL,
                results TEXT)""")
            conn.execute("""CREATE TABLE IF NOT EXISTS users(
                id TEXT PRIMARY KEY, username TEXT, display_name TEXT,
                is_admin INTEGER DEFAULT 0, source TEXT DEFAULT 'yz',
                synced_at REAL, updated_at REAL)""")
            conn.execute("""CREATE TABLE IF NOT EXISTS api_keys(
                id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT, key_hash TEXT UNIQUE,
                role TEXT DEFAULT 'user', enabled INTEGER DEFAULT 1,
                created REAL, last_used REAL, quota_json TEXT)""")
            conn.execute("""CREATE TABLE IF NOT EXISTS audit(
                id INTEGER PRIMARY KEY AUTOINCREMENT, actor TEXT, action TEXT,
                detail TEXT, created REAL)""")
            conn.execute("""CREATE TABLE IF NOT EXISTS presets(
                id INTEGER PRIMARY KEY AUTOINCREMENT, kind TEXT, value TEXT, created REAL,
                UNIQUE(kind, value))""")
            conn.execute("""CREATE TABLE IF NOT EXISTS projects(
                id TEXT PRIMARY KEY, name TEXT, owner TEXT, created REAL)""")
            conn.execute("""CREATE TABLE IF NOT EXISTS assets(
                id TEXT PRIMARY KEY, project_id TEXT, kind TEXT, path TEXT,
                meta TEXT, created REAL)""")
            conn.execute("""CREATE TABLE IF NOT EXISTS tts_audio(
                id TEXT PRIMARY KEY, created REAL NOT NULL, variant TEXT, text TEXT,
                language TEXT, speaker TEXT, instruct TEXT, file TEXT,
                duration REAL, elapsed REAL, size INTEGER,
                status TEXT DEFAULT 'ok', error TEXT)""")
            conn.execute("""CREATE TABLE IF NOT EXISTS asr_results(
                id TEXT PRIMARY KEY, created REAL NOT NULL, model TEXT,
                language TEXT, text TEXT, chars INTEGER,
                duration REAL, elapsed REAL, rtf REAL, owner TEXT)""")
            conn.execute("""CREATE INDEX IF NOT EXISTS idx_asr_results_created
                ON asr_results(created DESC)""")
            try:
                conn.execute("ALTER TABLE asr_results ADD COLUMN owner TEXT")
                conn.commit()
            except Exception:
                pass
            # owner 索引必须放在 ALTER 之后：旧库建表时没有 owner 列
            try:
                conn.execute("""CREATE INDEX IF NOT EXISTS idx_asr_results_owner
                    ON asr_results(owner, created DESC)""")
            except Exception:
                logger.warning("ASR owner 索引创建失败", exc_info=True)
            conn.execute("PRAGMA journal_mode=WAL")
            try:
                conn.execute("ALTER TABLE jobs ADD COLUMN status TEXT DEFAULT 'done'")
                conn.commit()
            except Exception:
                pass
            try:
                conn.execute("ALTER TABLE api_keys ADD COLUMN key_plain TEXT")
                conn.commit()
            except Exception:
                pass
            try:
                conn.execute("ALTER TABLE jobs ADD COLUMN project TEXT")
                conn.commit()
            except Exception:
                pass
            # 语音记录：所属模型 / 生成批次（同批多音色为一组）/ 音色标签
            for _col, _typ in (("model", "TEXT"), ("grp", "TEXT"), ("voice", "TEXT")):
                try:
                    conn.execute(f"ALTER TABLE tts_audio ADD COLUMN {_col} {_typ}")
                    conn.commit()
                except Exception:
                    pass
            conn.execute("CREATE INDEX IF NOT EXISTS idx_jobs_created ON jobs(created DESC)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_jobs_project_created "
                         "ON jobs(project, created DESC)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_tts_audio_created "
                         "ON tts_audio(created DESC)")
            conn.execute("UPDATE jobs SET status='interrupted' "
                         "WHERE status IN ('running','queued')")
            conn.commit()
        finally:
            conn.close()
        _schema_ready = True


def db(readonly=False):
    if _pg_enabled():
        pgdb.ensure_schema()
        return pgdb.connect(readonly=readonly)
    _ensure_schema()
    if readonly:
        conn = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True, timeout=5)
    else:
        conn = sqlite3.connect(DB_PATH, timeout=5)
    conn.execute("PRAGMA busy_timeout=5000")
    return conn


# ==================== 缩略图 ====================
_thumb_locks = {}
_thumb_locks_guard = threading.Lock()
_thumb_q = queue.Queue(maxsize=2000)
_thumb_workers_started = False
_thumb_workers_lock = threading.Lock()


def _thumb_path(filename, w):
    name = os.path.basename(filename)
    w = max(64, min(int(w), 1024))
    return os.path.join(THUMB_DIR, f"{os.path.splitext(name)[0]}_{w}.jpg")


def _find_source(filename):
    name = os.path.basename(filename)
    for d in [OUTPUT_DIR] + LEGACY_DIRS:
        p = os.path.join(d, name)
        if os.path.isfile(p):
            return p
    return None


def _thumb_lock(out):
    with _thumb_locks_guard:
        return _thumb_locks.setdefault(out, threading.Lock())


def _ensure_thumb(filename, w):
    from PIL import Image
    w = max(64, min(int(w), 1024))
    name = os.path.basename(filename)
    out = _thumb_path(name, w)
    if os.path.isfile(out):
        return out
    with _thumb_lock(out):
        if os.path.isfile(out):
            return out
        src = _find_source(name)
        if not src:
            return None
        im = Image.open(src).convert("RGB")
        im.thumbnail((w, w * 8))
        fd, tmp = tempfile.mkstemp(prefix=".thumb_", suffix=".jpg", dir=THUMB_DIR)
        os.close(fd)
        try:
            im.save(tmp, "JPEG", quality=82)
            os.replace(tmp, out)
        except Exception:
            try:
                os.remove(tmp)
            except OSError:
                pass
            raise
    return out


def _thumb_worker():
    while True:
        image, w = _thumb_q.get()
        try:
            _ensure_thumb(image, w)
        except Exception as e:
            logger.warning(f"缩略图预生成失败 {image} w={w}: {e}")
        finally:
            _thumb_q.task_done()


def _start_thumb_workers():
    global _thumb_workers_started
    with _thumb_workers_lock:
        if _thumb_workers_started:
            return
        _thumb_workers_started = True
        for _ in range(2):
            threading.Thread(target=_thumb_worker, daemon=True,
                             name="thumb-worker").start()


def _prewarm_thumbs(results):
    _start_thumb_workers()
    for r in results or []:
        if not isinstance(r, dict) or r.get("status") != "ok":
            continue
        image = r.get("image")
        if not image:
            continue
        for w in (160, 480, 1024):
            try:
                _thumb_q.put_nowait((image, w))
            except queue.Full:
                logger.warning("缩略图预生成队列已满，跳过剩余任务")
                return


def _prewarm_history_thumbs(limit=200):
    try:
        conn = db(readonly=True)
        rows = conn.execute("SELECT results FROM jobs ORDER BY created DESC LIMIT ?",
                            (limit,)).fetchall()
        conn.close()
    except Exception as e:
        logger.warning(f"读取历史缩略图回填失败: {e}")
        return
    for (raw,) in rows:
        try:
            results = json.loads(raw or "[]")
        except Exception:
            continue
        _prewarm_thumbs(results)


def http_post(url, payload, timeout=1800, headers=None):
    h = {"Content-Type": "application/json"}
    if headers:
        h.update(headers)
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                 headers=h)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def svc_alive(svc_key, timeout=3):
    svc = SERVICES.get(svc_key)
    if not svc or svc.get("pending"):
        return False
    try:
        hp = svc.get("health_path", "/health")
        with urllib.request.urlopen(f"http://127.0.0.1:{svc['port']}{hp}", timeout=timeout) as r:
            if r.status != 200:
                return False
            if svc.get("api") == "tela":
                try:
                    d = json.loads(r.read())
                except Exception:
                    return False
                return bool(d.get("ok") and d.get("ready"))
            return True
    except Exception:
        return False


def _pidfile(svc_key):
    return os.path.join(RUN_DIR, f"{svc_key}.pid")


def _read_pid(svc_key):
    try:
        with open(_pidfile(svc_key)) as f:
            return int(f.read().strip())
    except Exception:
        return None


def _pid_on_port(port):
    """兜底：找出监听指定端口的进程（处理非本进程启动的旧服务）"""
    try:
        ss = ("/usr/sbin/ss" if os.path.exists("/usr/sbin/ss")
              else (shutil.which("ss") or "/usr/bin/ss"))
        out = subprocess.run([ss, "-lptnH", f"sport = :{port}"],
                             capture_output=True, text=True, timeout=5).stdout
        m = re.search(r"pid=(\d+)", out)
        return int(m.group(1)) if m else None
    except Exception:
        return None


def _tts_url(path, port=None):
    return f"http://127.0.0.1:{port or TTS_WORKERS[0]['port']}{path}"


def _tts_json(path, timeout=5, port=None):
    """GET TTS 服务 JSON；不可达返回 None。"""
    try:
        with urllib.request.urlopen(_tts_url(path, port), timeout=timeout) as r:
            return json.loads(r.read())
    except Exception:
        return None


def _tts_call(method, path, body=None, data=None, content_type=None,
              timeout=600, port=None):
    """调用 TTS 服务，返回 (status, bytes, content_type)；不抛网络异常。"""
    headers = {}
    if body is not None:
        data = json.dumps(body).encode()
        headers["Content-Type"] = "application/json"
    elif content_type:
        headers["Content-Type"] = content_type
    req = urllib.request.Request(_tts_url(path, port), data=data, headers=headers,
                                 method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read(), r.headers.get("content-type", "")
    except urllib.error.HTTPError as e:
        return e.code, e.read(), e.headers.get("content-type", "application/json")
    except Exception as e:
        return 503, json.dumps({"detail": f"TTS 服务不可用: {e}"}).encode(), "application/json"


def _tts_detail(body):
    try:
        return json.loads(body).get("detail") or body.decode(errors="replace")[:200]
    except Exception:
        return body.decode(errors="replace")[:200]


def _tts_worker(port):
    return _tts["workers"].setdefault(
        port, {"proc": None, "state": "stopped", "error": None})


def _asr_gateway_unload():
    """释放 ASR；ASR 有活动任务时返回 409，不强行卸载。

    图像/TTS 入口每次都会调用本函数；ASR 明确空闲（无 loaded/running）时
    直接跳过，避免网关日志里“不停的卸载”。状态查不到时仍按原逻辑调用。
    """
    try:
        with urllib.request.urlopen(ASR_GATEWAY_URL + "/api/models",
                                    timeout=5) as r:
            models = (json.loads(r.read().decode("utf-8"))
                      .get("models") or {})
        if models and not any(
                int(m.get("running") or 0) or int(m.get("loaded") or 0)
                for m in models.values() if isinstance(m, dict)):
            return True
    except Exception:
        pass
    try:
        rq = urllib.request.Request(
            ASR_GATEWAY_URL + "/api/unload",
            data=json.dumps({}).encode(), method="POST",
            headers={"Content-Type": "application/json",
                     "X-Api-Key": ASR_GATEWAY_KEY})
        with urllib.request.urlopen(rq, timeout=60) as r:
            r.read()
        return True
    except urllib.error.HTTPError as e:
        return False
    except Exception:
        return False


def _asr_active_inc():
    global _asr_active
    with _cond:
        _asr_active += 1
        _cond.notify_all()


def _asr_active_dec():
    global _asr_active
    with _cond:
        _asr_active = max(0, _asr_active - 1)
        _cond.notify_all()


def _wait_asr_idle(timeout):
    deadline = time.time() + timeout
    with _cond:
        while _asr_active > 0:
            left = deadline - time.time()
            if left <= 0:
                return False
            _cond.wait(min(left, 2))
    return True


def _asr_release_for_image(timeout=900):
    """图像加载前释放 ASR；等 ASR 在途任务完成后卸载，不 kill。"""
    deadline = time.time() + timeout
    while True:
        left = deadline - time.time()
        if left <= 0 or not _wait_asr_idle(left):
            raise HTTPException(504, "等待 ASR 任务结束超时，暂时无法加载图像模型")
        left = deadline - time.time()
        if left <= 0 or not _arbiter_acquire(left):
            raise HTTPException(504, "等待 ASR 资源排队超时")
        unloaded = False
        try:
            # 拿到票后复核，防止等待期间又有 ASR 请求进入
            with _cond:
                if _asr_active > 0:
                    continue
            try:
                with urllib.request.urlopen(
                        ASR_GATEWAY_URL + "/api/models", timeout=10) as r:
                    models = (json.loads(r.read().decode("utf-8"))
                              .get("models") or {})
            except Exception:
                return
            if not any(int(v.get("loaded") or 0) for v in models.values()):
                return
            unloaded = _asr_gateway_unload()
        finally:
            _arbiter_release()
        if unloaded:
            # 网关返回成功不代表显存已释放：等 loaded 全部归零再让图像加载，
            # 否则会出现「ASR 已卸载但 GPU 还被 worker 占着」导致图像 OOM。
            wait_until = time.time() + 60
            while time.time() < wait_until:
                try:
                    with urllib.request.urlopen(
                            ASR_GATEWAY_URL + "/api/models", timeout=10) as r:
                        models = (json.loads(r.read().decode("utf-8"))
                                  .get("models") or {})
                    if not any(int(v.get("loaded") or 0)
                               for v in models.values()):
                        break
                except Exception:
                    break
                time.sleep(2)
            time.sleep(2)   # 给 CUDA 分配器留一点释放时间
            return
        if time.time() >= deadline:
            raise HTTPException(504, "ASR 仍在卸载，请稍后重试")
        time.sleep(2)


def _image_release_for_asr():
    """ASR 加载前停图像后端；调用方已确认图像空闲。"""
    for k in SERVICES:
        try:
            stop_service(k)
        except Exception:
            pass
    try:
        _stop_comfy()
    except Exception:
        pass
    with _cond:
        _state["loaded"] = None
        _state["comfy_loaded"] = None
    _save_state(None)


@contextlib.contextmanager
def _asr_resource_session(timeout=900):
    """ASR 资源窗口：拿票→停图像→放票→标记 ASR active；不长时间占票。

    ASR 已经 active 时直接复用窗口：并发请求无需再次等待图像空闲/停图像，
    否则每条请求都重复释放后端，既慢又让并发请求看起来串行。
    """
    global _asr_active
    with _cond:
        if _asr_active > 0:
            _asr_active += 1
            _cond.notify_all()
            reuse = True
        else:
            reuse = False
    if reuse:
        try:
            yield
        finally:
            _asr_active_dec()
        return
    deadline = time.time() + timeout
    while True:
        left = deadline - time.time()
        if left <= 0 or not _wait_image_idle(left):
            raise HTTPException(504, "等待图像任务结束超时，暂时无法加载 ASR 模型")
        left = deadline - time.time()
        if left <= 0 or not _arbiter_acquire(left):
            raise HTTPException(504, "等待 ASR 资源排队超时")
        acquired = True
        try:
            if _image_busy():
                continue
            with _cond:
                already = _asr_active > 0
            if not already:
                _image_release_for_asr()
            _asr_active_inc()
            _arbiter_release()
            acquired = False
            break
        finally:
            if acquired:
                _arbiter_release()
    try:
        yield
    finally:
        _asr_active_dec()


def _tts_start(timeout=300):
    """启动 2 个 TTS worker（GPU0/1），每个都加载三个模型。"""
    with _tts_lock:
        # 1) 先看现有 worker
        all_ready = True
        for w in TTS_WORKERS:
            st = _tts_worker(w["port"])
            health = _tts_json("/health", timeout=2, port=w["port"])
            if health and health.get("state") == "ready":
                st["state"] = "ready"
                st["error"] = None
                continue
            if health and health.get("state") == "error":
                st["state"] = "error"
                st["error"] = health.get("error") or "TTS 加载失败"
                _tts["state"] = "error"
                _tts["error"] = st["error"]
                _tts_stop(reset_error=False)
                return False
            all_ready = False
        if all_ready:
            _tts["state"] = "ready"
            _tts["error"] = None
            return True

        # 只有确实要启动 worker 时才释放 ASR
        _asr_gateway_unload()
        if not os.path.exists(TTS_PY):
            _tts["state"] = "error"
            _tts["error"] = f"TTS Python 不存在: {TTS_PY}"
            return False
        for path in TTS_MODELS.values():
            if not os.path.isdir(path):
                _tts["state"] = "error"
                _tts["error"] = f"模型目录不存在: {path}"
                return False

        # 2) 启动缺失的 worker
        for w in TTS_WORKERS:
            st = _tts_worker(w["port"])
            proc = st.get("proc")
            if proc and proc.poll() is None:
                continue
            env = os.environ.copy()
            env.update({
                "CUDA_VISIBLE_DEVICES": str(w["gpu"]),
                "PYTHONPATH": BASE_DIR,
                "HF_HUB_OFFLINE": "1",
                "TTS_BATCH_ROOT": TTS_BATCH_ROOT,
                "TTS_ASSET_ROOT": TTS_OUT_DIR,
            })
            cmd = [TTS_PY, "-m", "tts_service.app", "--host", "127.0.0.1",
                   "--port", str(w["port"]),
                   "--custom", TTS_MODELS["custom"],
                   "--design", TTS_MODELS["design"],
                   "--clone", TTS_MODELS["clone"],
                   "--devices", "cuda:0,cuda:0,cuda:0"]
            log_path = os.environ.get(
                "IMAGEHUB_TTS_LOG", f"/var/log/imagehub_tts_{w['port']}.log")
            try:
                log = open(log_path, "ab")
            except OSError:
                log = open(os.path.join(
                    RUN_DIR, f"imagehub_tts_{w['port']}.log"), "ab")
            try:
                proc = subprocess.Popen(
                    cmd, cwd=BASE_DIR, env=env, stdout=log,
                    stderr=subprocess.STDOUT, start_new_session=True)
            except Exception as e:  # noqa: BLE001
                _tts["state"] = "error"
                _tts["error"] = f"TTS worker {w['port']} 启动失败: {e}"
                _tts_stop(reset_error=False)
                return False
            finally:
                log.close()
            st["proc"] = proc
            st["state"] = "loading"
            st["error"] = None

        _tts["proc"] = _tts_worker(TTS_WORKERS[0]["port"]).get("proc")
        _tts["state"] = "loading"
        _tts["error"] = None

        # 3) 等所有 worker 就绪
        t0 = time.time()
        while time.time() - t0 < timeout:
            states = []
            for w in TTS_WORKERS:
                st = _tts_worker(w["port"])
                health = _tts_json("/health", timeout=2, port=w["port"])
                if health and health.get("state") == "ready":
                    st["state"] = "ready"
                    st["error"] = None
                elif health and health.get("state") == "error":
                    st["state"] = "error"
                    st["error"] = health.get("error") or "TTS 加载失败"
                else:
                    proc = st.get("proc")
                    if proc is not None and proc.poll() is not None:
                        st["state"] = "error"
                        st["error"] = f"TTS worker {w['port']} 退出（code={proc.returncode}）"
                states.append(st["state"])
            if all(s == "ready" for s in states):
                _tts["state"] = "ready"
                _tts["error"] = None
                return True
            if any(s == "error" for s in states):
                bad = next(_tts_worker(w["port"]) for w in TTS_WORKERS
                           if _tts_worker(w["port"])["state"] == "error")
                _tts["state"] = "error"
                _tts["error"] = bad.get("error") or "TTS 加载失败"
                _tts_stop(reset_error=False)
                return False
            time.sleep(2)
        _tts["state"] = "error"
        _tts["error"] = "TTS 加载超时"
        _tts_stop(reset_error=False)
        return False


def _tts_stop(timeout=60, reset_error=True):
    """停止所有 TTS worker，并清理仍占用端口的残留进程。"""
    with _tts_lock:
        procs = []
        for w in TTS_WORKERS:
            st = _tts_worker(w["port"])
            proc = st.get("proc")
            if proc and proc.poll() is None:
                proc.terminate()
                procs.append(proc)
            st["proc"] = None
            st["state"] = "stopped"
        for proc in procs:
            try:
                proc.wait(timeout)
            except subprocess.TimeoutExpired:
                proc.kill()
                try:
                    proc.wait(10)
                except subprocess.TimeoutExpired:
                    pass
        for w in TTS_WORKERS:
            pid = _pid_on_port(w["port"])
            if pid:
                try:
                    os.kill(pid, signal.SIGTERM)
                except Exception:
                    pass
                t0 = time.time()
                while time.time() - t0 < timeout and _pid_on_port(w["port"]):
                    time.sleep(1)
                pid = _pid_on_port(w["port"])
                if pid:
                    try:
                        os.kill(pid, signal.SIGKILL)
                    except Exception:
                        pass
        _tts["proc"] = None
        _tts["state"] = "stopped"
        if reset_error:
            _tts["error"] = None


def _tts_config_busy():
    if (_tts.get("active", 0) > 0 or _tts.get("pending", 0) > 0
            or _tts.get("state") == "loading"):
        return True
    try:
        if _sched is not None:
            t = _sched.snapshot().get("targets", {}).get("tts", {})
            if t.get("active") or t.get("waiting"):
                return True
    except Exception:
        pass
    return False


def _apply_tts_worker_specs(specs):
    """应用新的 TTS GPU/worker 配置；旧 worker 先停，空闲时自动释放。"""
    if specs == TTS_WORKERS:
        return False
    if _tts_config_busy():
        raise HTTPException(409, "TTS 正在加载/生成，请先释放 TTS 再修改 GPU 配置")
    if _tts.get("state") != "stopped" or any(
            _tts_worker(w["port"]).get("proc") for w in TTS_WORKERS):
        _tts_stop()
    TTS_WORKERS[:] = specs
    with _tts_lock:
        _tts["workers"] = {
            w["port"]: {"proc": None, "state": "stopped", "error": None}
            for w in specs
        }
        _tts["proc"] = None
        _tts["state"] = "stopped"
        _tts["active"] = 0
        _tts["pending"] = 0
        _tts["error"] = None
    logger.info(f"TTS 配置更新: {TTS_WORKERS}")
    return True


def _tts_adopt():
    """BFF 重启后接管仍在运行的 TTS worker。"""
    for w in TTS_WORKERS:
        health = _tts_json("/health", timeout=2, port=w["port"])
        st = _tts_worker(w["port"])
        if health and health.get("ok"):
            st["state"] = "ready"
            st["error"] = None
        elif health:
            st["state"] = health.get("state", "error")
            st["error"] = health.get("error")
    states = [_tts_worker(w["port"])["state"] for w in TTS_WORKERS]
    if all(s == "ready" for s in states):
        _tts["state"] = "ready"
        _tts["error"] = None
    elif any(s == "error" for s in states):
        _tts["state"] = "error"
        _tts["error"] = next((_tts_worker(w["port"]).get("error")
                              for w in TTS_WORKERS
                              if _tts_worker(w["port"])["state"] == "error"), None)
    elif any(s == "loading" for s in states):
        _tts["state"] = "loading"


def _wav_duration_bytes(data):
    try:
        with wave.open(io.BytesIO(data), "rb") as w:
            return round(w.getnframes() / float(w.getframerate()), 2)
    except Exception:
        return 0.0


def _tts_save_result(variant, text, language, speaker, instruct, data, elapsed,
                     model="qwen3-tts", grp=None, voice=""):
    """把合成结果写入 TTS 专用语音库（不写 jobs、不进图库）。"""
    name = f"tts_{uuid.uuid4().hex}.wav"
    path = os.path.join(TTS_OUT_DIR, name)
    os.makedirs(TTS_OUT_DIR, exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)
    jid = uuid.uuid4().hex
    conn = db()
    try:
        conn.execute(
            "INSERT INTO tts_audio(id,created,variant,text,language,speaker,instruct,"
            "file,duration,elapsed,size,status,model,grp,voice) "
            "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (jid, time.time(), variant, text, language or "", speaker or "",
             instruct or "", name, _wav_duration_bytes(data),
             round(elapsed, 1), len(data), "ok", model or "qwen3-tts",
             grp or None, voice or ""))
        conn.commit()
    finally:
        conn.close()
    return jid, name


def _tts_history_audio(filename):
    name = os.path.basename(filename or "")
    if not name or name != filename:
        return None
    path = os.path.join(TTS_OUT_DIR, name)
    return path if os.path.isfile(path) else None


_MULTIPART_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")
_MULTIPART_ALLOWED_TYPES = {
    "audio/wav", "audio/x-wav", "audio/wave", "audio/mpeg", "audio/mp3",
    "audio/mp4", "audio/x-m4a", "audio/aac", "audio/flac", "audio/x-flac",
    "audio/ogg", "audio/opus", "audio/webm", "audio/amr", "audio/x-ms-wma",
    "application/octet-stream",
}


def _safe_multipart_filename(name):
    """只保留基础名与安全字符，阻止 CRLF/引号注入与路径穿越。"""
    base = os.path.basename((name or "").replace("\\", "/"))
    base = base.replace("\r", "").replace("\n", "").replace('"', "")
    base = _MULTIPART_FILENAME_RE.sub("_", base).strip("._")
    return (base or "file")[:120]


def _safe_multipart_ctype(ctype):
    c = (ctype or "").split(";")[0].strip().lower()
    return c if c in _MULTIPART_ALLOWED_TYPES else "application/octet-stream"


def _multipart_encode(fields, files):
    """构造 multipart/form-data，避免给 BFF 增加新依赖。"""
    boundary = "----imagehub" + uuid.uuid4().hex
    out = []
    for key, value in fields.items():
        out.append((f"--{boundary}\r\nContent-Disposition: form-data; "
                    f"name=\"{key}\"\r\n\r\n{value}\r\n").encode())
    for key, (filename, data, ctype) in files.items():
        out.append((f"--{boundary}\r\nContent-Disposition: form-data; "
                    f"name=\"{key}\"; filename=\"{_safe_multipart_filename(filename)}\"\r\n"
                    f"Content-Type: {_safe_multipart_ctype(ctype)}\r\n\r\n").encode())
        out.append(data + b"\r\n")
    out.append(f"--{boundary}--\r\n".encode())
    return b"".join(out), f"multipart/form-data; boundary={boundary}"


# ==================== GPU 资源仲裁（图像 ↔ TTS 互斥） ====================
def _arbiter_acquire(timeout: float = 600):
    """FIFO 票号：所有后端切换按到达顺序串行，避免图像/TTS 同时抢显存。"""
    ev = threading.Event()
    with _arbiter_lock:
        _arbiter_q.append(ev)
        if _arbiter_q[0] is ev:
            ev.set()
    if ev.wait(timeout):
        return True
    with _arbiter_lock:
        if ev in _arbiter_q:
            was_head = _arbiter_q[0] is ev
            _arbiter_q.remove(ev)
            if was_head and _arbiter_q:
                _arbiter_q[0].set()
    return False


def _arbiter_release():
    with _arbiter_lock:
        if _arbiter_q:
            _arbiter_q.popleft()
        if _arbiter_q:
            _arbiter_q[0].set()


def _image_busy():
    """图像侧是否有正在运行或即将运行的请求（不含“已加载但空闲”）。"""
    with _cond:
        if (_state.get("active", 0) or _state.get("switching")
                or _state.get("image_pending", 0)):
            return True
    with _lock:
        running_job = any(j.get("status") == "running" for j in _jobs.values())
    with _dq["lock"]:
        dq = bool(_dq.get("running") or _dq.get("queue"))
    return bool(running_job or dq or _comfy_lock.locked())


def _wait_image_idle(timeout):
    deadline = time.time() + timeout
    while _image_busy():
        left = deadline - time.time()
        if left <= 0:
            return False
        with _cond:
            _cond.wait(min(left, 2))
    return True


def _tts_all_ready():
    for w in TTS_WORKERS:
        h = _tts_json("/health", timeout=2, port=w["port"])
        if not (h and h.get("state") == "ready"):
            return False
    return True


def _tts_pick_worker(lane=None):
    """选一个 TTS worker：lane 指定优先，否则轮询。"""
    ports = [w["port"] for w in TTS_WORKERS]
    try:
        lane = int(lane) if lane is not None else None
    except (TypeError, ValueError):
        lane = None
    if lane is not None and 0 <= lane < len(ports):
        return ports[lane]
    with _tts_rr_lock:
        port = ports[_tts_rr["i"] % len(ports)]
        _tts_rr["i"] += 1
    return port


def _tts_lora_meta(adapter_id):
    """读取 Qwen3-TTS LoRA adapter 元数据；拒绝路径穿越。"""
    aid = (adapter_id or "").strip()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", aid):
        raise HTTPException(400, "adapter_id 非法")
    root = TTS_LORA_DIR
    d = os.path.realpath(os.path.join(root, aid))
    if not d.startswith(root + os.sep) or not os.path.isdir(d):
        raise HTTPException(404, f"adapter 不存在: {aid}")
    for name in ("adapter_model.safetensors", "adapter_config.json",
                 "speaker_embedding.safetensors"):
        if not os.path.isfile(os.path.join(d, name)):
            raise HTTPException(400, f"adapter 缺少 {name}")
    try:
        with open(os.path.join(d, "meta.json"), encoding="utf-8") as f:
            meta = json.load(f)
    except Exception:
        raise HTTPException(500, f"adapter 元数据损坏: {aid}")
    if (meta.get("base") or "") != "qwen3-tts":
        raise HTTPException(400, "adapter 不是 Qwen3-TTS")
    speaker = str(meta.get("speaker") or "speaker")[:64]
    try:
        speaker_id = int(meta.get("speaker_id", 3000))
        scale = float(meta.get("lora_scale", 0.3))
    except (TypeError, ValueError):
        raise HTTPException(500, f"adapter 元数据无效: {aid}")
    wrap = meta.get("wrap") if meta.get("wrap") in ("talker", "model") else "talker"
    return {"adapter_id": aid, "dir": d, "speaker": speaker,
            "speaker_id": speaker_id, "scale": max(0.05, min(1.0, scale)),
            "wrap": wrap}


def _tts_begin_request(timeout=600):
    """TTS 请求入口：确保 TTS 已加载；必要时等图像任务结束并停掉图像后端。

    等图像空闲时**不持有仲裁票**，否则多模型对比的下一张图会拿不到票而死锁。
    """
    if not _settings.get("tts_enabled", True):
        raise HTTPException(403, "TTS 已禁用（设置页「启用模型」可开启）")
    deadline = time.time() + timeout
    while True:
        left = deadline - time.time()
        if left <= 0 or not _wait_asr_idle(left):
            _tts["state"] = "error"
            _tts["error"] = "等待 ASR 任务结束超时"
            return False
        left = deadline - time.time()
        if left <= 0 or not _wait_image_idle(left):
            _tts["state"] = "error"
            _tts["error"] = "等待图像任务结束超时"
            return False
        left = deadline - time.time()
        if left <= 0 or not _arbiter_acquire(left):
            _tts["state"] = "error"
            _tts["error"] = "等待 TTS 切换排队超时"
            return False
        try:
            if _tts_all_ready():
                with _cond:
                    _tts["state"] = "ready"
                    _tts["active"] += 1
                return True
            if _image_busy():
                continue
            for k in SERVICES:
                try:
                    stop_service(k)
                except Exception:
                    pass
            try:
                _stop_comfy()
            except Exception:
                pass
            with _cond:
                _state["loaded"] = None
                _state["comfy_loaded"] = None
            _save_state(None)
            if not _tts_start(timeout=300):
                return False
            with _cond:
                _tts["active"] += 1
            return True
        finally:
            _arbiter_release()


def _tts_end_request():
    with _cond:
        _tts["active"] = max(0, _tts["active"] - 1)
        _cond.notify_all()


def _gateway_idle(timeout=10):
    """tts_multi 网关是否没有在途任务。

    - 队列不可达 → 空闲（此时卸载同样无法送达，不会造成破坏；避免图像被依赖故障拖垮）
    - active=0 → 空闲
    - 队列已确认 active>0 但健康接口异常 → 忙（fail-closed，无法确认是否真在生成）
    - 有「新鲜」的 loading（worker 启动中，<600s）→ 忙
    - 有存活 worker 且 active>0 → 真的在生成 → 忙
    - active>0 但 worker 全未加载且无 loading → 只是「等图像」的排队，视为空闲
    """
    gw = os.environ.get("TTS_GATEWAY_URL", "http://127.0.0.1:5576")
    key = os.environ.get("TTS_GATEWAY_KEY", "")
    # ① 队列探测：仅「连接被拒/重置/DNS 失败」按空闲（依赖服务未运行或重启中，
    # 此时卸载同样送不达）；超时、HTTP 错误、解析失败属不可判定，按忙处理。
    try:
        rq = urllib.request.Request(f"{gw}/api/queue", headers={"X-Api-Key": key})
        with urllib.request.urlopen(rq, timeout=timeout) as r:
            d = json.loads(r.read())
    except Exception as e:
        reason = getattr(e, "reason", e)
        if isinstance(reason, (ConnectionRefusedError, ConnectionResetError,
                               socket.gaierror)):
            logger.warning(f"网关队列连接失败（服务未运行/重启中），按空闲处理: {e}")
            return True
        logger.warning(f"网关队列探测异常（超时/HTTP/解析），按忙处理: {e}")
        return False
    active = sum(int(t.get("active") or 0)
                 for t in d.get("targets", {}).values())
    if active == 0:
        return True
    # ② 健康探测：queue 已确认有 active，这里失败无法判断，按忙处理
    try:
        rq2 = urllib.request.Request(f"{gw}/health")
        with urllib.request.urlopen(rq2, timeout=timeout) as r:
            h = json.loads(r.read())
    except Exception as e:
        logger.warning(f"网关健康检查失败（active={active}），按忙处理: {e}")
        return False
    # 只把「新鲜」的加载算作忙；兼容两种格式（dict 带 age_s / 旧整数）
    loads = h.get("loading") or {}
    fresh = False
    if loads:
        for v in loads.values():
            age = float(v.get("age_s") or 0) if isinstance(v, dict) else 0.0
            if age < 600:
                fresh = True
                break
    elif int(h.get("loading_total") or 0) > 0:
        fresh = True                       # 旧格式仅有总数：保守按忙
    if fresh:
        return False
    # 关键：只看“当前驻留模型(hot)”上的 active。
    # 网关可能已 admit 了另一个模型、但它在等图像（active>0 属于非 hot），
    # 这时不能拿总 worker 数当忙，否则和网关的 busy 判断互相等待直到超时。
    hot = d.get("hot")
    tg = d.get("targets") or {}
    if hot:
        try:
            return int((tg.get(hot) or {}).get("active") or 0) == 0
        except (TypeError, ValueError):
            return False
    workers = int(sum((h.get("workers") or {}).values()))
    return workers == 0                    # 无 hot：全在等图像则空闲


def _gateway_unload_all():
    """图像互斥：让 tts_multi 网关卸载全部模型（在其任务跑完后调用）。

    每个图像/视频请求都会调用本函数；网关明确空闲（无驻留、无存活 worker、
    无加载）时直接跳过，避免日志里“不停的卸载”。状态查不到时仍按原逻辑卸载。
    """
    gw = os.environ.get("TTS_GATEWAY_URL", "http://127.0.0.1:5576")
    key = os.environ.get("TTS_GATEWAY_KEY", "")
    try:
        with urllib.request.urlopen(f"{gw}/health", timeout=5) as r:
            h = json.loads(r.read().decode("utf-8"))
        # fail-closed：只有 payload 完整且明确空闲才跳过；字段缺失、类型不对、
        # 值解析失败一律按“不确定”处理，继续走卸载。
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
        rq = urllib.request.Request(f"{gw}/api/unload", data=b"{}", method="POST",
                                    headers={"Content-Type": "application/json",
                                             "X-Api-Key": key})
        with urllib.request.urlopen(rq, timeout=30) as r:
            r.read()
    except Exception as e:
        logger.warning(f"网关模型卸载失败（忽略继续图像加载）: {e}")


def _gateway_drain(seconds=5):
    """图像优先：通知网关让等待中的 TTS 请求让位，避免与 _gateway_idle 环等待。
    只做几秒兜底——图像在途时 BFF 的 busy 一直是 True，网关靠它判断即可。"""
    gw = os.environ.get("TTS_GATEWAY_URL", "http://127.0.0.1:5576")
    key = os.environ.get("TTS_GATEWAY_KEY", "")
    try:
        rq = urllib.request.Request(
            f"{gw}/api/drain", data=json.dumps({"seconds": seconds}).encode(),
            method="POST",
            headers={"Content-Type": "application/json", "X-Api-Key": key})
        with urllib.request.urlopen(rq, timeout=10) as r:
            r.read()
    except Exception as e:
        logger.warning(f"网关 drain 通知失败（忽略）: {e}")


def _tts_release_for_image(timeout=900):
    """图像请求入口：等 TTS 生成结束，停掉整个 TTS 服务，再让图像加载。"""
    if not _arbiter_acquire(timeout):
        raise RuntimeError("等待图像任务排队超时")
    try:
        if not _wait_asr_idle(timeout):
            raise RuntimeError("等待 ASR 任务结束超时")
        _asr_gateway_unload()
        deadline = time.time() + timeout
        while True:
            with _cond:
                active = _tts["active"]
                state = _tts["state"]
            if active > 0:
                left = deadline - time.time()
                if left <= 0:
                    raise RuntimeError("等待 TTS 生成结束超时")
                with _cond:
                    _cond.wait(min(left, 2))
                continue
            if state != "stopped" or any(
                    _tts_json("/health", timeout=2, port=w["port"])
                    for w in TTS_WORKERS):
                _tts_stop()
            # 互斥：先通知网关让位（等待中的 TTS 保持等待），再等真正的在途生成结束并全卸。
            # drain 窗口只留 5s 兜底：图像请求从进门起 BFF 就报 busy（仲裁队列非空），
            # 网关靠 busy 就能挡住 TTS，不需要长窗口白等；若网关还有真实在途生成，
            # 等它跑完（上限 60s），超时则放弃本次图像请求，绝不在 TTS 生成中强卸。
            _gateway_drain(5)
            # 与排队超时共用同一个设置，避免视频等 TTS 只有 60s
            gw_deadline = time.time() + _queue_timeout()
            while not _gateway_idle():
                if time.time() > gw_deadline:
                    raise RuntimeError("等待 TTS 在途生成结束超时")
                time.sleep(2)
            _gateway_unload_all()
            with _cond:
                _state["image_pending"] = _state.get("image_pending", 0) + 1
            return
    finally:
        _arbiter_release()


def _image_done():
    with _cond:
        _state["image_pending"] = max(0, _state.get("image_pending", 0) - 1)
        _cond.notify_all()


@contextlib.contextmanager
def _image_session():
    _asr_release_for_image()
    _tts_release_for_image()
    try:
        yield
    finally:
        _image_done()


def _pid_matches(pid, svc_key):
    """pid 可能被系统复用；只对命令匹配的进程发进程组信号。"""
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            cmd = f.read().decode(errors="ignore").replace("\x00", " ")
    except OSError:
        return False
    svc = SERVICES.get(svc_key) or {}
    needle = svc.get("app") or os.path.basename(
        (svc.get("cmd") or [""])[0])
    return bool(needle and needle in cmd)


def stop_service(svc_key):
    """停止服务：Docker 容器按容器名停止，原生进程按进程组/端口兜底。"""
    import signal
    svc = SERVICES.get(svc_key) or {}
    container = svc.get("container")
    if container:
        try:
            import subprocess
            subprocess.run(["/usr/bin/docker", "stop", "-t", "10", container],
                           capture_output=True, text=True, timeout=40)
        except Exception:
            logger.warning("docker stop %s 失败", container, exc_info=True)
    pid = _read_pid(svc_key)
    if pid and _pid_matches(pid, svc_key):
        try:
            os.killpg(os.getpgid(pid), signal.SIGTERM)
        except Exception:
            try:
                os.kill(pid, signal.SIGTERM)
            except Exception:
                pass
        t0 = time.time()
        while time.time() - t0 < 20:
            if not svc_alive(svc_key):
                break
            time.sleep(1)
        if svc_alive(svc_key):
            try:
                os.killpg(os.getpgid(pid), signal.SIGKILL)
            except Exception:
                pass
            time.sleep(3)
    # 兜底：端口仍在监听说明是旧进程（非本进程启动），按端口找 PID 杀掉
    if svc_alive(svc_key):
        port = SERVICES[svc_key]["port"]
        pid2 = _pid_on_port(port)
        if pid2:
            try:
                os.kill(pid2, signal.SIGTERM)
                time.sleep(5)
                if svc_alive(svc_key):
                    os.kill(pid2, signal.SIGKILL)
            except Exception:
                pass
    try:
        os.remove(_pidfile(svc_key))
    except Exception:
        pass
    _svc_health_set(svc_key, False)


def start_service(svc_key, timeout=600):
    """启动直连服务并等待 /health 就绪"""
    svc = SERVICES[svc_key]
    if svc.get("pending") or not (svc.get("app") or svc.get("cmd")):
        raise RuntimeError(f"服务 {svc_key} 尚未接入")
    if svc_alive(svc_key):
        if str(svc_key).startswith("k6"):
            # 只复用能同时通过回环与令牌 HMAC 校验的实例
            if (_k6_loopback_ok(svc["port"])
                    and _k6_proc_ok(svc_key, svc["port"])
                    and _k6_health_ok(svc["port"])):
                _svc_health_set(svc_key, True)
                return True
            logger.warning("k6 实例无法验证来源/令牌，停止后重启")
            stop_service(svc_key)
            if svc_alive(svc_key):
                raise RuntimeError("k6 旧实例仍在监听，无法安全停止")
        else:
            _svc_health_set(svc_key, True)
            return True
    env = os.environ.copy()
    env.update({k: str(v) for k, v in svc.get("env", {}).items()})
    _img_gpus = (_settings.get("img_models", {}).get(svc_key) or {}).get("gpus")
    if svc_key in ("k6", "k6b", "k6c", "k6d"):
        # k6 多实例：按 k6 的 gpus 顺序绑定到各实例（每卡一个进程）
        k6g = ((_settings.get("img_models") or {}).get("k6") or {}).get("gpus") or []
        idx = {"k6": 0, "k6b": 1, "k6c": 2, "k6d": 3}[svc_key]
        _img_gpus = [int(k6g[idx])] if idx < len(k6g) else []
    if svc_key == "h3v2" and not _img_gpus:
        # 第二 Tela 实例沿用 h3v 的选卡（第二个 GPU）
        _img_gpus = ((_settings.get("img_models") or {}).get("h3v") or {}).get("gpus") or []
    if svc_key in ("h3t", "h3v", "h3v2"):
        # Tela 容器按单卡运行，GPU 由设置页决定；h3v2 用另一张 0/1 卡
        if svc_key == "h3v2":
            if _img_gpus and len(_img_gpus) >= 2:
                env["TELA_GPU"] = str(_img_gpus[1])
            elif _img_gpus:
                env["TELA_GPU"] = "0" if int(_img_gpus[0]) == 1 else "1"
            else:
                env["TELA_GPU"] = "0"
        elif _img_gpus:
            env["TELA_GPU"] = str(_img_gpus[0])
        else:
            env["TELA_GPU"] = "1" if svc_key in ("h3t", "h3v") else "0"
    if svc_key == "h3ray":
        # Raylight 容器用 RAYLIGHT_GPUS 选卡；必须两张，容器内编号仍是 0,1
        if _img_gpus and len(_img_gpus) >= 2:
            env["RAYLIGHT_GPUS"] = ",".join(str(g) for g in _img_gpus[:2])
        else:
            env["RAYLIGHT_GPUS"] = "0,1"
    if _img_gpus:
        env["CUDA_VISIBLE_DEVICES"] = ",".join(str(g) for g in _img_gpus)
        if len(_img_gpus) < 2:
            # 只给 1 张卡时必须关掉分卡模式，否则服务里写死的 cuda:1 会越界
            if svc_key == "zimage":
                env["ZIMAGE_BALANCED"] = "0"
            elif svc_key == "qwen":
                env["QIMAGE_SPLIT"] = "0"
            elif svc_key == "moss":
                env["MOSS_SPLIT"] = "0"
            elif svc_key == "edit" and env.get("EDIT_MODE") == "split":
                env["EDIT_MODE"] = "offload"
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    log = open(f"/var/log/imagehub_{svc_key}.log", "ab", buffering=0)
    if svc.get("cmd"):
        cmd = list(svc["cmd"])
    else:
        # 所有直连服务只给本机 BFF 用，统一绑回环（跨机经 Agent 单端口）
        _host = "127.0.0.1"
        cmd = [PY_BIN, "-m", "uvicorn", svc["app"], "--host", _host,
               "--port", str(svc["port"])]
    if svc_key == "h3" and "--backend" in cmd and _img_gpus:
        # sd.cpp 后端分配跟随设置：单卡全部 CUDA0，双卡 DiT=CUDA0 / LLM+VAE=CUDA1
        spec = ("diffusion=CUDA0,llm=CUDA0,vae=CUDA0" if len(_img_gpus) < 2
                else "diffusion=CUDA0,llm=CUDA1,vae=CUDA1")
        cmd[cmd.index("--backend") + 1] = spec
    if svc_key == "h3":
        # 与 ComfyUI 共用 5568：等它真正释放端口再启动，避免 bind 失败（退出码 0）
        import socket
        t_wait = time.time()
        while time.time() - t_wait < 60:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                if s.connect_ex(("127.0.0.1", svc["port"])) != 0:
                    break                     # 端口空闲
            time.sleep(1)
        # 等上一个服务真正释放显存（sd.cpp 需要 ~16.5G VRAM，不足会静默退出 0）
        def _gpu_free(idx):
            try:
                out = subprocess.run(
                    ["nvidia-smi", "-i", str(idx), "--query-gpu=memory.free",
                     "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, timeout=5).stdout.strip()
                return int(out)
            except Exception:
                return None
        gpu_idx = (_img_gpus or [0])[0]
        t_wait = time.time()
        while time.time() - t_wait < 90:
            free = _gpu_free(gpu_idx)
            if free is not None and free >= 18500:
                break
            time.sleep(2)
    logger.info(f"启动服务 {svc_key}: {' '.join(cmd)} (cwd={svc['cwd']})")
    p = subprocess.Popen(cmd, cwd=svc["cwd"], env=env, stdout=log, stderr=log,
                         start_new_session=True)
    with open(_pidfile(svc_key), "w") as f:
        f.write(str(p.pid))
    t0 = time.time()
    while time.time() - t0 < timeout:
        time.sleep(3)
        if svc_alive(svc_key):
            _k6_verify_or_stop(svc_key, svc["port"])
            _svc_health_set(svc_key, True)
            with _CLUSTER_CFG_LOCK:
                pr = _CLUSTER_CFG.get("pending_restart") or []
                if "IMG/VID" in pr:
                    _CLUSTER_CFG["pending_restart"] = [
                        x for x in pr if x != "IMG/VID"]
            logger.info(f"服务 {svc_key} 就绪（{time.time()-t0:.0f}s）")
            return True
        if p.poll() is not None:
            # 有些服务（sd.cpp）加载后会 fork/退出父进程，端口随后才就绪；
            # 只有正常退出（0）才给子进程宽限，异常退出直接失败。
            if p.returncode == 0:
                for _ in range(6):
                    time.sleep(2)
                    if svc_alive(svc_key):
                        _k6_verify_or_stop(svc_key, svc["port"])
                        _svc_health_set(svc_key, True)
                        logger.info(f"服务 {svc_key} 就绪（父进程已退出，端口可用）")
                        return True
            _svc_health_set(svc_key, False)
            try:
                os.remove(_pidfile(svc_key))
            except OSError:
                pass
            raise RuntimeError(f"服务 {svc_key} 启动失败，退出码 {p.returncode}，"
                               f"详见 /var/log/imagehub_{svc_key}.log")
    _svc_health_set(svc_key, False)
    raise RuntimeError(f"服务 {svc_key} 启动超时")


VLLM_METRICS = os.environ.get("VLLM_METRICS", "http://127.0.0.1:5563/metrics")


def _vllm_running():
    """当前 vLLM 正在执行的请求数；查不到返回 0（不阻塞）"""
    try:
        with urllib.request.urlopen(VLLM_METRICS, timeout=3) as r:
            for line in r.read().decode(errors="ignore").splitlines():
                if line.startswith("vllm:num_requests_running"):
                    return float(line.rsplit(" ", 1)[-1])
    except Exception:
        pass
    return 0.0


def _wait_vllm_idle(max_wait=25):
    """等 3.6 空闲（连续 3 次采样为 0）再动 GPU2/3，避免整机冻结。
    超时返回 False，由调用方快速失败，绝不硬闯。"""
    t0 = time.time()
    calm = 0
    while time.time() - t0 < max_wait:
        if _vllm_running() <= 0:
            calm += 1
            if calm >= 3:
                return True
        else:
            calm = 0
            logger.info(f"等待 3.6 空闲（running={_vllm_running():.0f}）")
        time.sleep(2)
    logger.warning(f"等待 3.6 空闲超时（{max_wait}s），放弃本次切换")
    return False


def acquire_model(model_key):
    """获取模型使用权：同模型并行、跨模型排队；切换 = 停旧服务 + 起新服务"""
    try:
        _cluster_config_refresh()
    except Exception:
        pass
    if not _model_enabled(model_key):
        raise RuntimeError(f"模型 {model_key} 已禁用")
    _asr_release_for_image()
    svc_key = MODELS[model_key]["svc"]
    with _cond:
        while True:
            if _state["switching"]:
                _cond.wait(); continue
            if _state["loaded"] == svc_key:
                if _svc_alive_cached(svc_key):
                    _state["active"] += 1
                    return
                # 状态残留但服务已不在：按未加载处理，走切换流程
                logger.warning(f"状态显示 {svc_key} 已加载，但服务无响应，重新启动")
                _state["loaded"] = None
            if _state["active"] > 0:
                _cond.wait(); continue
            _state["switching"] = True
            _state["loaded"] = None
            _state["target"] = model_key
            break
    ok = False
    try:
        # 可选门控（默认关闭）：IMAGEHUB_GATE=1 时等 3.6 空闲再切换
        if _settings.get("gate") and not _wait_vllm_idle():
            raise RuntimeError("对话服务 3.6 正在繁忙，暂停图像模型切换，请稍后再试")
        # GPU2/3 只能驻留一个图像服务
        for k in SERVICES:
            if k != svc_key:
                stop_service(k)
        start_service(svc_key)
        ok = True
    finally:
        with _cond:
            _state["switching"] = False
            _state["target"] = None
            if ok:
                _state["loaded"] = svc_key
                _state["active"] += 1
            _cond.notify_all()
        if ok:
            _save_state(svc_key)
    if not ok:
        raise RuntimeError(f"模型 {model_key} 启动失败")


def release_model():
    with _cond:
        _state["active"] = max(0, _state["active"] - 1)
        _cond.notify_all()


# ==================== ComfyUI 后端（可切换） ====================
def comfy_post(path, payload):
    req = urllib.request.Request(COMFY + path, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read())



def _comfy_alive(timeout=2):
    try:
        with urllib.request.urlopen(f"{COMFY}/system_stats", timeout=timeout) as r:
            return r.status == 200
    except Exception:
        return False



COMFY_DROPIN = "/etc/systemd/system/comfyui-h3.service.d/gpu.conf"


def _comfy_visible_gpus():
    """ComfyUI 进程可见 GPU = 设置里已启用图像模型 gpus 的并集（默认 0,1）。"""
    im = _settings.get("img_models") or {}
    me = _settings.get("model_enabled") or {}
    gpus = set()
    for k, v in im.items():
        if me.get(k) is False:
            continue
        for g in (v or {}).get("gpus") or []:
            try:
                gpus.add(int(g))
            except (TypeError, ValueError):
                continue
    return sorted(gpus) or [0, 1]


def _comfy_sync_gpus():
    """按设置写 systemd drop-in（CUDA_VISIBLE_DEVICES），返回是否变更。"""
    want = ('[Service]\nEnvironment="CUDA_VISIBLE_DEVICES='
            + ",".join(str(g) for g in _comfy_visible_gpus()) + '"\n')
    try:
        with open(COMFY_DROPIN, encoding="utf-8") as f:
            cur = f.read()
    except OSError:
        cur = ""
    if cur.strip() == want.strip():
        return False
    try:
        os.makedirs(os.path.dirname(COMFY_DROPIN), exist_ok=True)
        with open(COMFY_DROPIN, "w", encoding="utf-8") as f:
            f.write(want)
        subprocess.run(["systemctl", "daemon-reload"],
                       capture_output=True, timeout=60)
        logger.info(f"ComfyUI 可见 GPU 更新为 {_comfy_visible_gpus()}")
        return True
    except Exception as e:
        logger.warning(f"写入 ComfyUI GPU drop-in 失败: {e}")
        return False


def ensure_comfy(timeout=240):
    """确保 ComfyUI 在运行；未运行时通过 systemd 拉起（ImageHub 统一管理图像服务）"""
    changed = _comfy_sync_gpus()
    if _comfy_alive():
        if changed:                       # GPU 集合变了：重启让它按新设置加载
            logger.info("ComfyUI GPU 配置变更，重启服务")
            subprocess.run(["systemctl", "restart", "comfyui-h3.service"],
                           capture_output=True, timeout=120)
            t_stop = time.time()
            while time.time() - t_stop < 60 and _comfy_alive():
                time.sleep(2)             # 等旧进程真正退出，避免误判就绪
            _comfy_state["model"] = None  # 重启后底座模型状态清零
        else:
            return True
    logger.info("ComfyUI 未运行，正在启动 comfyui-h3.service ...")
    try:
        subprocess.run(["systemctl", "start", "comfyui-h3.service"],
                       capture_output=True, timeout=60)
    except Exception as e:
        logger.warning(f"启动 ComfyUI 失败: {e}")
        return False
    t0 = time.time()
    while time.time() - t0 < timeout:
        time.sleep(2)
        if _comfy_alive():
            logger.info(f"ComfyUI 已就绪（{time.time()-t0:.0f}s）")
            return True
    logger.error("ComfyUI 启动超时")
    return False



def comfy_free():
    """卸载 ComfyUI 已加载模型（仅在切换模型时调用）"""
    try:
        comfy_post("/free", {"unload_models": True, "free_memory": True})
    except Exception:
        pass
    time.sleep(3)



def _submit_wait(wf, timeout=1800):
    """提交工作流并等待完成，返回 (ok, images, error, duration)"""
    t0 = time.time()
    try:
        pid = comfy_post("/prompt", {"prompt": wf})["prompt_id"]
    except Exception as e:
        return False, [], f"提交失败: {e}", 0
    while time.time() - t0 < timeout:
        time.sleep(2)
        try:
            with urllib.request.urlopen(f"{COMFY}/history/{pid}", timeout=10) as r:
                hist = json.loads(r.read())
        except Exception:
            continue
        if pid in hist:
            st = hist[pid].get("status", {})
            if st.get("status_str") == "error":
                msg = ""
                for m in st.get("messages", []):
                    if m[0] == "execution_error":
                        msg = m[1].get("exception_message", "")[:300]
                return False, [], msg or "执行错误", round(time.time() - t0, 1)
            imgs = [im.get("filename") for n in hist[pid].get("outputs", {}).values()
                    for im in n.get("images", [])]
            return True, imgs, "", round(time.time() - t0, 1)
    return False, [], "timeout", timeout




# ComfyUI 工作流设备：按 settings.img_models.<模型>.gpus 分配（不再是写死 cuda:0/1）
_DIT_DEV = "cuda:0"
_TE_DEV = "cuda:1"


def _apply_comfy_devices(model_key):
    """按设置把 DiT/VAE 与文本编码器放到配置的 GPU 上。

    ComfyUI 的 CUDA_VISIBLE_DEVICES 是「已启用模型 gpus 的并集」，物理卡号会被
    重编号为 0..N-1，因此这里必须换算成逻辑序号（并集里的下标）。
    gpus 只配 1 张时文本编码器与 DiT 同卡，否则取第二张。
    """
    global _DIT_DEV, _TE_DEV
    gpus = (_settings.get("img_models", {}).get(model_key) or {}).get("gpus") or [0, 1]
    try:
        gpus = [int(g) for g in gpus]
    except (TypeError, ValueError):
        gpus = [0, 1]
    vis = _comfy_visible_gpus()

    def _logical(phys):
        return vis.index(phys) if phys in vis else 0

    _DIT_DEV = f"cuda:{_logical(gpus[0])}"
    _TE_DEV = f"cuda:{_logical(gpus[1])}" if len(gpus) > 1 else _DIT_DEV


def wf_h3(prompt, w, h, seed):
    return {
        "1": {"class_type": "UnetLoaderGGUFMultiGPU",
              "inputs": {"unet_name": "MiniMax-H3-Image-Pruned-Q5_K_M.gguf", "device": _DIT_DEV}},
        "2": {"class_type": "CLIPLoaderGGUFMultiGPU",
              "inputs": {"clip_name": "qwen3vl_32b_minimax_h3-Q4_K_M.gguf", "type": "minimax", "device": _TE_DEV}},
        "3": {"class_type": "VAELoaderMultiGPU",
              "inputs": {"vae_name": "minimax_h3_vae.safetensors", "device": _DIT_DEV}},
        "4": {"class_type": "MiniMaxH3ImageConditioning",
              "inputs": {"clip": ["2", 0], "prompt": prompt, "width": w, "height": h}},
        "5": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["4", 0]}},
        "6": {"class_type": "KSampler",
              "inputs": {"model": ["1", 0], "positive": ["4", 0], "negative": ["5", 0],
                         "latent_image": ["4", 1], "seed": seed, "steps": 6, "cfg": 1.0,
                         "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0}},
        "7": {"class_type": "VAEDecode", "inputs": {"samples": ["6", 0], "vae": ["3", 0]}},
        "8": {"class_type": "SaveImage", "inputs": {"images": ["7", 0], "filename_prefix": "hub_h3"}},
    }



def wf_qwen(prompt, w, h, seed):
    return {
        "1": {"class_type": "UNETLoaderMultiGPU",
              "inputs": {"unet_name": "qwen_image_2.1_turbo_bf16.safetensors", "weight_dtype": "default", "device": _DIT_DEV}},
        "2": {"class_type": "QwenImage21Cache", "inputs": {"model": ["1", 0], "device": "auto", "dtype": "default"}},
        "3": {"class_type": "CLIPLoaderMultiGPU",
              "inputs": {"clip_name": "qwen3vl_8b_bf16.safetensors", "type": "qwen_image", "device": _TE_DEV}},
        "4": {"class_type": "VAELoaderMultiGPU",
              "inputs": {"vae_name": "qwen_image_2.1_vae_bf16.safetensors", "device": _DIT_DEV}},
        "5": {"class_type": "TextEncodeQwenImage21",
              "inputs": {"clip": ["3", 0], "prompt": prompt, "negative_prompt": "",
                         "resolution": 1024, "images": []}},
        "6": {"class_type": "EmptyLatentImage", "inputs": {"width": w, "height": h, "batch_size": 1}},
        "7": {"class_type": "RandomNoise", "inputs": {"noise_seed": seed}},
        "8": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}},
        "9": {"class_type": "ManualSigmas",
              "inputs": {"sigmas": "1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568, 0"}},
        "10": {"class_type": "CFGGuider",
               "inputs": {"model": ["2", 0], "positive": ["5", 0], "negative": ["5", 1], "cfg": 1.0}},
        "11": {"class_type": "SamplerCustomAdvanced",
               "inputs": {"noise": ["7", 0], "guider": ["10", 0], "sampler": ["8", 0],
                          "sigmas": ["9", 0], "latent_image": ["6", 0]}},
        "12": {"class_type": "VAEDecode", "inputs": {"samples": ["11", 0], "vae": ["4", 0]}},
        "13": {"class_type": "SaveImage", "inputs": {"images": ["12", 0], "filename_prefix": "hub_qwen"}},
    }



def wf_zimage(prompt, w, h, seed):
    return {
        "1": {"class_type": "UNETLoaderMultiGPU",
              "inputs": {"unet_name": "z_image_turbo_bf16.safetensors", "weight_dtype": "default", "device": _DIT_DEV}},
        "2": {"class_type": "CLIPLoaderMultiGPU",
              "inputs": {"clip_name": "qwen_3_4b.safetensors", "type": "lumina2", "device": _TE_DEV}},
        "3": {"class_type": "VAELoaderMultiGPU",
              "inputs": {"vae_name": "ae.safetensors", "device": _DIT_DEV}},
        "4": {"class_type": "ModelSamplingAuraFlow", "inputs": {"model": ["1", 0], "shift": 3}},
        "5": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": prompt}},
        "6": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": ""}},
        "7": {"class_type": "EmptySD3LatentImage", "inputs": {"width": w, "height": h, "batch_size": 1}},
        "8": {"class_type": "KSampler",
              "inputs": {"model": ["4", 0], "positive": ["5", 0], "negative": ["6", 0],
                         "latent_image": ["7", 0], "seed": seed, "steps": 8, "cfg": 1.0,
                         "sampler_name": "res_multistep", "scheduler": "simple", "denoise": 1.0}},
        "9": {"class_type": "VAEDecode", "inputs": {"samples": ["8", 0], "vae": ["3", 0]}},
        "10": {"class_type": "SaveImage", "inputs": {"images": ["9", 0], "filename_prefix": "hub_zimage"}},
    }



def wf_moss(prompt, w, h, seed):
    return {
        "1": {"class_type": "UNETLoaderMultiGPU",
              "inputs": {"unet_name": "moss_image_sft_bf16.safetensors", "weight_dtype": "default", "device": _DIT_DEV}},
        "2": {"class_type": "CLIPLoaderMultiGPU",
              "inputs": {"clip_name": "qwen3.5_9b_bf16.safetensors", "type": "moss_image", "device": _TE_DEV}},
        "3": {"class_type": "VAELoaderMultiGPU",
              "inputs": {"vae_name": "flux2-vae.safetensors", "device": _DIT_DEV}},
        "4": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": prompt}},
        "5": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": ""}},
        "6": {"class_type": "EmptyFlux2LatentImage", "inputs": {"width": w, "height": h, "batch_size": 1}},
        "7": {"class_type": "KSampler",
              "inputs": {"model": ["1", 0], "positive": ["4", 0], "negative": ["5", 0],
                         "latent_image": ["6", 0], "seed": seed, "steps": 25, "cfg": 2.5,
                         "sampler_name": "er_sde", "scheduler": "simple", "denoise": 1.0}},
        "8": {"class_type": "VAEDecode", "inputs": {"samples": ["7", 0], "vae": ["3", 0]}},
        "9": {"class_type": "SaveImage", "inputs": {"images": ["8", 0], "filename_prefix": "hub_moss"}},
    }



def wf_qwen_edit(prompt, image_name, w, h, seed, steps=40, cfg=4.0):
    return {
        "1": {"class_type": "UnetLoaderGGUFMultiGPU",
              "inputs": {"unet_name": "qwen-image-edit-2511-Q6_K.gguf", "device": _DIT_DEV}},
        "2": {"class_type": "CLIPLoaderMultiGPU",
              "inputs": {"clip_name": "qwen_2.5_vl_7b_bf16.safetensors",
                         "type": "qwen_image", "device": _TE_DEV}},
        "3": {"class_type": "VAELoaderMultiGPU",
              "inputs": {"vae_name": "wan_2.1_vae.safetensors", "device": _DIT_DEV}},
        "4": {"class_type": "LoadImage", "inputs": {"image": image_name}},
        "5": {"class_type": "ImageScaleToTotalPixels",
              "inputs": {"image": ["4", 0], "upscale_method": "lanczos",
                         "megapixels": 2.0, "resolution_steps": 16}},
        "6": {"class_type": "TextEncodeQwenImageEditPlus",
              "inputs": {"clip": ["2", 0], "prompt": prompt, "vae": ["3", 0],
                         "image1": ["5", 0]}},
        "7": {"class_type": "TextEncodeQwenImageEditPlus",
              "inputs": {"clip": ["2", 0], "prompt": "", "vae": ["3", 0],
                         "image1": ["5", 0]}},
        "8": {"class_type": "ModelSamplingAuraFlow", "inputs": {"model": ["1", 0], "shift": 3}},
        "9": {"class_type": "EmptyLatentImage", "inputs": {"width": w, "height": h, "batch_size": 1}},
        "10": {"class_type": "KSampler",
               "inputs": {"model": ["8", 0], "positive": ["6", 0], "negative": ["7", 0],
                          "latent_image": ["9", 0], "seed": seed, "steps": steps, "cfg": cfg,
                          "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0}},
        "11": {"class_type": "VAEDecode", "inputs": {"samples": ["10", 0], "vae": ["3", 0]}},
        "12": {"class_type": "SaveImage", "inputs": {"images": ["11", 0], "filename_prefix": "hub_edit"}},
    }




def wf_qwen_cn(control_name, control_type, strength, prompt, w, h, seed, mask_name=None):
    """Qwen-Image-2.1 + Fun ControlNet Union（控制图已在 ComfyUI input 目录）"""
    wf = wf_qwen(prompt, w, h, seed)
    if control_type in ("canny", "lineart"):
        wf["20"] = {"class_type": "LoadImage", "inputs": {"image": control_name}}
        wf["21"] = {"class_type": "Canny",
                    "inputs": {"image": ["20", 0], "low_threshold": 0.4, "high_threshold": 0.8}}
        ctrl_src = ["21", 0]
    else:  # depth / normal / raw：用户上传的就是控制图
        wf["20"] = {"class_type": "LoadImage", "inputs": {"image": control_name}}
        ctrl_src = ["20", 0]
    wf["22"] = {"class_type": "ModelPatchLoader",
                "inputs": {"name": "qwen_image_2.1_fun_controlnet_union_int8_convrot.safetensors"}}
    wf["23"] = {"class_type": "QwenImageDiffsynthControlnet",
                "inputs": {"model": ["2", 0], "model_patch": ["22", 0], "vae": ["4", 0],
                           "image": ctrl_src, "strength": float(strength)}}
    if mask_name:
        wf["30"] = {"class_type": "LoadImageMask",
                    "inputs": {"image": mask_name, "channel": "red"}}
        wf["23"]["inputs"]["mask"] = ["30", 0]
    wf["10"]["inputs"]["model"] = ["23", 0]
    wf["13"]["inputs"]["filename_prefix"] = "hub_cn"
    return wf


# 工作流注册表：同一模型可按功能选用不同工作流
def wf_flux2klein(prompt, w, h, seed):
    """FLUX.2 Klein 4B（ComfyUI，4 步蒸馏）。"""
    return {
        "70": {"class_type": "UNETLoader",
               "inputs": {"unet_name": "flux-2-klein-4b-fp8.safetensors",
                          "weight_dtype": "default"}},
        "71": {"class_type": "CLIPLoader",
               "inputs": {"clip_name": "qwen_3_4b.safetensors",
                          "type": "flux2", "device": "default"}},
        "72": {"class_type": "VAELoader",
               "inputs": {"vae_name": "flux2-vae.safetensors"}},
        "74": {"class_type": "CLIPTextEncode",
               "inputs": {"clip": ["71", 0], "text": prompt}},
        "76": {"class_type": "ConditioningZeroOut",
               "inputs": {"conditioning": ["74", 0]}},
        "63": {"class_type": "CFGGuider",
               "inputs": {"model": ["70", 0], "positive": ["74", 0],
                          "negative": ["76", 0], "cfg": 1.0}},
        "66": {"class_type": "EmptyFlux2LatentImage",
               "inputs": {"width": w, "height": h, "batch_size": 1}},
        "62": {"class_type": "Flux2Scheduler",
               "inputs": {"steps": 4, "width": w, "height": h}},
        "61": {"class_type": "KSamplerSelect",
               "inputs": {"sampler_name": "euler"}},
        "73": {"class_type": "RandomNoise",
               "inputs": {"noise_seed": seed}},
        "64": {"class_type": "SamplerCustomAdvanced",
               "inputs": {"noise": ["73", 0], "guider": ["63", 0],
                          "sampler": ["61", 0], "sigmas": ["62", 0],
                          "latent_image": ["66", 0]}},
        "65": {"class_type": "VAEDecode",
               "inputs": {"samples": ["64", 0], "vae": ["72", 0]}},
        "9": {"class_type": "SaveImage",
              "inputs": {"images": ["65", 0],
                         "filename_prefix": "hub_flux2klein"}},
    }


def wf_nemotron(prompt, w, h, seed):
    """Nemotron-Labs-Image-30B-A3B（ComfyUI 自定义节点）。"""
    return {
        "1": {"class_type": "NemotronImageLoader",
              "inputs": {
                  "model_name": "nemotron-image/"
                                "nemotron_labs_image_30b_a3b_w4a8.safetensors",
                  "experts": "auto", "engine": "auto"}},
        "2": {"class_type": "NemotronImageGenerate",
              "inputs": {"model": ["1", 0], "prompt": prompt,
                         "width": w, "height": h, "seed": seed,
                         "batch_size": 1, "temperature": 0.9,
                         "top_p": 1.0, "top_k": 0}},
        "3": {"class_type": "NemotronImageDecoderLoader",
              "inputs": {"vae_name": "nemotron-image/"
                                    "nemotron_labs_image_tokenizer_bf16.safetensors"}},
        "4": {"class_type": "VAEDecode",
              "inputs": {"samples": ["2", 0], "vae": ["3", 0]}},
        "5": {"class_type": "SaveImage",
              "inputs": {"images": ["4", 0],
                         "filename_prefix": "hub_nemotron"}},
    }


WF_BUILDERS = {"h3": wf_h3, "qwen": wf_qwen, "zimage": wf_zimage, "moss": wf_moss,
               "flux2klein": wf_flux2klein, "nemotron": wf_nemotron}
MODEL_WORKFLOWS = {
    "qwen": {"t2i": wf_qwen, "controlnet": wf_qwen_cn},
    "h3": {"t2i": wf_h3},
    "zimage": {"t2i": wf_zimage},
    "moss": {"t2i": wf_moss},
    "flux2klein": {"t2i": wf_flux2klein},
    "nemotron": {"t2i": wf_nemotron},
}


def _sdcpp_generate(port, prompt, w, h, seed, timeout=1800):
    """sd-server 原生异步接口（h3）：提交任务 → 轮询结果，返回 b64"""
    payload = {"prompt": prompt, "negative_prompt": "低质量，模糊",
               "width": w, "height": h, "steps": 6, "cfg_scale": 1.0,
               "sampling_method": "euler", "scheduler": "simple",
               "batch_count": 1}
    if seed is not None:
        payload["seed"] = int(seed)
    job = http_post(f"http://127.0.0.1:{port}/sdcpp/v1/img_gen", payload, timeout=60)
    jid = job.get("id")
    if not jid:
        raise RuntimeError(f"sd-server 提交失败: {job}")
    t0 = time.time()
    while time.time() - t0 < timeout:
        time.sleep(2)
        try:
            with urllib.request.urlopen(
                    f"http://127.0.0.1:{port}/sdcpp/v1/jobs/{jid}", timeout=10) as r:
                st = json.loads(r.read())
        except Exception:
            continue
        if st.get("error"):
            raise RuntimeError(f"sd-server 错误: {st['error'].get('message')}")
        if st.get("status") == "completed":
            imgs = (st.get("result") or {}).get("images") or []
            if not imgs:
                raise RuntimeError("sd-server 未返回图片")
            return imgs[0].get("b64_json")
    raise RuntimeError("sd-server 生成超时")


_comfy_lock = threading.Lock()
_comfy_state = {"model": None}

# ==================== 入队调度器（严格优先 + 人多优先） ====================
_sched = None


def _hot_target():
    """当前已加载的目标；只读内存快照，不做网络探测。"""
    if _tts.get("state") == "ready":
        return "tts"
    svc = _state.get("loaded")
    if svc and _svc_alive_cached(svc):
        for mk, spec in MODELS.items():
            if spec.get("svc") == svc and not spec.get("comfy_only"):
                return "direct:" + mk
    cm = _comfy_state.get("model")
    if cm:
        return "comfy:" + cm
    return None


def _tts_total_workers():
    """已配置 TTS 模型中最大的总实例数（勾选卡数 × 每卡 worker）。
    模型之间互斥，BFF 队列并发取最大值，避免多 worker 模型被 qwen3 的
    worker 数压住；网关自己还会按模型的实例数排队。"""
    best = 0
    for m, c in (_settings.get("tts_models") or {}).items():
        if not isinstance(c, dict):
            continue
        try:
            if "gpus" in c or "workers" in c:
                per = min(int(c.get("workers") or 0),
                          TTS_PER_CARD_MAX.get(m, 64))
                best = max(best, per * len(c.get("gpus") or []))
            else:
                best = max(best, sum(max(0, int(v)) for v in c.values()))
        except (TypeError, ValueError):
            continue
    return best


def _target_concurrency(target):
    if target == "tts":
        # TTS 并发 = 当前配置下最大的总实例数（卡数 × 每卡 worker）
        return max(1, _tts_total_workers(), len(TTS_WORKERS))
    if target == "direct:h3v":
        # Tela 池：设置里选几张卡就几个实例，每实例独占一张卡
        return _tela_pool_size()
    if target == "direct:k6":
        # k6 多实例：每张卡一个进程
        return _k6_pool_size()
    if target.startswith("comfy:") or target.startswith("direct:"):
        # 直连 pipeline 不是线程安全的、ComfyUI 全局串行，均固定 1
        return 1
    return 1


def _ensure_scheduler():
    global _sched
    if _sched is None:
        _sched = queue_sched.Scheduler(
            limit_fn=_queue_limit,
            timeout_fn=_queue_timeout,
            debounce_fn=_switch_debounce_s,
            hot_fn=_hot_target,
            concurrency_fn=_target_concurrency,
        )
    return _sched


def _target_for(model_key, backend=None):
    be = (backend or _settings.get("backend", "comfy") or "comfy").lower()
    spec = MODELS.get(model_key, {})
    if spec.get("direct_only"):
        return "direct:" + model_key
    if be in ("comfy", "comfyui", "com") or spec.get("comfy_only"):
        return "comfy:" + model_key
    return "direct:" + model_key


@contextlib.contextmanager
def _admit(target, weight=1):
    if _sched is None:
        yield None
        return
    with _sched.admit(target, weight):
        yield


def _comfy_prepare(model_key):
    """仅在切换底座模型时卸载；同模型（含 ControlNet patch）直接复用"""
    if _comfy_state["model"] != model_key:
        logger.info(f"ComfyUI 切换底座模型 {_comfy_state['model']} -> {model_key}，卸载后重载")
        comfy_free()
        _comfy_state["model"] = model_key


def _req_backend(backend=None, legacy=None):
    """请求级后端：comfyui|comfy → ComfyUI；direct → 直连；留空 → 全局设置（默认 comfyui）"""
    v = (backend or legacy or "").strip().lower()
    if v in ("comfyui", "comfy", "com"):
        return "comfy"
    if v in ("direct", "直接", "直连"):
        return "direct"
    return _settings.get("backend", "comfy")


def _comfy_running():
    try:
        with urllib.request.urlopen(f"{COMFY}/system_stats", timeout=2) as r:
            return r.status == 200
    except Exception:
        return False


def _stop_comfy():
    """直连模式下停掉 ComfyUI，避免显存冲突"""
    if not _comfy_running():
        return
    _comfy_state["model"] = None
    try:
        subprocess.run(["systemctl", "stop", "comfyui-h3"], capture_output=True, timeout=60)
    except Exception:
        pass
    t0 = time.time()
    while time.time() - t0 < 60 and _comfy_alive(2):
        time.sleep(2)


def _run_comfy(model_key, prompt, w, h, seed):
    """ComfyUI 后端：停直连服务 → 起 ComfyUI → 提交工作流 → 读输出图"""
    with _comfy_lock:
        t0 = time.time()
        for k in SERVICES:
            stop_service(k)
        with _cond:
            _state["loaded"] = None
        _save_state(None)
        if not ensure_comfy():
            return {"model": model_key, "status": "error", "error": "ComfyUI 未就绪", "duration": 0}
        _comfy_prepare(model_key)
        with _cond:
            # 开始生成就如实显示当前模型；原来只在生成成功后更新，
            # 生成期间状态条仍显示上一个模型（如已加载 flux2klein 却已在跑 nemotron）
            _state["comfy_loaded"] = model_key
        _apply_comfy_devices(model_key)        # 按设置分配 DiT/文本编码器到 GPU
        builder = WF_BUILDERS.get(model_key)
        if not builder:
            return {"model": model_key, "status": "error",
                    "error": f"ComfyUI 后端不支持 {model_key}", "duration": 0}
        ok, imgs, err, dur = _submit_wait(builder(prompt, w, h, seed))
        if not ok:
            return {"model": model_key, "status": "error", "error": err, "duration": dur}
        name = imgs[0] if imgs else None
        with _cond:
            _state["comfy_loaded"] = model_key if name else None
        return {"model": model_key, "status": "ok", "image": name,
                "duration": dur, "size": f"{w}x{h}", "seed": seed}


def _run_model_impl(model_key, prompt, width, height, seed, backend=None):
    spec = MODELS[model_key]
    if not _model_enabled(model_key):
        return {"model": model_key, "status": "error", "error": "模型已禁用",
                "duration": 0}
    w, h = (width or spec["size"][0]), (height or spec["size"][1])
    cap = spec.get("max_size")
    if cap and max(w, h) > cap:
        return {"model": model_key, "status": "error",
                "error": f"{model_key} 最大支持 {cap}×{cap}（当前 {w}×{h}）", "duration": 0}
    backend = backend or _settings.get("backend", "comfy")
    if spec.get("comfy_only"):
        backend = "comfy"
    if spec.get("direct_only"):
        backend = "direct"
    if backend == "comfy":
        try:
            logger.info(f"[comfy][{model_key}] prompt={prompt[:60]!r} size={w}x{h}")
            return _run_comfy(model_key, prompt, w, h, seed)
        except Exception as e:
            return {"model": model_key, "status": "error", "error": str(e)[:300], "duration": 0}
    try:
        _stop_comfy()
        acquire_model(model_key)
    except Exception as e:
        return {"model": model_key, "status": "error", "error": str(e)[:300], "duration": 0}
    try:
        logger.info(f"[{model_key}] prompt={prompt[:60]!r} size={w}x{h} seed={seed}")
        svc = SERVICES[spec["svc"]]
        port = svc["port"]
        t0 = time.time()
        if svc.get("api") == "sdcpp":
            b64 = _sdcpp_generate(port, prompt, w, h, seed)
        else:
            d = http_post(f"http://127.0.0.1:{port}/v1/images/generations",
                          {"prompt": prompt, "size": f"{w}x{h}", "seed": seed,
                           "n": 1, "response_format": "b64_json"}, timeout=1800)
            item = (d.get("data") or [{}])[0]
            b64 = item.get("b64_json")
        if not b64:
            return {"model": model_key, "status": "error",
                    "error": "服务未返回图片", "duration": round(time.time() - t0, 1)}
        name = f"hub_{model_key}_{uuid.uuid4().hex[:8]}.png"
        with open(os.path.join(OUTPUT_DIR, name), "wb") as f:
            f.write(base64.b64decode(b64))
        return {"model": model_key, "status": "ok", "image": name,
                "duration": round(time.time() - t0, 1), "size": f"{w}x{h}",
                "seed": seed}
    except Exception as e:
        return {"model": model_key, "status": "error",
                "error": str(e)[:300], "duration": 0}
    finally:
        release_model()


def run_model(model_key, prompt, width, height, seed, backend=None):
    be = (backend or _settings.get("backend", "comfy") or "comfy").lower()
    if MODELS.get(model_key, {}).get("comfy_only"):
        be = "comfy"
    if MODELS.get(model_key, {}).get("direct_only"):
        be = "direct"
    with _admit(_target_for(model_key, be)):
        with _image_session():
            return _run_model_impl(model_key, prompt, width, height, seed,
                                   backend=be)


def _admin_seed():
    raw = os.environ.get("IMAGEHUB_ADMINS", "grigs")
    return {x.strip() for x in raw.split(",") if x.strip()}


def _hash_key(k):
    import hashlib
    return hashlib.sha256(k.encode()).hexdigest()


def _api_authed(apikey, request=None):
    """外部调用必须有 Key（body apikey 或 Authorization: Bearer）；网页登录会话可直接调用"""
    if apikey:
        ok, _ = _key_valid(apikey)
        return ok
    if request is not None:
        if request.session.get("user") or {}:
            return True
        if _api_key_user(request):
            return True
    return False


def _key_valid(raw):
    """校验请求体中的 apikey；返回 (ok, info)"""
    if not raw:
        return True, {"name": "anonymous", "role": "user", "is_admin": False}
    h = _hash_key(raw.strip())
    try:
        conn = db()
        row = conn.execute("SELECT name, role, enabled FROM api_keys WHERE key_hash=?",
                           (h,)).fetchone()
        if row and row[2]:
            conn.execute("UPDATE api_keys SET last_used=? WHERE key_hash=?", (time.time(), h))
            conn.commit()
        conn.close()
    except Exception:
        return False, None
    if not row or not row[2]:
        return False, None
    return True, {"name": row[0], "role": row[1], "is_admin": row[1] == "admin"}


def _api_key_user(request):
    """Bearer key → {name, role, is_admin}"""
    auth = request.headers.get("authorization", "")
    if not auth.lower().startswith("bearer "):
        return None
    h = _hash_key(auth[7:].strip())
    try:
        conn = db()
        row = conn.execute("SELECT name, role, enabled FROM api_keys WHERE key_hash=?",
                           (h,)).fetchone()
        if row and row[2]:
            conn.execute("UPDATE api_keys SET last_used=? WHERE key_hash=?", (time.time(), h))
            conn.commit()
        conn.close()
    except Exception:
        return None
    if not row or not row[2]:
        return None
    return {"name": row[0], "role": row[1], "is_admin": row[1] == "admin"}


def _is_admin(request):
    tok = os.environ.get("IMAGEHUB_ADMIN_TOKEN", "")
    if tok and request.headers.get("x-admin-token") == tok:
        return True
    u = _api_key_user(request)
    if u and u.get("is_admin"):
        return True
    sess = request.session.get("user") or {}
    return bool(sess.get("is_admin"))


def _require_admin(request):
    if not _is_admin(request):
        raise HTTPException(403, "需要管理员权限")


def _audit(actor, action, detail=None):
    try:
        conn = db()
        conn.execute("INSERT INTO audit(actor,action,detail,created) VALUES(?,?,?,?)",
                     (actor, action,
                      json.dumps(detail if detail is not None else "",
                                 ensure_ascii=False)[:2000],
                      time.time()))
        conn.commit()
        conn.close()
    except Exception:
        pass


def _upsert_user(u):
    """登录时同步 yz-login 用户；is_admin 以本地为准（新用户按种子/票据初始化）"""
    uid = str(u.get("id") or u.get("username") or "")
    if not uid:
        return 0
    now = time.time()
    conn = db()
    row = conn.execute("SELECT is_admin FROM users WHERE id=?", (uid,)).fetchone()
    if row is None:
        seed_admin = 1 if (u.get("username") in _admin_seed() or u.get("is_admin")) else 0
        conn.execute("INSERT INTO users VALUES(?,?,?,?,?,?,?)",
                     (uid, u.get("username"), u.get("display_name"), seed_admin, "yz", now, now))
        is_admin = seed_admin
    else:
        conn.execute("UPDATE users SET username=?, display_name=?, synced_at=? WHERE id=?",
                     (u.get("username"), u.get("display_name"), now, uid))
        is_admin = row[0]
    conn.commit()
    conn.close()
    return is_admin


def _upsert_job_result(job_id, prompt, models, created, results, status):
    conn = db()
    try:
        conn.execute(
            "INSERT INTO jobs(id,prompt,models,created,results,status) "
            "VALUES(?,?,?,?,?,?) ON DUPLICATE KEY UPDATE "
            "results=VALUES(results), status=VALUES(status)",
            (job_id, prompt, json.dumps(models), created,
             json.dumps(results), status),
        )
        conn.commit()
    finally:
        conn.close()


def record_job(prompt, model_keys, results, status="done", project=None):
    """把单次生成写入历史（供 /v1 与 /api/edit 使用）"""
    jid = uuid.uuid4().hex[:12]
    try:
        conn = db()
        conn.execute("INSERT INTO jobs(id,prompt,models,created,results,status,project) "
                     "VALUES (?,?,?,?,?,?,?) ON DUPLICATE KEY UPDATE "
                     "prompt=VALUES(prompt), models=VALUES(models), created=VALUES(created), "
                     "results=VALUES(results), status=VALUES(status), project=VALUES(project)",
                     (jid, prompt, json.dumps(model_keys), time.time(),
                      json.dumps(results), status, project))
        conn.commit()
        conn.close()
        _prewarm_thumbs(results)
    except Exception as e:
        logger.warning(f"写入历史失败: {e}")
    return jid


def run_job(job_id, prompt, model_keys, width, height, seed, backend=None):
    """对比任务：所有模型同时进入队列（并发提交），由调度器排队依次执行。

    并发提交的目的：对比期间各目标都在队列中以等待人数占位，
    TTS 等其它目标无法插队；实际执行仍由 GPU 调度串行化。
    """
    created = _jobs.get(job_id, {}).get("created", time.time())
    results = []
    lock = threading.Lock()

    def _work(mk):
        try:
            r = run_model(mk, prompt, width, height, seed, backend=backend)
        except Exception as e:
            r = {"model": mk, "status": "error", "error": str(e)[:300]}
        with lock:                       # 结果按完成顺序追加（前端按 model 匹配）
            results.append(r)
            with _lock:
                _jobs[job_id]["results"] = list(results)
            try:
                _upsert_job_result(job_id, prompt, model_keys, created,
                                   list(results), "running")
            except Exception:
                pass

    threads = [threading.Thread(target=_work, args=(mk,), daemon=True)
               for mk in model_keys]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    with _lock:
        _jobs[job_id]["status"] = "done"
    _upsert_job_result(job_id, prompt, model_keys, created, list(results), "done")
    _prewarm_thumbs(results)



# ==================== GPU 功耗控制 ====================
def _power_info():
    """读取各 GPU 功耗信息；无 GPU/无 nvidia-smi 时返回空列表（中心无卡）。"""
    try:
        r = subprocess.run(
            ["nvidia-smi",
             "--query-gpu=index,power.limit,power.default_limit,"
             "power.min_limit,power.max_limit",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return []
    if r.returncode != 0:
        return []
    out = (r.stdout or "").strip()
    rows = []
    for line in out.split("\n"):
        p = [x.strip() for x in line.split(",")]
        if len(p) < 5:
            continue
        try:
            rows.append({"index": int(p[0]),
                         "limit": int(float(p[1])),
                         "default": int(float(p[2])),
                         "min": int(float(p[3])),
                         "max": int(float(p[4]))})
        except (TypeError, ValueError):
            continue
    return rows


class PowerReq(BaseModel):
    gpu: str = "all"          # "all" 或 "0".."3"
    limit: Optional[int] = None   # None = 恢复默认


@app.get("/api/power")
def api_power():
    return _power_info()


@app.post("/api/power")
def api_set_power(req: PowerReq, request: Request):
    _require_admin(request)
    info = {r["index"]: r for r in _power_info()}
    targets = list(info.keys()) if str(req.gpu) == "all" else [int(req.gpu)]
    changed = []
    for i in targets:
        if i not in info:
            continue
        g = info[i]
        val = g["default"] if req.limit is None else int(req.limit)
        if not (g["min"] <= val <= g["max"]):
            raise HTTPException(400, f"GPU{i} 功耗需在 {g['min']}~{g['max']}W 之间")
        r = subprocess.run(["nvidia-smi", "-i", str(i), "-pl", str(val)],
                           capture_output=True, text=True, timeout=20)
        if r.returncode != 0:
            raise HTTPException(500, f"GPU{i} 设置失败: {(r.stderr or r.stdout)[:200]}")
        changed.append({"index": i, "limit": val})
    logger.info(f"功耗调整: {changed}")
    return {"ok": True, "changed": changed, "current": _power_info()}


# ==================== OpenAI 兼容接口 ====================
MODEL_ALIASES = {
    "h3": "h3", "h3-image": "h3", "minimax-h3": "h3", "minimax_h3": "h3",
    "h3t": "h3t", "h3-tela": "h3t", "tela": "h3t",
    "h3t-image": "h3t", "minimax-h3-tela": "h3t",
    "qwen": "qwen", "qwen-image": "qwen", "qwen-image-2.1": "qwen",
    "qwen-image-2.1-turbo": "qwen",
    "zimage": "zimage", "z-image": "zimage", "z-image-turbo": "zimage",
    "moss": "moss", "moss-image": "moss",
    "flux2klein": "flux2klein", "flux-2-klein": "flux2klein",
    "flux2-klein": "flux2klein", "flux-klein": "flux2klein",
    "flux": "flux2klein", "flux2": "flux2klein",
    "nemotron": "nemotron", "nemotron-image": "nemotron",
    "nemotron-labs-image": "nemotron", "nemotron-30b": "nemotron",
}


class OAIImageRequest(BaseModel):
    prompt: str
    model: Optional[str] = "qwen"
    backend: Optional[str] = None  # 生成后端：comfyui | direct；留空用全局设置（默认 comfyui）
    com: Optional[str] = None      # 兼容旧参数（等同 backend），后续可移除
    apikey: Optional[str] = None   # 可选：调用密钥，留空匿名调用
    only_loaded: bool = False   # true=只用当前已加载模型，不触发切换
    n: int = 1
    size: str = "1024x1024"
    response_format: str = "b64_json"
    seed: Optional[int] = None


@app.get("/v1/models")
def v1_models():
    return {"object": "list",
            "data": [{"id": k, "object": "model", "owned_by": "imagehub",
                      "label": v["label"], "default_size": list(v["size"]),
                      "max_size": v.get("max_size"),
                      "capabilities": (["t2i", "edit"] if k == "edit" else
                                       (["t2i", "controlnet"] if k == "qwen" else ["t2i"]))}
                     for k, v in MODELS.items() if not v.get("hidden")
                     and _model_enabled(k)]}


@app.post("/v1/images/generations")
def v1_generate(req: OAIImageRequest, request: Request):
    if not _api_authed(getattr(req, "apikey", None), request):
        raise HTTPException(401, "需要 API Key（网页登录状态可直接调用）")
    raw_key = (req.model or "auto").strip()
    lowered = raw_key.lower()
    # model=auto/loaded/current：直接使用当前已加载模型
    if lowered in ("auto", "loaded", "current"):
        with _cond:
            cur = _state["loaded"]
        if cur and _model_enabled(cur):
            key = cur                      # 有已加载且启用的模型 → 直接用
        elif req.only_loaded:
            raise HTTPException(503, {
                "error": ("当前已加载模型已禁用" if cur else
                          "当前没有已加载的模型（only_loaded=true 不加载）"),
                "hint": "去掉 only_loaded 或显式指定 model",
                "loaded": cur,
            })
        else:
            key = "qwen" if _model_enabled("qwen") else _first_enabled_model()
            if not key:
                raise HTTPException(503, {"error": "没有启用的模型"})
            logger.info("auto: 无可用已加载模型，回落到 %s", key)
    else:
        key = MODEL_ALIASES.get(lowered, raw_key)
        if key not in MODELS:
            raise HTTPException(400, f"未知模型 {raw_key}，可用: {list(MODELS)} + auto")
        if not _model_enabled(key):
            raise HTTPException(403, {"error": f"模型 {key} 已禁用",
                                      "hint": "管理员可在设置页重新启用"})
        if not _model_ready(key):
            raise HTTPException(503, {"error": f"模型 {key} 尚未就绪",
                                      "hint": "权重或服务配置未完成"})
        if req.only_loaded:
            with _cond:
                cur = _state["loaded"]
            if cur != key:
                raise HTTPException(409, {
                    "error": f"当前已加载的是 {cur or '无'}，未加载 {key}",
                    "hint": "去掉 only_loaded 会自动切换（约 20~40 秒）",
                    "loaded": cur,
                    "requested": key,
                })
    try:
        w, h = [int(x) for x in req.size.lower().split("x")]
    except Exception:
        raise HTTPException(400, "size 格式应为 1024x1024")
    res = run_model(key, req.prompt, w, h, req.seed if req.seed is not None else 42,
                    backend=_req_backend(getattr(req, "backend", None),
                                        getattr(req, "com", None)))
    if res.get("status") != "ok" or not res.get("image"):
        err = res.get("error", "生成失败")
        if "最大支持" in err:
            raise HTTPException(400, err)
        raise HTTPException(500, err)
    data = []
    if req.response_format == "b64_json":
        # ComfyUI 输出在 /opt/ComfyUI/output，直连输出在 OUTPUT_DIR；统一走回退查找
        path = _find_source(res["image"])
        if not path:
            raise HTTPException(500, f"找不到生成结果文件: {res['image']}")
        with open(path, "rb") as f:
            data.append({"b64_json": base64.b64encode(f.read()).decode(),
                         "revised_prompt": req.prompt})
    else:
        data.append({"url": f"/image/{res['image']}", "revised_prompt": req.prompt})
    if _api_store("image"):
        job_id = record_job(req.prompt, [key],
                            [{"model": key, "status": "ok", "image": res["image"],
                              "duration": res.get("duration"), "size": res.get("size"),
                              "seed": res.get("seed")}])
    else:
        job_id = None
        src = _find_source(res["image"])
        if src:
            _api_temp_add(src)
    return {"created": int(time.time()), "data": data,
            "model": key, "duration_s": res.get("duration"),
            "size": res.get("size"), "job_id": job_id}


# ==================== 图片编辑（Qwen-Image-Edit-2511 直连服务） ====================
EDIT_LABEL = "Qwen-Image-Edit-2511"
EDIT_NEEDS = SERVICES["edit"]["needs"]

MODELS["edit"] = {"name": "edit", "svc": "edit", "label": EDIT_LABEL,
                  "size": (1024, 1024), "warm": (1024, 1024), "hidden": True,
                  "note": "上传图片 + 指令编辑", "gpus": "GPU2+GPU3 · DiT@2 编码器@3"}


class EditReq(BaseModel):
    prompt: str
    image_b64: str
    seed: Optional[int] = None
    steps: int = 20


def _api_edit_impl(req: EditReq):
    if not _model_enabled("edit"):
        raise HTTPException(403, {"error": "编辑模型已禁用"})
    if not all(os.path.exists(p) for p in EDIT_NEEDS):
        raise HTTPException(503, {"error": "编辑模型权重尚未就绪",
                                  "hint": "需要 diffusers 组件 + GGUF DiT"})
    raw = req.image_b64.split(",")[-1]
    try:
        base64.b64decode(raw)
    except Exception:
        raise HTTPException(400, "图片 base64 解析失败")
    if _settings.get("backend") == "comfy":
        # ComfyUI 编辑路径
        os.makedirs(COMFY_INPUT, exist_ok=True)
        name = f"hub_edit_{uuid.uuid4().hex[:8]}.png"
        with open(os.path.join(COMFY_INPUT, name), "wb") as f:
            f.write(base64.b64decode(raw))
        with _comfy_lock:
            if not ensure_comfy():
                raise HTTPException(503, "ComfyUI 未就绪")
            comfy_free()
            _apply_comfy_devices("edit")      # 按设置的 GPU 分配（避免沿用上个模型的设备）
            t0 = time.time()
            ok, imgs, err, dur = _submit_wait(
                wf_qwen_edit(req.prompt, name, 1024, 1024,
                             req.seed if req.seed is not None else 42, req.steps))
        if not ok:
            return {"status": "error", "error": err, "duration": dur}
        record_job(req.prompt, ["edit"],
                   [{"model": "edit", "status": "ok",
                     "image": imgs[0] if imgs else None, "duration": dur}])
        return {"status": "ok", "image": imgs[0] if imgs else None,
                "duration": dur, "model": EDIT_LABEL}
    try:
        acquire_model("edit")
    except Exception as e:
        raise HTTPException(503, f"编辑服务启动失败: {str(e)[:200]}")
    try:
        port = SERVICES["edit"]["port"]
        t0 = time.time()
        d = http_post(f"http://127.0.0.1:{port}/v1/images/generations",
                      {"prompt": req.prompt, "image": raw, "size": "1024x1024",
                       "seed": req.seed if req.seed is not None else 42,
                       "num_inference_steps": req.steps,
                       "response_format": "b64_json"}, timeout=1800)
        item = (d.get("data") or [{}])[0]
        b64 = item.get("b64_json")
        if not b64:
            return {"status": "error", "error": "编辑服务未返回图片",
                    "duration": round(time.time() - t0, 1)}
        name = f"hub_edit_{uuid.uuid4().hex[:8]}.png"
        with open(os.path.join(OUTPUT_DIR, name), "wb") as f:
            f.write(base64.b64decode(b64))
        record_job(req.prompt, ["edit"],
                   [{"model": "edit", "status": "ok", "image": name,
                     "duration": round(time.time() - t0, 1)}])
        return {"status": "ok", "image": name,
                "duration": round(time.time() - t0, 1), "model": EDIT_LABEL}
    except Exception as e:
        return {"status": "error", "error": str(e)[:300],
                "duration": round(time.time() - t0, 1)}
    finally:
        release_model()


@app.post("/api/edit")
def api_edit(req: EditReq):
    be = (_settings.get("backend", "comfy") or "comfy").lower()
    target = "comfy:qwen" if be == "comfy" else "direct:edit"
    with _admit(target):
        with _image_session():
            return _api_edit_impl(req)


@app.get("/api/edit/model")
def api_edit_model():
    return {"key": "edit", "label": EDIT_LABEL,
            "note": "上传图片 + 指令进行编辑（20 步）",
            "ready": all(os.path.exists(p) for p in EDIT_NEEDS),
            "enabled": _model_enabled("edit")}


@app.get("/api/edit/ready")
def api_edit_ready():
    return {"ready": all(os.path.exists(p) for p in EDIT_NEEDS)}


# ==================== API ====================
class CompareReq(BaseModel):
    prompt: str
    models: List[str]
    backend: Optional[str] = None
    width: Optional[int] = None
    height: Optional[int] = None
    seed: Optional[int] = None


class VideoReq(BaseModel):
    model: str = "tela"
    prompt: str = ""
    size: str = "736x1024"
    seconds: float = 3.0
    frames: Optional[int] = None
    steps: Optional[int] = None
    audio: str = "generate"
    seed: Optional[int] = None
    apikey: Optional[str] = None


_VIDEO_JOBS = {}
_VIDEO_JOBS_LOCK = threading.Lock()
VIDEO_DIR = os.path.join(OUTPUT_DIR, "video")
os.makedirs(VIDEO_DIR, exist_ok=True)


def _video_retention_once():
    """删除超过 video_ttl_days（默认 7 天）的视频与 sidecar。"""
    try:
        days = int(_settings.get("video_ttl_days", 7))
    except (TypeError, ValueError):
        days = 7
    if days <= 0:
        return 0
    cutoff = time.time() - days * 86400
    removed = 0
    try:
        names = os.listdir(VIDEO_DIR)
    except OSError:
        return 0
    for fn in names:
        if not (fn.endswith(".mp4") or fn.endswith(".json")):
            continue
        path = os.path.join(VIDEO_DIR, fn)
        try:
            if os.path.getmtime(path) < cutoff:
                os.remove(path)
                removed += 1
        except OSError:
            continue
    return removed


def _video_retention_loop():
    time.sleep(60)
    while True:
        try:
            n = _video_retention_once()
            if n:
                logger.info("视频保留清理：删除 %s 个过期文件", n)
        except Exception:
            logger.exception("视频保留清理失败")
        time.sleep(86400)


def _video_set(job_id, **kw):
    with _VIDEO_JOBS_LOCK:
        job = _VIDEO_JOBS.get(job_id)
        if job:
            job.update(kw)


def _video_get_json(url, timeout=10, headers=None):
    req = urllib.request.Request(url, headers=headers or {})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


_RAYLIGHT_PRESETS = [
    (1344, 768, "Горизонт 16:9 — 1344x768 (максимум)"),
    (1152, 640, "Горизонт 16:9 — 1152x640"),
    (864, 480, "Горизонт 16:9 — 864x480 (быстро)"),
    (1024, 768, "Горизонт 4:3 — 1024x768"),
    (768, 1344, "Вертикаль 9:16 — 768x1344 (Shorts, Reels)"),
    (640, 1152, "Вертикаль 9:16 — 640x1152"),
    (480, 864, "Вертикаль 9:16 — 480x864 (быстро)"),
    (768, 1024, "Вертикаль 3:4 — 768x1024"),
    (768, 768, "Квадрат 1:1 — 768x768"),
]


def _raylight_match(w, h):
    """按画幅比例优先、面积次之，选最接近的 Raylight 预设。

    返回 (宽, 高, 预设字符串)；预设字符串必须与节点 H3Resolution 的选项完全一致。
    """
    req_ar = math.log(max(1, w) / max(1, h))
    req_area = math.log(max(1, w) * max(1, h))
    best = None
    for pw, ph, label in _RAYLIGHT_PRESETS:
        ar = abs(math.log(pw / ph) - req_ar)
        area = abs(math.log(pw * ph) - req_area)
        score = ar * 4 + area * 0.25
        if best is None or score < best[0]:
            best = (score, pw, ph, label)
    if best is None:
        return 768, 768, "Квадрат 1:1 — 768x768"
    return best[1], best[2], best[3]


def _raylight_find_output(entry):
    outs = (entry or {}).get("outputs") or {}
    for _node, out in outs.items():
        for key in ("images", "gifs", "videos", "files"):
            items = out.get(key) if isinstance(out, dict) else None
            if isinstance(items, list):
                for it in items:
                    if isinstance(it, dict) and (it.get("filename") or "").lower().endswith(".mp4"):
                        return it
    return None


def _video_worker_raylight(job_id, req):
    t0 = time.time()
    try:
        if not _model_enabled("h3ray"):
            raise RuntimeError("模型 h3ray 已禁用")
        if not _model_ready("h3ray"):
            raise RuntimeError("h3ray 模型未就绪")
        _video_set(job_id, status="waiting", progress=0)
        with _admit(_target_for("h3ray", "direct")):
            with _image_session():
                _stop_comfy()
                _video_set(job_id, status="starting", progress=0)
                acquire_model("h3ray")
                try:
                    port = SERVICES["h3ray"]["port"]
                    try:
                        w, h = [int(x) for x in req.size.lower().split("x")]
                    except Exception:
                        w, h = 768, 1024
                    tpl = os.path.join(BASE_DIR, "tools", "raylight_h3_t2v.json")
                    with open(tpl, encoding="utf-8") as f:
                        graph = json.load(f)
                    graph["1"]["inputs"]["GPU_SELECT"] = "0,1"
                    graph["1"]["inputs"]["GPU"] = 2
                    rw, rh, preset = _raylight_match(w, h)
                    graph["9"]["inputs"]["preset"] = preset
                    _video_set(job_id, size=f"{rw}x{rh}")
                    # 双保险：工作流只认 seconds，入口已校验，这里再夹一次
                    secs = float(req.seconds or 3)
                    if not (1 <= secs <= 15):
                        secs = 3.0
                    graph["11"]["inputs"]["seconds"] = secs
                    # 步数：6 步 turbo 会明显软化音频，默认 8 步
                    steps = int(req.steps or 8)
                    if not (4 <= steps <= 30):
                        steps = 8
                    graph["10"]["inputs"]["value"] = steps
                    graph["12"]["inputs"]["prompt"] = req.prompt
                    seed = int(req.seed) if req.seed is not None else random.randint(1, 2**31 - 1)
                    graph["14"]["inputs"]["noise_seed"] = seed
                    graph["18"]["inputs"]["filename_prefix"] = f"video/raylight_{job_id}"
                    r = http_post(f"http://127.0.0.1:{port}/prompt",
                                  {"prompt": graph, "client_id": job_id}, timeout=120)
                    pid = r.get("prompt_id")
                    if not pid:
                        raise RuntimeError("Raylight 未返回 prompt_id")
                    _video_set(job_id, status="running", progress=10,
                               tela_id=pid)
                    _tmo = _video_timeout_s()
                    deadline = (time.time() + _tmo) if _tmo > 0 else None
                    item = None
                    entry = {}
                    while deadline is None or time.time() < deadline:
                        time.sleep(3)
                        with _VIDEO_JOBS_LOCK:
                            _cur = _VIDEO_JOBS.get(job_id)
                        if not _cur or _cur.get("status") == "cancelled":
                            raise RuntimeError("任务已取消")
                        hist = _video_get_json(
                            f"http://127.0.0.1:{port}/history/{pid}", timeout=15)
                        entry = hist.get(pid) or {}
                        if entry:
                            item = _raylight_find_output(entry)
                            if item:
                                break
                            st = entry.get("status") or {}
                            if st.get("status_str") == "error":
                                raise RuntimeError("Raylight 生成失败")
                            _video_set(job_id, status="running", progress=60)
                    if not item:
                        raise RuntimeError(f"Raylight 生成超时（{_tmo}s）")
                    _video_set(job_id, status="running", progress=90)
                    from urllib.parse import quote as _q
                    fn = item.get("filename") or ""
                    sub = item.get("subfolder") or ""
                    typ = item.get("type") or "output"
                    url = (f"http://127.0.0.1:{port}/view?filename={_q(fn)}"
                           f"&subfolder={_q(sub)}&type={_q(typ)}")
                    with _VIDEO_JOBS_LOCK:
                        store = bool((_VIDEO_JOBS.get(job_id) or {}).get("store", True))
                    name = (f"vid_{job_id}.mp4" if store
                            else f"tmp_api_vid_{job_id}.mp4")
                    out_path = os.path.join(VIDEO_DIR, name)
                    _video_download(url, out_path, timeout=300)
                    if not store:
                        _api_temp_add(out_path)
                    _video_set(job_id, status="completed", progress=100,
                               file=name, url=f"/video/{name}",
                               duration=round(time.time() - t0, 1),
                               bytes=os.path.getsize(out_path),
                               tela={"wall_ms": int((time.time() - t0) * 1000)})
                    if store:
                        with _VIDEO_JOBS_LOCK:
                            job = dict(_VIDEO_JOBS.get(job_id) or {})
                        job.update(model="raylight", seed=seed)
                        _video_write_meta(job)
                    # 删除 Raylight 自己的输出，避免重复占盘
                    try:
                        src = os.path.realpath(os.path.join(
                            "/opt/raylight-output", sub or "", fn))
                        root = os.path.realpath("/opt/raylight-output") + os.sep
                        if src.startswith(root) and os.path.isfile(src):
                            os.unlink(src)
                    except OSError:
                        pass
                finally:
                    release_model()
    except Exception as e:
        logger.exception("Raylight 视频任务失败: %s", job_id)
        _video_set(job_id, status="failed", error=str(e)[:500],
                   duration=round(time.time() - t0, 1))


def _video_worker(job_id, req):
    """视频任务独立线程：从入队到 MP4 下载完成，全程持有图像会话。"""
    with _VIDEO_JOBS_LOCK:
        _job = _VIDEO_JOBS.get(job_id) or {}
        _vmodel = _job.get("model", "tela")
        if _job.get("status") == "cancelled":
            return
    if _vmodel == "raylight":
        return _video_worker_raylight(job_id, req)
    if _vmodel == "k6":
        return _video_worker_http(job_id, req, "k6")
    return _video_worker_http(job_id, req, "h3v")


class SlotPool:
    """通用槽位池：谁空谁接，拿到即标记，finally 释放。

    slots_fn 每次调用返回当前槽位列表，实例数调整无需重建池。
    占用以本地标记为准；进程崩溃导致的残留由调用方 finally 释放兜底。
    """

    def __init__(self, slots_fn):
        self._slots_fn = slots_fn
        self._cond = threading.Condition()
        self._active = {}

    def slots(self):
        return list(self._slots_fn())

    def acquire(self, timeout=120, what="实例"):
        deadline = time.time() + timeout
        with self._cond:
            while True:
                for slot in self._slots_fn():
                    if self._active.get(slot, 0) == 0:
                        self._active[slot] = 1
                        return slot
                left = deadline - time.time()
                if left <= 0:
                    raise RuntimeError(f"等待{what}超时")
                self._cond.wait(min(left, 2))

    def release(self, slot):
        with self._cond:
            self._active[slot] = max(0, self._active.get(slot, 0) - 1)
            self._cond.notify_all()

    def snapshot(self):
        out = {}
        slots = self._slots_fn()
        with self._cond:
            for s in slots:
                out[s] = self._active.get(s, 0)
        return out


def _video_timeout_s():
    """0 = 完全不限；其他值 60~14400 秒。

    设置缺失/损坏时回退 3600，只有显式配置 0 才视为不限。
    """
    raw = _settings.get("video_timeout_s", 0)
    try:
        v = int(raw)
    except (TypeError, ValueError):
        v = 0
    return 0 if v == 0 else min(14400, max(60, v))


def _tela_pool_size():
    try:
        n = int(_settings.get("vid_tela_instances") or 1)
    except (TypeError, ValueError):
        n = 1
    g = ((_settings.get("img_models") or {}).get("h3v") or {}).get("gpus") or []
    # 新规则：选了几张卡就几个实例；未配置时才用旧 vid_tela_instances
    n = len(g) if g else n
    return max(1, min(2, n))


def _tela_pool_services():
    return ["h3v", "h3v2"][:_tela_pool_size()]


_TELA_POOL = SlotPool(_tela_pool_services)


def _k6_pool_size():
    g = ((_settings.get("img_models") or {}).get("k6") or {}).get("gpus") or []
    return max(1, min(4, len(g) or 1))


def _k6_pool_services():
    return ["k6", "k6b", "k6c", "k6d"][:_k6_pool_size()]


_K6_POOL = SlotPool(_k6_pool_services)


def _video_worker_http(job_id, req, svc_key):
    """Tela / Kandinsky 共用的异步 HTTP 视频接口。"""
    t0 = time.time()
    pool_slot = None
    pool_counted = False
    try:
        if not _model_enabled(svc_key):
            raise RuntimeError(f"模型 {svc_key} 已禁用")
        if not _model_ready(svc_key):
            raise RuntimeError(f"{svc_key} 模型未就绪")
        _video_set(job_id, status="waiting", progress=0)
        with _admit(_target_for(svc_key, "direct")):
            with _image_session():
                _stop_comfy()
                _video_set(job_id, status="starting", progress=0)
                if svc_key == "h3v":
                    # Tela 池：每个实例独占一张卡；整机只保留池内服务
                    pool_slot = _TELA_POOL.acquire(what="Tela 实例")
                    work_svc = pool_slot
                elif svc_key == "k6":
                    # k6 多实例：每张卡一个进程
                    pool_slot = _K6_POOL.acquire(what="Kandinsky6 实例")
                    work_svc = pool_slot
                else:
                    work_svc = svc_key
                    acquire_model(work_svc)
                try:
                    _video_set(job_id, svc=work_svc)
                    if pool_slot:
                        pool_svcs = (_tela_pool_services() if svc_key == "h3v"
                                     else _k6_pool_services())
                        keep = set(pool_svcs) | {work_svc}
                        for k in SERVICES:
                            if k not in keep:
                                stop_service(k)
                        start_service(work_svc)
                        with _cond:
                            _state["loaded"] = ("h3v" if svc_key == "h3v"
                                                else "k6")
                            _state["active"] += 1
                        pool_counted = True
                    port = SERVICES[work_svc]["port"]
                    hdr = None
                    if work_svc in ("k6", "k6b", "k6c", "k6d"):
                        # 发令牌前确认实例只监听回环且健康接口校验通过
                        if not (_k6_loopback_ok(SERVICES[work_svc]["port"])
                                and _k6_proc_ok(work_svc,
                                                SERVICES[work_svc]["port"])
                                and _k6_health_ok(SERVICES[work_svc]["port"])):
                            raise RuntimeError(
                                f"{work_svc} 未通过回环/令牌校验，拒绝发送 K6 token")
                        hdr = {"X-K6-Token": SERVICES["k6"]["env"]["K6_TOKEN"]}
                    payload = {"prompt": req.prompt, "size": req.size,
                               "audio": req.audio}
                    if work_svc in ("k6", "k6b", "k6c", "k6d"):
                        payload["seconds"] = float(req.seconds)
                    elif req.frames:
                        payload["frames"] = int(req.frames)
                    else:
                        payload["seconds"] = float(req.seconds)
                    if req.seed is not None:
                        payload["seed"] = int(req.seed)
                    if work_svc in ("h3v", "h3v2") and req.steps is not None:
                        # Tela（h3v 池）支持 steps，官方 POST /v1/videos 接受该字段
                        payload["steps"] = int(req.steps)
                    r = http_post(f"http://127.0.0.1:{port}/v1/videos",
                                  payload, timeout=120, headers=hdr)
                    vid = r.get("id")
                    if not vid:
                        raise RuntimeError("视频服务未返回任务 ID")
                    _video_set(job_id, status="running", tela_id=vid,
                               progress=0)
                    _tmo = _video_timeout_s()
                    deadline = (time.time() + _tmo) if _tmo > 0 else None
                    st = {}
                    while deadline is None or time.time() < deadline:
                        time.sleep(2)
                        with _VIDEO_JOBS_LOCK:
                            _cur = _VIDEO_JOBS.get(job_id)
                        if not _cur or _cur.get("status") == "cancelled":
                            raise RuntimeError("任务已取消")
                        st = _video_get_json(
                            f"http://127.0.0.1:{port}/v1/videos/{vid}",
                            timeout=15, headers=hdr)
                        status = (st.get("status") or "").lower()
                        prog = int(st.get("progress") or 0)
                        _video_set(job_id, status="running",
                                   progress=max(0, min(100, prog)))
                        if status == "completed":
                            break
                        if status == "failed":
                            err = st.get("error")
                            msg = err.get("message") if isinstance(err, dict) else err
                            raise RuntimeError(msg or "视频生成失败")
                    else:
                        raise RuntimeError(f"视频生成超时（{_tmo}s）")
                    with _VIDEO_JOBS_LOCK:
                        store = bool((_VIDEO_JOBS.get(job_id) or {}).get("store", True))
                    name = (f"vid_{job_id}.mp4" if store
                            else f"tmp_api_vid_{job_id}.mp4")
                    out_path = os.path.join(VIDEO_DIR, name)
                    _video_download(
                        f"http://127.0.0.1:{port}/v1/videos/{vid}/content",
                        out_path, timeout=300, headers=hdr)
                    if not store:
                        _api_temp_add(out_path)
                    try:
                        req_del = urllib.request.Request(
                            f"http://127.0.0.1:{port}/v1/videos/{vid}",
                            method="DELETE", headers=hdr or {})
                        urllib.request.urlopen(req_del, timeout=10).read()
                    except Exception:
                        pass
                    meta = (st.get("tela") or {})
                    _video_set(job_id, status="completed", progress=100,
                               file=name, url=f"/video/{name}",
                               duration=round(time.time() - t0, 1),
                               bytes=os.path.getsize(out_path),
                               tela=meta)
                    if store:
                        with _VIDEO_JOBS_LOCK:
                            job = dict(_VIDEO_JOBS.get(job_id) or {})
                        if job:
                            _video_write_meta(job)
                finally:
                    _video_set(job_id, svc=None)
                    if pool_slot:
                        if pool_counted:
                            with _cond:
                                _state["active"] = max(0, _state["active"] - 1)
                                _cond.notify_all()
                        if svc_key == "h3v":
                            _TELA_POOL.release(pool_slot)
                        else:
                            _K6_POOL.release(pool_slot)
                    else:
                        release_model()
    except Exception as e:
        logger.exception("视频任务失败: %s", job_id)
        _video_set(job_id, status="failed", error=str(e)[:500],
                   duration=round(time.time() - t0, 1))


def _video_public(job):
    out = {k: job.get(k) for k in
           ("id", "model", "status", "progress", "prompt", "size", "seconds",
            "frames", "steps", "audio", "seed", "created", "file", "url",
            "duration", "bytes", "error", "tela")}
    return out


def _video_meta_path(name):
    base = os.path.basename(name)
    if not base.endswith(".mp4"):
        return None
    return os.path.join(VIDEO_DIR, base[:-4] + ".json")


def _video_write_meta(job):
    name = job.get("file") or ""
    path = _video_meta_path(name)
    if not path:
        return
    meta = dict(job)
    meta.pop("progress", None)
    meta.pop("error", None)
    try:
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
        os.replace(tmp, path)
    except Exception:
        logger.warning("视频元数据写入失败: %s", name, exc_info=True)


def _video_read_meta(name):
    path = _video_meta_path(name)
    if not path or not os.path.isfile(path):
        return {}
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def _video_backfill():
    """把历史 MP4 补进视频库；内存里还有 job 时带上原始 prompt。"""
    try:
        names = [n for n in os.listdir(VIDEO_DIR) if n.endswith(".mp4")]
    except OSError:
        return
    for name in names:
        if name.startswith("tmp_api_"):
            continue
        mp = _video_meta_path(name)
        if mp and os.path.isfile(mp):
            continue
        jid = name[4:-4] if name.startswith("vid_") else name[:-4]
        with _VIDEO_JOBS_LOCK:
            job = dict(_VIDEO_JOBS.get(jid) or {})
        meta = job or {"id": jid, "prompt": "历史测试视频", "size": "",
                       "seconds": None, "audio": "generate",
                       "created": os.path.getmtime(os.path.join(VIDEO_DIR, name)),
                       "status": "completed"}
        meta.update(file=name, url=f"/video/{name}",
                    status="completed", progress=None)
        _video_write_meta(meta)


def _video_owner(apikey, request):
    """视频任务归属：与 _request_identity 同一套校验，Bearer 也归到对应 key。"""
    return _request_identity(request, apikey)


def _request_identity(request, apikey=None):
    """调用方身份：只采用通过校验的凭据，避免用未校验字段伪造 owner。"""
    raw = str(apikey or "").strip()
    if raw:
        try:
            ok, _ = _key_valid(raw)
        except Exception:
            ok = False
        if ok:
            return "key:" + _hash_key(raw)
    if request is not None and _api_key_user(request):
        auth = request.headers.get("authorization") or ""
        return "key:" + _hash_key(auth[7:].strip())
    u = (request.session.get("user") or {}) if request is not None else {}
    return "user:" + str(u.get("id") or u.get("username") or "anonymous")


def _video_can_read(job, apikey, request):
    if not _api_authed(apikey, request):
        return False
    if _is_admin(request):
        return True
    return bool(job.get("owner")) and job.get("owner") == _video_owner(apikey, request)


def _video_download(url, path, max_bytes=512 * 1024 * 1024, timeout=300,
                    headers=None):
    """流式下载 MP4，限制最大字节数，避免把大响应读进内存。"""
    try:
        req = urllib.request.Request(url, headers=headers or {})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            cl = r.headers.get("Content-Length")
            if cl and int(cl) > max_bytes:
                raise RuntimeError("视频文件超过 512MB")
            total = 0
            with open(path, "wb") as f:
                while True:
                    b = r.read(1024 * 1024)
                    if not b:
                        break
                    total += len(b)
                    if total > max_bytes:
                        raise RuntimeError("视频文件超过 512MB")
                    f.write(b)
        return total
    except Exception:
        try:
            os.unlink(path)
        except OSError:
            pass
        raise


@app.post("/api/video/generations")
def api_video_generations(req: VideoReq, request: Request):
    if not _api_authed(req.apikey, request):
        raise HTTPException(401, "需要登录或 API Key")
    try:
        clen = int(request.headers.get("content-length") or 0)
    except ValueError:
        clen = 0
    if clen > 65536:
        raise HTTPException(413, "请求体过大")
    vmodel = (req.model or "tela").strip().lower()
    if vmodel not in ("tela", "raylight", "k6"):
        raise HTTPException(400, "model 只能是 tela/raylight/k6")
    svc_key = {"tela": "h3v", "raylight": "h3ray", "k6": "k6"}[vmodel]
    if not _model_enabled(svc_key):
        raise HTTPException(403, f"模型 {svc_key} 已禁用")
    if not _model_ready(svc_key):
        raise HTTPException(503, f"{svc_key} 模型未就绪")
    raw_prompt = req.prompt or ""
    if len(raw_prompt) > 8000:
        raise HTTPException(400, "prompt 过长")
    prompt = raw_prompt.strip()
    if not prompt:
        raise HTTPException(400, "prompt 不能为空")
    if len(prompt) > 6000:
        raise HTTPException(400, "prompt 不能超过 6000 字")
    m = re.fullmatch(r"(\d{2,5})x(\d{2,5})", (req.size or "").strip())
    if not m:
        raise HTTPException(400, "size 必须是 宽x高")
    w, h = int(m.group(1)), int(m.group(2))
    if not (480 <= w <= 2048 and 480 <= h <= 2048):
        raise HTTPException(400, "视频宽高需在 480~2048（最小分辨率 480）")
    if req.frames is not None:
        req.frames = int(req.frames)
        if not (5 <= req.frames <= 481):
            raise HTTPException(400, "frames 需在 5~481")
        frames_est = req.frames
    else:
        frames_est = int(math.ceil(float(req.seconds) * 24))
    # 规范化为秒；Raylight 只按 seconds 执行，必须独立校验上限，
    # 否则传 frames 时 seconds 会绕过校验直接进入工作流
    secs = frames_est / 24.0 if req.frames is not None else float(req.seconds)
    if not (1 <= secs <= 15) and (vmodel == "raylight" or req.frames is None):
        raise HTTPException(400, "seconds 需在 1~15")
    if vmodel == "k6" and req.frames is not None:
        raise HTTPException(400, "Kandinsky 6 只支持 seconds，不支持 frames")
    if vmodel == "k6" and not (1 <= secs <= 5):
        raise HTTPException(400, "Kandinsky 6 支持 1~5 秒")
    if w * h * max(1, frames_est) > 400_000_000:
        raise HTTPException(400, "分辨率×帧数过大")
    audio = (req.audio or "generate").lower()
    if audio not in ("generate", "none", "forced"):
        raise HTTPException(400, "audio 只能是 generate/none/forced")
    if req.steps is not None:
        req.steps = int(req.steps)
        if not (4 <= req.steps <= 30):
            raise HTTPException(400, "steps 需在 4~30")
    # 只把校验后的值传给 worker
    req.prompt = prompt
    req.size = f"{w}x{h}"
    req.audio = audio
    req.seconds = secs
    if req.seed is not None:
        req.seed = int(req.seed)
    jid = uuid.uuid4().hex[:12]
    api_call = bool(req.apikey) or bool(_api_key_user(request))
    store = (not api_call) or _api_store("video")
    with _VIDEO_JOBS_LOCK:
        _VIDEO_JOBS[jid] = {"id": jid, "model": vmodel,
                            "status": "queued", "progress": 0,
                            "store": store,
                            "prompt": prompt, "size": f"{w}x{h}",
                            "seconds": req.seconds, "frames": req.frames,
                            # Tela 未传 steps 时服务端走默认 6 步；传了则按请求记录
                            "steps": (6 if vmodel == "tela" and req.steps is None
                                      else req.steps),
                            "audio": audio, "seed": req.seed,
                            "owner": _video_owner(req.apikey, request),
                            "created": time.time()}
    threading.Thread(target=_video_worker, args=(jid, req),
                     daemon=True).start()
    with _VIDEO_JOBS_LOCK:
        return _video_public(_VIDEO_JOBS[jid])


@app.post("/api/video/jobs/{job_id}/cancel")
def api_video_cancel(job_id: str, request: Request,
                     req: Optional[dict] = None):
    """停止视频任务：只允许停止排队/运行中的任务。"""
    apikey = (req or {}).get("apikey") if isinstance(req, dict) else None
    with _VIDEO_JOBS_LOCK:
        job = _VIDEO_JOBS.get(job_id)
        if not job:
            raise HTTPException(404, "任务不存在")
        if not _video_can_read(job, apikey, request):
            raise HTTPException(401, "需要登录或 API Key")
        if job.get("status") not in ("queued", "running"):
            raise HTTPException(409, "任务已结束，无法停止")
        job["status"] = "cancelled"
        job["error"] = "用户已停止"
        model = job.get("model", "tela")
        svc = job.get("svc")
        pid = job.get("tela_id")
    try:
        if model == "raylight" and pid:
            # 只中断正在执行的那条 prompt，避免误伤后续任务
            port = SERVICES["h3ray"]["port"]
            try:
                q = _video_get_json(f"http://127.0.0.1:{port}/queue", timeout=5)
                running = [x[1] for x in (q.get("queue_running") or [])
                           if isinstance(x, list) and len(x) > 1]
                if running and running[0] != pid:
                    running = []
            except Exception:
                running = [pid]
            if running:
                http_post(f"http://127.0.0.1:{port}/interrupt", {}, timeout=10)
        elif svc and svc_alive(svc):
            stop_service(svc)
    except Exception:
        logger.warning("停止视频后端失败: %s", job_id, exc_info=True)
    return {"ok": True, "id": job_id, "status": "cancelled"}


@app.get("/api/video/jobs/{job_id}")
def api_video_job(job_id: str, request: Request,
                  apikey: Optional[str] = None):
    with _VIDEO_JOBS_LOCK:
        job = _VIDEO_JOBS.get(job_id)
        if not job:
            raise HTTPException(404, "任务不存在")
        if not _video_can_read(job, apikey, request):
            raise HTTPException(401, "需要登录或 API Key")
        return _video_public(job)


@app.get("/api/video/jobs/{job_id}/content")
def api_video_content(job_id: str, request: Request,
                      apikey: Optional[str] = None):
    with _VIDEO_JOBS_LOCK:
        job = _VIDEO_JOBS.get(job_id)
        if not job:
            raise HTTPException(404, "任务不存在")
        if not _video_can_read(job, apikey, request):
            raise HTTPException(401, "需要登录或 API Key")
        name = job.get("file")
        status = job.get("status")
    if status != "completed" or not name:
        raise HTTPException(409, "视频尚未完成")
    path = os.path.join(VIDEO_DIR, os.path.basename(name))
    if not os.path.isfile(path):
        raise HTTPException(404, "视频文件不存在")
    return FileResponse(path, media_type="video/mp4",
                        filename=os.path.basename(name))


@app.get("/video/{filename}")
def serve_video(filename: str, request: Request,
                apikey: Optional[str] = None):
    name = os.path.basename(filename or "")
    if not name or name != filename or not name.endswith(".mp4"):
        raise HTTPException(404, "视频不存在")
    with _VIDEO_JOBS_LOCK:
        job = next((j for j in _VIDEO_JOBS.values()
                    if j.get("file") == name), None)
        if not job:
            meta = _video_read_meta(name)
            if meta:
                job = meta
        if not job or not _video_can_read(job, apikey, request):
            raise HTTPException(401, "需要登录或 API Key")
    path = os.path.join(VIDEO_DIR, name)
    if not os.path.isfile(path):
        raise HTTPException(404, "视频不存在")
    return FileResponse(path, media_type="video/mp4")


def _video_library_items(limit=100):
    """本机视频库列表（不按 owner 过滤；调用方负责权限）。"""
    _video_backfill()
    out = []
    try:
        names = [n for n in os.listdir(VIDEO_DIR) if n.endswith(".mp4")]
    except OSError:
        names = []
    for name in names:
        if name.startswith("tmp_api_"):
            continue
        meta = _video_read_meta(name)
        if not meta:
            continue
        out.append({"id": meta.get("id") or name[4:-4],
                    "file": name, "url": f"/video/{name}",
                    "prompt": meta.get("prompt") or "",
                    "size": meta.get("size") or "",
                    "seconds": meta.get("seconds"),
                    "frames": meta.get("frames"),
                    "audio": meta.get("audio") or "generate",
                    "model": meta.get("model") or "tela",
                    "seed": meta.get("seed"),
                    "created": meta.get("created") or 0,
                    "duration": meta.get("duration")})
    out.sort(key=lambda x: x.get("created") or 0, reverse=True)
    limit = max(1, min(500, int(limit or 100)))
    return out[:limit]


@app.get("/api/video/library")
def api_video_library(request: Request, apikey: Optional[str] = None,
                      limit: int = 100):
    if not _api_authed(apikey, request):
        raise HTTPException(401, "需要登录或 API Key")
    admin = _is_admin(request)
    ident = _video_owner(apikey, request)
    out = _video_library_items(limit)
    if not admin:
        out = [v for v in _video_library_items(500)
               if (_video_read_meta(v["file"]) or {}).get("owner") == ident][:max(1, min(200, int(limit or 100)))]
    return {"ok": True, "videos": out}


def _internal_node_auth(request):
    """内部接口：节点必须显式带正确 node token；中心/单机要求管理员。"""
    if APP_ROLE == "node":
        got = (request.headers.get("x-node-token") or "").strip()
        if not NODE_TOKEN or not hmac.compare_digest(got, NODE_TOKEN):
            raise HTTPException(401, "unauthorized")
        return
    _require_admin(request)


@app.get("/api/internal/video/library")
def api_internal_video_library(request: Request):
    _internal_node_auth(request)
    return {"ok": True, "videos": _video_library_items(500)}


@app.post("/api/internal/video/delete/{video_id}")
def api_internal_video_delete(video_id: str, request: Request):
    """内部/管理员：删除本机视频（不做 owner 过滤）。"""
    _internal_node_auth(request)
    if not re.fullmatch(r"[A-Za-z0-9]{1,64}", video_id or ""):
        raise HTTPException(400, "video_id 非法")
    name = f"vid_{video_id}.mp4"
    path = os.path.join(VIDEO_DIR, name)
    if not os.path.isfile(path):
        raise HTTPException(404, "视频不存在")
    for pth in (path, _video_meta_path(name)):
        try:
            os.remove(pth)
        except OSError:
            pass
    return {"ok": True}


@app.post("/api/internal/video/clear")
def api_internal_video_clear(request: Request):
    """内部/管理员：清空本机视频库（物理删除）。"""
    _internal_node_auth(request)
    removed = 0
    try:
        names = os.listdir(VIDEO_DIR)
    except OSError:
        names = []
    for fn in names:
        if not (fn.startswith("vid_") and
                (fn.endswith(".mp4") or fn.endswith(".json"))):
            continue
        try:
            os.remove(os.path.join(VIDEO_DIR, fn))
            removed += 1
        except OSError:
            pass
    return {"ok": True, "removed": removed}


@app.get("/api/internal/video/file/{filename}")
def api_internal_video_file(filename: str, request: Request):
    """内部/管理员：直接读视频文件，不做 owner 过滤。"""
    _internal_node_auth(request)
    name = os.path.basename(filename or "")
    if not name or name != filename or not name.endswith(".mp4"):
        raise HTTPException(404, "视频不存在")
    path = os.path.join(VIDEO_DIR, name)
    if not os.path.isfile(path):
        raise HTTPException(404, "视频不存在")
    return FileResponse(path, media_type="video/mp4", filename=name)


@app.delete("/api/video/library/{video_id}")
def api_video_library_delete(video_id: str, request: Request,
                             apikey: Optional[str] = None):
    if not _api_authed(apikey, request):
        raise HTTPException(401, "需要登录或 API Key")
    if not re.fullmatch(r"[A-Za-z0-9]{1,64}", video_id or ""):
        raise HTTPException(400, "video_id 非法")
    name = f"vid_{video_id}.mp4"
    meta_path = _video_meta_path(name)
    meta = _video_read_meta(name)
    if not os.path.isfile(os.path.join(VIDEO_DIR, name)):
        raise HTTPException(404, "视频不存在")
    if not _is_admin(request) and meta.get("owner") != _video_owner(apikey, request):
        raise HTTPException(403, "无权删除该视频")
    with _VIDEO_JOBS_LOCK:
        job = _VIDEO_JOBS.get(video_id)
        if job and job.get("status") in ("queued", "running"):
            raise HTTPException(409, "视频正在生成，不能删除")
        _VIDEO_JOBS.pop(video_id, None)
    for p in (os.path.join(VIDEO_DIR, name), meta_path):
        try:
            if p:
                os.unlink(p)
        except OSError:
            pass
    return {"ok": True}

class VideoLibraryBatchReq(BaseModel):
    ids: List[str] = []
    apikey: Optional[str] = None


def _video_library_delete_one(video_id, request, apikey):
    if not re.fullmatch(r"[A-Za-z0-9]{1,64}", video_id or ""):
        return False
    name = f"vid_{video_id}.mp4"
    meta_path = _video_meta_path(name)
    meta = _video_read_meta(name)
    path = os.path.join(VIDEO_DIR, name)
    if not os.path.isfile(path):
        return False
    if not _is_admin(request) and meta.get("owner") != _video_owner(apikey, request):
        raise HTTPException(403, f"无权删除: {video_id}")
    with _VIDEO_JOBS_LOCK:
        job = _VIDEO_JOBS.get(video_id)
        if job and job.get("status") in ("queued", "running"):
            raise HTTPException(409, f"视频正在生成: {video_id}")
        _VIDEO_JOBS.pop(video_id, None)
    for pth in (path, meta_path):
        try:
            if pth:
                os.unlink(pth)
        except OSError:
            pass
    return True


@app.post("/api/video/library/batch-delete")
def api_video_library_batch_delete(req: VideoLibraryBatchReq, request: Request):
    if not _api_authed(req.apikey, request):
        raise HTTPException(401, "需要登录或 API Key")
    ids = list(dict.fromkeys(req.ids or []))[:200]
    deleted = 0
    for vid in ids:
        if _video_library_delete_one(vid, request, req.apikey):
            deleted += 1
    return {"ok": True, "deleted": deleted}


@app.post("/api/video/library/clear")
def api_video_library_clear(request: Request):
    _require_admin(request)
    deleted = 0
    try:
        names = [n for n in os.listdir(VIDEO_DIR) if n.endswith(".mp4")]
    except OSError:
        names = []
    for name in names:
        if not name.startswith("vid_"):
            continue
        vid = name[4:-4]
        try:
            if _video_library_delete_one(vid, request, None):
                deleted += 1
        except HTTPException:
            continue
    return {"ok": True, "deleted": deleted}


def _gpu_label(model_key):
    """卡片上的 GPU 文案：按 settings.img_models 的 gpus 动态生成。"""
    spec = MODELS.get(model_key) or {}
    gpus = (_settings.get("img_models", {}).get(model_key) or {}).get("gpus") or []
    try:
        gpus = [int(g) for g in gpus]
    except (TypeError, ValueError):
        gpus = []
    if spec.get("comfy_only"):
        vis = _comfy_visible_gpus()
        return "ComfyUI · " + ("GPU" + "+".join(str(g) for g in vis))
    if not gpus:
        return "未配置 GPU"
    txt = "GPU" + "+".join(str(g) for g in gpus)
    if _req_backend(None) == "comfy":
        return "ComfyUI · " + txt
    return txt + ("（单卡）" if len(gpus) == 1 else "")


@app.get("/api/models")
def api_models():
    out = []
    for k, v in MODELS.items():
        if v.get("hidden"):
            continue
        out.append({"key": k, "label": v["label"], "default_size": list(v["size"]),
                    "max_size": v.get("max_size"), "note": v["note"],
                    "gpus": _gpu_label(k), "ready": _model_ready(k),
                    "enabled": _model_enabled(k)})
    return out


@app.post("/api/compare")
def api_compare(req: CompareReq):
    if len(req.models) > len(MODELS):
        raise HTTPException(400, f"模型数量超过上限（{len(MODELS)}）")
    disabled = [m for m in req.models if m in MODELS and not _model_enabled(m)]
    # 去重并保持顺序：防止重复模型占用多个队列名额/线程
    keys = list(dict.fromkeys(
        m for m in req.models if m in MODELS and _model_enabled(m)))
    if not keys:
        raise HTTPException(403, {"error": "未选择启用中的模型",
                                  "disabled": disabled})
    skipped = [k for k in keys if not _model_ready(k)]
    keys = [k for k in keys if k not in skipped]
    if not keys:
        raise HTTPException(503, {"error": "所选模型均未就绪", "skipped": skipped,
                                  "disabled": disabled})
    job_id = uuid.uuid4().hex[:12]
    with _lock:
        _jobs[job_id] = {"id": job_id, "status": "running", "prompt": req.prompt,
                         "models": keys, "results": [], "created": time.time(),
                         "skipped": skipped}
    seed = req.seed if req.seed is not None else 42
    threading.Thread(target=run_job, daemon=True,
                     args=(job_id, req.prompt, keys, req.width, req.height, seed,
                           _req_backend(getattr(req, "backend", None)))).start()
    return {"job_id": job_id}


@app.get("/api/jobs/{job_id}")
def api_job(job_id: str):
    j = _jobs.get(job_id)
    if not j:
        conn = db(readonly=True)
        row = conn.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
        conn.close()
        if not row:
            raise HTTPException(404, "job not found")
        status = row[5] if len(row) > 5 and row[5] else "done"
        return {"id": row[0], "prompt": row[1], "models": json.loads(row[2]),
                "created": row[3], "results": json.loads(row[4]),
                "status": status, "project": row[6] if len(row) > 6 else None}
    return j


class LaunchReq(BaseModel):
    model: str


@app.post("/api/launch")
def api_launch(req: LaunchReq):
    if req.model not in MODELS:
        raise HTTPException(400, "未知模型")
    if not _model_enabled(req.model):
        raise HTTPException(403, {"error": f"模型 {req.model} 已禁用"})
    if not _model_ready(req.model):
        raise HTTPException(503, {"error": f"模型 {req.model} 尚未就绪",
                                  "hint": "权重或服务配置未完成"})
    spec = MODELS[req.model]
    ww, wh = spec.get("warm", (640, 640))
    threading.Thread(target=run_model, daemon=True,
                     args=(req.model, "warmup", ww, wh, 1)).start()
    return {"status": "launching", "model": req.model, "size": f"{ww}x{wh}"}


_gpu_cache = {"t": 0, "data": None}


@app.get("/api/gpu")
def api_gpu():
    import subprocess
    now = time.time()
    if _gpu_cache["data"] is not None and now - _gpu_cache["t"] < 2:
        return _gpu_cache["data"]
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,memory.used,memory.total,power.draw,power.limit,temperature.gpu,utilization.gpu", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5).stdout.strip()
        rows = []
        for line in out.split("\n"):
            parts = [x.strip() for x in line.split(",")]
            if len(parts) >= 7:
                rows.append({"index": int(parts[0]), "used": int(parts[1]), "total": int(parts[2]),
                             "power_draw": int(float(parts[3])), "power_limit": int(float(parts[4])),
                             "temp": int(parts[5]), "sm": int(parts[6].rstrip("%"))})
        _gpu_cache["t"] = now
        _gpu_cache["data"] = rows
        return rows
    except Exception:
        return []


# ==================== 多服务器（server-first） ====================
_SERVER_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
try:
    _GPU_CACHE_MAX_S = max(60, int(
        os.environ.get("CLUSTER_GPU_CACHE_MAX_S", "86400")))
except (TypeError, ValueError):
    _GPU_CACHE_MAX_S = 86400


def _servers_cfg():
    v = _settings.get("servers")
    return v if isinstance(v, list) else []


def _save_servers(lst):
    _settings["servers"] = lst
    _save_settings()


_DOMAINS = ("IMG", "VID", "TTS", "ASR", "OCR", "PADDLEOCR")


def _local_domain_on(k):
    d = _settings.get("local_domains")
    if isinstance(d, dict) and k in d:
        return bool(d.get(k))
    return True


_MODEL_ENABLED_KEYS = tuple(IMG_MODELS) + ("flux2klein", "nemotron")

_CLUSTER_MODEL_DOMAINS = {
    "IMG": tuple(m for m in IMG_MODELS if m not in ("h3v", "h3ray")),
    "VID": ("h3v", "h3ray", "k6"),
    "TTS": TTS_CFG_MODELS,
    "ASR": ASR_CFG_MODELS,
}


def _server_cfg_by_id(sid):
    for s in _servers_cfg():
        if isinstance(s, dict) and str(s.get("id") or "") == str(sid):
            return s
    return None


def _agent_gpu_indices(st):
    out = set()
    for g in ((st or {}).get("gpus") or []):
        if isinstance(g, dict) and g.get("index") is not None:
            try:
                out.add(int(g["index"]))
            except (TypeError, ValueError):
                pass
    return sorted(out)


def _server_managed_gpus(s):
    """该服务器可选 GPU = 节点实际 GPU − 操作者保留卡。

    实时 Agent 上报优先；离线时只允许用“启用服务器 + 未过期”的缓存做预配。
    租约路径不使用缓存（见 _cluster_managed）。
    """
    sid = str((s or {}).get("id") or "")
    if sid == "local":
        try:
            actual = sorted(int(g) for g in _gpu_indices())
        except Exception:
            return []
    else:
        st = _agent_status_get(sid)
        actual = _agent_gpu_indices(st)
        if (st or {}).get("online"):
            # Agent 在线：以实时结果为准，哪怕报告 0 张卡，也不能用旧缓存翻盘
            pass
        else:
            if (not (s or {}).get("enabled", True)):
                return []
            try:
                ts = float((s or {}).get("gpus_cached_at") or 0)
            except (TypeError, ValueError):
                ts = 0.0
            now = time.time()
            if (not ts or ts > now + 300
                    or now - ts > _GPU_CACHE_MAX_S):
                return []
            cached = (s or {}).get("gpus_cached") or []
            for g in cached:
                try:
                    gi = int(g)
                except (TypeError, ValueError):
                    continue
                if gi >= 0 and gi not in actual:
                    actual.append(gi)
            actual.sort()
    reserved = set()
    for g in ((s or {}).get("reserved_gpus") or []):
        try:
            reserved.add(int(g))
        except (TypeError, ValueError):
            continue
    return [g for g in actual if g not in reserved]


def _server_config_epoch(s):
    e = str((s or {}).get("config_epoch") or "")
    if e:
        return e
    # 旧服务器没有 epoch：用确定值兜底，避免中心重启后 epoch 漂移导致节点重放
    sid = str((s or {}).get("id") or "")
    return hashlib.sha256(("aster-config-epoch:" + sid).encode()
                          ).hexdigest()[:12]


def _server_config_revision(s):
    try:
        return max(0, int((s or {}).get("config_revision") or 0))
    except (TypeError, ValueError):
        return 0


def _clean_cluster_models(domain, raw, allowed_gpus):
    """中心侧校验某域的整表配置（不合并中心本机 settings）。"""
    if not isinstance(raw, dict):
        raise HTTPException(400, "models 需为对象")
    allowed_keys = _CLUSTER_MODEL_DOMAINS.get(domain)
    if allowed_keys is None:
        raise HTTPException(400, f"{domain} 不支持下发模型表")
    for m in raw:
        if m not in allowed_keys:
            raise HTTPException(400, f"{domain}: 不支持的模型 {m}")
    if not raw:
        return {}
    if not allowed_gpus:
        raise HTTPException(
            400, "该服务器暂无受管 GPU 信息（Agent 未上报/离线），无法配置")
    if domain in ("IMG", "VID"):
        out = _clean_img_models(raw, allowed_gpus=allowed_gpus)
        for m, cfg in raw.items():
            if (cfg or {}).get("gpus") and m not in out:
                raise HTTPException(
                    400, f"{domain}.{m}: GPU 不在该服务器受管范围")
        return out
    if domain == "TTS":
        out = _clean_tts_models(raw, allowed_gpus=allowed_gpus, base={})
        for m, cfg in raw.items():
            if (cfg or {}).get("gpus") and not (out.get(m) or {}).get("gpus"):
                raise HTTPException(
                    400, f"TTS.{m}: GPU 不在该服务器受管范围")
        return out
    out = _clean_asr_models(raw, allowed_gpus=allowed_gpus, base={})
    for m, cfg in raw.items():
        if (cfg or {}).get("gpus") and not (out.get(m) or {}).get("gpus"):
            raise HTTPException(400, f"ASR.{m}: GPU 不在该服务器受管范围")
    return out


def _clean_cluster_tts_workers(raw, allowed_gpus):
    out = _clean_tts_gpu_workers(raw, allowed_gpus=allowed_gpus)
    for k, v in (raw or {}).items():
        try:
            g, n = int(k), int(v)
        except (TypeError, ValueError):
            continue
        if n > 0 and str(g) not in out:
            raise HTTPException(400, f"TTS GPU {g} 不在该服务器受管范围")
    return out


def _cluster_config_payload(s):
    """只输出本服务器 managed 域，白名单字段，供节点拉取。"""
    sid = str((s or {}).get("id") or "")
    doms = {}
    for k, v in ((s or {}).get("domains") or {}).items():
        if not isinstance(v, dict):
            continue
        if k in ("OCR", "PADDLEOCR"):
            item = {"enabled": bool(v.get("enabled"))}
            if isinstance(v.get("api_store"), bool):
                item["api_store"] = v["api_store"]
            if isinstance(v.get("timeout_s"), int):
                item["timeout_s"] = v["timeout_s"]
            if isinstance(v.get("retention_days"), int):
                item["retention_days"] = v["retention_days"]
            doms[str(k)] = item
            continue
        if k not in _CLUSTER_MODEL_DOMAINS or not v.get("managed"):
            continue
        item = {"enabled": bool(v.get("enabled")),
                "models": v.get("models") if isinstance(v.get("models"), dict)
                else {}}
        if isinstance(v.get("fallback"), str) and v.get("fallback"):
            item["fallback"] = v["fallback"]
        if k == "TTS" and isinstance(v.get("tts_gpu_workers"), dict):
            tw = {}
            for g, n in v["tts_gpu_workers"].items():
                try:
                    gi, ni = int(g), int(n)
                except (TypeError, ValueError):
                    continue
                if gi >= 0 and ni > 0:
                    tw[str(gi)] = ni
            item["tts_gpu_workers"] = tw
        if isinstance(v.get("api_store"), bool):
            item["api_store"] = v["api_store"]
        if (k == "IMG" and isinstance(v.get("model_enabled"), dict)):
            item["model_enabled"] = {
                mm: bool(mv) for mm, mv in v["model_enabled"].items()
                if mm in _MODEL_ENABLED_KEYS}
        if isinstance(v.get("retention_days"), int):
            item["retention_days"] = v["retention_days"]
        if isinstance(v.get("timeout_s"), int):
            item["timeout_s"] = v["timeout_s"]
        if k == "VID" and isinstance(v.get("video_timeout_s"), int):
            item["video_timeout_s"] = v["video_timeout_s"]
        doms[str(k)] = item
    return {"server_id": sid,
            "epoch": _server_config_epoch(s),
            "revision": _server_config_revision(s),
            "domains": doms}


def _domain_state():
    """本机四域状态：stopped / loading / ready / busy（仅供 UI 展示）。"""
    out = {}
    # IMG
    try:
        img_active = int(_state.get("active") or 0)
        snap = _sched.snapshot() if _sched is not None else {}
        tg = (snap or {}).get("targets") or {}
        tgt_active = sum(int((v or {}).get("active") or 0)
                         for t, v in tg.items()
                         if str(t).startswith(("direct:", "comfy:")))
    except Exception:
        img_active = tgt_active = 0
    if img_active > 0 or tgt_active > 0 or int(_state.get("image_pending") or 0) > 0:
        out["IMG"] = "busy"
    elif _state.get("switching"):
        out["IMG"] = "loading"
    elif _state.get("loaded") or _state.get("comfy_loaded"):
        out["IMG"] = "ready"
    else:
        out["IMG"] = "stopped"
    # VID
    try:
        sts = [str((j or {}).get("status") or "") for j in _VIDEO_JOBS.values()]
    except Exception:
        sts = []
    if any(x == "running" for x in sts):
        out["VID"] = "busy"
    elif any(x in ("waiting", "starting", "queued") for x in sts):
        out["VID"] = "loading"
    elif any(_svc_alive_cached(k) for k in ("h3v", "h3v2", "h3ray", "k6")):
        out["VID"] = "ready"
    else:
        out["VID"] = "stopped"
    # TTS（网关队列快照）
    q = _gateway_queue_snapshot()
    if q:
        tg = q.get("targets") or {}
        act = sum(int((v or {}).get("active") or 0) for v in tg.values())
        loading = int(q.get("loading_total") or 0)
        if act > 0:
            out["TTS"] = "busy"
        elif loading > 0:
            out["TTS"] = "loading"
        elif q.get("hot"):
            out["TTS"] = "ready"
        else:
            out["TTS"] = "stopped"
    else:
        out["TTS"] = "stopped"
    # ASR（网关模型状态；无 active 计数，loaded 视为就绪）
    try:
        rq = urllib.request.Request(ASR_GATEWAY_URL + "/api/models")
        with urllib.request.urlopen(rq, timeout=2) as r:
            ms = (json.loads(r.read().decode("utf-8")).get("models") or {})
        st = [(int(m.get("running") or 0), int(m.get("loaded") or 0))
              for m in ms.values() if isinstance(m, dict)]
        if any(l > 0 for _r, l in st):
            out["ASR"] = "ready"
        elif any(rr > 0 for rr, _l in st):
            out["ASR"] = "loading"
        else:
            out["ASR"] = "stopped"
    except Exception:
        out["ASR"] = "stopped"
    return out


def _local_server_payload(request):
    gpus = []
    for g in api_gpu():
        total = int(g.get("total") or 0)
        used = int(g.get("used") or 0)
        gpus.append({"index": g.get("index"), "used": used,
                     "free": max(0, total - used), "total": total,
                     "util": g.get("sm"), "temp": g.get("temp")})
    _dst = _domain_state()
    return {
        "id": "local", "label": _settings.get("local_label") or "本机（当前服务器）",
        "address": (_settings.get("local_address") or _primary_ip()
                    or request.headers.get("host", "")),
        "online": True, "local": True, "enabled": True, "drain": False,
        "domains": {
            "IMG": {"enabled": _local_domain_on("IMG"), "state": _dst.get("IMG", "stopped"),
                    "models": _settings.get("img_models") or {},
                    "api_store": _api_store("image"),
                    "timeout_s": (_settings.get("domain_timeouts") or {}).get("IMG"),
                    "retention_days": (_settings.get("domain_retention_days") or {}).get("IMG"),
                    "model_enabled": dict(_settings.get("model_enabled") or {})},
            "VID": {"enabled": _local_domain_on("VID"), "state": _dst.get("VID", "stopped"), "models": {
                "tela": {"instances": _settings.get("vid_tela_instances") or 1},
                "raylight": {}},
                    "api_store": _api_store("video"),
                    "timeout_s": (_settings.get("domain_timeouts") or {}).get("VID"),
                    "retention_days": (_settings.get("domain_retention_days") or {}).get("VID", _settings.get("video_ttl_days")),
                    "video_timeout_s": _settings.get("video_timeout_s")},
            "TTS": {"enabled": _local_domain_on("TTS"), "state": _dst.get("TTS", "stopped"),
                    "models": _settings.get("tts_models") or {},
                    "api_store": _api_store("voice"),
                    "timeout_s": (_settings.get("domain_timeouts") or {}).get("TTS"),
                    "retention_days": (_settings.get("domain_retention_days") or {}).get("TTS")},
            "ASR": {"enabled": _local_domain_on("ASR"), "state": _dst.get("ASR", "stopped"),
                    "models": _settings.get("asr_models") or {},
                    "api_store": _api_store("asr"),
                    "timeout_s": (_settings.get("domain_timeouts") or {}).get("ASR"),
                    "retention_days": (_settings.get("domain_retention_days") or {}).get("ASR")},
        },
        "gpus": gpus,
        "resident": {"img": _state.get("loaded"), "tts": _tts.get("state"),
                     "tela": _TELA_POOL.snapshot()},
    }


@app.get("/api/servers")
def api_servers(request: Request):
    _require_admin(request)
    local = _local_server_payload(request)
    lst = _agent_status_get("local")
    local.update({"agent_online": bool(lst.get("online")),
                  "agent_url": lst.get("url") or "",
                  "agent_checked": lst.get("checked"),
                  "agent_error": lst.get("error") or "",
                  "agent_installed": bool(_settings.get("local_agent_token_hash")),
                  "agent_version": lst.get("version") or ""})
    out = [local]
    for s in _servers_cfg():
        if not isinstance(s, dict):
            continue
        st = _agent_status_get(s.get("id"))
        online = bool(st.get("online"))
        note = ""
        if not online:
            note = st.get("error") or "正在探测 Agent…"
        out.append({"id": s.get("id"), "label": s.get("label") or s.get("id"),
                    "address": s.get("address") or "", "online": online,
                    "local": False, "enabled": bool(s.get("enabled", True)),
                    "drain": bool(s.get("drain")),
                    "domains": s.get("domains") or {},
                    "config_epoch": _server_config_epoch(s),
                    "config_revision": _server_config_revision(s),
                    "managed_gpus_cached": s.get("managed_gpus_cached") or [],
                    "gpus_cached": s.get("gpus_cached") or [],
                    "gpus_cached_at": s.get("gpus_cached_at") or 0,
                    "reserved_gpus": s.get("reserved_gpus") or [],
                    "gpus": st.get("gpus") or [],
                    "managed_gpus": st.get("managed_gpus") or [],
                    "resident": st.get("resident") or {},
                    "services": st.get("services") or {},
                    "agent_url": st.get("url") or "",
                    "agent_installed": bool(s.get("agent_token_hash")),
                    "agent_version": st.get("version") or "",
                    "agent_checked": st.get("checked"),
                    "agent_error": st.get("error") or "",
                    "note": note})
    return {"servers": out}


@app.get("/api/servers/{sid}/status")
def api_server_status(sid: str, request: Request):
    """即时探测某台服务器（不等待后台轮询）。"""
    _require_admin(request)
    if sid == "local":
        payload = _local_server_payload(request)
        payload["agent"] = _agent_poll_once(_agent_local_cfg())
        return payload
    s = next((x for x in _servers_cfg()
              if isinstance(x, dict) and x.get("id") == sid), None)
    if not s:
        raise HTTPException(404, "服务器不存在")
    return _agent_poll_once(s)


@app.get("/api/servers/{sid}/config")
def api_server_config(sid: str, request: Request):
    """读取某台服务器当前生效的调度配置（管理员）。"""
    _require_admin(request)
    if sid == "local":
        return {"ok": True, "effective": _effective_cfg_snapshot(),
                "applied": _cluster_cfg_applied_snapshot()}
    s = _server_cfg_by_id(sid)
    if not s:
        raise HTTPException(404, "服务器不存在")
    tok = str(_agent_plain_tokens().get(sid) or "")
    if not tok:
        raise HTTPException(
            503, "缺少该服务器的 Agent token 明文，请重新生成安装命令")
    host = _agent_host(s)
    if not host:
        raise HTTPException(503, "服务器地址为空")
    # Agent 代理到节点 BFF，并注入 X-Node-Token；本端点本身是中心本地管理员接口
    url = (f"http://{host}:{_agent_port(s)}"
           "/agent/proxy/5569/api/config/status")
    try:
        d = _agent_get_json(url, tok, timeout=5)
    except urllib.error.HTTPError as e:
        raise HTTPException(502, f"节点配置接口返回 HTTP {e.code}")
    except Exception as e:
        raise HTTPException(502, f"代理节点配置失败：{str(e)[:200]}")
    if not isinstance(d, dict):
        raise HTTPException(502, "节点配置响应格式非法")
    eff = d.get("effective")
    return {"ok": True,
            "effective": eff if isinstance(eff, dict) else {},
            "applied": {"epoch": d.get("epoch") or "",
                        "revision": d.get("revision") or 0,
                        "applied_at": d.get("applied_at") or 0,
                        "pending_restart": d.get("pending_restart") or [],
                        "last_error": d.get("last_error") or ""}}


@app.get("/api/servers/videos")
def api_servers_videos(request: Request):
    """管理员：聚合各节点视频库，按服务器分组。"""
    _require_admin(request)
    groups = []
    if _local_domain_on("VID"):
        groups.append({"server_id": "local",
                       "label": _settings.get("local_label") or "本机",
                       "videos": _video_library_items(500)})
    for s in _servers_cfg():
        if not isinstance(s, dict) or not s.get("enabled", True):
            continue
        dom = (s.get("domains") or {}).get("VID") or {}
        if not dom.get("enabled", False):
            continue
        sid = str(s.get("id") or "")
        tok = str(_agent_plain_tokens().get(sid) or "")
        host = _agent_host(s)
        item = {"server_id": sid, "label": s.get("label") or sid,
                "videos": [], "error": ""}
        if not tok or not host:
            item["error"] = "缺少 Agent 令牌或地址"
            groups.append(item)
            continue
        url = (f"http://{host}:{_agent_port(s)}"
               "/agent/proxy/5569/api/internal/video/library")
        try:
            d = _agent_get_json(url, tok, timeout=8)
            vids = d.get("videos") or []
            for v in vids:
                if not isinstance(v, dict):
                    continue
                fn = str(v.get("file") or "")
                if not re.fullmatch(r"vid_[A-Za-z0-9]+\.mp4", fn):
                    continue
                v["server_id"] = sid
                v["url"] = f"/api/servers/{sid}/video/{fn}"
                item["videos"].append(v)
        except urllib.error.HTTPError as e:
            item["error"] = f"HTTP {e.code}"
        except Exception as e:
            item["error"] = str(e)[:120]
        groups.append(item)
    return {"ok": True, "servers": groups}


def _server_video_token_host(sid):
    s = _server_cfg_by_id(sid)
    if not s:
        return None, None, None, "服务器不存在"
    tok = str(_agent_plain_tokens().get(sid) or "")
    host = _agent_host(s)
    if not tok or not host:
        return s, None, None, "缺少 Agent 令牌或地址"
    return s, tok, host, ""


def _server_video_delete_one(sid, vid):
    if sid == "local":
        name = f"vid_{vid}.mp4"
        path = os.path.join(VIDEO_DIR, name)
        if not os.path.isfile(path):
            return False
        for pth in (path, _video_meta_path(name)):
            try:
                os.remove(pth)
            except OSError:
                pass
        return True
    s, tok, host, err = _server_video_token_host(sid)
    if err:
        return False
    url = (f"http://{host}:{_agent_port(s)}"
           f"/agent/proxy/5569/api/internal/video/delete/{vid}")
    try:
        req = urllib.request.Request(url, data=b"{}", method="POST",
                                     headers={"X-Agent-Token": tok,
                                              "Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=15) as r:
            r.read(65536)
        return True
    except Exception:
        return False


@app.post("/api/servers/videos/batch-delete")
def api_servers_videos_batch_delete(req: dict, request: Request):
    """管理员：跨服务器删除选中视频（物理删除）。"""
    _require_admin(request)
    items = req.get("items") if isinstance(req, dict) else None
    if not isinstance(items, list) or not items:
        raise HTTPException(400, "items 不能为空")
    ok = failed = 0
    for it in items[:1000]:
        if not isinstance(it, dict):
            failed += 1
            continue
        sid = str(it.get("server_id") or "local")
        vid = str(it.get("id") or "")
        if not re.fullmatch(r"[A-Za-z0-9]{1,64}", vid):
            failed += 1
            continue
        if _server_video_delete_one(sid, vid):
            ok += 1
        else:
            failed += 1
    return {"ok": True, "deleted": ok, "failed": failed}


@app.post("/api/servers/videos/clear")
def api_servers_videos_clear(request: Request):
    """管理员：清空所有服务器视频库（物理删除）。"""
    _require_admin(request)
    removed = 0
    errors = []
    def clear_local():
        nonlocal removed
        try:
            names = os.listdir(VIDEO_DIR)
        except OSError:
            names = []
        for fn in names:
            if fn.startswith("vid_") and (fn.endswith(".mp4")
                                          or fn.endswith(".json")):
                try:
                    os.remove(os.path.join(VIDEO_DIR, fn))
                    removed += 1
                except OSError:
                    pass
    if _local_domain_on("VID"):
        clear_local()
    for s in _servers_cfg():
        if not isinstance(s, dict) or not s.get("enabled", True):
            continue
        dom = (s.get("domains") or {}).get("VID") or {}
        if not dom.get("enabled", False):
            continue
        sid = str(s.get("id") or "")
        _s, tok, host, err = _server_video_token_host(sid)
        if err:
            errors.append(f"{sid}: {err}")
            continue
        url = (f"http://{host}:{_agent_port(_s)}"
               "/agent/proxy/5569/api/internal/video/clear")
        try:
            req = urllib.request.Request(url, data=b"{}", method="POST",
                                         headers={"X-Agent-Token": tok,
                                                  "Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=15) as r:
                d = json.loads(r.read(65536))
                removed += int(d.get("removed") or 0)
        except Exception as e:
            errors.append(f"{sid}: {str(e)[:80]}")
    return {"ok": True, "removed": removed, "errors": errors}


@app.get("/api/servers/{sid}/video/{name}")
def api_server_video(sid: str, name: str, request: Request):
    """管理员：经节点代理读取视频内容。"""
    _require_admin(request)
    nm = os.path.basename(name or "")
    if not nm or nm != name or not re.fullmatch(r"vid_[A-Za-z0-9]+\.mp4", nm):
        raise HTTPException(404, "视频不存在")
    if sid == "local":
        path = os.path.join(VIDEO_DIR, nm)
        if not os.path.isfile(path):
            raise HTTPException(404, "视频不存在")
        return FileResponse(path, media_type="video/mp4", filename=nm)
    s = _server_cfg_by_id(sid)
    if not s:
        raise HTTPException(404, "服务器不存在")
    tok = str(_agent_plain_tokens().get(sid) or "")
    host = _agent_host(s)
    if not tok or not host:
        raise HTTPException(503, "缺少 Agent 令牌或地址")
    url = (f"http://{host}:{_agent_port(s)}"
           f"/agent/proxy/5569/api/internal/video/file/{nm}")
    try:
        req = urllib.request.Request(url, headers={"X-Agent-Token": tok})
        with urllib.request.urlopen(req, timeout=60) as r:
            body = r.read(512 * 1024 * 1024 + 1)
    except urllib.error.HTTPError as e:
        raise HTTPException(404 if e.code == 404 else 502,
                            f"节点视频接口 HTTP {e.code}")
    except Exception as e:
        raise HTTPException(502, f"代理视频失败：{str(e)[:120]}")
    if len(body) > 512 * 1024 * 1024:
        raise HTTPException(413, "视频过大")
    return Response(content=body, media_type="video/mp4",
                    headers={"Content-Disposition": f'inline; filename="{nm}"'})


@app.delete("/api/servers/{sid}/video/{video_id}")
def api_server_video_delete(sid: str, video_id: str, request: Request):
    _require_admin(request)
    if not re.fullmatch(r"[A-Za-z0-9]{1,64}", video_id or ""):
        raise HTTPException(400, "video_id 非法")
    if sid == "local":
        name = f"vid_{video_id}.mp4"
        path = os.path.join(VIDEO_DIR, name)
        if not os.path.isfile(path):
            raise HTTPException(404, "视频不存在")
        for pth in (path, _video_meta_path(name)):
            try:
                os.remove(pth)
            except OSError:
                pass
        return {"ok": True}
    s = _server_cfg_by_id(sid)
    if not s:
        raise HTTPException(404, "服务器不存在")
    tok = str(_agent_plain_tokens().get(sid) or "")
    host = _agent_host(s)
    if not tok or not host:
        raise HTTPException(503, "缺少 Agent 令牌或地址")
    url = (f"http://{host}:{_agent_port(s)}"
           f"/agent/proxy/5569/api/internal/video/delete/{video_id}")
    try:
        req = urllib.request.Request(url, method="POST", data=b"{}",
                                     headers={"X-Agent-Token": tok,
                                              "Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=15) as r:
            r.read(65536)
    except urllib.error.HTTPError as e:
        raise HTTPException(404 if e.code == 404 else 502,
                            f"节点删除失败 HTTP {e.code}")
    except Exception as e:
        raise HTTPException(502, f"代理删除失败：{str(e)[:120]}")
    return {"ok": True}


@app.post("/api/servers")
def api_server_add(req: dict, request: Request):
    _require_admin(request)
    sid = str(req.get("id") or "").strip()
    addr = str(req.get("address") or "").strip()
    if not addr:
        raise HTTPException(400, "address 不能为空")
    lst = _servers_cfg()
    if not sid:
        # UI 不显示 id：服务端自动生成唯一的内部标识
        used = {str((x or {}).get("id") or "") for x in lst}
        for _ in range(20):
            sid = "srv-" + uuid.uuid4().hex[:8]
            if sid not in used and sid != "local":
                break
        else:
            raise HTTPException(500, "无法生成服务器 id")
    if not _SERVER_ID_RE.fullmatch(sid) or sid == "local":
        raise HTTPException(400, "id 需为 1~64 位字母数字._-，且不能是 local")
    if any((x or {}).get("id") == sid for x in lst):
        raise HTTPException(409, "服务器 id 已存在")
    doms = {}
    if isinstance(req.get("domains"), dict):
        for k, v in req["domains"].items():
            if k in _DOMAINS and isinstance(v, dict):
                doms[k] = {"enabled": bool(v.get("enabled"))}
    with _SETTINGS_LOCK:
        lst.append({"id": sid, "label": str(req.get("label") or addr),
                    "address": addr, "enabled": True, "drain": False,
                    "domains": doms,
                    "config_epoch": uuid.uuid4().hex[:12],
                    "config_revision": 0,
                    "agent_port": _AGENT_DEFAULT_PORT})
        _save_servers(lst)
    return {"ok": True}


@app.patch("/api/servers/{sid}")
def api_server_patch(sid: str, req: dict, request: Request):
    _require_admin(request)
    try:
        clen = int(request.headers.get("content-length") or 0)
    except (TypeError, ValueError):
        clen = 0
    if clen > 512 * 1024:
        raise HTTPException(413, "请求体过大")
    if sid == "local":
        # 本机可改显示名/显示地址；id 固定为 local（服务器注册锚点）
        if str(req.get("id") or "").strip() not in ("", "local"):
            raise HTTPException(400, "本机 id 固定为 local，不能修改")
        changed = False
        with _SETTINGS_LOCK:
            if "label" in req:
                v = str(req.get("label") or "本机（当前服务器）")
                if _settings.get("local_label") != v:
                    _settings["local_label"] = v
                    changed = True
            if "address" in req:
                addr = str(req.get("address") or "").strip()
                if addr and _settings.get("local_address") != addr:
                    _settings["local_address"] = addr
                    changed = True
            if isinstance(req.get("domains"), dict):
                d = dict(_settings.get("local_domains") or {})
                tos = dict(_settings.get("domain_timeouts") or {})
                rmap = dict(_settings.get("domain_retention_days") or {})
                pending_ttl = None
                for k, v in req["domains"].items():
                    if k in _DOMAINS and isinstance(v, dict):
                        if "enabled" in v:
                            bv = bool(v.get("enabled"))
                            if d.get(k) != bv:
                                d[k] = bv
                                changed = True
                            if k == "TTS" and _settings.get("tts_enabled") != bv:
                                _settings["tts_enabled"] = bv
                                changed = True
                        if k == "IMG" and isinstance(v.get("model_enabled"), dict):
                            me = dict(_settings.get("model_enabled") or {})
                            for mm, mv in v["model_enabled"].items():
                                if mm in _MODEL_ENABLED_KEYS:
                                    me[mm] = bool(mv)
                            _settings["model_enabled"] = me
                            changed = True
                        if "retention_days" in v:
                            try:
                                rd = int(v.get("retention_days") or 0)
                            except (TypeError, ValueError):
                                raise HTTPException(400, "retention_days 需为 0~365")
                            rd = max(0, min(365, rd))
                            if rmap.get(k) != rd:
                                rmap[k] = rd
                                changed = True
                            if k == "VID":
                                pending_ttl = rd
                        if "timeout_s" in v:
                            try:
                                tv = int(v.get("timeout_s") or 0)
                            except (TypeError, ValueError):
                                raise HTTPException(400, "timeout_s 需为 0~14400")
                            tv = max(0, min(14400, tv))
                            if tos.get(k) != tv:
                                tos[k] = tv
                                changed = True
                        if "api_store" in v:
                            mp = {"IMG": "image", "VID": "video",
                                  "TTS": "voice", "ASR": "asr",
                                  "OCR": "ocr", "PADDLEOCR": "paddleocr"}
                            st = dict(_settings.get("api_store") or {})
                            if k in mp and st.get(mp[k]) != bool(v.get("api_store")):
                                st[mp[k]] = bool(v.get("api_store"))
                                _settings["api_store"] = st
                                changed = True
                _settings["local_domains"] = d
                _settings["domain_timeouts"] = tos
                _settings["domain_retention_days"] = rmap
                if (pending_ttl is not None
                        and _settings.get("video_ttl_days") != pending_ttl):
                    _settings["video_ttl_days"] = pending_ttl
                    changed = True
            if changed:
                _save_settings()
        return {"ok": True}
    lst = _servers_cfg()
    for idx, s in enumerate(lst):
        if (s or {}).get("id") != sid:
            continue
        # 先深拷贝并在副本上完成全部修改/校验；任何 400 都不污染原对象
        new = copy.deepcopy(s)
        new_id = str(req.get("id") or "").strip()
        if new_id and new_id != sid:
            if not _SERVER_ID_RE.fullmatch(new_id) or new_id == "local":
                raise HTTPException(400, "新 id 需为 1~64 位字母数字._-，且不能是 local")
            if any((x or {}).get("id") == new_id for x in lst):
                raise HTTPException(409, "服务器 id 已存在")
            new["id"] = new_id
        if "label" in req:
            new["label"] = str(req.get("label") or new.get("label"))
        if "address" in req:
            addr = str(req.get("address") or "").strip()
            if addr:
                new["address"] = addr
        if "agent_port" in req:
            try:
                p = int(req.get("agent_port") or 0)
            except (TypeError, ValueError):
                raise HTTPException(400, "agent_port 需为 1~65535")
            if not 0 < p < 65536:
                raise HTTPException(400, "agent_port 需为 1~65535")
            new["agent_port"] = p
        if "enabled" in req:
            new["enabled"] = bool(req.get("enabled"))
        if "drain" in req:
            new["drain"] = bool(req.get("drain"))
        if "reserved_gpus" in req:
            rg = []
            for g in (req.get("reserved_gpus") or []):
                try:
                    g = int(g)
                except (TypeError, ValueError):
                    raise HTTPException(400, "reserved_gpus 需为整数列表")
                if g < 0:
                    raise HTTPException(400, "reserved_gpus 需为非负整数")
                if g not in rg:
                    rg.append(g)
            new["reserved_gpus"] = sorted(rg)
        if isinstance(req.get("domains"), dict):
            d = dict(new.get("domains") or {})
            changed = False
            for k, v in req["domains"].items():
                if k not in _DOMAINS or not isinstance(v, dict):
                    continue
                cur = dict(d.get(k) or {})
                if k == "IMG" and isinstance(v.get("model_enabled"), dict):
                    me = dict(cur.get("model_enabled") or {})
                    for mm, mv in v["model_enabled"].items():
                        if mm in _MODEL_ENABLED_KEYS:
                            me[mm] = bool(mv)
                    if cur.get("model_enabled") != me:
                        cur["model_enabled"] = me
                        changed = True
                if "enabled" in v:
                    bv = bool(v.get("enabled"))
                    if cur.get("enabled") != bv:
                        cur["enabled"] = bv
                        changed = True
                if "retention_days" in v:
                    try:
                        rd = int(v.get("retention_days") or 0)
                    except (TypeError, ValueError):
                        raise HTTPException(400, "retention_days 需为 0~365")
                    if not 0 <= rd <= 365:
                        raise HTTPException(400, "retention_days 需为 0~365")
                    if cur.get("retention_days") != rd:
                        cur["retention_days"] = rd
                        changed = True
                if k in ("OCR", "PADDLEOCR"):
                    if "timeout_s" in v:
                        try:
                            tv = int(v.get("timeout_s") or 0)
                        except (TypeError, ValueError):
                            raise HTTPException(400, "timeout_s 需为 0~14400")
                        if not 0 <= tv <= 14400:
                            raise HTTPException(400, "timeout_s 需为 0~14400")
                        if cur.get("timeout_s") != tv:
                            cur["timeout_s"] = tv
                            changed = True
                    if "api_store" in v:
                        bv = bool(v.get("api_store"))
                        if cur.get("api_store") != bv:
                            cur["api_store"] = bv
                            changed = True
                    d[k] = cur
                    continue
                if k in _CLUSTER_MODEL_DOMAINS:
                    mg = _server_managed_gpus(s)
                    if "managed" in v:
                        bv = bool(v.get("managed"))
                        if cur.get("managed") != bv:
                            cur["managed"] = bv
                            changed = True
                    if "models" in v:
                        raw_models = v.get("models") or {}
                        if k == "TTS" and not raw_models:
                            raise HTTPException(
                                400, "TTS 暂不支持整域清空；如需停用请关闭 enabled")
                        cleaned = _clean_cluster_models(k, raw_models, mg)
                        if cur.get("models") != cleaned:
                            cur["models"] = cleaned
                            changed = True
                        if not cur.get("managed"):
                            cur["managed"] = True
                            changed = True
                        if k == "TTS":
                            tw = v.get("tts_gpu_workers")
                            if isinstance(tw, dict):
                                twc = _clean_cluster_tts_workers(tw, mg)
                                if cur.get("tts_gpu_workers") != twc:
                                    cur["tts_gpu_workers"] = twc
                                    changed = True
                            elif not cur.get("tts_gpu_workers") and cur["models"]:
                                raise HTTPException(
                                    400, "TTS 需同时提供 tts_gpu_workers")
                    if "timeout_s" in v:
                        try:
                            tv = int(v.get("timeout_s") or 0)
                        except (TypeError, ValueError):
                            raise HTTPException(400, "timeout_s 需为 0~14400")
                        if not 0 <= tv <= 14400:
                            raise HTTPException(400, "timeout_s 需为 0~14400")
                        if cur.get("timeout_s") != tv:
                            cur["timeout_s"] = tv
                            changed = True
                    if k == "VID" and "video_timeout_s" in v:
                        try:
                            vt = int(v.get("video_timeout_s") or 0)
                        except (TypeError, ValueError):
                            raise HTTPException(400, "video_timeout_s 需为 0~14400")
                        if not 0 <= vt <= 14400:
                            raise HTTPException(400, "video_timeout_s 需为 0~14400")
                        if cur.get("video_timeout_s") != vt:
                            cur["video_timeout_s"] = vt
                            changed = True
                    if "api_store" in v:
                        bv = bool(v.get("api_store"))
                        if cur.get("api_store") != bv:
                            cur["api_store"] = bv
                            changed = True
                    if k in ("IMG", "TTS", "ASR") and "fallback" in v:
                        fbv = str(v.get("fallback") or "").strip()
                        if fbv and fbv not in _CLUSTER_MODEL_DOMAINS[k]:
                            raise HTTPException(
                                400, f"{k}: 兜底模型 {fbv} 不在该域模型列表")
                        if cur.get("fallback") != fbv:
                            cur["fallback"] = fbv
                            changed = True
                d[k] = cur
            new["domains"] = d
            if changed:
                new["config_revision"] = _server_config_revision(s) + 1
                new.setdefault("config_epoch", _server_config_epoch(new))
                new["config_updated_at"] = time.strftime(
                    "%Y-%m-%dT%H:%M:%S%z")
        # 地址/启用/ID 变化或禁用后，旧的 GPU 缓存不再可信
        if (new.get("address") != s.get("address")
                or not new.get("enabled", True)
                or new.get("id") != sid):
            new.pop("gpus_cached", None)
            new.pop("gpus_cached_at", None)
            new.pop("managed_gpus_cached", None)
        with _SETTINGS_LOCK:
            lst[idx] = new
            _save_servers(lst)
        _audit((request.session.get("user") or {}).get("username", "admin"),
               "server.config", {"sid": sid,
                                 "revision": new.get("config_revision")})
        return {"ok": True}
    raise HTTPException(404, "服务器不存在")


@app.delete("/api/servers/{sid}")
def api_server_del(sid: str, request: Request):
    _require_admin(request)
    if sid == "local":
        raise HTTPException(400, "不能移除本机")
    with _SETTINGS_LOCK:
        lst = [s for s in _servers_cfg() if (s or {}).get("id") != sid]
        _save_servers(lst)
    return {"ok": True}


@app.post("/api/servers/{sid}/drain")
def api_server_drain(sid: str, request: Request):
    _require_admin(request)
    if sid == "local":
        raise HTTPException(400, "本机不支持 drain（会中断自身服务）")
    with _SETTINGS_LOCK:
        lst = _servers_cfg()
        for s in lst:
            if (s or {}).get("id") == sid:
                s["drain"] = True
                _save_servers(lst)
                return {"ok": True}
    raise HTTPException(404, "服务器不存在")


# ==================== 中心调度：GPU 租约（两级调度·阶段 A） ====================
# 中心只管资源与域互斥：受管 GPU 账本、租约/epoch、等待队列（FCFS+回填）、TTL。
# 域实例（server_id, domain）负责收任务、加载、干活、卸载、上报。

_CLUSTER_DOMAINS = ("IMG", "VID", "TTS", "ASR", "OCR", "PADDLEOCR")
_cluster_cv = threading.Condition()
_cluster_leases = {}      # lease_id -> dict
_cluster_waiters = []     # [{id, server_id, domain, gpus:set, workers, mem, enqueued_at, lease}]
_cluster_epoch = {}       # server_id -> int
_cluster_status = {}      # (server_id, domain) -> dict
_cluster_ready = False
_cluster_sweeper = None


def _cluster_server_ok(server_id):
    """local 或已注册、启用的服务器（跨机租约由节点令牌认证后进入）。"""
    sid = str(server_id or "")
    if sid == "local":
        return True
    return any(isinstance(s, dict) and str(s.get("id") or "") == sid
               and bool(s.get("enabled", True))
               for s in _servers_cfg())


def _cluster_managed(server_id):
    """租约可用 GPU：必须来自实时探测（远端 Agent 在线，本机 nvidia-smi）。

    离线缓存只用于配置预配，不参与租约授权；保留卡从可用集合中扣除。
    """
    sid = str(server_id or "")
    if sid == "local":
        try:
            actual = sorted(int(g) for g in _gpu_indices())
        except Exception:
            actual = []
        reserved = set()
        for g in (_settings.get("reserved_gpus") or []):
            try:
                reserved.add(int(g))
            except (TypeError, ValueError):
                continue
        return [g for g in actual if g not in reserved]
    try:
        actual = _agent_gpu_indices(_agent_status_get(sid))
        s = _server_cfg_by_id(sid)
        reserved = set()
        for g in ((s or {}).get("reserved_gpus") or []):
            try:
                reserved.add(int(g))
            except (TypeError, ValueError):
                continue
        return [g for g in actual if g not in reserved]
    except Exception:
        return []


def _cluster_ensure():
    global _cluster_ready, _cluster_sweeper
    with _cluster_cv:
        if _cluster_ready:
            return
        conn = db()
        try:
            conn.execute("""CREATE TABLE IF NOT EXISTS cluster_leases(
                lease_id TEXT PRIMARY KEY, server_id TEXT, domain TEXT,
                gpus TEXT, workers INTEGER, mem_budget_mb INTEGER,
                epoch BIGINT, state TEXT,
                expires_at DOUBLE PRECISION, created DOUBLE PRECISION,
                updated DOUBLE PRECISION)""")
            conn.execute("""CREATE TABLE IF NOT EXISTS cluster_requests(
                id TEXT PRIMARY KEY, server_id TEXT, domain TEXT,
                gpus TEXT, workers INTEGER, mem_budget_mb INTEGER,
                state TEXT, enqueued_at DOUBLE PRECISION,
                decided_at DOUBLE PRECISION)""")
            conn.execute("""CREATE TABLE IF NOT EXISTS cluster_status(
                server_id TEXT, domain TEXT, lease_id TEXT, epoch BIGINT,
                active_jobs INTEGER, queue_depth INTEGER,
                loaded TEXT, gpu_usage TEXT, updated DOUBLE PRECISION,
                PRIMARY KEY(server_id, domain))""")
            conn.commit()
            rows = conn.execute(
                "SELECT lease_id,server_id,domain,gpus,workers,mem_budget_mb,"
                "epoch,state,expires_at,created FROM cluster_leases "
                "WHERE state='active'").fetchall()
        finally:
            conn.close()
        now = time.time()
        for r in rows:
            if r[8] and float(r[8]) <= now:
                continue
            lid, sid, dom, gpus, workers, mem, epoch, state, exp, created = r
            try:
                gset = {int(g) for g in json.loads(gpus or "[]")}
            except Exception:
                gset = set()
            _cluster_leases[lid] = {
                "lease_id": lid, "server_id": sid, "domain": dom,
                "gpus": gset, "workers": int(workers or 0),
                "mem_budget_mb": int(mem or 0), "epoch": int(epoch or 0),
                "state": state, "expires_at": float(exp or 0),
                "created": float(created or 0)}
            _cluster_epoch[sid] = max(_cluster_epoch.get(sid, 0), int(epoch or 0))
        _cluster_ready = True
        _cluster_sweeper = threading.Thread(target=_cluster_sweep_loop,
                                            name="cluster-sweep", daemon=True)
        _cluster_sweeper.start()


def _cluster_free_gpus(server_id, need=None):
    managed = set(_cluster_managed(server_id))
    busy = set()
    for l in _cluster_leases.values():
        if l["server_id"] == server_id and l["state"] == "active":
            busy |= l["gpus"]
    free = managed - busy
    if need is not None:
        return need <= free
    return sorted(free)


def _cluster_write_lease(l):
    conn = db()
    try:
        vals = (json.dumps(sorted(l["gpus"])), l["workers"], l["mem_budget_mb"],
                l["epoch"], l["state"], l["expires_at"], time.time(), l["lease_id"])
        cur = conn.execute(
            "UPDATE cluster_leases SET gpus=?, workers=?, mem_budget_mb=?, "
            "epoch=?, state=?, expires_at=?, updated=? WHERE lease_id=?", vals)
        if cur.rowcount == 0:
            conn.execute(
                "INSERT INTO cluster_leases(lease_id,server_id,domain,gpus,workers,"
                "mem_budget_mb,epoch,state,expires_at,created,updated) "
                "VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                (l["lease_id"], l["server_id"], l["domain"],
                 json.dumps(sorted(l["gpus"])), l["workers"], l["mem_budget_mb"],
                 l["epoch"], l["state"], l["expires_at"], l["created"], time.time()))
        conn.commit()
    finally:
        conn.close()


def _cluster_grant(server_id, domain, gpus, workers, mem, ttl_s):
    _cluster_epoch[server_id] = int(_cluster_epoch.get(server_id, 0)) + 1
    now = time.time()
    lid = "lease-" + uuid.uuid4().hex[:12]
    l = {"lease_id": lid, "server_id": server_id, "domain": domain,
         "gpus": set(gpus), "workers": int(workers or 0),
         "mem_budget_mb": int(mem or 0), "epoch": _cluster_epoch[server_id],
         "state": "active", "expires_at": (now + ttl_s) if ttl_s else 0.0,
         "created": now}
    _cluster_leases[lid] = l
    _cluster_write_lease(l)
    return l


def _cluster_release_locked(lease_id, epoch=None):
    l = _cluster_leases.get(lease_id)
    if not l or l["state"] != "active":
        return False
    if epoch is not None and int(epoch) != l["epoch"]:
        return False
    l["state"] = "released"
    _cluster_write_lease(l)
    return True


def _cluster_dispatch_waiters_locked():
    """回填：按 enqueued_at 顺序，能放下的就授予。"""
    changed = False
    _cluster_waiters.sort(key=lambda w: w["enqueued_at"])
    remain = []
    for w in _cluster_waiters:
        if w["lease"] is not None:
            remain.append(w)
            continue
        if w["gpus"] and w["gpus"] <= set(_cluster_free_gpus(w["server_id"])):
            l = _cluster_grant(w["server_id"], w["domain"], w["gpus"],
                               w["workers"], w["mem"], w.get("ttl_s", 0))
            w["lease"] = l
            changed = True
        remain.append(w)
    _cluster_waiters[:] = remain
    if changed:
        _cluster_cv.notify_all()
    return changed


def _cluster_sweep_loop():
    while True:
        time.sleep(5)
        try:
            with _cluster_cv:
                now = time.time()
                for l in list(_cluster_leases.values()):
                    if l["state"] == "active" and l["expires_at"] and l["expires_at"] <= now:
                        _cluster_release_locked(l["lease_id"])
                _cluster_dispatch_waiters_locked()
        except Exception:
            logger.warning("cluster sweep failed", exc_info=True)


def _cluster_acquire(server_id, domain, gpus, workers, mem, ttl_s, wait_s):
    gpus = {int(g) for g in (gpus or [])}
    if not gpus:
        raise ValueError("gpus 不能为空")
    managed = set(_cluster_managed(server_id))
    if not gpus <= managed:
        raise ValueError(f"gpus 必须属于受管卡 {sorted(managed)}")
    with _cluster_cv:
        _cluster_ensure()
        # 同域已有活动租约：子集直接复用，超集尝试扩容
        for l in _cluster_leases.values():
            if (l["server_id"] == server_id and l["domain"] == domain
                    and l["state"] == "active"):
                if gpus <= l["gpus"]:
                    return l
                if gpus <= (set(_cluster_free_gpus(server_id)) | l["gpus"]):
                    l["gpus"] = gpus
                    l["workers"] = max(int(workers or 0), l["workers"])
                    l["mem_budget_mb"] = max(int(mem or 0), l["mem_budget_mb"])
                    l["expires_at"] = (time.time() + ttl_s) if ttl_s else 0.0
                    _cluster_write_lease(l)
                    return l
                raise ValueError("扩容所需 GPU 被其它域占用")
        if _cluster_free_gpus(server_id, gpus):
            return _cluster_grant(server_id, domain, gpus, workers, mem, ttl_s)
        # 等待队列：同域实例合并
        w = None
        for x in _cluster_waiters:
            if x["server_id"] == server_id and x["domain"] == domain:
                w = x
                break
        if w is None:
            w = {"id": "req-" + uuid.uuid4().hex[:12], "server_id": server_id,
                 "domain": domain, "gpus": set(), "workers": 0, "mem": 0,
                 "enqueued_at": time.time(), "lease": None,
                 "ttl_s": int(ttl_s or 0)}
            _cluster_waiters.append(w)
        w["gpus"] |= gpus
        w["workers"] = max(int(workers or 0), w["workers"])
        w["mem"] = max(int(mem or 0), w["mem"])
        deadline = time.time() + max(0.0, float(wait_s or 0))
        while w["lease"] is None and time.time() < deadline:
            _cluster_cv.wait(min(1.0, max(0.05, deadline - time.time())))
        if w["lease"] is None:
            try:
                _cluster_waiters.remove(w)
            except ValueError:
                pass
            raise TimeoutError("等待 GPU 租约超时")
        # 已授予：从等待队列移除，避免 status 永远显示 waiting（同域合并的其它线程
        # 共用同一个 w，重复移除会 ValueError，静默即可）
        try:
            _cluster_waiters.remove(w)
        except ValueError:
            pass
        return w["lease"]


@app.post("/api/cluster/acquire")
def api_cluster_acquire(req: dict, request: Request):
    _require_admin(request)
    sid = str(req.get("server_id") or "local")
    if not _cluster_server_ok(sid):
        raise HTTPException(400, "阶段 A 仅支持 server_id=local")
    dom = str(req.get("domain") or "").upper()
    if dom not in _CLUSTER_DOMAINS:
        raise HTTPException(400, "domain 必须是 IMG/VID/TTS/ASR")
    try:
        l = _cluster_acquire(sid, dom,
                             req.get("gpus") or [], req.get("workers") or 0,
                             req.get("mem_budget_mb") or 0,
                             int(req.get("ttl_s") or 300),
                             int(req.get("wait_s") or 30))
    except TimeoutError as e:
        raise HTTPException(504, str(e))
    except ValueError as e:
        raise HTTPException(400, str(e))
    return {"ok": True, "lease_id": l["lease_id"], "epoch": l["epoch"],
            "gpus": sorted(l["gpus"]), "workers": l["workers"],
            "mem_budget_mb": l["mem_budget_mb"],
            "expires_at": l["expires_at"]}


@app.post("/api/cluster/release")
def api_cluster_release(req: dict, request: Request):
    _require_admin(request)
    lid = str(req.get("lease_id") or "")
    dom = str(req.get("domain") or "").upper()
    epoch = req.get("epoch")
    if epoch is None:
        raise HTTPException(400, "epoch 必须提供")
    if not dom:
        raise HTTPException(400, "domain 必须提供")
    with _cluster_cv:
        _cluster_ensure()
        l = _cluster_leases.get(lid)
        if not l or l["state"] != "active" or not _cluster_server_ok(l["server_id"]):
            raise HTTPException(404, "租约不存在或已释放")
        if l["domain"] != dom:
            raise HTTPException(403, "domain 与租约不匹配")
        if int(epoch) != int(l["epoch"]):
            raise HTTPException(409, "epoch 不匹配")
        ok = _cluster_release_locked(lid, int(epoch))
        if ok:
            _cluster_dispatch_waiters_locked()
    return {"ok": True}


@app.post("/api/cluster/renew")
def api_cluster_renew(req: dict, request: Request):
    _require_admin(request)
    lid = str(req.get("lease_id") or "")
    dom = str(req.get("domain") or "").upper()
    epoch = req.get("epoch")
    if epoch is None:
        raise HTTPException(400, "epoch 必须提供")
    if not dom:
        raise HTTPException(400, "domain 必须提供")
    with _cluster_cv:
        _cluster_ensure()
        l = _cluster_leases.get(lid)
        if not l or l["state"] != "active" or not _cluster_server_ok(l["server_id"]):
            raise HTTPException(404, "租约不存在或已释放")
        if l["domain"] != dom:
            raise HTTPException(403, "domain 与租约不匹配")
        if int(epoch) != int(l["epoch"]):
            raise HTTPException(409, "epoch 不匹配")
        ttl = int(req.get("ttl_s") or 300)
        l["expires_at"] = (time.time() + ttl) if ttl else 0.0
        _cluster_write_lease(l)
    return {"ok": True, "expires_at": l["expires_at"]}


@app.post("/api/cluster/lease/acquire")
def api_cluster_lease_acquire(req: dict, request: Request):
    """节点侧申请租约（X-Agent-Token，server_id 由令牌决定）。"""
    sid = _node_lease_auth(request)
    dom = str(req.get("domain") or "").upper()
    if dom not in _CLUSTER_DOMAINS:
        raise HTTPException(400, "domain 不合法")
    # 服务端夹紧等待/租约时长，避免单请求长期占用线程
    wait_s = max(0, min(int(req.get("wait_s") or 600), 600))
    ttl_s = max(30, min(int(req.get("ttl_s") or 900), 86400))
    try:
        l = _cluster_acquire(sid, dom, req.get("gpus") or [],
                             req.get("workers") or 0,
                             req.get("mem_budget_mb") or 0,
                             ttl_s, wait_s)
    except TimeoutError:
        raise HTTPException(504, "等待 GPU 租约超时")
    except ValueError as e:
        raise HTTPException(400, str(e))
    return {"ok": True, "lease_id": l["lease_id"], "epoch": l["epoch"],
            "server_id": l["server_id"], "gpus": sorted(l["gpus"]),
            "workers": l["workers"], "expires_at": l["expires_at"]}


def _node_lease_owned(lid, epoch, dom, sid):
    with _cluster_cv:
        _cluster_ensure()
        l = _cluster_leases.get(lid)
        if not l or l["state"] != "active" or l["server_id"] != sid:
            raise HTTPException(404, "租约不存在或已释放")
        if l["domain"] != dom:
            raise HTTPException(403, "domain 与租约不匹配")
        if int(epoch) != int(l["epoch"]):
            raise HTTPException(409, "epoch 不匹配")
        return l


@app.post("/api/cluster/lease/release")
def api_cluster_lease_release(req: dict, request: Request):
    sid = _node_lease_auth(request)
    lid = str(req.get("lease_id") or "")
    dom = str(req.get("domain") or "").upper()
    epoch = req.get("epoch")
    if epoch is None:
        raise HTTPException(400, "epoch 必须提供")
    l = _node_lease_owned(lid, int(epoch), dom, sid)
    with _cluster_cv:
        ok = _cluster_release_locked(l["lease_id"], int(epoch))
        if ok:
            _cluster_dispatch_waiters_locked()
    return {"ok": bool(ok)}


@app.post("/api/cluster/lease/renew")
def api_cluster_lease_renew(req: dict, request: Request):
    sid = _node_lease_auth(request)
    lid = str(req.get("lease_id") or "")
    dom = str(req.get("domain") or "").upper()
    epoch = req.get("epoch")
    if epoch is None:
        raise HTTPException(400, "epoch 必须提供")
    l = _node_lease_owned(lid, int(epoch), dom, sid)
    with _cluster_cv:
        ttl = int(req.get("ttl_s") or 900)
        l["expires_at"] = (time.time() + ttl) if ttl else 0.0
        _cluster_write_lease(l)
    return {"ok": True, "expires_at": l["expires_at"]}


@app.get("/api/cluster/config")
def api_cluster_config(request: Request):
    """节点拉取自己的域调度表（X-Agent-Token → server_id，按服务器隔离）。"""
    sid = _node_lease_auth(request)
    s = None
    if sid == "local":
        body = {"server_id": "local", "epoch": "", "revision": 0,
                "domains": {}}
    else:
        s = _server_cfg_by_id(sid)
        if s is None:
            # 令牌映射成功但服务器已删除：按无效令牌处理，避免枚举
            raise HTTPException(401, "节点令牌无效")
        body = _cluster_config_payload(s)
    body.update({"ok": True, "schema_version": 1,
                 "updated_at": str(s.get("config_updated_at") or "")
                 if s else ""})
    resp = JSONResponse(body)
    resp.headers["Cache-Control"] = "no-store"
    resp.headers["Vary"] = "X-Agent-Token"
    return resp


@app.post("/api/cluster/heartbeat")
def api_cluster_heartbeat(req: dict, request: Request):
    _require_admin(request)
    sid = str(req.get("server_id") or "local")
    dom = str(req.get("domain") or "").upper()
    if not _cluster_server_ok(sid):
        raise HTTPException(400, "阶段 A 仅支持 server_id=local")
    if dom not in _CLUSTER_DOMAINS:
        raise HTTPException(400, "domain 必须是 IMG/VID/TTS/ASR")
    st = {"server_id": sid, "domain": dom,
          "lease_id": req.get("lease_id") or "",
          "epoch": int(req.get("epoch") or 0),
          "active_jobs": int(req.get("active_jobs") or 0),
          "queue_depth": int(req.get("queue_depth") or 0),
          "loaded": json.dumps(req.get("loaded_models") or []),
          "gpu_usage": json.dumps(req.get("gpu_usage") or {}),
          "updated": time.time()}
    with _cluster_cv:
        _cluster_status[(sid, dom)] = st
    try:
        conn = db()
        try:
            vals = (st["lease_id"], st["epoch"], st["active_jobs"],
                    st["queue_depth"], st["loaded"], st["gpu_usage"],
                    st["updated"], sid, dom)
            cur = conn.execute(
                "UPDATE cluster_status SET lease_id=?, epoch=?, active_jobs=?, "
                "queue_depth=?, loaded=?, gpu_usage=?, updated=? "
                "WHERE server_id=? AND domain=?", vals)
            if cur.rowcount == 0:
                conn.execute(
                    "INSERT INTO cluster_status(server_id,domain,lease_id,epoch,"
                    "active_jobs,queue_depth,loaded,gpu_usage,updated) "
                    "VALUES(?,?,?,?,?,?,?,?,?)",
                    (sid, dom, st["lease_id"], st["epoch"], st["active_jobs"],
                     st["queue_depth"], st["loaded"], st["gpu_usage"], st["updated"]))
            conn.commit()
        finally:
            conn.close()
    except Exception:
        logger.warning("cluster heartbeat 写入失败", exc_info=True)
    return {"ok": True}


def _agent_server_cfg(sid):
    if sid == "local":
        return {"id": "local",
                "address": _settings.get("local_address") or _primary_ip(),
                "agent_port": _AGENT_DEFAULT_PORT}
    for s in _servers_cfg():
        if isinstance(s, dict) and s.get("id") == sid:
            return s
    return None


def _agent_base_for(sid):
    s = _agent_server_cfg(sid)
    if not s:
        return ""
    host = _agent_host(s)
    port = _agent_port(s)
    return f"http://{host}:{port}" if host else ""


def _agent_exec(sid, body, timeout=60):
    base = _agent_base_for(sid)
    tok = _agent_plain_tokens().get(sid)
    if not base or not tok:
        raise HTTPException(400, f"Agent 未配置: {sid}")
    req = urllib.request.Request(
        base + "/agent/exec", data=json.dumps(body).encode(),
        headers={"X-Agent-Token": tok, "Content-Type": "application/json"},
        method="POST")
    try:
        with _AGENT_OPENER.open(req, timeout=timeout) as r:
            return json.loads(r.read().decode() or "{}")
    except urllib.error.HTTPError as e:
        try:
            d = json.loads(e.read().decode() or "{}")
        except Exception:
            d = {}
        raise HTTPException(e.code, d.get("error") or f"Agent HTTP {e.code}")
    except Exception as e:
        raise HTTPException(502, f"Agent 不可达: {str(e)[:160]}")


_model_jobs = {}
_model_jobs_lock = threading.Lock()


def _model_job_update(jid, **kw):
    with _model_jobs_lock:
        j = _model_jobs.get(jid)
        if j:
            j.update(kw)
            j["updated"] = time.time()


def _model_install_worker(jid, target, vendor, model, files,
                          source="", repo="", revision=""):
    try:
        _model_job_update(jid, status="checking", message="检查目标机")
        has = _agent_exec(target, {"op": "model.has", "vendor": vendor,
                                   "model": model}, timeout=30)
        if has.get("exists"):
            _model_job_update(jid, status="done", message="目标机已有该模型",
                              result=has)
            return
        sids = [s.get("id") for s in _servers_cfg()
                if isinstance(s, dict) and s.get("id")]
        if "local" not in sids:
            sids.append("local")
        source = None
        for sid in sids:
            if sid == target:
                continue
            try:
                h = _agent_exec(sid, {"op": "model.has", "vendor": vendor,
                                      "model": model}, timeout=20)
            except HTTPException:
                continue
            if h.get("exists"):
                source = sid
                prefix = h.get("path") or ""
                break
        if source:
            _model_job_update(jid, status="transferring",
                              message=f"从 {source} 直传")
            tcfg = _agent_server_cfg(target)
            ticket = uuid.uuid4().hex
            _agent_exec(source, {"op": "transfer.allow", "ticket": ticket,
                                 "prefix": prefix,
                                 "target_ip": _agent_host(tcfg) or "",
                                 "ttl": 3600}, timeout=20)
            res = _agent_exec(target, {
                "op": "model.fetch", "vendor": vendor, "model": model,
                "base_url": _agent_base_for(source), "ticket": ticket},
                timeout=21600)
            _model_job_update(jid, status="done", message="直传完成",
                              source=source, result=res)
            return
        if files:
            _model_job_update(jid, status="downloading",
                              message="外网下载")
            res = _agent_exec(target, {"op": "model.pull", "vendor": vendor,
                                       "model": model, "files": files,
                                       "source": source or "url",
                                       "repo": repo, "revision": revision},
                              timeout=21600)
            _model_job_update(jid, status="done", message="下载完成",
                              source="external", result=res)
            return
        _model_job_update(jid, status="failed",
                          message="其他节点没有该模型，且未提供外网文件清单")
    except HTTPException as e:
        _model_job_update(jid, status="failed", message=str(e.detail)[:300])
    except Exception as e:
        _model_job_update(jid, status="failed", message=str(e)[:300])


@app.post("/api/cluster/models/install")
def api_cluster_model_install(req: dict, request: Request):
    _require_admin(request)
    target = str((req or {}).get("target") or "")
    vendor = str((req or {}).get("vendor") or "")
    model = str((req or {}).get("model") or "")
    files = (req or {}).get("files")
    source = str((req or {}).get("source") or "")
    repo = str((req or {}).get("repo") or "")
    revision = str((req or {}).get("revision") or "")
    if not target or not vendor or not model:
        raise HTTPException(400, "target/vendor/model 必填")
    if not _agent_server_cfg(target):
        raise HTTPException(404, "目标服务器不存在")
    if files is not None and not isinstance(files, list):
        raise HTTPException(400, "files 必须是数组")
    jid = uuid.uuid4().hex[:12]
    with _model_jobs_lock:
        _model_jobs[jid] = {"id": jid, "target": target, "vendor": vendor,
                            "model": model, "status": "queued",
                            "message": "排队", "source": "",
                            "started": time.time(), "updated": time.time()}
        if len(_model_jobs) > 200:
            for k in sorted(_model_jobs, key=lambda x: _model_jobs[x]["started"])[:50]:
                _model_jobs.pop(k, None)
    threading.Thread(target=_model_install_worker,
                     args=(jid, target, vendor, model, files,
                           source, repo, revision),
                     daemon=True, name="model-install").start()
    return {"ok": True, "job_id": jid}


@app.get("/api/cluster/models/jobs/{jid}")
def api_cluster_model_job(jid: str, request: Request):
    _require_admin(request)
    with _model_jobs_lock:
        j = dict(_model_jobs.get(jid) or {})
    if not j:
        raise HTTPException(404, "任务不存在")
    return j


@app.get("/api/cluster/models")
def api_cluster_models(request: Request):
    _require_admin(request)
    sids = ["local"] + [s.get("id") for s in _servers_cfg()
                        if isinstance(s, dict) and s.get("id")]
    out = []
    for sid in sids:
        try:
            d = _agent_exec(sid, {"op": "model.inventory"}, timeout=20)
            out.append({"server_id": sid, "ok": True,
                        "models": d.get("models") or []})
        except HTTPException as e:
            out.append({"server_id": sid, "ok": False, "error": e.detail})
    return {"servers": out}


@app.post("/api/cluster/models/transfer")
def api_cluster_model_transfer(req: dict, request: Request):
    _require_admin(request)
    target = str((req or {}).get("target") or "")
    source = str((req or {}).get("source") or "")
    vendor = str((req or {}).get("vendor") or "")
    model = str((req or {}).get("model") or "")
    try:
        ttl = int((req or {}).get("ttl") or 600)
    except (TypeError, ValueError):
        ttl = 600
    if not target or not source or not vendor or not model:
        raise HTTPException(400, "target/source/vendor/model 必填")
    if target == source:
        raise HTTPException(400, "source 与 target 不能相同")
    tcfg = _agent_server_cfg(target)
    scfg = _agent_server_cfg(source)
    if not tcfg or not scfg:
        raise HTTPException(404, "服务器不存在")
    has = _agent_exec(source, {"op": "model.has", "vendor": vendor,
                               "model": model}, timeout=30)
    if not has.get("exists"):
        raise HTTPException(404, "源端没有该模型")
    ticket = uuid.uuid4().hex
    _agent_exec(source, {"op": "transfer.allow", "ticket": ticket,
                         "prefix": has.get("path") or "",
                         "target_ip": _agent_host(tcfg) or "",
                         "ttl": ttl}, timeout=20)
    return {"ok": True, "ticket": ticket, "base_url": _agent_base_for(source),
            "vendor": vendor, "model": model, "target": target,
            "source": source, "prefix": has.get("path") or "", "ttl": ttl,
            "hint": "目标 Agent exec model.fetch {vendor,model,base_url,ticket}"}


@app.get("/api/cluster/status")
def api_cluster_status(request: Request):
    _require_admin(request)
    with _cluster_cv:
        _cluster_ensure()
        servers = {}
        for sid in {l["server_id"] for l in _cluster_leases.values()} | {"local"}:
            servers[sid] = {"managed_gpus": _cluster_managed(sid),
                            "free_gpus": _cluster_free_gpus(sid),
                            "leases": [], "waiting": []}
        for l in _cluster_leases.values():
            if l["state"] != "active":
                continue
            servers.setdefault(l["server_id"], {"managed_gpus": _cluster_managed(l["server_id"]),
                                                "free_gpus": _cluster_free_gpus(l["server_id"]),
                                                "leases": [], "waiting": []})
            servers[l["server_id"]]["leases"].append({
                "lease_id": l["lease_id"], "domain": l["domain"],
                "gpus": sorted(l["gpus"]), "workers": l["workers"],
                "mem_budget_mb": l["mem_budget_mb"], "epoch": l["epoch"],
                "expires_at": l["expires_at"]})
        for pos, w in enumerate(sorted(_cluster_waiters, key=lambda x: x["enqueued_at"])):
            if w.get("lease") is not None:
                continue        # 已授予（等待线程尚未返回）不算 waiting
            servers.setdefault(w["server_id"], {"managed_gpus": _cluster_managed(w["server_id"]),
                                                "free_gpus": _cluster_free_gpus(w["server_id"]),
                                                "leases": [], "waiting": []})
            servers[w["server_id"]]["waiting"].append({
                "domain": w["domain"], "position": pos + 1,
                "gpus": sorted(w["gpus"]), "enqueued_at": w["enqueued_at"]})
        domains = []
        for (sid, dom), st in _cluster_status.items():
            domains.append({"server_id": sid, "domain": dom,
                            "active_jobs": st["active_jobs"],
                            "queue_depth": st["queue_depth"],
                            "lease_id": st["lease_id"], "epoch": st["epoch"],
                            "loaded": json.loads(st["loaded"] or "[]"),
                            "gpu_usage": json.loads(st["gpu_usage"] or "{}"),
                            "updated": st["updated"]})
    return {"ok": True, "servers": servers, "domains": domains}


# ==================== 每机 Agent：安装与分发（阶段 B 基础） ====================
_AGENT_FILES = {"install.sh": "tools/install_agent.sh", "agent.py": "agent.py"}


def _primary_ip():
    """本机内网 IPv4（local_address 缺失/为回环时兜底）。"""
    import socket
    try:
        out = socket.gethostbyname_ex(socket.gethostname())[2]
        for ip in out:
            if not ip.startswith("127."):
                return ip
    except Exception:
        pass
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("192.168.0.1", 80))
        ip = s.getsockname()[0]
        s.close()
        if ip and not ip.startswith("127."):
            return ip
    except Exception:
        pass
    return ""


def _agent_hash(tok):
    return hashlib.sha256(str(tok).encode("utf-8")).hexdigest()


# ---- 出站轮询：中心 -> Agent -------------------------------------------------
# settings 只存 token 的 SHA-256（入站校验用）；中心主动探测 Agent 需要明文，
# 因此单独存 run/agent_tokens.json（0600，不随 settings 接口返回）。
_AGENT_TOK_FILE = os.path.join(RUN_DIR, "agent_tokens.json")
_AGENT_DEFAULT_PORT = 5578
_agent_status = {}          # sid -> 最近一次探测结果
_agent_status_lock = threading.Lock()


def _agent_plain_tokens():
    try:
        with open(_AGENT_TOK_FILE, encoding="utf-8") as f:
            d = json.load(f)
        return d if isinstance(d, dict) else {}
    except Exception:
        return {}


def _agent_token_put(sid, tok):
    d = _agent_plain_tokens()
    d[str(sid)] = str(tok)
    tmp = _AGENT_TOK_FILE + ".tmp"
    try:
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(d, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, _AGENT_TOK_FILE)
        os.chmod(_AGENT_TOK_FILE, 0o600)
    except OSError as e:
        logger.warning(f"保存 Agent token 明文失败: {e}")


def _agent_host(s):
    """服务器登记地址里的主机名（忽略其端口，Agent 端口单独配置）。"""
    from urllib.parse import urlsplit
    addr = str((s or {}).get("address") or "").strip()
    if not addr:
        return ""
    raw = addr if "://" in addr else "//" + addr
    try:
        return urlsplit(raw).hostname or ""
    except Exception:
        return ""


def _agent_port(s):
    try:
        p = int((s or {}).get("agent_port") or _AGENT_DEFAULT_PORT)
        return p if 0 < p < 65536 else _AGENT_DEFAULT_PORT
    except (TypeError, ValueError):
        return _AGENT_DEFAULT_PORT


def _agent_get_json(url, tok, timeout=3):
    req = urllib.request.Request(
        url, headers={"X-Agent-Token": tok, "Accept": "application/json"})
    with _AGENT_OPENER.open(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def _agent_poll_once(s):
    """探测一台服务器的 Agent，返回归一化状态（不抛异常）。"""
    sid = str((s or {}).get("id") or "")
    host = _agent_host(s)
    port = _agent_port(s)
    tok = str(_agent_plain_tokens().get(sid) or "")
    res = {"id": sid, "online": False, "checked": time.time(),
           "url": f"http://{host}:{port}" if host else "",
           "error": "", "gpus": [], "managed_gpus": [],
           "resident": {}, "loading": [], "services": {}, "version": ""}
    if not host:
        res["error"] = "服务器地址为空"
    elif not tok:
        res["error"] = "未保存 Agent token 明文，请重新生成安装命令（会轮换 token 并需重装）"
    else:
        try:
            d = _agent_get_json(f"http://{host}:{port}/agent/status", tok)
            def _num(x, cast=int):
                try:
                    return cast(float(x))
                except (TypeError, ValueError):
                    return None

            gpus = []
            for g in (d.get("gpus") or []):
                if not isinstance(g, dict):
                    continue
                try:
                    idx = int(g.get("index"))
                except (TypeError, ValueError):
                    continue
                total = _num(g.get("total_mb"), int) or 0
                used = _num(g.get("used_mb"), int) or 0
                gpus.append({"index": idx,
                             "name": str(g.get("name") or "")[:80],
                             "used": used, "free": max(0, total - used),
                             "total": total, "util": _num(g.get("util"), int),
                             "temp": _num(g.get("temp"), int),
                             "power_draw": _num(g.get("power_draw"), float),
                             "power_limit": _num(g.get("power_limit"), float)})
            mg = []
            for x in (d.get("managed_gpus") or []):
                try:
                    mg.append(int(x))
                except (TypeError, ValueError):
                    pass
            res.update({"online": True, "gpus": gpus,
                        "managed_gpus": mg,
                        "resident": d.get("resident") or {},
                        "loading": d.get("loading") or [],
                        "services": d.get("services") or {},
                        "version": str(d.get("version") or "")})
        except urllib.error.HTTPError as e:
            if e.code == 401:
                res["error"] = "token 无效（401），请重新生成安装命令"
            else:
                res["error"] = f"Agent 返回 HTTP {e.code}"
        except Exception as e:
            res["error"] = f"连接失败：{e}"
    with _agent_status_lock:
        prev = _agent_status.get(sid) or {}
        _agent_status[sid] = res
    if sid and sid != "local" and res["online"]:
        try:
            actual = _agent_gpu_indices(res)
            with _SETTINGS_LOCK:
                srv = _server_cfg_by_id(sid)
                dirty = False
                if srv is not None:
                    if (res["managed_gpus"]
                            and srv.get("managed_gpus_cached") != res["managed_gpus"]):
                        srv["managed_gpus_cached"] = res["managed_gpus"]
                        dirty = True
                    if srv.get("gpus_cached") != actual:
                        srv["gpus_cached"] = actual
                        dirty = True
                    try:
                        old_ts = float(srv.get("gpus_cached_at") or 0)
                    except (TypeError, ValueError):
                        old_ts = 0.0
                    # 每 5 分钟落一次时间戳，避免每 5s 轮询都写盘
                    if time.time() - old_ts > 300:
                        srv["gpus_cached_at"] = time.time()
                        dirty = True
                if dirty:
                    _save_settings()
        except Exception:
            pass
    if (not prev or prev.get("online") != res["online"]
            or (res.get("error") and res["error"] != prev.get("error"))):
        if res["online"]:
            logger.info(f"Agent {sid} 在线 {res['url']}")
        else:
            logger.warning(f"Agent {sid} 离线 {res['url']}：{res['error']}")
    return res


def _agent_status_get(sid):
    with _agent_status_lock:
        st = _agent_status.get(str(sid))
        return dict(st) if st else {}


def _agent_local_cfg():
    """中心所在机也作为一台服务器参与 Agent 轮询（中心模型：每台机都有 Agent）。"""
    addr = str(_settings.get("local_address") or "").strip()
    if not addr or addr.startswith("127.") or addr.startswith("localhost"):
        addr = _primary_ip() or "127.0.0.1"
    return {"id": "local", "address": addr,
            "agent_port": _AGENT_DEFAULT_PORT}


def _agent_poll_loop(interval=5.0):
    while True:
        try:
            targets = list(_servers_cfg()) + [_agent_local_cfg()]
            for s in targets:
                if isinstance(s, dict):
                    _agent_poll_once(s)
        except Exception:
            pass
        time.sleep(interval)


def _agent_cert_path():
    return os.environ.get("IMAGEHUB_TLS_CERT", "/etc/imagehub/tls/imagehub.crt")


def _agent_cert_bytes():
    try:
        with open(_agent_cert_path(), "rb") as f:
            return f.read()
    except OSError:
        return b""


def _agent_install_script():
    """install.sh 内容（注入 agent.py 的 SHA-256）。"""
    try:
        with open(os.path.join(BASE_DIR, "tools", "install_agent.sh"),
                  encoding="utf-8") as f:
            content = f.read()
        with open(os.path.join(BASE_DIR, "agent.py"), "rb") as f:
            digest = hashlib.sha256(f.read()).hexdigest()
        rel_pub = os.environ.get("IMAGEHUB_AGENT_RELEASE_PUB",
                                 os.path.join(BASE_DIR, "agent-release.pub"))
        with open(rel_pub, "rb") as f:
            pub_digest = hashlib.sha256(f.read()).hexdigest()
        content = content.replace('EXPECTED_SHA="__AGENT_SHA256__"',
                                   f'EXPECTED_SHA="{digest}"')
        return content.replace('"__RELEASE_PUB_SHA256__"',
                               f'"{pub_digest}"')
    except OSError:
        return ""


# Agent 清单只下发启动所需的非机密环境变量；TOKEN/SECRET/KEY 一律不出中心
_AGENT_ENV_ALLOW = {
    "CUDA_VISIBLE_DEVICES", "QIMAGE_VAE_TILING", "ZIMAGE_BALANCED",
    "MOSS_SPLIT", "EDIT_MODE", "KANDINSKY_MODEL_DIR",
}


def _agent_service_manifest():
    """节点服务清单：Agent 据此执行白名单启停（不下发任意命令/机密）。"""
    svcs = {}
    for name, s in SERVICES.items():
        if not isinstance(s, dict):
            continue
        if not (s.get("app") or s.get("cmd") or s.get("container")):
            continue
        if name == "k6" or str(name).startswith("k6"):
            # k6 启动需要 K6_TOKEN；在节点级密钥注入方案落地前不交给 Agent
            continue
        env = {str(k): str(v) for k, v in (s.get("env") or {}).items()
               if str(k) in _AGENT_ENV_ALLOW}
        if str(s.get("env", {}).get("K6_TOKEN") or ""):
            env.pop("K6_TOKEN", None)
        svcs[name] = {
            "port": int(s.get("port") or 0),
            "cwd": s.get("cwd") or BASE_DIR,
            "app": s.get("app") or "",
            "cmd": [str(x) for x in (s.get("cmd") or [])],
            "env": env,
            "container": s.get("container") or "",
            "health_path": s.get("health_path") or "/health",
            "api": s.get("api") or "",
            "timeout": 600,
        }
    # OCR（MinerU）是 Docker 容器，不在 SERVICES 里，单独登记
    svcs["ocr"] = {"port": 5555, "cwd": "/", "app": "", "cmd": [],
                   "env": {}, "container": "mineru-web",
                   "health_path": "/", "api": "mineru", "timeout": 300}
    # PaddleOCR 三引擎（71）：VL 产线 / VL vLLM / PP-OCRv6，容器启停由 Agent 白名单控制
    svcs["paddleocr-vl"] = {"port": 7862, "cwd": "/", "app": "", "cmd": [],
                            "env": {}, "container": "paddle-vl18",
                            "health_path": "/health", "api": "paddleocr-vl",
                            "timeout": 600}
    svcs["paddleocr-vlm"] = {"port": 8118, "cwd": "/", "app": "", "cmd": [],
                             "env": {}, "container": "paddle-vlm-server",
                             "health_path": "/health", "api": "paddleocr-vlm",
                             "timeout": 600}
    svcs["ppocrv6"] = {"port": 5561, "cwd": "/", "app": "", "cmd": [],
                       "env": {}, "container": "paddleocr-gpu",
                       "health_path": "/health", "api": "ppocrv6",
                       "timeout": 600}
    proxy_ports = {int(x.get("port") or 0) for x in SERVICES.values()
                   if isinstance(x, dict)}
    proxy_ports |= {5568, 5569, 5576, 5577, 5555}
    proxy_ports.discard(0)
    return {"version": APP_VERSION, "python": PY_BIN,
            "services": svcs, "comfy": {"unit": "comfyui-h3.service",
                                        "port": 5568},
            "proxy_ports": sorted(proxy_ports),
            "proxy_tls_ports": [5569],       # 节点 BFF 是 HTTPS（回环自签）
            "proxy_node_ports": [5569],      # 只有节点 BFF 需要 X-Node-Token
            "log_dir": "/var/log", "pid_dir": "/run/imagehub-agent"}


def _agent_tokens():
    """返回已登记 Agent token 的 SHA-256（不保存明文）。"""
    out = []
    with _SETTINGS_LOCK:
        local_tok = str(_settings.get("local_agent_token") or "")
        if local_tok:
            _settings["local_agent_token_hash"] = _agent_hash(local_tok)
            _settings.pop("local_agent_token", None)
            _save_settings()
        if _settings.get("local_agent_token_hash"):
            out.append(str(_settings["local_agent_token_hash"]))
        changed = False
        for s in _servers_cfg():
            if not isinstance(s, dict):
                continue
            plain = str(s.get("agent_token") or "")
            if plain:
                s["agent_token_hash"] = _agent_hash(plain)
                s.pop("agent_token", None)
                changed = True
            if s.get("agent_token_hash"):
                out.append(str(s["agent_token_hash"]))
        if changed:
            _save_servers(_servers_cfg())
    return out


def _agent_token_ok(tok):
    if not tok:
        return False
    h = _agent_hash(tok)
    return any(hmac.compare_digest(h, t) for t in _agent_tokens())


def _agent_server_by_token(tok):
    """节点令牌 -> server_id；local 或已注册服务器的 Agent 令牌。

    先匹配已注册服务器，再匹配 local：历史上 70 的令牌曾与中心 local 令牌相同，
    若先匹配 local，70 的租约/配置会被错误归属到本机。
    """
    if not tok:
        return ""
    h = _agent_hash(tok)
    for s in _servers_cfg():
        if not isinstance(s, dict) or not s.get("enabled", True):
            continue
        th = str(s.get("agent_token_hash") or "")
        if th and hmac.compare_digest(h, th):
            return str(s.get("id") or "")
    lh = str(_settings.get("local_agent_token_hash") or "")
    if lh and hmac.compare_digest(h, lh):
        return "local"
    return ""


def _node_lease_auth(request):
    """节点侧租约接口鉴权：返回令牌对应的 server_id，无效则 401。"""
    tok = (request.headers.get("x-agent-token")
           or request.headers.get("authorization", "").replace("Bearer ", "")
           or "").strip()
    sid = _agent_server_by_token(tok)
    if not sid:
        raise HTTPException(401, "节点令牌无效")
    return sid


def _center_base(request):
    """中心对外地址：主机名取本机配置/主网卡 IP，端口取本进程实际监听端口。

    不信任浏览器 Host（Web 迁到 50 后 Host 是 50，代理端口也可能是 443/8443，
    都不能写进 Agent 的 --center）。ASGI scope["server"] 是客户端连到本进程的
    本地地址（如 192.168.0.70:5569），反代场景下仍然是中心真实端口。
    返回 (scheme://, host, port)。
    """
    from urllib.parse import urlsplit
    scope_srv = request.scope.get("server") or ("", None)
    srv_host, srv_port = scope_srv[0], scope_srv[1]
    try:
        srv_port = int(srv_port) if srv_port else None
    except (TypeError, ValueError):
        srv_port = None
    cand = str(_settings.get("local_address") or "").strip()
    cand_host, cand_port = "", None
    if cand:
        raw = cand if "://" in cand else "//" + cand
        try:
            cp = urlsplit(raw)
            cand_host, cand_port = cp.hostname or "", cp.port
        except Exception:
            cand_host, cand_port = "", None
    host = cand_host
    if not host or host.startswith("127.") or host == "localhost":
        host = _primary_ip() or srv_host or ""
    port = cand_port or srv_port or 5569
    if not 0 < int(port) < 65536:
        port = 5569
    scheme = "https://" if _tls_enabled() else "http://"
    return scheme, host, int(port)


@app.post("/api/servers/{sid}/agent-install")
def api_server_agent_install(sid: str, request: Request, req: dict | None = None):
    """生成该服务器的 Agent 安装命令。

    默认只允许首次生成；已生成过返回 409，需显式 rotate=true 重置
    （旧 token 立即失效，已安装的 Agent 必须重装）。
    """
    _require_admin(request)
    rotate = bool((req or {}).get("rotate"))
    node_host = ""
    if sid == "local":
        if _settings.get("local_agent_token_hash") and not rotate:
            raise HTTPException(409, "本机已生成过 Agent token；重装请显式重置")
        addr = str(_settings.get("local_address") or request.headers.get("host") or "127.0.0.1")
    else:
        lst = _servers_cfg()
        s = next((x for x in lst if isinstance(x, dict) and x.get("id") == sid), None)
        if not s:
            raise HTTPException(404, "服务器不存在")
        if s.get("agent_token_hash") and not rotate:
            raise HTTPException(409, "该服务器已生成过 Agent token；重装请显式重置")
        addr = str(s.get("address") or "")
    try:
        from urllib.parse import urlsplit
        raw = addr if "://" in addr else "//" + addr
        node_host = urlsplit(raw).hostname or ""
    except Exception:
        node_host = ""
    if not node_host or node_host.startswith("127."):
        alt = _primary_ip()
        if alt:
            node_host = alt
    if not node_host or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.:_-]{0,252}", node_host):
        raise HTTPException(400, "无法解析合法的内网地址，请先在编辑里填写服务器地址")
    # 每次生成都轮换 token（旧 token 立即失效，需重装 Agent）
    tok = uuid.uuid4().hex
    with _SETTINGS_LOCK:
        if sid == "local":
            _settings["local_agent_token_hash"] = _agent_hash(tok)
            _settings.pop("local_agent_token", None)
            _save_settings()
        else:
            lst = _servers_cfg()
            s = next((x for x in lst if isinstance(x, dict)
                      and x.get("id") == sid), None)
            if not s:
                raise HTTPException(404, "服务器不存在")
            s["agent_token_hash"] = _agent_hash(tok)
            s.pop("agent_token", None)
            s.pop("gpus_cached", None)
            s.pop("gpus_cached_at", None)
            s.pop("managed_gpus_cached", None)
            _save_servers(lst)
    # 出站轮询用的明文单独存 0600 文件（settings 里只留 SHA-256）
    _agent_token_put(sid, tok)
    scheme, center_host, center_port = _center_base(request)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.-]{0,252}", center_host):
        raise HTTPException(400, "无法确定中心对外地址，请先填写本机显示地址")
    center = f"{scheme}{center_host}:{center_port}"
    if not re.fullmatch(r"https?://[A-Za-z0-9][A-Za-z0-9.-]{0,252}(:[0-9]{1,5})?",
                        center):
        raise HTTPException(400, "中心地址不合法")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.:_-]{0,252}", node_host):
        raise HTTPException(400, "节点地址不合法")
    script = _agent_install_script()
    script_sha = hashlib.sha256(script.encode("utf-8")).hexdigest() if script else ""
    cert = _agent_cert_bytes()
    cert_pin = hashlib.sha256(cert).hexdigest() if cert else ""
    if not script_sha or not cert_pin:
        raise HTTPException(500, "中心证书或安装脚本缺失")
    # 安全要点（防 CWE-494/377/214）：
    #   - 下载到 root 私有临时目录，校验失败即中止（set -euo pipefail，整段在 sudo 内执行）；
    #   - token 通过 stdin 传入（不在任何进程 argv 中），脚本用 --token-stdin 读取；
    #   - 不再使用可预测的 /tmp 固定路径。
    inner = (
        "set -euo pipefail\n"
        "umask 077\n"
        "D=$(mktemp -d)\n"
        'trap "rm -rf $D" EXIT\n'
        f'curl -fsSL -k {center}/api/cluster/agent/install.sh -o "$D/install.sh"\n'
        f'echo "{script_sha}  $D/install.sh" | sha256sum -c -\n'
        f'bash "$D/install.sh" --center {center} --host {node_host} '
        f'--gpus 0,1 --pin {cert_pin} --token-stdin')
    cmd = ("T=" + shlex.quote(tok) + "\n"
           "printf '%s' \"$T\" | sudo bash -c " + shlex.quote(inner))
    return {"ok": True, "center": center, "token": tok,
            "host": node_host, "command": cmd,
            "script_sha256": script_sha, "cert_sha256": cert_pin}


@app.get("/api/cluster/agent/ca.crt")
def api_cluster_agent_ca():
    """中心公开证书（用于安装脚本首次信任引导）。"""
    data = _agent_cert_bytes()
    if not data:
        raise HTTPException(404, "证书不存在")
    return Response(content=data, media_type="application/x-pem-file")


@app.get("/api/cluster/agent/root-ca.crt")
def api_cluster_agent_root_ca():
    """分发中心证书的根 CA（Agent 自动更新校验链用）。"""
    path = os.environ.get("IMAGEHUB_AGENT_ROOT_CA",
                          os.path.join(BASE_DIR, "tproxy-ca.crt"))
    try:
        with open(path, "rb") as f:
            data = f.read()
    except OSError:
        raise HTTPException(404, "根 CA 不存在")
    return Response(content=data, media_type="application/x-pem-file")


@app.get("/api/cluster/agent/manifest.json")
def api_cluster_agent_manifest(request: Request):
    """Agent 自动更新清单（离线签名；需 Agent token）。"""
    tok = (request.headers.get("x-agent-token")
           or request.headers.get("authorization", "").replace("Bearer ", "")
           or "").strip()
    if not _agent_token_ok(tok):
        raise HTTPException(401, "Agent token 无效")
    rel_path = os.environ.get("IMAGEHUB_AGENT_RELEASE",
                              os.path.join(BASE_DIR, "agent-release.json"))
    try:
        with open(rel_path, encoding="utf-8") as f:
            d = json.load(f)
    except Exception:
        raise HTTPException(503, "发布清单缺失（未签名发布）")
    sha = str(d.get("agent_sha256") or "")
    aver = str(d.get("agent_version") or "")
    ts = d.get("ts") or 0
    if len(sha) != 64:
        raise HTTPException(503, "发布清单不合法")
    inst = _agent_install_script()
    if not inst:
        raise HTTPException(404, "install.sh 不存在")
    out = dict(d)
    out.update({"version": APP_VERSION,
                "install_sh_sha256": hashlib.sha256(inst.encode()).hexdigest()})
    return out


@app.get("/api/cluster/agent/release.pub")
def api_cluster_agent_release_pub():
    """Agent 发布公钥（用于离线签名校验）。"""
    path = os.environ.get("IMAGEHUB_AGENT_RELEASE_PUB",
                          os.path.join(BASE_DIR, "agent-release.pub"))
    try:
        with open(path, "rb") as f:
            data = f.read()
    except OSError:
        raise HTTPException(404, "发布公钥不存在")
    return Response(content=data, media_type="application/x-pem-file")


@app.get("/api/cluster/agent/services.json")
def api_cluster_agent_services(request: Request):
    """节点服务清单（已离线签名；Agent 启停白名单的唯一来源）。

    只发放发布时签好的 agent-services.json，不在运行时动态生成未签名清单：
    该文件决定 Agent（root）执行哪些 cmd，必须与 agent.py 同等级签名。
    文件缺失时 fail-closed 返回 503（Agent 保留本地旧清单）。
    """
    tok = (request.headers.get("x-agent-token")
           or request.headers.get("authorization", "").replace("Bearer ", "")
           or "").strip()
    if not _agent_token_ok(tok):
        raise HTTPException(401, "Agent token 无效")
    path = os.environ.get("IMAGEHUB_AGENT_SERVICES",
                          os.path.join(BASE_DIR, "agent-services.json"))
    try:
        with open(path, "rb") as f:
            data = f.read()
    except OSError:
        raise HTTPException(503, "已签名的服务清单不存在，请随发布部署 agent-services.json")
    return Response(content=data, media_type="application/json")


@app.get("/api/cluster/agent/{name}")
def api_cluster_agent_file(name: str, request: Request):
    # install.sh 不含秘密且首次下载尚未建立信任：免 token，靠命令里的哈希校验
    if name == "install.sh":
        content = _agent_install_script()
        if not content:
            raise HTTPException(404, "文件不存在")
        return Response(content=content, media_type="text/plain; charset=utf-8")
    tok = (request.headers.get("x-agent-token")
           or request.headers.get("authorization", "").replace("Bearer ", "")
           or "").strip()
    if not _agent_token_ok(tok):
        raise HTTPException(401, "Agent token 无效")
    rel = _AGENT_FILES.get(name)
    if not rel:
        raise HTTPException(404, "文件不存在")
    path = os.path.join(BASE_DIR, rel)
    try:
        with open(path, "rb") as f:
            data = f.read()
    except OSError:
        raise HTTPException(404, "文件不存在")
    return Response(content=data, media_type="application/octet-stream")


# ==================== Docker 服务管理 ====================
_docker_cache = {"t": 0.0, "data": {}}
_docker_lock = threading.Lock()


def _docker_state(name):
    """容器状态：running / exited / created / missing / unknown。"""
    try:
        import subprocess
        r = subprocess.run(["/usr/bin/docker", "inspect", "-f",
                            "{{.State.Status}}", name],
                           capture_output=True, text=True, timeout=5)
        if r.returncode != 0:
            return "missing" if "no such" in (r.stderr or "").lower() else "unknown"
        return (r.stdout or "").strip() or "unknown"
    except Exception:
        return "unknown"


def _docker_snapshot():
    now = time.time()
    with _docker_lock:
        c = _docker_cache
        if now - c["t"] < 3:
            return dict(c["data"])
    out = {}
    for key, svc in SERVICES.items():
        name = svc.get("container")
        if name:
            out[key] = {"container": name, "state": _docker_state(name)}
    with _docker_lock:
        _docker_cache.update(t=time.time(), data=out)
    return dict(out)


@app.get("/api/docker/status")
def api_docker_status(request: Request):
    """Docker 托管的模型服务容器状态（设置页 GPU 调度表用）。"""
    _require_admin(request)
    return {"services": _docker_snapshot()}


def _docker_svc_or_400(svc_key):
    svc = SERVICES.get(svc_key)
    if not svc or not svc.get("container"):
        raise HTTPException(400, "不是 Docker 托管服务")
    return svc


@app.post("/api/services/{svc_key}/start")
def api_service_start(svc_key: str, request: Request):
    _require_admin(request)
    svc = _docker_svc_or_400(svc_key)
    if not _model_enabled(svc_key):
        raise HTTPException(400, "服务已禁用")
    for p in svc.get("needs") or []:
        if not os.path.exists(p):
            raise HTTPException(409, f"权重缺失: {p}")
    _preload_model_async(svc_key)
    return {"ok": True, "svc": svc_key, "container": svc["container"]}


@app.post("/api/services/{svc_key}/stop")
def api_service_stop(svc_key: str, request: Request):
    _require_admin(request)
    svc = _docker_svc_or_400(svc_key)
    with _cond:
        busy = bool(_state.get("switching") or _state.get("active", 0) > 0
                    or _state.get("image_pending", 0) > 0)
    if busy:
        raise HTTPException(409, "有任务在运行，稍后再停止")
    try:
        stop_service(svc_key)   # 内部按容器名 docker stop
    except Exception as e:
        raise HTTPException(500, f"停止容器失败: {e}")
    with _cond:
        if _state.get("loaded") == svc_key:
            _state["loaded"] = None
    _save_state(_state.get("loaded"))
    _svc_health_set(svc_key, False)
    return {"ok": True, "svc": svc_key,
            "state": _docker_state(svc["container"])}


# ==================== 3.6 压测 ====================
VLLM_CHAT = os.environ.get("VLLM_CHAT", "http://127.0.0.1:5563/v1/chat/completions")
VLLM_MODEL = os.environ.get("VLLM_MODEL", "qwen-3")
_s36 = {"running": False, "ok": 0, "err": 0, "start": 0, "conc": 4, "duration": 0}
_s36_stop = threading.Event()


def _s36_worker():
    prompt = ("请详细解释大语言模型推理中的 KV 缓存、连续批处理与投机解码，并举例说明。") * 3
    payload = json.dumps({"model": VLLM_MODEL,
                          "messages": [{"role": "user", "content": prompt}],
                          "max_tokens": 256, "temperature": 0.8}).encode()
    while not _s36_stop.is_set():
        if _s36["duration"] and time.time() - _s36["start"] > _s36["duration"]:
            break
        try:
            req = urllib.request.Request(VLLM_CHAT, data=payload,
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=300) as r:
                r.read()
            with _lock:
                _s36["ok"] += 1
        except Exception:
            with _lock:
                _s36["err"] += 1
            time.sleep(1)


def _s36_monitor():
    while not _s36_stop.is_set():
        if _s36["duration"] and time.time() - _s36["start"] > _s36["duration"]:
            break
        time.sleep(1)
    _s36_stop.set()
    time.sleep(1)
    with _lock:
        _s36["running"] = False
    logger.info(f"3.6 压测结束 ok={_s36['ok']} err={_s36['err']}")


class Stress36Req(BaseModel):
    conc: int = 4
    duration: int = 300


@app.post("/api/stress36/start")
def api_stress36_start(req: Stress36Req, request: Request):
    _require_admin(request)
    global _s36
    if _s36["running"]:
        raise HTTPException(409, "压测正在进行中")
    _s36_stop.clear()
    with _lock:
        _s36 = {"running": True, "ok": 0, "err": 0, "start": time.time(),
                "conc": max(1, min(req.conc, 32)), "duration": max(0, req.duration)}
    for _ in range(_s36["conc"]):
        threading.Thread(target=_s36_worker, daemon=True).start()
    threading.Thread(target=_s36_monitor, daemon=True).start()
    logger.info(f"3.6 压测开始 conc={_s36['conc']} duration={_s36['duration']}s")
    return {"ok": True, **_s36}


@app.post("/api/stress36/stop")
def api_stress36_stop(request: Request):
    _require_admin(request)
    _s36_stop.set()
    with _lock:
        _s36["running"] = False
    return {"ok": True, **_s36}


@app.get("/api/stress36/status")
def api_stress36_status():
    d = dict(_s36)
    d["elapsed"] = round(time.time() - d["start"], 0) if d["start"] else 0
    return d


class DesignRenderReq(BaseModel):
    prompt: str
    control_image: Optional[str] = None    # base64 控制图（线稿/深度/白模截图）
    control_type: str = "canny"            # canny | lineart | depth | normal | raw
    control_strength: float = 0.8
    mask_image: Optional[str] = None       # base64 蒙版（局部重绘）
    size: str = "1024x1024"
    seed: Optional[int] = 42
    model: str = "qwen"
    apikey: Optional[str] = None
    backend: Optional[str] = None
    project: Optional[str] = None


def _save_b64(b64, prefix):
    os.makedirs(COMFY_INPUT, exist_ok=True)
    raw = (b64 or "").split(",")[-1]
    try:
        data = base64.b64decode(raw)
    except Exception:
        raise HTTPException(400, "图片 base64 解析失败")
    name = f"{prefix}_{uuid.uuid4().hex[:8]}.png"
    with open(os.path.join(COMFY_INPUT, name), "wb") as f:
        f.write(data)
    return name


def _design_generate_impl(prompt, control_b64, control_type, strength, w, h, seed,
                          mask_b64=None, model="qwen"):
    """ControlNet 结构化生成（ComfyUI），返回 (image, duration)"""
    if not _model_enabled(model):
        raise HTTPException(403, {"error": f"模型 {model} 已禁用"})
    if control_type not in ("canny", "lineart", "depth", "normal", "raw"):
        raise HTTPException(400, "control_type 仅支持 canny/lineart/depth/normal/raw")
    cap = MODELS.get(model, {}).get("max_size", 2048)
    if max(w, h) > cap:
        raise HTTPException(400, f"{model} 最大支持 {cap}×{cap}（当前 {w}×{h}）")
    name = _save_b64(control_b64, "design")
    mask_name = _save_b64(mask_b64, "mask") if mask_b64 else None
    if not _comfy_lock.acquire(timeout=600):
        raise HTTPException(503, "图像服务繁忙（队列已满），请稍后重试")
    try:
        # 设计走 ComfyUI：先停掉直连服务，避免两边抢 GPU2/3 显存
        for k in SERVICES:
            try:
                stop_service(k)
            except Exception:
                pass
        with _cond:
            _state["loaded"] = None
        _save_state(None)
        if not ensure_comfy():
            raise HTTPException(503, "ComfyUI 未就绪（ControlNet 目前依赖 ComfyUI 后端）")
        _comfy_prepare("qwen")
        with _cond:
            _state["comfy_loaded"] = "qwen"    # 设计走 qwen 底座的 ControlNet
        _apply_comfy_devices("qwen")           # 按设置分配 GPU
        wf = wf_qwen_cn(name, control_type, strength, prompt, w, h,
                        seed if seed is not None else 42, mask_name)
        ok, imgs, err, dur = _submit_wait(wf, timeout=1800)
    finally:
        _comfy_lock.release()
    if not ok:
        raise HTTPException(500, err)
    return (imgs[0] if imgs else None), dur


def _design_generate(prompt, control_b64, control_type, strength, w, h, seed,
                     mask_b64=None, model="qwen"):
    with _admit("comfy:" + model):
        with _image_session():
            return _design_generate_impl(prompt, control_b64, control_type,
                                         strength, w, h, seed, mask_b64, model)


def _design_response(prompt, image, dur, w, h, seed, control_type, strength, workflow,
                     model="qwen", project=None):
    jid = record_job(prompt, [model],
                     [{"model": model, "status": "ok", "image": image,
                       "duration": dur, "size": f"{w}x{h}", "seed": seed,
                       "workflow": workflow, "control_type": control_type}],
                     project=project)
    return {"created": int(time.time()), "job_id": jid, "image": image,
            "url": f"/image/{image}", "duration_s": dur, "size": f"{w}x{h}",
            "seed": seed, "control_type": control_type,
            "control_strength": strength, "workflow": workflow}


@app.post("/v1/design/render")
def api_design_render(req: DesignRenderReq, request: Request):
    """结构化生成：控制图 + 提示词（ComfyUI + Qwen-Image-2.1 Fun ControlNet）"""
    if not _api_authed(req.apikey, request):
        raise HTTPException(401, "需要 API Key（网页登录状态可直接调用）")
    if not req.control_image:
        raise HTTPException(400, "需要 control_image（base64）")
    w, h = _parse_size(req.size)
    image, dur = _design_generate(req.prompt, req.control_image, req.control_type,
                                  req.control_strength, w, h, req.seed, req.mask_image)
    return _design_response(req.prompt, image, dur, w, h, req.seed,
                            req.control_type, req.control_strength,
                            "inpaint" if req.mask_image else "controlnet",
                            project=req.project)


class ClayReq(BaseModel):
    image: str                              # 白模截图（base64）
    materials: str = "清水混凝土、超白玻璃、深灰金属"
    lighting: str = "黄昏暖光，柔和阴影"
    style: str = "写实建筑摄影"
    prompt: Optional[str] = None
    size: str = "1024x1024"
    seed: Optional[int] = 42
    strength: float = 0.9
    apikey: Optional[str] = None


@app.post("/v1/design/clay2render")
def api_clay2render(req: ClayReq, request: Request):
    """白模 → 效果图（预设提示词模板，raw 控制）"""
    if not _api_authed(req.apikey, request):
        raise HTTPException(401, "需要 API Key（网页登录状态可直接调用）")
    prompt = req.prompt or (
        f"以输入的白模渲染图为结构参考，生成{req.style}。"
        f"材质：{req.materials}；光照：{req.lighting}。"
        "严格保持原有建筑体量、开窗位置、透视与构图不变，只替换材质与环境。")
    w, h = _parse_size(req.size)
    image, dur = _design_generate(prompt, req.image, "raw", req.strength, w, h, req.seed)
    return _design_response(prompt, image, dur, w, h, req.seed, "raw", req.strength, "clay2render")


class SketchReq(BaseModel):
    sketch: str                             # 线稿/SU 截图（base64）
    style: str = "写实建筑效果图"
    prompt: Optional[str] = None
    size: str = "1024x1024"
    seed: Optional[int] = 42
    strength: float = 0.8
    apikey: Optional[str] = None


@app.post("/v1/design/sketch2render")
def api_sketch2render(req: SketchReq, request: Request):
    """线稿 / SU 截图 → 效果图（lineart 控制）"""
    if not _api_authed(req.apikey, request):
        raise HTTPException(401, "需要 API Key（网页登录状态可直接调用）")
    prompt = req.prompt or (
        f"以输入线稿为结构参考，生成{req.style}。"
        "保持建筑轮廓、体块关系与构图不变，补充合理的材质、光影与环境。")
    w, h = _parse_size(req.size)
    image, dur = _design_generate(prompt, req.sketch, "lineart", req.strength, w, h, req.seed)
    return _design_response(prompt, image, dur, w, h, req.seed, "lineart", req.strength, "sketch2render")


class BatchReq(BaseModel):
    prompt: str
    n: int = 4
    seed_start: int = 42
    size: str = "1024x1024"
    control_image: Optional[str] = None
    control_type: str = "canny"
    control_strength: float = 0.8
    apikey: Optional[str] = None


@app.post("/v1/design/batch")
def api_design_batch(req: BatchReq, request: Request):
    """批量方案：同一提示词多 seed 出图（n ≤ 4）"""
    if not _api_authed(req.apikey, request):
        raise HTTPException(401, "需要 API Key（网页登录状态可直接调用）")
    n = max(1, min(int(req.n), 4))
    w, h = _parse_size(req.size)
    out = []
    t0 = time.time()
    for i in range(n):
        seed = req.seed_start + i
        if req.control_image:
            image, dur = _design_generate(req.prompt, req.control_image, req.control_type,
                                          req.control_strength, w, h, seed)
            workflow, ctype, strength = "batch-controlnet", req.control_type, req.control_strength
        else:
            res = run_model("qwen", req.prompt, w, h, seed, backend="comfy")
            image, dur = res.get("image"), res.get("duration")
            workflow, ctype, strength = "batch-t2i", None, None
        out.append(_design_response(req.prompt, image, dur, w, h, seed, ctype, strength, workflow))
    return {"created": int(time.time()), "count": len(out),
            "jobs": out, "total_s": round(time.time() - t0, 1)}


def _parse_size(size):
    try:
        return [int(x) for x in size.lower().split("x")]
    except Exception:
        raise HTTPException(400, "size 格式应为 1024x1024")


@app.get("/v1/jobs/{jid}")
def v1_job(jid: str):
    return api_job(jid)


# ==================== 设计预设 / 多角度 / 异步 ====================
DESIGN_PRESETS = {
    "materials": ["清水混凝土", "超白玻璃", "玻璃幕墙", "红砖", "木格栅", "铝板",
                  "石材", "白色涂料", "穿孔金属", "陶土板"],
    "lighting": ["清晨柔光", "正午硬光", "黄昏暖光", "夜景灯光", "阴天散射",
                 "雨后反光", "室内暖光"],
    "styles": ["写实建筑摄影", "建筑竞赛效果图", "水彩手绘", "轴测图",
               "室内表现图", "极简插画"],
    "views": ["人视", "鸟瞰", "正立面", "左侧", "右侧", "室内"],
}


@app.get("/v1/design/presets")
def api_design_presets(request: Request, apikey: Optional[str] = None):
    if not _api_authed(apikey, request):
        raise HTTPException(401, "需要 API Key")
    out = {k: list(v) for k, v in DESIGN_PRESETS.items()}
    try:
        conn = db(readonly=True)
        for kind, value in conn.execute("SELECT kind,value FROM presets ORDER BY id").fetchall():
            if kind in out and value not in out[kind]:
                out[kind].append(value)
        conn.close()
    except Exception:
        pass
    return out


class PresetReq(BaseModel):
    kind: str
    value: str


@app.get("/api/admin/presets")
def admin_presets(request: Request):
    _require_admin(request)
    conn = db(readonly=True)
    rows = conn.execute("SELECT id,kind,value FROM presets ORDER BY kind,id").fetchall()
    conn.close()
    return [{"id": r[0], "kind": r[1], "value": r[2]} for r in rows]


@app.post("/api/admin/presets")
def admin_add_preset(req: PresetReq, request: Request):
    _require_admin(request)
    if req.kind not in DESIGN_PRESETS:
        raise HTTPException(400, f"kind 只能是 {list(DESIGN_PRESETS)}")
    v = (req.value or "").strip()
    if not v:
        raise HTTPException(400, "value 不能为空")
    conn = db()
    try:
        conn.execute("INSERT OR IGNORE INTO presets(kind,value,created) VALUES(?,?,?)",
                     (req.kind, v, time.time()))
        conn.commit()
    finally:
        conn.close()
    _audit((request.session.get("user") or {}).get("username", "admin"),
           "preset.add", {"kind": req.kind, "value": v})
    return {"ok": True}


@app.delete("/api/admin/presets/{pid}")
def admin_del_preset(pid: int, request: Request):
    _require_admin(request)
    conn = db()
    conn.execute("DELETE FROM presets WHERE id=?", (pid,))
    conn.commit()
    conn.close()
    return {"ok": True}


# ---- 深度 / 法线预处理（CPU）----
_depth_pipe = None


def _get_depth_pipe():
    global _depth_pipe
    if _depth_pipe is None:
        from transformers import pipeline as _hf_pipeline
        _depth_pipe = _hf_pipeline(
            "depth-estimation",
            model="/opt/models/depth-anything/Depth-Anything-V2-Small-hf",
            device=-1)
    return _depth_pipe


class PreprocessReq(BaseModel):
    image: str
    type: str = "depth"        # depth | normal
    apikey: Optional[str] = None


@app.post("/v1/design/preprocess")
def api_design_preprocess(req: PreprocessReq, request: Request):
    """自动生成控制图：深度图或法线图（CPU 推理，不占显存）"""
    if not _api_authed(req.apikey, request):
        raise HTTPException(401, "需要 API Key")
    import io as _io
    from PIL import Image as _Img
    raw = (req.image or "").split(",")[-1]
    try:
        img = _Img.open(_io.BytesIO(base64.b64decode(raw))).convert("RGB")
    except Exception:
        raise HTTPException(400, "image base64 解析失败")
    try:
        depth = _get_depth_pipe()(img)["depth"]
    except Exception as e:
        raise HTTPException(500, f"深度推理失败: {str(e)[:200]}")
    if req.type == "normal":
        import numpy as np
        d = np.asarray(depth.resize(img.size)).astype(np.float32) / 255.0
        gy, gx = np.gradient(d)
        nz = np.ones_like(d) * 0.6
        nx, ny = -gx * 8.0, -gy * 8.0
        ln = np.sqrt(nx ** 2 + ny ** 2 + nz ** 2)
        rgb = np.stack([(nx / ln + 1) / 2, (ny / ln + 1) / 2, (nz / ln)], axis=-1)
        out = _Img.fromarray((rgb * 255).clip(0, 255).astype(np.uint8), "RGB")
    else:
        out = depth.convert("RGB") if getattr(depth, "mode", None) != "RGB" else depth
    buf = _io.BytesIO(); out.save(buf, "PNG")
    return {"type": req.type, "width": out.width, "height": out.height,
            "image_b64": base64.b64encode(buf.getvalue()).decode()}


class ViewsReq(BaseModel):
    image: str
    base_prompt: str = "现代简约建筑，清水混凝土与超白玻璃"
    views: List[str] = ["人视", "鸟瞰"]
    size: str = "1024x1024"
    seed: Optional[int] = 42
    strength: float = 0.9
    apikey: Optional[str] = None
    project: Optional[str] = None


@app.post("/v1/design/views")
def api_design_views(req: ViewsReq, request: Request):
    """多角度：同一参考图，按视角批量生成（最多 4 个视角）"""
    if not _api_authed(req.apikey, request):
        raise HTTPException(401, "需要 API Key")
    views = [v for v in req.views if v in DESIGN_PRESETS["views"]][:4] or ["人视"]
    w, h = _parse_size(req.size)
    out = []
    t0 = time.time()
    for i, v in enumerate(views):
        prompt = (f"{req.base_prompt}。视角：{v}。保持建筑体量、材质与整体风格一致，"
                  "只改变观察角度，输出写实效果图。")
        image, dur = _design_generate(prompt, req.image, "raw", req.strength,
                                      w, h, (req.seed or 42) + i)
        out.append(_design_response(prompt, image, dur, w, h, (req.seed or 42) + i,
                                    "raw", req.strength, f"views-{v}", project=req.project))
    return {"created": int(time.time()), "count": len(out), "views": views,
            "jobs": out, "total_s": round(time.time() - t0, 1)}


# ---- 异步任务队列（单 worker，webhook 可选）----
_dq = {"queue": [], "running": False, "lock": threading.Lock()}


def _dq_worker():
    while True:
        with _dq["lock"]:
            if not _dq["queue"]:
                _dq["running"] = False
                return
            item = _dq["queue"].pop(0)
        jid, payload, callback = item
        logger.info(f"异步任务开始 {jid}")
        try:
            w, h = _parse_size(payload.get("size", "1024x1024"))
            image, dur = _design_generate(payload["prompt"], payload["control_image"],
                                          payload.get("control_type", "raw"),
                                          float(payload.get("control_strength", 0.9)),
                                          w, h, payload.get("seed"),
                                          payload.get("mask_image"))
            conn = db()
            conn.execute("UPDATE jobs SET status='done', results=? WHERE id=?",
                         (json.dumps([{"model": "qwen", "status": "ok", "image": image,
                                       "duration": dur, "size": f"{w}x{h}",
                                       "seed": payload.get("seed"),
                                       "workflow": payload.get("workflow", "async")}]),
                          jid))
            conn.commit()
            conn.close()
            logger.info(f"异步任务完成 {jid} -> {image}")
            _prewarm_thumbs([{"status": "ok", "image": image}])
            if callback:
                try:
                    http_post(callback, {"job_id": jid, "status": "done",
                                         "url": f"/image/{image}", "duration_s": dur},
                              timeout=10)
                except Exception:
                    pass
        except Exception as e:
            logger.warning(f"异步任务失败 {jid}: {e}")
            conn = db()
            conn.execute("UPDATE jobs SET status='error', results=? WHERE id=?",
                         (json.dumps([{"model": "qwen", "status": "error",
                                       "error": str(e)[:300]}]), jid))
            conn.commit()
            conn.close()


class AsyncReq(DesignRenderReq):
    callback_url: Optional[str] = None


@app.post("/v1/design/async")
def api_design_async(req: AsyncReq, request: Request):
    """异步提交：立即返回 job_id，后台排队执行；可选 callback_url 回调"""
    if not _api_authed(req.apikey, request):
        raise HTTPException(401, "需要 API Key")
    if not req.control_image:
        raise HTTPException(400, "需要 control_image（base64）")
    jid = uuid.uuid4().hex[:12]
    conn = db()
    conn.execute("INSERT INTO jobs(id,prompt,models,created,results,status,project) "
                 "VALUES (?,?,?,?,?,?,?) ON DUPLICATE KEY UPDATE "
                 "prompt=VALUES(prompt), models=VALUES(models), created=VALUES(created), "
                 "results=VALUES(results), status=VALUES(status), project=VALUES(project)",
                 (jid, req.prompt, json.dumps(["qwen"]), time.time(), "[]",
                  "queued", req.project))
    conn.commit()
    conn.close()
    with _dq["lock"]:
        if len(_dq["queue"]) >= max(1, _queue_limit()):
            raise HTTPException(429, {
                "error": "queue_full",
                "hint": "异步任务队列已满，请稍后重试",
                "limit": max(1, _queue_limit()),
            })
        _dq["queue"].append((jid, req.dict(), req.callback_url))
        start = not _dq["running"]
        _dq["running"] = True
    if start:
        threading.Thread(target=_dq_worker, daemon=True).start()
    return {"ok": True, "job_id": jid, "status": "queued",
            "queue_len": len(_dq["queue"])}


class OutpaintReq(BaseModel):
    image: str
    prompt: str = ""
    expand: int = 256          # 每边扩展像素（16 的倍数）
    seed: Optional[int] = 42
    strength: float = 1.0
    apikey: Optional[str] = None
    project: Optional[str] = None


@app.post("/v1/design/outpaint")
def api_design_outpaint(req: OutpaintReq, request: Request):
    """扩图：四边扩展并重新生成边缘内容（蒙版=新增区域）"""
    if not _api_authed(req.apikey, request):
        raise HTTPException(401, "需要 API Key")
    import io as _io
    from PIL import Image as _Img, ImageDraw as _Draw
    raw = (req.image or "").split(",")[-1]
    try:
        im = _Img.open(_io.BytesIO(base64.b64decode(raw))).convert("RGB")
    except Exception:
        raise HTTPException(400, "image base64 解析失败")
    e = max(16, min(int(req.expand) // 16 * 16, 512))
    W, H = im.width + 2 * e, im.height + 2 * e
    if W > 2048 or H > 2048:
        raise HTTPException(400, f"扩图后尺寸 {W}x{H} 超过 2048 上限")
    canvas = _Img.new("RGB", (W, H))
    # 边缘拉伸填充，避免纯色边界
    canvas.paste(im.resize((W, H)), (0, 0))
    canvas.paste(im, (e, e))
    mask = _Img.new("L", (W, H), 0)
    _Draw.Draw(mask).rectangle([0, 0, W, H], fill=255)
    _Draw.Draw(mask).rectangle([e, e, e + im.width, e + im.height], fill=0)
    def _b64(img):
        buf = _io.BytesIO(); img.save(buf, "PNG")
        return base64.b64encode(buf.getvalue()).decode()
    prompt = req.prompt or "延续原图的建筑风格、材质与光影，自然补全扩展区域"
    image, dur = _design_generate(prompt, _b64(canvas), "raw", req.strength,
                                  W, H, req.seed, _b64(mask.convert("RGB")))
    return _design_response(prompt, image, dur, W, H, req.seed, "raw",
                            req.strength, "outpaint", project=req.project)


class SettingsReq(BaseModel):
    backend: Optional[str] = None
    gate: Optional[bool] = None
    clocks: Optional[bool] = None
    queue_limit: Optional[int] = None
    queue_timeout: Optional[int] = None
    switch_debounce_ms: Optional[int] = None
    model_concurrency: Optional[dict] = None
    model_enabled: Optional[dict] = None
    tts_gpu_workers: Optional[dict] = None
    tts_models: Optional[dict] = None
    tts_enabled: Optional[bool] = None
    asr_models: Optional[dict] = None
    asr_idle_ttl_s: Optional[int] = None
    asr_fallback: Optional[str] = None
    img_models: Optional[dict] = None
    tts_fallback: Optional[str] = None
    img_fallback: Optional[str] = None
    api_store: Optional[dict] = None
    api_temp_ttl_h: Optional[int] = None
    vid_tela_instances: Optional[int] = None
    video_timeout_s: Optional[int] = None


@app.get("/api/settings")
def api_get_settings():
    # 公开接口：不能把运维配置（服务器注册表、本机显示名/地址）带出去。
    # 服务器信息只走管理员接口 /api/servers。
    s = {k: v for k, v in _settings.items()
         if k not in ("servers", "local_address", "local_label",
                      "local_domains", "local_agent_token",
                      "local_agent_token_hash", "domain_targets")}
    s["clocks_now"] = _clocks_locked()
    s["gpu_indices"] = _gpu_indices()
    return s


@app.post("/api/settings")
def api_set_settings(req: SettingsReq, request: Request):
    # 与 pull/Agent 轮询共用设置锁，避免序列化期间被并发修改
    with _SETTINGS_LOCK:
        return _api_set_settings_locked(req, request)


def _api_set_settings_locked(req: SettingsReq, request: Request):
    _require_admin(request)
    if req.backend in ("direct", "comfy"):
        if req.backend != _settings.get("backend"):
            with _cond:
                _state["loaded"] = None
                _state["comfy_loaded"] = None
            _save_state(None)
        _settings["backend"] = req.backend
    if req.gate is not None:
        _settings["gate"] = bool(req.gate)
    if req.clocks is not None and bool(req.clocks) != _settings["clocks"]:
        _settings["clocks"] = bool(req.clocks)
        _clocks_set(_settings["clocks"])
    if req.queue_limit is not None:
        _settings["queue_limit"] = max(1, min(2000, int(req.queue_limit)))
    if req.queue_timeout is not None:
        _settings["queue_timeout"] = max(1, min(86400, int(req.queue_timeout)))
    if req.switch_debounce_ms is not None:
        _settings["switch_debounce_ms"] = max(
            0, min(5000, int(req.switch_debounce_ms)))
    if req.model_concurrency is not None:
        clean = {}
        for k, v in (req.model_concurrency or {}).items():
            try:
                clean[str(k)] = max(1, min(16, int(v)))
            except (TypeError, ValueError):
                continue
        _settings["model_concurrency"] = clean
    if req.model_enabled is not None:
        clean = dict(_settings.get("model_enabled") or {})
        for k, v in (req.model_enabled or {}).items():
            if k in MODELS:
                clean[str(k)] = bool(v)
        _settings["model_enabled"] = clean
    new_map = _clean_tts_gpu_workers(
        req.tts_gpu_workers if req.tts_gpu_workers is not None
        else _settings.get("tts_gpu_workers"))
    new_specs = _tts_worker_specs(new_map)
    if new_specs != TTS_WORKERS and _tts_config_busy():
        raise HTTPException(409, "TTS 正在加载/生成，请先释放 TTS 再修改 GPU 配置")
    _settings["tts_gpu_workers"] = new_map
    if req.tts_models is not None:
        _settings["tts_models"] = _clean_tts_models(req.tts_models)
    if req.tts_enabled is not None:
        _settings["tts_enabled"] = bool(req.tts_enabled)
    if req.asr_models is not None:
        _settings["asr_models"] = _clean_asr_models(req.asr_models)
    if req.asr_idle_ttl_s is not None:
        _settings["asr_idle_ttl_s"] = max(0, min(86400, int(req.asr_idle_ttl_s)))
    if req.asr_fallback is not None:
        fb = str(req.asr_fallback or "").strip()
        _settings["asr_fallback"] = fb if fb in ASR_CFG_MODELS else ""
    if req.img_models is not None:
        _settings["img_models"] = _clean_img_models(req.img_models)
    if req.tts_fallback is not None:
        fb = str(req.tts_fallback or "").strip()
        _settings["tts_fallback"] = fb if fb in TTS_CFG_MODELS else ""
    if req.img_fallback is not None:
        fb = str(req.img_fallback or "").strip()
        _settings["img_fallback"] = fb if fb in IMG_MODELS else ""
    if req.api_store is not None:
        cur = dict(_settings.get("api_store") or {})
        for k in ("image", "video", "voice", "asr"):
            if k in (req.api_store or {}):
                cur[k] = bool(req.api_store[k])
        _settings["api_store"] = cur
    if req.api_temp_ttl_h is not None:
        _settings["api_temp_ttl_h"] = max(1, min(720, int(req.api_temp_ttl_h)))
    if req.vid_tela_instances is not None:
        _settings["vid_tela_instances"] = max(1, min(2, int(req.vid_tela_instances)))
    if req.video_timeout_s is not None:
        _settings["video_timeout_s"] = max(0, min(14400, int(req.video_timeout_s)))
    _save_settings()
    _schedule_thread_limit()
    if new_specs != TTS_WORKERS:
        _apply_tts_worker_specs(new_specs)
    logger.info(f"设置已保存: {_settings}")
    return {"ok": True, **_settings, "clocks_now": _clocks_locked(),
            "gpu_indices": _gpu_indices()}


def _clocks_locked():
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=clocks.applications.graphics", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5).stdout.strip().split("\n")
        return all(int(x) and int(x) < 1600 for x in out if x.strip())
    except Exception:
        return False


def _preload_default():
    """启动后自动加载默认模型（qwen）；等 3.6 就绪且空闲后再加载，避免并发分配显存"""
    if os.environ.get("IMAGEHUB_PRELOAD", "qwen").strip() in ("", "0", "off"):
        return
    if _tts.get("state") in ("ready", "loading") or any(
            _tts_json("/health", timeout=2, port=w["port"])
            for w in TTS_WORKERS):
        logger.info("TTS 已加载/加载中，跳过图像预加载")
        return
    target = os.environ.get("IMAGEHUB_PRELOAD", "qwen").strip() or "qwen"
    if not _model_enabled(target):
        logger.info(f"预加载目标 {target} 已禁用，跳过预加载")
        return
    time.sleep(10)
    try:
        t0 = time.time()
        while time.time() - t0 < 300:
            ready = False
            try:
                with urllib.request.urlopen("http://127.0.0.1:5563/v1/models", timeout=3) as r:
                    ready = r.status == 200
            except Exception:
                ready = False
            if ready and _vllm_running() <= 0:
                break
            time.sleep(5)
        if target not in MODELS:
            return
        if _settings.get("backend") == "direct":
            with _image_session():
                acquire_model(target)
                release_model()
        else:
            # ComfyUI 后端：跑一次小尺寸预热
            ww, wh = MODELS[target].get("warm", (640, 640))
            run_model(target, "warmup", ww, wh, 42)
        logger.info(f"启动预加载完成: {target}")
    except Exception as e:
        logger.warning(f"启动预加载失败: {e}")


@app.on_event("startup")
def _node_bind_check():
    """node 角色启动自检：本进程的所有监听必须是回环，否则拒绝服务。"""
    if APP_ROLE != "node":
        return
    try:
        out = subprocess.run(["ss", "-ltnpH"], capture_output=True,
                             text=True, timeout=5).stdout
    except Exception:
        logger.warning("node 绑定自检失败（ss 不可用）", exc_info=True)
        return
    pid = str(os.getpid())
    bad = []
    for line in out.splitlines():
        if f"pid={pid}" not in line:
            continue
        parts = line.split()
        local = parts[3] if len(parts) > 3 else ""
        host = local.rsplit(":", 1)[0]
        if host not in ("127.0.0.1", "::1", "[::1]"):
            bad.append(local)
    if bad:
        logger.error(f"node 角色检测到非回环监听 {bad}，拒绝服务")
        os._exit(3)


@app.on_event("startup")
def _on_startup_schema():
    _ensure_schema()
    _health_refresh_once()
    threading.Thread(target=_health_loop, daemon=True,
                     name="svc-health").start()
    threading.Thread(target=_api_temp_loop, daemon=True,
                     name="api-temp-clean").start()
    _ensure_scheduler()
    threading.Thread(target=_agent_poll_loop, daemon=True,
                     name="agent-poll").start()
    threading.Thread(target=_prewarm_history_thumbs, daemon=True).start()


@app.on_event("startup")
async def _on_startup_event_loop():
    global _MAIN_LOOP
    _MAIN_LOOP = asyncio.get_running_loop()
    await _apply_thread_limit_async()


@app.on_event("startup")
def _adopt_running_services():
    """接管重启前已在运行的直连服务，避免状态丢失"""
    for k in SERVICES:
        try:
            if svc_alive(k):
                if (str(k).startswith("k6")
                        and not (_k6_loopback_ok(SERVICES[k]["port"])
                                 and _k6_proc_ok(k, SERVICES[k]["port"])
                                 and _k6_health_ok(SERVICES[k]["port"]))):
                    logger.warning("k6 接管校验失败（回环/令牌），停止实例")
                    stop_service(k)
                    continue
                with _cond:
                    _state["loaded"] = k
                _svc_health_set(k, True)
                _save_state(k)
                logger.info(f"接管已在运行的服务: {k}")
                return
        except Exception:
            pass
    # 没有服务在跑：清掉 state.json 里残留的“已驻留”，避免状态页谎报
    with _cond:
        _state["loaded"] = None
    _save_state(None)


@app.on_event("startup")
def _adopt_tts_service():
    try:
        _tts_adopt()
    except Exception:
        pass


@app.on_event("startup")
def _video_retention_start():
    threading.Thread(target=_video_retention_loop, daemon=True,
                     name="video-retention").start()


@app.on_event("startup")
def _cluster_config_start():
    if APP_ROLE == "node" and CLUSTER_CONFIG_PULL:
        threading.Thread(target=_cluster_config_loop, daemon=True,
                         name="cluster-config").start()


_preload_lock = threading.Lock()


def _preload_model_async(model_key):
    if model_key not in MODELS:
        return
    def run():
        with _preload_lock:
            try:
                if MODELS[model_key].get("comfy_only"):
                    ensure_comfy()
                    logger.info(f"预热 ComfyUI 完成: {model_key}")
                    return
                with _image_session():
                    acquire_model(model_key)
                    release_model()
                logger.info(f"预热完成: {model_key}")
            except Exception as e:
                logger.warning(f"预热失败: {model_key}: {e}")
    threading.Thread(target=run, daemon=True).start()


def _do_preload_tts(model):
    if model not in TTS_CFG_MODELS:
        raise HTTPException(400, f"模型不存在: {model}")
    gw = os.environ.get("TTS_GATEWAY_URL", "http://127.0.0.1:5576")
    key = os.environ.get("TTS_GATEWAY_KEY", "")
    tok = _tts_lease_acquire(int(_settings.get("queue_timeout") or 600))
    if not tok:
        raise HTTPException(503, "TTS 等待 GPU 租约超时")
    try:
        if model == "qwen3-tts":
            ok = _tts_begin_request(timeout=600)
            if ok:
                _tts_end_request()
            if not ok:
                raise HTTPException(503, _tts.get("error") or "Qwen3-TTS 加载失败")
            return {"ok": True, "model": model}
        body = json.dumps({"model": model}).encode()
        req = urllib.request.Request(
            f"{gw}/api/load", data=body, method="POST",
            headers={"Content-Type": "application/json", "X-Api-Key": key})
        with urllib.request.urlopen(req, timeout=900) as r:
            r.read()
        return {"ok": True, "model": model}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(503, f"预热失败: {e}")
    finally:
        _tts_lease_put(tok)


@app.post("/api/tts/preload")
def api_tts_preload(req: dict, request: Request):
    _require_admin(request)
    return _do_preload_tts((req or {}).get("model"))


def _do_preload_model(model):
    if model not in MODELS:
        raise HTTPException(400, f"模型不存在: {model}")
    if not _model_enabled(model):
        raise HTTPException(400, "模型已禁用")
    spec = MODELS[model]
    if spec.get("comfy_only"):
        if not ensure_comfy():
            raise HTTPException(503, "ComfyUI 启动失败")
        return {"ok": True, "model": model, "note": "ComfyUI 已就绪"}
    for p in spec.get("needs") or []:
        if not os.path.exists(p):
            raise HTTPException(409, f"权重缺失: {p}")
    _preload_model_async(model)
    return {"ok": True, "model": model}


@app.post("/api/models/preload")
def api_preload(req: dict, request: Request):
    _require_admin(request)
    return _do_preload_model((req or {}).get("model"))


@app.on_event("startup")
def _on_startup_preload():
    threading.Thread(target=_preload_default, daemon=True).start()


# ==================== 管理后台 ====================
class UserAdminReq(BaseModel):
    is_admin: bool


class KeyReq(BaseModel):
    name: str = ""
    role: str = "user"      # user | admin


@app.get("/api/admin/users")
def admin_users(request: Request):
    _require_admin(request)
    conn = db(readonly=True)
    rows = conn.execute("SELECT id,username,display_name,is_admin,source,synced_at "
                        "FROM users ORDER BY is_admin DESC, username").fetchall()
    conn.close()
    return [{"id": r[0], "username": r[1], "display_name": r[2],
             "is_admin": bool(r[3]), "source": r[4], "synced_at": r[5]} for r in rows]


PROTECTED_USERS = {"grigs"}


@app.delete("/api/admin/users/{uid}")
def admin_del_user(uid: str, request: Request):
    _require_admin(request)
    conn = db()
    row = conn.execute("SELECT username FROM users WHERE id=?", (uid,)).fetchone()
    if not row:
        conn.close()
        raise HTTPException(404, "用户不存在")
    if (row[0] or "") in PROTECTED_USERS:
        conn.close()
        raise HTTPException(403, "该用户受保护，不可删除")
    conn.execute("DELETE FROM users WHERE id=?", (uid,))
    conn.commit()
    conn.close()
    _audit((request.session.get("user") or {}).get("username", "admin"), "user.delete", {"uid": uid})
    return {"ok": True}


@app.post("/api/admin/users/{uid}")
def admin_set_user(uid: str, req: UserAdminReq, request: Request):
    _require_admin(request)
    conn = db()
    row = conn.execute("SELECT username FROM users WHERE id=?", (uid,)).fetchone()
    if not row:
        conn.close()
        raise HTTPException(404, "用户不存在（需先登录过一次）")
    if (row[0] or "") in PROTECTED_USERS:
        conn.close()
        raise HTTPException(403, "该用户受保护，不可修改")
    cur = conn.execute("UPDATE users SET is_admin=?, updated_at=? WHERE id=?",
                       (1 if req.is_admin else 0, time.time(), uid))
    conn.commit()
    ok = cur.rowcount > 0
    conn.close()
    if not ok:
        raise HTTPException(404, "用户不存在（需先登录过一次）")
    _audit((request.session.get("user") or {}).get("username", "admin"),
           "user.set_admin", {"uid": uid, "is_admin": req.is_admin})
    return {"ok": True}


@app.get("/api/admin/keys")
def admin_keys(request: Request):
    _require_admin(request)
    conn = db(readonly=True)
    rows = conn.execute("SELECT id,name,role,enabled,created,last_used,key_plain "
                        "FROM api_keys ORDER BY id DESC").fetchall()
    conn.close()
    return [{"id": r[0], "name": r[1], "role": r[2], "enabled": bool(r[3]),
             "created": r[4], "last_used": r[5], "key": r[6]} for r in rows]


@app.post("/api/admin/keys")
def admin_create_key(req: KeyReq, request: Request):
    _require_admin(request)
    if req.role not in ("user", "admin"):
        raise HTTPException(400, "role 只能是 user 或 admin")
    name = (req.name or "").strip() or f"key-{time.strftime('%m%d-%H%M%S')}"
    raw = "ih-" + uuid.uuid4().hex + uuid.uuid4().hex[:8]
    conn = db()
    conn.execute("INSERT INTO api_keys(name,key_hash,role,enabled,created,key_plain) "
                 "VALUES(?,?,?,1,?,?)",
                 (name, _hash_key(raw), req.role, time.time(), raw))
    conn.commit()
    conn.close()
    _audit((request.session.get("user") or {}).get("username", "admin"),
           "key.create", {"name": name, "role": req.role})
    return {"ok": True, "key": raw, "note": "只显示一次，请立即保存"}


@app.delete("/api/admin/keys/{kid}")
def admin_delete_key(kid: int, request: Request):
    _require_admin(request)
    conn = db()
    conn.execute("DELETE FROM api_keys WHERE id=?", (kid,))
    conn.commit()
    conn.close()
    _audit((request.session.get("user") or {}).get("username", "admin"), "key.delete", {"id": kid})
    return {"ok": True}


@app.get("/api/admin/audit")
def admin_audit(request: Request, limit: int = 100):
    _require_admin(request)
    conn = db(readonly=True)
    rows = conn.execute("SELECT id,actor,action,detail,created FROM audit "
                        "ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    conn.close()
    return [{"id": r[0], "actor": r[1], "action": r[2], "detail": r[3], "created": r[4]}
            for r in rows]


# ==================== 项目 / 素材 ====================
class ProjectReq(BaseModel):
    name: str


@app.get("/api/projects")
def api_projects():
    conn = db(readonly=True)
    rows = conn.execute("SELECT id,name,owner,created FROM projects ORDER BY created DESC").fetchall()
    conn.close()
    return [{"id": r[0], "name": r[1], "owner": r[2], "created": r[3]} for r in rows]


@app.post("/api/projects")
def api_create_project(req: ProjectReq):
    name = (req.name or "").strip()
    if not name:
        raise HTTPException(400, "项目名不能为空")
    pid = uuid.uuid4().hex[:8]
    conn = db()
    conn.execute("INSERT INTO projects VALUES(?,?,?,?)", (pid, name, "", time.time()))
    conn.commit()
    conn.close()
    return {"ok": True, "id": pid, "name": name}


@app.get("/api/projects/{pid}/assets")
def api_project_assets(pid: str):
    conn = db(readonly=True)
    rows = conn.execute("SELECT id,prompt,results,created FROM jobs WHERE project=? ORDER BY created DESC LIMIT 100",
                        (pid,)).fetchall()
    conn.close()
    out = []
    for r in rows:
        try:
            res = json.loads(r[2] or "[]")
        except Exception:
            res = []
        out.append({"job": r[0], "prompt": r[1], "created": r[3],
                    "images": [x.get("image") for x in res if x.get("image")]})
    return out


# ==================== TTS 路由 ====================
def _tts_authed(apikey, request):
    return _api_authed(apikey, request) or bool(_api_key_user(request))


class TTSSpeakReq(BaseModel):
    variant: str = "custom"
    text: str = ""
    language: str = "Auto"
    speaker: Optional[str] = None
    instruct: Optional[str] = None
    lane: Optional[int] = None
    apikey: Optional[str] = None
    store: bool = True


class TTSAdapterReq(BaseModel):
    adapter_id: str = ""


class TTSAdapterSpeakReq(BaseModel):
    adapter_id: str = ""
    text: str = ""
    language: str = "Auto"
    max_new_tokens: int = 4096


class TTSSpeechReq(BaseModel):
    input: str = ""
    voice: str = "Vivian"
    language: str = "Auto"
    response_format: str = "wav"
    apikey: Optional[str] = None


class TTSBatchItem(BaseModel):
    id: str
    variant: str = "custom"
    text: str = ""
    language: str = "Auto"
    speaker: Optional[str] = None
    instruct: Optional[str] = None
    voice_id: Optional[str] = None
    ref_audio: Optional[str] = None
    ref_text: Optional[str] = None
    x_vector_only_mode: bool = False


class TTSBatchReq(BaseModel):
    items: List[TTSBatchItem]
    max_batch_tokens: int = 12000
    max_batch_items: int = 3
    apikey: Optional[str] = None


class TTSDesignReq(BaseModel):
    model: str = "qwen3-tts"     # qwen3-tts 走本地服务，其余走网关
    description: str = ""
    sample_text: str = ""
    name: str = ""
    language: str = "Chinese"
    apikey: Optional[str] = None


@app.get("/api/tts/status")
def api_tts_status():
    with _cond:
        loaded = _state.get("loaded") or _state.get("comfy_loaded")
    workers = []
    states = []
    total_active = 0
    total_pending = 0
    models = {}
    adapter = None
    error = None
    for w in TTS_WORKERS:
        r = _tts_json("/api/status", timeout=3, port=w["port"]) or {}
        st = _tts_worker(w["port"]).get("state", "stopped")
        if r:
            st = r.get("state") or st
            total_active += int(r.get("active", 0) or 0)
            total_pending += int(r.get("pending", 0) or 0)
            if not models:
                models = r.get("models", {}) or {}
            if r.get("adapter"):
                adapter = r["adapter"]
            error = error or r.get("error")
        states.append(st)
        workers.append({"port": w["port"], "gpu": w["gpu"], "state": st,
                        "active": int(r.get("active", 0) or 0),
                        "pending": int(r.get("pending", 0) or 0),
                        "models": r.get("models", {}) or {},
                        "adapter": r.get("adapter"),
                        "error": r.get("error")})
    if any(s == "error" for s in states):
        state = "error"
    elif any(s == "loading" for s in states):
        state = "loading"
    elif states and all(s == "ready" for s in states):
        state = "ready"
    elif any(s == "stopped" for s in states):
        state = "stopped"
    else:
        state = _tts.get("state", "stopped")
    if _tts.get("state") in ("loading", "error"):
        state = _tts["state"]
    active = total_active if state == "ready" else int(_tts.get("active", 0) or 0)
    pending = total_pending if state == "ready" else int(_tts.get("pending", 0) or 0)
    return {"loaded": state == "ready", "state": state,
            "active": active, "pending": pending,
            "models": models, "workers": workers, "adapter": adapter,
            "error": error or _tts.get("error"),
            "image": {"loaded": loaded, "busy": _image_busy()}}


@app.post("/api/tts/load")
def api_tts_load(request: Request, apikey: Optional[str] = None):
    if not _tts_authed(apikey, request):
        raise HTTPException(401, "需要登录或 API Key")
    tok = _tts_lease_acquire(int(_settings.get("queue_timeout") or 600))
    if not tok:
        raise HTTPException(503, "TTS 等待 GPU 租约超时")
    try:
        ok = _tts_begin_request(timeout=600)
        if ok:
            _tts_end_request()
        if not ok:
            raise HTTPException(503, _tts.get("error") or "TTS 启动失败")
        return {"ok": True, "state": _tts["state"]}
    finally:
        _tts_lease_put(tok)


@app.post("/api/tts/unload")
def api_tts_unload(request: Request, apikey: Optional[str] = None):
    if not _tts_authed(apikey, request):
        raise HTTPException(401, "需要登录或 API Key")
    _tts_stop()
    return {"ok": True, "state": _tts["state"]}


@app.get("/api/tts/voices")
def api_tts_voices():
    code, body, _ = _tts_call("GET", "/api/voices", timeout=10,
                              port=TTS_WORKERS[0]["port"])
    if code != 200:
        raise HTTPException(code if code >= 400 else 503, _tts_detail(body))
    return JSONResponse(json.loads(body))


def _tts_audio_response(body):
    return Response(content=body, media_type="audio/wav",
                    headers={"Content-Disposition": 'attachment; filename="tts.wav"'})


# ---- TTS 域租约（node 角色，经中心 /api/cluster/lease/*） ----
_TTS_LEASE = {"id": "", "epoch": 0, "expires": 0.0, "users": 0,
              "acquiring": False, "releasing": False, "release_token": ""}
_TTS_LEASE_LOCK = threading.Lock()
_TTS_LEASE_CV = threading.Condition(_TTS_LEASE_LOCK)
_TTS_LEASE_THREAD = {"t": None}


class _LeaseNoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def _node_center_creds():
    """node 角色：从 env 或 /etc/imagehub/agent.env 取中心地址与 Agent 令牌。"""
    center = os.environ.get("IMAGEHUB_AGENT_CENTER", "").strip().rstrip("/")
    token = os.environ.get("IMAGEHUB_AGENT_TOKEN", "").strip()
    if center and token:
        return center, token
    try:
        d = {}
        with open("/etc/imagehub/agent.env", encoding="utf-8") as f:
            for line in f:
                if "=" in line:
                    k, v = line.strip().split("=", 1)
                    d[k] = v
        return (d.get("IMAGEHUB_AGENT_CENTER", "").rstrip("/"),
                d.get("IMAGEHUB_AGENT_TOKEN", ""))
    except Exception:
        return "", ""


def _center_lease_post(path, body, timeout=30):
    center, token = _node_center_creds()
    if not center.startswith("https://"):
        raise ValueError("中心必须是 HTTPS")
    ctx = ssl.create_default_context(
        cafile=os.environ.get("IMAGEHUB_AGENT_CA",
                              "/etc/imagehub/agent-ca.crt"))
    opener = urllib.request.build_opener(
        _LeaseNoRedirect, urllib.request.HTTPSHandler(context=ctx))
    req = urllib.request.Request(
        center + path, data=json.dumps(body).encode(), method="POST",
        headers={"X-Agent-Token": token, "Content-Type": "application/json"})
    with opener.open(req, timeout=timeout) as r:
        return json.loads(r.read(1024 * 1024).decode())


# ---- 中心配置下拉（node pull） ----
CLUSTER_CONFIG_PULL = os.environ.get("CLUSTER_CONFIG_PULL", "0").strip().lower() \
    in ("1", "true", "yes", "on")
try:
    CLUSTER_CONFIG_TTL_S = max(10, min(3600, int(
        os.environ.get("CLUSTER_CONFIG_TTL_S", "60"))))
except (TypeError, ValueError):
    CLUSTER_CONFIG_TTL_S = 60
CLUSTER_CONFIG_CACHE = os.path.join(RUN_DIR, "cluster-config.json")

_CLUSTER_CFG = {"epoch": "", "revision": 0, "applied_at": 0.0,
                "last_try": 0.0, "last_error": "", "pending_restart": [],
                "retry_pending": False, "loaded": False}
_CLUSTER_CFG_LOCK = threading.RLock()


def _cluster_cfg_cache_load():
    try:
        with open(CLUSTER_CONFIG_CACHE, encoding="utf-8") as f:
            d = json.load(f)
        ap = d.get("applied") if isinstance(d, dict) else None
        if isinstance(ap, dict):
            with _CLUSTER_CFG_LOCK:
                _CLUSTER_CFG["epoch"] = str(ap.get("epoch") or "")
                _CLUSTER_CFG["revision"] = int(ap.get("revision") or 0)
                _CLUSTER_CFG["applied_at"] = float(ap.get("applied_at") or 0)
                _CLUSTER_CFG["pending_restart"] = list(
                    ap.get("pending_restart") or [])
                _CLUSTER_CFG["loaded"] = True
    except OSError:
        pass
    except Exception as e:
        logger.warning(f"读取 cluster-config 缓存失败：{e}")


def _cluster_cfg_cache_save(snapshot):
    try:
        with _CLUSTER_CFG_LOCK:
            data = {"applied": {
                "epoch": _CLUSTER_CFG["epoch"],
                "revision": _CLUSTER_CFG["revision"],
                "applied_at": _CLUSTER_CFG["applied_at"],
                "pending_restart": list(_CLUSTER_CFG["pending_restart"]),
            }, "snapshot": snapshot}
        tmp = (f"{CLUSTER_CONFIG_CACHE}.{os.getpid()}."
               f"{threading.get_ident()}.{uuid.uuid4().hex[:8]}.tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, CLUSTER_CONFIG_CACHE)
    except Exception as e:
        logger.warning(f"写 cluster-config 缓存失败：{e}")


def _cluster_cfg_allowed_gpus():
    try:
        local = sorted({int(g) for g in _gpu_indices()})
    except Exception:
        local = []
    if not local:
        raise ValueError("本机探测不到可用 GPU")
    return local


def _cluster_cfg_validate(domains):
    """校验中心下发的域表（节点独立校验，非法整域拒绝）。"""
    if not isinstance(domains, dict):
        raise ValueError("domains 需为对象")
    out = {}
    allowed = None
    for k, v in domains.items():
        if k in ("OCR", "PADDLEOCR"):
            if not isinstance(v, dict):
                raise ValueError(f"{k}: 域配置需为对象")
            item = {"enabled": bool(v.get("enabled", True))}
            if "api_store" in v:
                item["api_store"] = bool(v.get("api_store"))
            if "timeout_s" in v:
                try:
                    tv = int(v.get("timeout_s") or 0)
                except (TypeError, ValueError):
                    raise ValueError("timeout_s 需为 0~14400")
                if not 0 <= tv <= 14400:
                    raise ValueError("timeout_s 需为 0~14400")
                item["timeout_s"] = tv
            out[k] = item
            continue
        if k not in _CLUSTER_MODEL_DOMAINS:
            raise ValueError(f"未知域 {k}")
        if not isinstance(v, dict):
            raise ValueError(f"{k}: 域配置需为对象")
        models = v.get("models") or {}
        if not isinstance(models, dict):
            raise ValueError(f"{k}: models 需为对象")
        if allowed is None:
            allowed = _cluster_cfg_allowed_gpus()
        for m in models:
            if m not in _CLUSTER_MODEL_DOMAINS[k]:
                raise ValueError(f"{k}: 不支持的模型 {m}")
        fb = str(v.get("fallback") or "").strip()
        if fb:
            if k == "VID" or fb not in _CLUSTER_MODEL_DOMAINS[k]:
                raise ValueError(f"{k}: 兜底模型 {fb} 不合法")
        try:
            if k in ("IMG", "VID"):
                clean = _clean_img_models(models, allowed_gpus=allowed)
                for m, cfg in models.items():
                    if (cfg or {}).get("gpus") and m not in clean:
                        raise ValueError(f"{k}.{m}: GPU 不在受管范围")
                out[k] = {"enabled": bool(v.get("enabled", True)),
                          "models": clean, "fallback": fb}
            elif k == "TTS":
                clean = _clean_tts_models(models, allowed_gpus=allowed,
                                          base={})
                for m, cfg in models.items():
                    if ((cfg or {}).get("gpus")
                            and not (clean.get(m) or {}).get("gpus")):
                        raise ValueError(f"TTS.{m}: GPU 不在受管范围")
                tw = v.get("tts_gpu_workers")
                if not isinstance(tw, dict):
                    raise ValueError("TTS: 缺少 tts_gpu_workers")
                tw = _clean_tts_gpu_workers(tw, allowed_gpus=allowed)
                out[k] = {"enabled": bool(v.get("enabled", True)),
                          "models": clean, "tts_gpu_workers": tw,
                          "fallback": fb}
            else:
                clean = _clean_asr_models(models, allowed_gpus=allowed,
                                          base={})
                for m, cfg in models.items():
                    if ((cfg or {}).get("gpus")
                            and not (clean.get(m) or {}).get("gpus")):
                        raise ValueError(f"ASR.{m}: GPU 不在受管范围")
                out[k] = {"enabled": bool(v.get("enabled", True)),
                          "models": clean, "fallback": fb}
        except HTTPException as e:
            raise ValueError(str(e.detail))
    for k, item in out.items():
        if "api_store" in domains[k]:
            item["api_store"] = bool(domains[k].get("api_store"))
        if k == "IMG" and isinstance(domains[k].get("model_enabled"), dict):
            item["model_enabled"] = {
                mm: bool(mv) for mm, mv in domains[k]["model_enabled"].items()
                if mm in _MODEL_ENABLED_KEYS}
        if "retention_days" in domains[k]:
            try:
                rd = int(domains[k].get("retention_days") or 0)
            except (TypeError, ValueError):
                raise ValueError("retention_days 需为 0~365")
            if not 0 <= rd <= 365:
                raise ValueError("retention_days 需为 0~365")
            item["retention_days"] = rd
        if "timeout_s" in domains[k]:
            try:
                tv = int(domains[k].get("timeout_s") or 0)
            except (TypeError, ValueError):
                raise ValueError("timeout_s 需为 0~14400")
            if not 0 <= tv <= 14400:
                raise ValueError("timeout_s 需为 0~14400")
            item["timeout_s"] = tv
        if k == "VID" and "video_timeout_s" in domains[k]:
            try:
                vt = int(domains[k].get("video_timeout_s") or 0)
            except (TypeError, ValueError):
                raise ValueError("video_timeout_s 需为 0~14400")
            if not 0 <= vt <= 14400:
                raise ValueError("video_timeout_s 需为 0~14400")
            item["video_timeout_s"] = vt
    return out


def _cluster_cfg_apply(data):
    """应用一份中心快照；返回 applied/unchanged/error 文本。"""
    epoch = str(data.get("epoch") or "")[:64]
    try:
        rev = max(0, int(data.get("revision") or 0))
    except (TypeError, ValueError):
        raise ValueError("revision 非法")
    domains = data.get("domains") or {}
    with _CLUSTER_CFG_LOCK:
        if (_CLUSTER_CFG["epoch"] == epoch
                and rev <= _CLUSTER_CFG["revision"]
                and not _CLUSTER_CFG.get("retry_pending")):
            return "unchanged"
    cleaned = _cluster_cfg_validate(domains)
    changed = []
    pending = []
    # pull 专用回滚点：只在真正应用前保存，避免被日常保存覆盖
    try:
        if os.path.exists(SETTINGS_FILE):
            shutil.copy2(SETTINGS_FILE, SETTINGS_FILE + ".pullprev")
    except OSError:
        pass
    with _SETTINGS_LOCK:
        old = {k: _settings.get(k) for k in
               ("img_models", "tts_models", "tts_gpu_workers", "asr_models",
                "img_fallback", "tts_fallback", "asr_fallback", "api_store",
                "video_timeout_s", "domain_timeouts",
                "domain_retention_days", "video_ttl_days", "model_enabled",
                "tts_enabled", "local_domains")}
        try:
            if "IMG" in cleaned or "VID" in cleaned:
                img = dict(_settings.get("img_models") or {})
                if "IMG" in cleaned:
                    for m in [x for x in img if x not in ("h3v", "h3ray")]:
                        img.pop(m, None)
                    img.update(cleaned["IMG"]["models"])
                if "VID" in cleaned:
                    for m in ("h3v", "h3ray"):
                        img.pop(m, None)
                    img.update(cleaned["VID"]["models"])
                _settings["img_models"] = img
                changed.append("IMG")
            if "TTS" in cleaned:
                _settings["tts_enabled"] = bool(
                    cleaned["TTS"].get("enabled", True))
                # 节点本地字段（如 lora_reserve_base）中心不感知，按模型保留
                new_tts = dict(cleaned["TTS"]["models"])
                old_tts = _settings.get("tts_models") or {}
                for m, cfg in new_tts.items():
                    lr = (old_tts.get(m) or {}).get("lora_reserve_base")
                    if lr is not None and isinstance(cfg, dict):
                        cfg.setdefault("lora_reserve_base", lr)
                _settings["tts_models"] = new_tts
                _settings["tts_gpu_workers"] = cleaned["TTS"]["tts_gpu_workers"]
                changed.append("TTS")
            if "ASR" in cleaned:
                # models:{} = 清空覆盖，回到节点默认（空），不是“全部禁用”
                _settings["asr_models"] = (cleaned["ASR"]["models"]
                                           if cleaned["ASR"]["models"] else {})
                changed.append("ASR")
            for dom, key in (("IMG", "img_fallback"),
                             ("TTS", "tts_fallback"),
                             ("ASR", "asr_fallback")):
                if dom in cleaned and "fallback" in cleaned[dom]:
                    fb = cleaned[dom]["fallback"]
                    if _settings.get(key) != fb:
                        _settings[key] = fb
            store = dict(_settings.get("api_store") or {})
            for dom, kind in (("IMG", "image"), ("VID", "video"),
                              ("TTS", "voice"), ("ASR", "asr"),
                              ("OCR", "ocr"), ("PADDLEOCR", "paddleocr")):
                if dom in cleaned and "api_store" in cleaned[dom]:
                    store[kind] = bool(cleaned[dom]["api_store"])
            if store != (_settings.get("api_store") or {}):
                _settings["api_store"] = store
            ld = dict(_settings.get("local_domains") or {})
            for dom, item in cleaned.items():
                if "enabled" in item:
                    ld[dom] = bool(item["enabled"])
            if ld != (_settings.get("local_domains") or {}):
                _settings["local_domains"] = ld
            if "IMG" in cleaned and "model_enabled" in cleaned["IMG"]:
                me = dict(_settings.get("model_enabled") or {})
                me.update(cleaned["IMG"]["model_enabled"])
                _settings["model_enabled"] = me
            rets = dict(_settings.get("domain_retention_days") or {})
            for dom, item in cleaned.items():
                if "retention_days" in item:
                    rets[dom] = int(item["retention_days"])
            if rets != (_settings.get("domain_retention_days") or {}):
                _settings["domain_retention_days"] = rets
            if "VID" in cleaned and "retention_days" in cleaned["VID"]:
                _settings["video_ttl_days"] = int(
                    cleaned["VID"]["retention_days"])
            if "VID" in cleaned and "video_timeout_s" in cleaned["VID"]:
                _settings["video_timeout_s"] = int(
                    cleaned["VID"]["video_timeout_s"])
            tos = dict(_settings.get("domain_timeouts") or {})
            for dom, item in cleaned.items():
                if "timeout_s" in item:
                    tos[dom] = int(item["timeout_s"])
            if tos != (_settings.get("domain_timeouts") or {}):
                _settings["domain_timeouts"] = tos
            if not _save_settings():
                raise RuntimeError("写 settings.json 失败")
        except Exception:
            for k, v in old.items():
                _settings[k] = v
            raise
    last_error = ""
    if "TTS" in changed:
        try:
            _apply_tts_worker_specs(
                _tts_worker_specs(_settings["tts_gpu_workers"]))
        except Exception as e:
            # 忙时 409：保留 pending，下个 TTL 重试
            last_error = str(getattr(e, "detail", e))[:200]
            pending.append("TTS")
    if "IMG" in changed:
        pending.append("IMG/VID")
    if "ASR" in changed:
        pending.append("ASR")
    with _CLUSTER_CFG_LOCK:
        _CLUSTER_CFG.update({
            "epoch": epoch, "revision": rev, "applied_at": time.time(),
            "last_error": last_error, "pending_restart": pending,
            "retry_pending": bool(last_error), "loaded": True})
    _cluster_cfg_cache_save(data)
    logger.info(f"应用中心配置 epoch={epoch or '-'} revision={rev} "
                f"changed={','.join(changed) or '-'} "
                f"pending={','.join(pending) or '-'}")
    return "applied" if changed else "unchanged"


def _center_get_json(path, timeout=3):
    center, token = _node_center_creds()
    if not center.startswith("https://"):
        raise ValueError("中心必须是 HTTPS")
    if not token:
        raise ValueError("缺少 Agent 令牌")
    ctx = ssl.create_default_context(
        cafile=os.environ.get("IMAGEHUB_AGENT_CA",
                              "/etc/imagehub/agent-ca.crt"))
    opener = urllib.request.build_opener(
        _LeaseNoRedirect, urllib.request.HTTPSHandler(context=ctx))
    req = urllib.request.Request(
        center + path, method="GET", headers={"X-Agent-Token": token})
    with opener.open(req, timeout=timeout) as r:
        raw = r.read(256 * 1024 + 1)
    if len(raw) > 256 * 1024:
        raise ValueError("配置响应过大")
    d = json.loads(raw.decode())
    if not isinstance(d, dict):
        raise ValueError("配置响应非对象")
    return d


def _cluster_config_refresh(force=False):
    """拉取并应用中心配置；任何异常只记录，不影响业务。"""
    if APP_ROLE != "node" or not CLUSTER_CONFIG_PULL:
        return
    now = time.time()
    with _CLUSTER_CFG_LOCK:
        if not force and now - _CLUSTER_CFG["last_try"] < CLUSTER_CONFIG_TTL_S:
            return
        _CLUSTER_CFG["last_try"] = now
    try:
        with _CLUSTER_CFG_LOCK:
            if not _CLUSTER_CFG["loaded"]:
                _CLUSTER_CFG["loaded"] = True
                _cluster_cfg_cache_load()
        d = _center_get_json("/api/cluster/config", timeout=3)
        if not d.get("ok"):
            raise ValueError("中心返回失败")
        _cluster_cfg_apply(d)
    except urllib.error.HTTPError as e:
        msg = f"HTTP {e.code}"
        with _CLUSTER_CFG_LOCK:
            _CLUSTER_CFG["last_error"] = msg
            if e.code in (401, 403):
                # 令牌问题退避到约 10 分钟，避免每 TTL 打无效请求
                _CLUSTER_CFG["last_try"] = now + max(
                    0, 600 - CLUSTER_CONFIG_TTL_S)
        logger.warning(f"拉取中心配置失败：{msg}")
    except Exception as e:
        with _CLUSTER_CFG_LOCK:
            _CLUSTER_CFG["last_error"] = str(e)[:200]
        logger.warning(f"拉取中心配置失败：{e}")


def _cluster_config_loop():
    _cluster_cfg_cache_load()
    while True:
        try:
            _cluster_config_refresh(force=True)
        except Exception:
            pass
        time.sleep(CLUSTER_CONFIG_TTL_S)


_EFFECTIVE_CFG_KEYS = ("img_models", "tts_models", "tts_gpu_workers",
                       "asr_models", "img_fallback", "tts_fallback",
                       "asr_fallback", "api_store", "video_timeout_s",
                       "domain_timeouts", "domain_retention_days",
                       "video_ttl_days", "model_enabled", "tts_enabled")


def _effective_cfg_snapshot():
    """当前生效的调度配置；只暴露调度字段，不含 servers/token 等敏感信息。"""
    with _SETTINGS_LOCK:
        out = {}
        for k in _EFFECTIVE_CFG_KEYS:
            if k.endswith("_fallback"):
                default = ""
            elif k == "video_timeout_s":
                default = 0
            else:
                default = {}
            v = _settings.get(k, default)
            if v is None:
                v = default
            out[k] = copy.deepcopy(v)
        return out


def _cluster_cfg_applied_snapshot():
    with _CLUSTER_CFG_LOCK:
        return {"epoch": _CLUSTER_CFG["epoch"],
                "revision": _CLUSTER_CFG["revision"],
                "applied_at": _CLUSTER_CFG["applied_at"],
                "pending_restart": list(_CLUSTER_CFG["pending_restart"]),
                "last_error": _CLUSTER_CFG["last_error"]}


@app.get("/api/config/status")
def api_config_status(request: Request):
    """节点回报的配置应用状态（节点侧由 node gate 鉴权；中心/单机需管理员）。"""
    if APP_ROLE != "node":
        _require_admin(request)
    effective = _effective_cfg_snapshot()
    with _CLUSTER_CFG_LOCK:
        return {"ok": True,
                "pull_enabled": bool(CLUSTER_CONFIG_PULL),
                "epoch": _CLUSTER_CFG["epoch"],
                "revision": _CLUSTER_CFG["revision"],
                "applied_at": _CLUSTER_CFG["applied_at"],
                "pending_restart": list(_CLUSTER_CFG["pending_restart"]),
                "last_error": _CLUSTER_CFG["last_error"],
                "effective": effective}


def _tts_lease_keepalive():
    while True:
        time.sleep(600)
        with _TTS_LEASE_CV:
            lid, epoch = _TTS_LEASE["id"], _TTS_LEASE["epoch"]
            releasing = _TTS_LEASE.get("releasing")
        if not lid:
            return
        if releasing:
            continue
        try:
            d = _center_lease_post("/api/cluster/lease/renew",
                                   {"lease_id": lid, "epoch": epoch,
                                    "domain": "TTS", "ttl_s": 1800},
                                   timeout=15)
        except urllib.error.HTTPError as e:
            if 400 <= e.code < 500:
                logger.warning(f"TTS 租约被中心撤销（HTTP {e.code}），停止 TTS")
                with _TTS_LEASE_CV:
                    if _TTS_LEASE["id"] == lid:
                        _TTS_LEASE.update(id="", epoch=0, expires=0.0,
                                          users=0, releasing=False,
                                          release_token="")
                        _TTS_LEASE_THREAD["t"] = None
                        _TTS_LEASE_CV.notify_all()
                try:
                    _tts_stop()
                except Exception:
                    pass
                return
            continue
        except Exception:
            continue
        with _TTS_LEASE_CV:
            if _TTS_LEASE["id"] == lid:
                _TTS_LEASE["expires"] = float(
                    d.get("expires_at") or time.time() + 1800)


def _tts_lease_token():
    lid, epoch = _TTS_LEASE["id"], _TTS_LEASE["epoch"]
    return f"{lid}:{epoch}" if lid else ""


def _tts_lease_start_renewer_locked():
    t = _TTS_LEASE_THREAD["t"]
    if t is None or not t.is_alive():
        t = threading.Thread(target=_tts_lease_keepalive, daemon=True,
                             name="tts-lease-renew")
        _TTS_LEASE_THREAD["t"] = t
        t.start()


def _tts_lease_acquire(wait_s=600):
    """TTS 请求前拿 (本机, TTS) 租约；成功返回租约 token（id:epoch）。"""
    if APP_ROLE != "node":
        return "local"
    center, token = _node_center_creds()
    if not center or not token:
        logger.error("TTS 租约：节点缺少中心地址/Agent 令牌，拒绝 TTS")
        return ""
    wait = max(30, min(int(wait_s), 600))
    deadline = time.time() + wait + 30
    while True:
        with _TTS_LEASE_CV:
            while True:
                if _TTS_LEASE.get("releasing") or _TTS_LEASE.get("acquiring"):
                    left = deadline - time.time()
                    if left <= 0:
                        return ""
                    _TTS_LEASE_CV.wait(min(1.0, left))
                    continue
                if _TTS_LEASE["id"] and time.time() < _TTS_LEASE["expires"]:
                    _TTS_LEASE["users"] = int(
                        _TTS_LEASE.get("users") or 0) + 1
                    _tts_lease_start_renewer_locked()
                    return _tts_lease_token()
                _TTS_LEASE["acquiring"] = True
                break
        gpus = sorted({int(w.get("gpu") or 0) for w in TTS_WORKERS}) or [0]
        workers = max(1, len(TTS_WORKERS))
        ok = False
        d = {}
        try:
            d = _center_lease_post(
                "/api/cluster/lease/acquire",
                {"domain": "TTS", "gpus": gpus, "workers": workers,
                 "ttl_s": 1800, "wait_s": wait},
                timeout=wait + 30)
            ok = bool(d.get("lease_id"))
        except urllib.error.HTTPError as e:
            logger.warning(f"TTS 租约申请失败: HTTP {e.code}")
        except Exception as e:
            logger.warning(f"TTS 租约申请失败: {str(e)[:160]}")
        token = ""
        rel_token = ""
        with _TTS_LEASE_CV:
            _TTS_LEASE["acquiring"] = False
            if ok and not _TTS_LEASE.get("releasing"):
                _TTS_LEASE.update(id=str(d.get("lease_id") or ""),
                                  epoch=int(d.get("epoch") or 0),
                                  expires=float(d.get("expires_at") or
                                                time.time() + 1800),
                                  users=1)
                _tts_lease_start_renewer_locked()
                token = _tts_lease_token()
            else:
                ok = False   # 释放进行中：不安装刚拿到的租约，退回并重试
                rel_token = str(_TTS_LEASE.get("release_token") or "")
            _TTS_LEASE_CV.notify_all()
        if token:
            return token
        granted = f"{d.get('lease_id')}:{int(d.get('epoch') or 0)}"
        if not ok and d.get("lease_id") and granted != rel_token:
            try:
                _center_lease_post(
                    "/api/cluster/lease/release",
                    {"lease_id": str(d.get("lease_id") or ""),
                     "epoch": int(d.get("epoch") or 0),
                     "domain": "TTS"}, timeout=15)
            except Exception as e:
                logger.warning(f"TTS 回退刚授予的租约失败: {str(e)[:160]}")
        if time.time() >= deadline:
            return ""
        time.sleep(1)


def _tts_lease_put(token):
    """请求结束：只有 token 仍匹配当前租约才减引用；归零时停 worker 并释放。"""
    if APP_ROLE != "node" or not token or token == "local":
        return
    try:
        lid, ep = token.rsplit(":", 1)
        ep = int(ep)
    except (ValueError, AttributeError):
        return
    with _TTS_LEASE_CV:
        if _TTS_LEASE["id"] != lid or int(_TTS_LEASE["epoch"]) != ep:
            return
        if _TTS_LEASE.get("releasing"):
            return
        _TTS_LEASE["users"] = max(0, int(_TTS_LEASE.get("users") or 0) - 1)
        if _TTS_LEASE["users"] > 0:
            return
        _TTS_LEASE["releasing"] = True
        _TTS_LEASE["release_token"] = f"{lid}:{ep}"
        _TTS_LEASE_CV.notify_all()
    try:
        _tts_stop()
    except Exception:
        pass
    try:
        _center_lease_post("/api/cluster/lease/release",
                           {"lease_id": lid, "epoch": ep,
                            "domain": "TTS"}, timeout=15)
    except Exception as e:
        logger.warning(f"TTS 租约释放失败（等 TTL 回收）: {str(e)[:160]}")
    with _TTS_LEASE_CV:
        # 只有本次释放仍是 releasing 的持有者才收尾；过期释放不能清掉新释放的保护
        if _TTS_LEASE.get("release_token") == f"{lid}:{ep}":
            if (_TTS_LEASE["id"] == lid
                    and int(_TTS_LEASE["epoch"]) == ep):
                _TTS_LEASE.update(id="", epoch=0, expires=0.0, users=0)
            _TTS_LEASE["releasing"] = False
            _TTS_LEASE["release_token"] = ""
        _TTS_LEASE_CV.notify_all()


def _tts_generation(call, weight=1):
    """TTS 生成统一入口：pending 只统计“还在等待”的请求。"""
    with _cond:
        _tts["pending"] += 1
    waiting = True
    try:
        with _admit("tts", weight):
            tok = _tts_lease_acquire(
                int(_settings.get("queue_timeout") or 600))
            if not tok:
                raise HTTPException(503, "TTS 等待 GPU 租约超时")
            try:
                if not _tts_begin_request(timeout=600):
                    raise HTTPException(503, _tts.get("error") or "TTS 资源繁忙，请稍后重试")
                waiting = False
                with _cond:
                    _tts["pending"] = max(0, _tts["pending"] - 1)
                try:
                    return call()
                finally:
                    _tts_end_request()
            finally:
                _tts_lease_put(tok)
    finally:
        if waiting:
            with _cond:
                _tts["pending"] = max(0, _tts["pending"] - 1)


def _validate_tts_speak(variant, text, language, speaker, instruct):
    """BFF 侧先校验，避免非法请求触发停图像 + 加载 TTS 的 30~120s 切换。"""
    if variant not in ("custom", "design"):
        raise HTTPException(400, "variant 必须是 custom 或 design")
    if not (text or "").strip():
        raise HTTPException(400, "text 不能为空")
    if len(text) > 2000:
        raise HTTPException(400, "text 不能超过 2000 字")
    if not (language or "").strip():
        raise HTTPException(400, "language 不能为空")
    if variant == "custom" and not (speaker or "").strip():
        raise HTTPException(400, "custom 需要 speaker")
    if variant == "design" and not (instruct or "").strip():
        raise HTTPException(400, "design 需要 instruct")


# ==================== Clone 音色库（voice_id 复用） ====================
_VOICE_ID_RE = re.compile(r"^v_[A-Za-z0-9]{8,32}$")


def _voice_paths(voice_id):
    if not _VOICE_ID_RE.fullmatch(voice_id or ""):
        return None, None
    base = os.path.join(TTS_VOICES_DIR, voice_id)
    return base + ".wav", base + ".json"


def _load_voice(voice_id):
    wav, meta = _voice_paths(voice_id)
    if not wav or not os.path.isfile(wav) or not os.path.isfile(meta):
        return None
    try:
        with open(meta, encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        return None
    data["id"] = voice_id
    data["ref_audio"] = wav
    return data


def _list_voices():
    out = []
    try:
        names = sorted(os.listdir(TTS_VOICES_DIR))
    except OSError:
        return out
    for name in names:
        if not name.endswith(".json"):
            continue
        vid = name[:-5]
        data = _load_voice(vid)
        if data:
            data.pop("ref_audio", None)
            out.append(data)
    return out


def _save_voice(wav_path, ref_text, name="", description="",
                x_vector_only_mode=False):
    """把已转好的 24k 单声道 WAV 注册为可复用音色。"""
    voice_id = "v_" + uuid.uuid4().hex[:16]
    dst_wav, dst_meta = _voice_paths(voice_id)
    os.makedirs(TTS_VOICES_DIR, exist_ok=True)
    try:
        os.replace(wav_path, dst_wav)
    except OSError:
        # /tmp 与输出目录可能不在同一文件系统，跨设备时用 move 兜底
        import shutil
        shutil.move(wav_path, dst_wav)
    try:
        with wave.open(dst_wav, "rb") as w:
            duration = round(w.getnframes() / float(w.getframerate()), 2)
    except Exception:
        duration = 0.0
    meta = {"id": voice_id, "name": name or voice_id,
            "ref_text": ref_text or "", "file": os.path.basename(dst_wav),
            "duration": duration, "created": time.time(),
            "x_vector_only_mode": bool(x_vector_only_mode),
            "description": description or ""}
    with open(dst_meta, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    return meta


def _convert_ref_to_wav(src, dst):
    """把上传的参考音频转成 24k 单声道 WAV，限制 60 秒。"""
    cmd = ["ffmpeg", "-nostdin", "-y", "-loglevel", "error",
           "-protocol_whitelist", "file", "-i", src,
           "-t", "60", "-ac", "1", "-ar", "24000", "-f", "wav", dst]
    try:
        subprocess.run(cmd, check=True, capture_output=True, timeout=180)
    except (subprocess.CalledProcessError, FileNotFoundError,
            subprocess.TimeoutExpired):
        raise HTTPException(400, "无法解析参考音频")
    try:
        with wave.open(dst, "rb") as w:
            duration = w.getnframes() / float(w.getframerate())
    except Exception:
        raise HTTPException(400, "参考音频转换失败")
    if duration <= 0 or duration > 60:
        raise HTTPException(400, "参考音频时长需在 60 秒以内")
    return duration


# ==================== 批量合成（2 个 worker 动态分 batch） ====================
def _batch_item_dict(item):
    if hasattr(item, "model_dump"):
        return item.model_dump()
    return item.dict()


def _estimate_tts_tokens(text):
    """保守估算单条需要的 max_new_tokens；12Hz 约 2.5–3 帧/字。"""
    return min(8000, max(256, int(len(text or "") * 3) + 256))


def _resolve_batch_items(items):
    out = []
    voice_root = os.path.realpath(TTS_VOICES_DIR) + os.sep
    for it in items:
        if it.variant == "clone" and it.voice_id:
            voice = _load_voice(it.voice_id)
            if not voice:
                raise HTTPException(400, f"{it.id}: voice_id 不存在")
            it.ref_audio = voice["ref_audio"]
            it.ref_text = voice.get("ref_text", "")
            it.x_vector_only_mode = bool(voice.get("x_vector_only_mode"))
        if it.variant == "clone":
            if not (it.ref_audio or "").strip():
                raise HTTPException(400, f"{it.id}: clone 需要 voice_id 或 ref_audio")
            real = os.path.realpath(it.ref_audio)
            if not real.startswith(voice_root) or not os.path.isfile(real):
                raise HTTPException(400, f"{it.id}: ref_audio 不在音色库目录")
        out.append(it)
    return out


def _pack_batch_groups(items, max_tokens, max_items):
    """按 variant/speaker/voice 分组，再按 token 预算和条数打包。"""
    groups = {}
    for it in items:
        if it.variant == "design":
            key = ("design", it.id)
        elif it.variant == "clone":
            key = ("clone", os.path.realpath(it.ref_audio or ""),
                   it.ref_text or "", bool(it.x_vector_only_mode))
        else:
            key = ("custom", it.speaker or "", it.language or "Auto")
        groups.setdefault(key, []).append(it)
    batches = []
    for key, group in groups.items():
        if key[0] == "design":
            for it in group:
                batches.append([it])
            continue
        cur, cur_tokens = [], 0
        for it in group:
            tokens = _estimate_tts_tokens(it.text)
            if cur and (len(cur) >= max_items
                        or cur_tokens + tokens > max_tokens):
                batches.append(cur)
                cur, cur_tokens = [], 0
            cur.append(it)
            cur_tokens += tokens
        if cur:
            batches.append(cur)
    return batches


def _run_tts_batch(req):
    if not req.items:
        raise HTTPException(400, "items 不能为空")
    if len(req.items) > 200:
        raise HTTPException(400, "items 不能超过 200 条")
    ids = set()
    for it in req.items:
        if not (it.id or "").strip() or it.id in ids:
            raise HTTPException(400, "item id 不能为空或重复")
        ids.add(it.id)
        if it.variant not in ("custom", "clone", "design"):
            raise HTTPException(400, f"{it.id}: 未知 variant")
        if not (it.text or "").strip():
            raise HTTPException(400, f"{it.id}: text 不能为空")
        if len(it.text) > 8000:
            raise HTTPException(400, f"{it.id}: text 不能超过 8000 字")
        if not (it.language or "").strip():
            raise HTTPException(400, f"{it.id}: language 不能为空")
        if it.variant == "custom" and not (it.speaker or "").strip():
            raise HTTPException(400, f"{it.id}: custom 需要 speaker")
        if it.variant == "design" and not (it.instruct or "").strip():
            raise HTTPException(400, f"{it.id}: design 需要 instruct")
    req.items = _resolve_batch_items(req.items)
    max_tokens = max(512, min(30000, int(req.max_batch_tokens)))
    max_items = max(1, min(16, int(req.max_batch_items)))
    batches = _pack_batch_groups(req.items, max_tokens, max_items)

    if not _tts_begin_request(timeout=600):
        raise HTTPException(503, _tts.get("error") or "TTS 资源繁忙，请稍后重试")
    try:
        job_id = uuid.uuid4().hex
        job_dir = os.path.join(TTS_BATCH_ROOT, job_id)
        os.makedirs(job_dir, exist_ok=True)
        q = queue.Queue()
        for batch in batches:
            q.put((batch, max(_estimate_tts_tokens(it.text) for it in batch)))
        results = []
        results_lock = threading.Lock()
        errors = []

        def _lane(port):
            while True:
                try:
                    batch, max_new = q.get_nowait()
                except queue.Empty:
                    return
                body = {"job_id": job_id,
                        "items": [_batch_item_dict(it) for it in batch],
                        "max_new_tokens": max_new}
                code, resp, _ = _tts_call(
                    "POST", "/api/tts/batch", body=body, timeout=7200,
                    port=port)
                if code == 200:
                    try:
                        data = json.loads(resp)
                        with results_lock:
                            results.extend(data.get("items") or [])
                    except Exception as e:  # noqa: BLE001
                        with results_lock:
                            errors.append(str(e))
                else:
                    err = _tts_detail(resp)
                    with results_lock:
                        for it in batch:
                            results.append({"id": it.id, "file": None,
                                            "duration": 0, "error": err})

        threads = [threading.Thread(target=_lane, args=(w["port"],), daemon=True)
                   for w in TTS_WORKERS]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        manifest = {"job_id": job_id, "created": time.time(),
                    "items": results, "errors": errors}
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("manifest.json",
                       json.dumps(manifest, ensure_ascii=False, indent=2))
            for item in results:
                name = item.get("file")
                if not name:
                    continue
                path = os.path.join(job_dir, os.path.basename(name))
                if os.path.isfile(path):
                    z.write(path, arcname="audio/" + os.path.basename(name))
        return Response(
            content=buf.getvalue(), media_type="application/zip",
            headers={"Content-Disposition":
                     f'attachment; filename="tts_{job_id}.zip"'})
    finally:
        _tts_end_request()


@app.post("/api/tts/batch")
def api_tts_batch(req: TTSBatchReq, request: Request):
    if not _tts_authed(req.apikey, request):
        raise HTTPException(401, "需要登录或 API Key")
    # 批量任务同时占用所有 TTS worker 槽位
    with _admit("tts", weight=max(1, len(TTS_WORKERS))):
        tok = _tts_lease_acquire(
            int(_settings.get("queue_timeout") or 600))
        if not tok:
            raise HTTPException(503, "TTS 等待 GPU 租约超时")
        try:
            return _run_tts_batch(req)
        finally:
            _tts_lease_put(tok)


@app.post("/api/tts/voices/clone")
def api_tts_clone_voice(request: Request,
                        ref_text: str = Form(""),
                        name: str = Form(""),
                        x_vector_only_mode: str = Form("false"),
                        apikey: str = Form(""),
                        ref_audio: UploadFile = File(...)):
    if not _tts_authed(apikey, request):
        raise HTTPException(401, "需要登录或 API Key")
    xv = (x_vector_only_mode or "").lower() in ("1", "true", "yes", "on")
    if not xv and not (ref_text or "").strip():
        raise HTTPException(400, "注册克隆音色需要 ref_text，或启用 x_vector_only_mode")
    if len(ref_text or "") > 2000:
        raise HTTPException(400, "ref_text 不能超过 2000 字")
    data = ref_audio.file.read(TTS_MAX_UPLOAD + 1)
    if len(data) > TTS_MAX_UPLOAD:
        raise HTTPException(400, f"参考音频超过 {TTS_MAX_UPLOAD // (1024 * 1024)}MB")
    suffix = os.path.splitext(ref_audio.filename or "ref.wav")[1].lower()
    if not re.fullmatch(r"\.[a-z0-9]{1,8}", suffix):
        suffix = ".wav"
    fd, tmp = tempfile.mkstemp(prefix="imagehub-voice-", suffix=suffix)
    converted = tmp + ".wav"
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        _convert_ref_to_wav(tmp, converted)
        meta = _save_voice(converted, ref_text, name, x_vector_only_mode=xv)
        return JSONResponse({"ok": True, **meta})
    finally:
        for p in (tmp, converted):
            try:
                os.remove(p)
            except OSError:
                pass


@app.get("/api/tts/clone_voices")
def api_tts_clone_voices(request: Request, apikey: Optional[str] = None):
    if not _tts_authed(apikey, request):
        raise HTTPException(401, "需要登录或 API Key")
    # 只返回展示所需字段；ref_text / description / 路径不回传给调用方
    voices = []
    for v in _list_voices():
        voices.append({k: v.get(k) for k in
                       ("id", "name", "duration", "created",
                        "x_vector_only_mode")})
    return {"voices": voices}


@app.get("/api/tts/clone_voices/{voice_id}/audio")
def api_tts_clone_voice_audio(voice_id: str, request: Request,
                              apikey: Optional[str] = None):
    if not _tts_authed(apikey, request):
        raise HTTPException(401, "需要登录或 API Key")
    wav, _ = _voice_paths(voice_id)
    if not wav or not os.path.isfile(wav):
        raise HTTPException(404, "音色不存在")
    return FileResponse(wav, media_type="audio/wav",
                        filename=f"{voice_id}.wav")


@app.delete("/api/tts/clone_voices/{voice_id}")
def api_tts_clone_voice_delete(voice_id: str, request: Request,
                               apikey: Optional[str] = None):
    if not _tts_authed(apikey, request):
        raise HTTPException(401, "需要登录或 API Key")
    wav, meta = _voice_paths(voice_id)
    if not wav:
        raise HTTPException(404, "音色不存在")
    for p in (wav, meta):
        try:
            os.remove(p)
        except OSError:
            pass
    return {"ok": True}


@app.post("/api/tts/voices/design")
def api_tts_design_voice(req: TTSDesignReq, request: Request):
    """Design 一次 → 存为 Clone 音色，后续所有 lane 复用同一参考音频。"""
    if not _tts_authed(req.apikey, request):
        raise HTTPException(401, "需要登录或 API Key")
    model = (req.model or "qwen3-tts").strip()
    if model not in DESIGN_CAPABLE_MODELS:
        raise HTTPException(400, f"模型 {model} 不支持声音设计")
    if not _tts_model_enabled(model):
        raise HTTPException(400, f"模型 {model} 未启用")
    if not (req.description or "").strip():
        raise HTTPException(400, "description 不能为空")
    if len(req.description) > 1000:
        raise HTTPException(400, "description 不能超过 1000 字")
    if not (req.sample_text or "").strip():
        raise HTTPException(400, "sample_text 不能为空")
    if len(req.sample_text) > 2000:
        raise HTTPException(400, "sample_text 不能超过 2000 字")
    if len(req.name or "") > 256:
        raise HTTPException(400, "name 不能超过 256 字")
    t0 = time.time()
    if model == "qwen3-tts":
        payload = {"variant": "design", "text": req.sample_text,
                   "language": req.language, "speaker": None,
                   "instruct": req.description}
        port = _tts_pick_worker(0)
        code, body, _ = _tts_generation(
            lambda: _tts_call("POST", "/api/tts/speak", body=payload,
                              timeout=1800, port=port))
    else:
        # 网关设计（Breeze/CosyVoice3/MOSS-VG）：无参考音频，按描述生成样本，
        # 保存为本地设计音色；后续合成复用同一参考音频，避免每卡音色漂移。
        payload = json.dumps({"model": model, "text": req.sample_text,
                              "language": req.language,
                              "instruct": req.description}).encode()
        code, body = _gw_post("/api/speak", payload, "application/json",
                              timeout=1800)
    elapsed = time.time() - t0
    if code != 200:
        detail = (_tts_detail(body) if model == "qwen3-tts"
                  else body.decode("utf-8", "ignore")[:200])
        raise HTTPException(code if code >= 400 else 503, detail)
    voice_id = "v_" + uuid.uuid4().hex[:16]
    wav, meta = _voice_paths(voice_id)
    os.makedirs(TTS_VOICES_DIR, exist_ok=True)
    with open(wav, "wb") as f:
        f.write(body)
    try:
        with wave.open(wav, "rb") as w:
            duration = round(w.getnframes() / float(w.getframerate()), 2)
    except Exception:
        duration = 0.0
    data = {"id": voice_id, "name": req.name or voice_id, "model": model,
            "ref_text": req.sample_text, "file": os.path.basename(wav),
            "duration": duration, "created": time.time(),
            "x_vector_only_mode": False,
            "description": req.description, "elapsed": round(elapsed, 1)}
    with open(meta, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    return {"ok": True, **data}


@app.post("/api/tts/speak")
def api_tts_speak(req: TTSSpeakReq, request: Request):
    if not _tts_authed(req.apikey, request):
        raise HTTPException(401, "需要登录或 API Key")
    _validate_tts_speak(req.variant, req.text, req.language, req.speaker, req.instruct)
    payload = {"variant": req.variant, "text": req.text, "language": req.language,
               "speaker": req.speaker, "instruct": req.instruct}
    port = _tts_pick_worker(req.lane)
    t0 = time.time()
    code, body, _ = _tts_generation(
        lambda: _tts_call("POST", "/api/tts/speak", body=payload, timeout=1800,
                          port=port))
    elapsed = time.time() - t0
    if code != 200:
        raise HTTPException(code if code >= 400 else 503, _tts_detail(body))
    if req.store:
        try:
            _tts_save_result(req.variant, req.text, req.language, req.speaker or "",
                             req.instruct or "", body, elapsed)
        except Exception:
            logger.warning("TTS 记录写入失败", exc_info=True)
    return _tts_audio_response(body)


@app.post("/api/tts/adapter/load")
def api_tts_adapter_load(req: TTSAdapterReq, request: Request):
    """把 Qwen3-TTS LoRA adapter 加载到所有 TTS worker（管理员）。"""
    _require_admin(request)
    meta = _tts_lora_meta(req.adapter_id)

    def call():
        loaded = []
        try:
            for w in TTS_WORKERS:
                code, body, _ = _tts_call(
                    "POST", "/adapter/load", body=meta, timeout=900,
                    port=w["port"])
                if code != 200:
                    raise HTTPException(
                        code if code >= 400 else 503, _tts_detail(body))
                loaded.append(w["port"])
            return loaded
        except HTTPException:
            for p in loaded:
                _tts_call("POST", "/adapter/unload", body={}, timeout=120,
                          port=p)
            raise

    ports = _tts_generation(call)
    return {"ok": True, "adapter_id": meta["adapter_id"],
            "speaker": meta["speaker"], "speaker_id": meta["speaker_id"],
            "scale": meta["scale"], "wrap": meta["wrap"], "workers": ports}


@app.post("/api/tts/adapter/unload")
def api_tts_adapter_unload(request: Request):
    _require_admin(request)
    done, skipped, failed = [], [], []
    for w in TTS_WORKERS:
        if _tts_worker(w["port"])["state"] != "ready":
            skipped.append(w["port"])
            continue
        code, body, _ = _tts_call("POST", "/adapter/unload", body={},
                                  timeout=120, port=w["port"])
        if code == 200:
            done.append(w["port"])
        else:
            failed.append({"port": w["port"], "code": code,
                           "detail": _tts_detail(body)})
    if failed:
        raise HTTPException(409, f"部分 worker 卸载失败（可能有请求在途）: {failed}")
    return {"ok": True, "unloaded": done, "skipped": skipped}


@app.get("/api/tts/adapter/status")
def api_tts_adapter_status(request: Request):
    _require_admin(request)
    out = []
    for w in TTS_WORKERS:
        code, body, _ = _tts_call("GET", "/adapter/status", timeout=10,
                                  port=w["port"])
        if code == 200:
            try:
                out.append({"port": w["port"],
                            "adapter": json.loads(body).get("adapter")})
            except Exception:
                out.append({"port": w["port"], "adapter": None})
        else:
            out.append({"port": w["port"], "adapter": None,
                        "error": _tts_detail(body)})
    return {"ok": True, "workers": out}


@app.post("/api/tts/adapter_speak")
def api_tts_adapter_speak(req: TTSAdapterSpeakReq, request: Request):
    """用 Qwen3-TTS LoRA adapter 合成。管理员专用，供 TTS 网关代理调用。"""
    _require_admin(request)
    meta = _tts_lora_meta(req.adapter_id)
    text = (req.text or "").strip()
    if not text:
        raise HTTPException(400, "text 不能为空")
    if len(text) > 2000:
        raise HTTPException(400, "text 不能超过 2000 字")
    language = (req.language or "Auto").strip() or "Auto"
    n = max(64, min(8192, int(req.max_new_tokens or 4096)))
    port = _tts_pick_worker()

    def call():
        code, body, _ = _tts_call("POST", "/adapter/load", body=meta,
                                  timeout=900, port=port)
        if code != 200:
            raise HTTPException(code if code >= 400 else 503,
                                _tts_detail(body))
        code, body, _ = _tts_call(
            "POST", "/api/tts/adapter_speak",
            body={"adapter_id": meta["adapter_id"], "text": text,
                  "language": language, "max_new_tokens": n},
            timeout=1800, port=port)
        if code != 200:
            raise HTTPException(code if code >= 400 else 503,
                                _tts_detail(body))
        return body

    t0 = time.time()
    data = _tts_generation(call)
    elapsed = time.time() - t0
    try:
        _tts_save_result("adapter", text, language, meta["adapter_id"], "",
                         data, elapsed, model="qwen3-tts")
    except Exception:
        logger.warning("TTS adapter 记录写入失败", exc_info=True)
    resp = _tts_audio_response(data)
    resp.headers["X-LoRA-Adapter"] = meta["adapter_id"]
    resp.headers["X-LoRA-Scale"] = str(meta["scale"])
    resp.headers["X-Speaker"] = meta["speaker"]
    return resp


@app.post("/api/tts/clone")
def api_tts_clone(request: Request,
                  text: str = Form(""), language: str = Form("Auto"),
                  ref_text: str = Form(""), x_vector_only_mode: str = Form("false"),
                  apikey: str = Form(""),
                  ref_audio: UploadFile = File(...)):
    if not _tts_authed(apikey, request):
        raise HTTPException(401, "需要登录或 API Key")
    if not (text or "").strip():
        raise HTTPException(400, "text 不能为空")
    if len(text) > 2000:
        raise HTTPException(400, "text 不能超过 2000 字")
    if not (language or "").strip():
        raise HTTPException(400, "language 不能为空")
    xv = (x_vector_only_mode or "").lower() in ("1", "true", "yes", "on")
    if not xv and not (ref_text or "").strip():
        raise HTTPException(400, "克隆需要 ref_text，或启用 x_vector_only_mode")
    data = ref_audio.file.read(TTS_MAX_UPLOAD + 1)
    if len(data) > TTS_MAX_UPLOAD:
        raise HTTPException(400, f"参考音频超过 {TTS_MAX_UPLOAD // (1024 * 1024)}MB")
    body, ctype = _multipart_encode(
        {"text": text, "language": language, "ref_text": ref_text,
         "x_vector_only_mode": x_vector_only_mode},
        {"ref_audio": (ref_audio.filename or "ref.wav", data,
                       ref_audio.content_type or "application/octet-stream")})
    t0 = time.time()
    port = _tts_pick_worker()
    code, resp, _ = _tts_generation(
        lambda: _tts_call("POST", "/api/tts/clone", data=body,
                          content_type=ctype, timeout=1800, port=port))
    elapsed = time.time() - t0
    if code != 200:
        raise HTTPException(code if code >= 400 else 503, _tts_detail(resp))
    try:
        _tts_save_result("clone", text, language, "", ref_text or "", resp, elapsed)
    except Exception:
        logger.warning("TTS 记录写入失败", exc_info=True)
    return _tts_audio_response(resp)


# ==================== 音色库（预设 + 克隆/设计）与整组合成 ====================
TTS_MODEL_INFO = {
    "qwen3-tts": ("Qwen3-TTS 1.7B",
                  "三合一（预设/设计/克隆），BFF 自管生命周期，代理转发"),
    "cosyvoice3": ("CosyVoice3",
                   "Fun-CosyVoice3-0.5B（阿里）：最快、最省显存，支持克隆+文字设计"),
    "indextts2": ("IndexTTS2", "IndexTTS2 1.5B（B站）：情绪/时长控制强，支持克隆"),
    "indextts2-5": ("IndexTTS-2.5",
                    "IndexTTS-2.5 0.8B（B站）：中英日西阿、情绪/语速控制，RTF 约 0.2"),
    "breeze-tts": ("Breeze TTS 2",
                   "Breeze TTS 2 3B：中英，音色设计/克隆/方向（情绪语速），流式低延迟；权重非商用"),
    "fish-s2-pro": ("Fish Audio S2 Pro",
                    "Fish Audio S2 Pro 4.56B：80+ 语言，克隆 + 行内 tag 情绪控制；权重非商用"),
    "gpt-sovits": ("GPT-SoVITS V5",
                   "GPT-SoVITS V5：5 秒零样本克隆，中英日韩粤，语速控制；MIT 许可"),
    "moss": ("MOSS-TTS", "MOSS-TTS-Local 1.7B（OpenMOSS）：长文本稳定，支持克隆"),
    "moss-vg": ("MOSS-VG", "MOSS-VoiceGenerator：按文字描述设计音色"),
    "moss15": ("MOSS-TTS v1.5 BF16", "MOSS-TTS-Local v1.5 4B GGUF bf16（audio.cpp）："
                                      "48kHz、31 语言、[pause] 停顿控制"),
    "moss15-8b": ("MOSS-TTS v1.5 8B", "MOSS-TTS-v1.5 8B GGUF q8_0（audio.cpp）："
                                      "中英克隆，RTF 约 0.4"),
    "voxcpm2": ("VoxCPM2", "VoxCPM2 2B（OpenBMB）：48kHz、30 语言+9 方言，"
                            "音色设计/克隆/风格；Apache-2.0"),
}
TTS_MODEL_LABELS = {k: v[0] for k, v in TTS_MODEL_INFO.items()}
# 各模型现有能力：design=造音色（描述生成新音色），style=情绪/风格指令
TTS_MODEL_CAPS = {
    "qwen3-tts": {"preset": True, "clone": True, "design": True, "style": False},
    "cosyvoice3": {"preset": False, "clone": True, "design": True, "style": True},
    "indextts2": {"preset": False, "clone": True, "design": False, "style": True},
    "indextts2-5": {"preset": False, "clone": True, "design": False, "style": True},
    "breeze-tts": {"preset": False, "clone": True, "design": True, "style": True},
    "fish-s2-pro": {"preset": False, "clone": True, "design": False, "style": True},
    "gpt-sovits": {"preset": False, "clone": True, "design": False, "style": False},
    "moss": {"preset": False, "clone": True, "design": False, "style": False},
    "moss-vg": {"preset": False, "clone": True, "design": True, "style": False},
    "moss15": {"preset": False, "clone": True, "design": False, "style": False},
    "moss15-8b": {"preset": False, "clone": True, "design": False, "style": False},
    "voxcpm2": {"preset": False, "clone": True, "design": True, "style": True, "lora": True},
}
# 可接收 voice_id（克隆/设计音色）的网关模型（qwen3-tts 走本地服务，单独处理）
_GATEWAY_VOICE_MODELS = ("cosyvoice3", "indextts2", "indextts2-5",
                         "breeze-tts", "fish-s2-pro", "gpt-sovits", "moss",
                         "moss-vg", "moss15", "moss15-8b", "voxcpm2",
                         )


def _tts_model_enabled(m):
    """模型是否真正可用：与网关 _pool 语义一致（有可启动的 worker 池才算启用）。
    不能用 dict 真值判断——{} 与 {"workers":0,...} 都会误判。"""
    cfg = (_settings.get("tts_models") or {}).get(m) or {}
    try:
        if "gpus" in cfg or "cards" in cfg or "instances" in cfg:
            gpus = [int(g) for g in (cfg.get("gpus") or [])]
            workers = int(cfg.get("workers") or 0)
            return bool(gpus) and workers > 0
        inst = 0
        for _k, v in cfg.items():      # 兼容旧格式 {gpu: worker 数}
            try:
                inst += max(0, int(v))
            except (TypeError, ValueError):
                continue
        return inst > 0
    except (TypeError, ValueError):
        return False
_TTS_PRESET_FALLBACK = ["Vivian", "Serena", "Uncle_Fu", "Dylan", "Eric",
                        "Ryan", "Aiden", "Ono_Anna", "Sohee"]
_gw_voice_cache = {}          # 本库 voice_id -> 网关侧 voice_id（音色库全模型共享）
_gw_voice_lock = threading.Lock()


def _tts_presets():
    """预设音色：本地 qwen 服务就绪时取 /api/voices，否则用内置列表。"""
    try:
        code, body, _ = _tts_call("GET", "/api/voices", timeout=5,
                                  port=TTS_WORKERS[0]["port"])
        if code == 200:
            names = [s.get("name") for s in (json.loads(body).get("speakers") or [])
                     if s.get("name")]
            if names:
                return names
    except Exception:
        pass
    return list(_TTS_PRESET_FALLBACK)


def _voice_label_of(v):
    return ("设计音色 · " if (v.get("description") or "").strip()
            else "克隆音色 · ") + (v.get("name") or v.get("id") or "")


def _gw_post(path, data, content_type, timeout=1800):
    gw = os.environ.get("TTS_GATEWAY_URL", "http://127.0.0.1:5576")
    key = os.environ.get("TTS_GATEWAY_KEY", "")
    tok = _tts_lease_acquire(int(_settings.get("queue_timeout") or 600))
    if not tok:
        raise HTTPException(503, "TTS 等待 GPU 租约超时")
    try:
        rq = urllib.request.Request(gw + path, data=data, method="POST",
                                    headers={"Content-Type": content_type,
                                             "X-Api-Key": key})
        try:
            with urllib.request.urlopen(rq, timeout=timeout) as r:
                return r.status, r.read()
        except urllib.error.HTTPError as e:
            return e.code, e.read()
        except Exception:
            logger.warning("TTS 网关不可达", exc_info=True)
            raise HTTPException(503, "TTS 网关不可达")
    finally:
        _tts_lease_put(tok)


def _gw_register_wav(model, key, name, ref_wav_bytes, ref_text=""):
    """把参考音频注册到网关音色库，返回网关 voice_id（按 key 缓存，音色库共享）。"""
    with _gw_voice_lock:
        hit = _gw_voice_cache.get(key)
    if hit:
        return hit
    body, ctype = _multipart_encode(
        {"model": model, "name": name or key or "", "ref_text": ref_text or ""},
        {"file": ("ref.wav", ref_wav_bytes, "audio/wav")})
    code, resp = _gw_post("/api/voices/clone", body, ctype, timeout=180)
    try:
        gid = json.loads(resp).get("id")
    except Exception:
        gid = None
    if code != 200 or not gid:
        raise HTTPException(503, f"网关 {model} 音色注册失败: "
                                 + resp.decode("utf-8", "ignore")[:160])
    with _gw_voice_lock:
        _gw_voice_cache[key] = gid
    return gid


def _gw_register_voice(model, voice, ref_wav_bytes):
    return _gw_register_wav(model, voice.get("id"),
                            voice.get("name") or voice.get("id") or "",
                            ref_wav_bytes, voice.get("ref_text") or "")


# 以能力表为唯一事实来源，避免与 TTS_MODEL_CAPS 漂移（新增设计模型自动生效）
DESIGN_CAPABLE_MODELS = tuple(m for m, c in TTS_MODEL_CAPS.items()
                              if c.get("design"))


def _tts_design_item(model, text, language, description):
    """声音设计：qwen3-tts 走本地服务，其余走网关 instruct。"""
    label = "声音设计"
    if model == "qwen3-tts":
        payload = {"variant": "design", "text": text, "language": language,
                   "speaker": None, "instruct": description}
        port = _tts_pick_worker()
        code, body, _ = _tts_generation(
            lambda: _tts_call("POST", "/api/tts/speak", body=payload,
                              timeout=1800, port=port))
        if code != 200:
            raise HTTPException(code if code >= 400 else 503, _tts_detail(body))
        return body, "design", "", label
    data = json.dumps({"model": model, "text": text, "language": language,
                       "instruct": description}).encode()
    code, resp = _gw_post("/api/speak", data, "application/json", timeout=1800)
    if code != 200:
        raise HTTPException(code if code >= 400 else 503,
                            resp.decode("utf-8", "ignore")[:200])
    return resp, "design", "", label


def _tts_clone_item(model, text, language, ref_bytes, ref_text, x_vector_only):
    """声音克隆：qwen3-tts 走本地服务；其余模型注册到网关音色库后按 voice_id 合成。"""
    label = "声音克隆"
    if model == "qwen3-tts":
        body, ctype = _multipart_encode(
            {"text": text, "language": language, "ref_text": ref_text or "",
             "x_vector_only_mode": "true" if x_vector_only else "false"},
            {"ref_audio": ("ref.wav", ref_bytes, "audio/wav")})
        port = _tts_pick_worker()
        code, resp, _ = _tts_generation(
            lambda: _tts_call("POST", "/api/tts/clone", data=body,
                              content_type=ctype, timeout=1800, port=port))
        if code != 200:
            raise HTTPException(code if code >= 400 else 503, _tts_detail(resp))
        return resp, "clone", "", label
    import hashlib as _hl
    key = "upload:" + _hl.sha256(ref_bytes).hexdigest()[:16]
    gid = _gw_register_wav(model, key, label, ref_bytes, ref_text or "")
    data = json.dumps({"model": model, "text": text, "language": language,
                       "voice_id": gid}).encode()
    code, resp = _gw_post("/api/speak", data, "application/json", timeout=1800)
    if code != 200:
        raise HTTPException(code if code >= 400 else 503,
                            resp.decode("utf-8", "ignore")[:200])
    return resp, "clone", "", label


def _tts_job_item(kind, job, it):
    if kind == "design":
        return _tts_design_item(it["model"], job["text"], job["language"],
                                job["description"])
    if kind == "clone":
        return _tts_clone_item(it["model"], job["text"], job["language"],
                               job["ref_bytes"], job.get("ref_text", ""),
                               job.get("xv", False))
    req = TTSSynthItem(model=it["model"], kind=it["kind"],
                       voice_id=it.get("voice_id"), speaker=it.get("speaker"),
                       name=it.get("voice"))
    return _tts_synth_item(req, job["text"], job["language"])


def _tts_synth_item(it, text, language):
    """按一条 {model,kind,voice_id,speaker} 合成，返回 (wav, variant, speaker, label)。"""
    if it.model == "qwen3-tts":
        if it.kind == "preset":
            speaker = (it.speaker or it.name or "").strip()
            if not speaker:
                raise HTTPException(400, "预设音色缺少 speaker")
            payload = {"variant": "custom", "text": text, "language": language,
                       "speaker": speaker, "instruct": None}
            port = _tts_pick_worker()
            code, body, _ = _tts_generation(
                lambda: _tts_call("POST", "/api/tts/speak", body=payload,
                                  timeout=1800, port=port))
            if code != 200:
                raise HTTPException(code if code >= 400 else 503, _tts_detail(body))
            return body, "custom", speaker, "自定义音色 · " + speaker
        voice = _load_voice(it.voice_id or "")
        if not voice:
            raise HTTPException(400, f"音色不存在: {it.voice_id}")
        with open(voice["ref_audio"], "rb") as f:
            ref = f.read()
        ref_text = voice.get("ref_text") or ""
        body, ctype = _multipart_encode(
            {"text": text, "language": language, "ref_text": ref_text,
             "x_vector_only_mode": "false" if ref_text else "true"},
            {"ref_audio": ("ref.wav", ref, "audio/wav")})
        port = _tts_pick_worker()
        code, resp, _ = _tts_generation(
            lambda: _tts_call("POST", "/api/tts/clone", data=body,
                              content_type=ctype, timeout=1800, port=port))
        if code != 200:
            raise HTTPException(code if code >= 400 else 503, _tts_detail(resp))
        return resp, "clone", voice.get("name") or voice["id"], _voice_label_of(voice)

    if it.model in _GATEWAY_VOICE_MODELS:
        voice = _load_voice(it.voice_id or "")
        if not voice:
            raise HTTPException(400, f"音色不存在: {it.voice_id}")
        with open(voice["ref_audio"], "rb") as f:
            ref = f.read()
        gid = _gw_register_voice(it.model, voice, ref)
        payload = json.dumps({"model": it.model, "text": text,
                              "language": language, "voice_id": gid}).encode()
        code, resp = _gw_post("/api/speak", payload, "application/json", timeout=1800)
        if code != 200:
            raise HTTPException(code if code >= 400 else 503,
                                resp.decode("utf-8", "ignore")[:200])
        return resp, "clone", voice.get("name") or voice["id"], _voice_label_of(voice)

    raise HTTPException(400, f"模型 {it.model} 暂不支持按音色合成")


class TTSSynthItem(BaseModel):
    model: str = "qwen3-tts"
    kind: str = "preset"        # preset | clone | design
    voice_id: Optional[str] = None
    speaker: Optional[str] = None
    name: Optional[str] = None


class TTSSynthReq(BaseModel):
    text: str = ""
    language: str = "Auto"
    items: List[TTSSynthItem] = []
    apikey: Optional[str] = None


@app.get("/api/tts/voice_library")
def api_tts_voice_library(request: Request, apikey: Optional[str] = None):
    """全部音色 + 每个音色支持（可勾选）的模型。"""
    if not _tts_authed(apikey, request):
        raise HTTPException(401, "需要登录或 API Key")
    # 只对外提供管理员在设置里启用的模型（tts_models 非空即启用），
    # 不在 UI 上宣传未配置的模型（可用性由管理员配置决定）
    enabled = [m for m in TTS_MODEL_INFO if _tts_model_enabled(m)]
    caps = {m: TTS_MODEL_CAPS.get(m, {}) for m in enabled}
    preset_models = [m for m in enabled if caps[m].get("preset")]
    clone_models = [m for m in enabled if caps[m].get("clone")]
    preset_names = _tts_presets() if preset_models else []
    voices = []
    for name in preset_names:
        voices.append({"key": "preset:" + name, "kind": "preset", "name": name,
                       "label": "自定义音色 · " + name,
                       "models": preset_models})
    for v in _list_voices():
        kind = "design" if (v.get("description") or "").strip() else "clone"
        voices.append({"key": "voice:" + v["id"], "kind": kind, "name": v.get("name") or v["id"],
                       "voice_id": v["id"], "label": _voice_label_of(v),
                       "models": clone_models,
                       "duration": v.get("duration"), "created": v.get("created")})
    models_out = []
    for m in enabled:
        c = caps[m]
        models_out.append({
            "id": m, "label": TTS_MODEL_INFO[m][0], "desc": TTS_MODEL_INFO[m][1],
            "capabilities": {
                "preset": preset_names if c.get("preset") else [],
                "clone": bool(c.get("clone")),
                "design": bool(c.get("design")),
                "style": bool(c.get("style")),
                "lora": bool(c.get("lora")),
            },
        })
    return {"models": models_out, "voices": voices}


@app.post("/api/tts/synth_group")
def api_tts_synth_group(req: TTSSynthReq, request: Request):
    """按「音色 × 模型」多选整组合成，结果同一 grp 落语音库。"""
    if not _tts_authed(req.apikey, request):
        raise HTTPException(401, "需要登录或 API Key")
    text = (req.text or "").strip()
    if not text:
        raise HTTPException(400, "text 不能为空")
    if len(text) > 2000:
        raise HTTPException(400, "text 不能超过 2000 字")
    items = req.items or []
    if not items:
        raise HTTPException(400, "请至少选择一个音色")
    if len(items) > 32:
        raise HTTPException(400, "一次最多 32 个音色组合")
    for it in items:
        if not _tts_model_enabled(it.model):
            raise HTTPException(400, f"模型 {it.model} 未启用")
    grp = uuid.uuid4().hex[:6]
    out = []
    for it in items:
        t0 = time.time()
        label = it.name or it.voice_id or it.speaker or ""
        try:
            wav, variant, speaker, label = _tts_synth_item(it, text, req.language)
            elapsed = time.time() - t0
            jid, name = _tts_save_result(
                variant, text, req.language, speaker, "", wav, elapsed,
                model=it.model, grp=grp, voice=label)
            out.append({"id": jid, "model": it.model,
                        "model_label": TTS_MODEL_LABELS.get(it.model, it.model),
                        "voice": label, "file": name,
                        "duration": _wav_duration_bytes(wav),
                        "elapsed": round(elapsed, 1), "size": len(wav)})
        except HTTPException as e:
            out.append({"model": it.model, "voice": label, "error": str(e.detail)})
        except Exception as e:
            out.append({"model": it.model, "voice": label, "error": str(e)[:200]})
    return {"grp": grp, "items": out}


_tts_synth_jobs = {}
_tts_synth_jobs_lock = threading.Lock()
_tts_synth_run_lock = threading.Lock()   # 同一时间只跑一批，避免并发抢显存


def _tts_prune_jobs():
    """只清理已结束（done）的旧任务；排队/运行中的任务永不按数量淘汰。
    排队/运行中超过 6 小时仍无结果（异常僵死）才强制丢弃，避免永久占用配额。"""
    now = time.time()
    active = {jid: j for jid, j in _tts_synth_jobs.items()
              if j["status"] in ("queued", "running")
              and now - j["created"] <= 6 * 3600}
    done = [(jid, j) for jid, j in _tts_synth_jobs.items()
            if j["status"] not in ("queued", "running")
            and now - j["created"] <= 3600]
    if len(done) > 100:
        done = sorted(done, key=lambda kv: kv[1]["created"])[-100:]
    new = dict(active)
    new.update(dict(done))
    _tts_synth_jobs.clear()
    _tts_synth_jobs.update(new)


def _tts_caller(request, apikey=None):
    """返回**已校验**的调用者身份（u:<用户> 或 k:<Key 哈希>），无效返回 None。

    只信任真正通过校验的凭据：显式传了 apikey 就必须有效（不能退回用 Bearer/
    会话冒充）；没传才看网页会话，再看 Bearer。避免用没校验过的字符串当归属
    绕过按用户限流或任务归属。
    """
    key = (apikey or "").strip()
    if key:
        ok, info = _key_valid(key)
        if not ok or not info or info.get("name") == "anonymous":
            return None
        return "k:" + _hash_key(key)[:16]
    sess = getattr(request, "session", None) or {}
    user = sess.get("user") or {}
    if user:
        return "u:" + str(user.get("username") or user.get("id") or "?")
    auth = request.headers.get("authorization", "")
    if auth.lower().startswith("bearer "):
        raw = auth[7:].strip()
        ok, info = _key_valid(raw)
        if ok and info and info.get("name") != "anonymous":
            return "k:" + _hash_key(raw)[:16]
    return None


def _tts_synth_worker(job_id):
    with _tts_synth_run_lock:
        with _tts_synth_jobs_lock:
            job = _tts_synth_jobs.get(job_id)
            if job:
                job["status"] = "running"
        if not job:
            return
        kind = job.get("kind", "compare")
        text, language = job["text"], job["language"]
        try:
            for it in job["items"]:
                with _tts_synth_jobs_lock:
                    it["status"] = "running"
                t0 = time.time()
                try:
                    wav, variant, speaker, label = _tts_job_item(kind, job, it)
                    elapsed = time.time() - t0
                    jid, name = _tts_save_result(
                        variant, text, language, speaker, "", wav, elapsed,
                        model=it["model"], grp=job["grp"], voice=label)
                    with _tts_synth_jobs_lock:
                        it.update({"status": "ok", "id": jid, "file": name,
                                   "voice": label,
                                   "duration": _wav_duration_bytes(wav),
                                   "elapsed": round(elapsed, 1), "size": len(wav)})
                except HTTPException as e:
                    with _tts_synth_jobs_lock:
                        it.update({"status": "error", "error": str(e.detail)[:300],
                                   "elapsed": round(time.time() - t0, 1)})
                except Exception:
                    logger.warning("语音合成失败", exc_info=True)
                    with _tts_synth_jobs_lock:
                        it.update({"status": "error", "error": "合成失败",
                                   "elapsed": round(time.time() - t0, 1)})
        finally:
            job.pop("ref_bytes", None)      # 克隆上传的参考音频不长期驻留
            with _tts_synth_jobs_lock:
                job["status"] = "done"


def _tts_job_submit(job, owner):
    """统一入队：配额检查（每人 2 个、全局 4 个）后启动后台线程。"""
    with _tts_synth_jobs_lock:
        _tts_prune_jobs()
        outstanding = [j for j in _tts_synth_jobs.values()
                       if j["status"] in ("queued", "running")]
        mine = sum(1 for j in outstanding if j.get("owner") == owner)
        if mine >= 2:
            raise HTTPException(429, "你已有语音合成任务在排队，请稍后再试")
        if len(outstanding) >= 4:
            raise HTTPException(429, "语音合成任务已满，请稍后再试")
        _tts_synth_jobs[job["id"]] = job
    threading.Thread(target=_tts_synth_worker, args=(job["id"],), daemon=True).start()
    return {"job_id": job["id"], "grp": job["grp"]}


@app.post("/api/tts/synth_job")
def api_tts_synth_job(req: TTSSynthReq, request: Request):
    """异步整组合成：立即返回 job_id，前端轮询逐条出结果。"""
    if not _tts_authed(req.apikey, request):
        raise HTTPException(401, "需要登录或 API Key")
    text = (req.text or "").strip()
    if not text:
        raise HTTPException(400, "text 不能为空")
    if len(text) > 2000:
        raise HTTPException(400, "text 不能超过 2000 字")
    items = req.items or []
    if not items:
        raise HTTPException(400, "请至少选择一个音色")
    if len(items) > 32:
        raise HTTPException(400, "一次最多 32 个音色组合")
    for it in items:
        if not _tts_model_enabled(it.model):
            raise HTTPException(400, f"模型 {it.model} 未启用")
    grp = uuid.uuid4().hex[:6]
    job_id = uuid.uuid4().hex[:12]
    out = []
    for it in items:
        if it.kind == "preset":
            label = "自定义音色 · " + (it.speaker or it.name or "").strip()
        else:
            v = _load_voice(it.voice_id or "")
            label = _voice_label_of(v) if v else (it.name or it.voice_id or "")
        out.append({"model": it.model,
                    "model_label": TTS_MODEL_LABELS.get(it.model, it.model),
                    "kind": it.kind, "voice_id": it.voice_id,
                    "speaker": it.speaker, "voice": label,
                    "status": "queued", "id": None, "file": None,
                    "duration": 0, "elapsed": 0, "size": 0, "error": None})
    owner = _tts_caller(request, req.apikey)
    if not owner:
        raise HTTPException(401, "API Key 无效（不要同时混用无效 apikey 与 Bearer）")
    job = {"id": job_id, "status": "queued", "created": time.time(),
           "owner": owner, "kind": "compare",
           "grp": grp, "text": text, "language": req.language,
           "items": out}
    return _tts_job_submit(job, owner)


class TTSDesignJobReq(BaseModel):
    text: str = ""
    language: str = "Auto"
    description: str = ""
    models: List[str] = []
    apikey: Optional[str] = None


@app.post("/api/tts/design_job")
def api_tts_design_job(req: TTSDesignJobReq, request: Request):
    """声音设计（多模型）：描述 + 文本，逐模型合成一条。"""
    if not _tts_authed(req.apikey, request):
        raise HTTPException(401, "需要登录或 API Key")
    text = (req.text or "").strip()
    description = (req.description or "").strip()
    if not text:
        raise HTTPException(400, "text 不能为空")
    if len(text) > 2000:
        raise HTTPException(400, "text 不能超过 2000 字")
    if not description:
        raise HTTPException(400, "声音描述不能为空")
    if len(description) > 1000:
        raise HTTPException(400, "声音描述不能超过 1000 字")
    models = list(dict.fromkeys(m for m in (req.models or []) if m))
    if not models:
        raise HTTPException(400, "请至少选择一个模型")
    for m in models:
        if m not in DESIGN_CAPABLE_MODELS:
            raise HTTPException(400, f"模型 {m} 不支持声音设计")
        if not _tts_model_enabled(m):
            raise HTTPException(400, f"模型 {m} 未启用")
    owner = _tts_caller(request, req.apikey)
    if not owner:
        raise HTTPException(401, "API Key 无效")
    out = [{"model": m, "model_label": TTS_MODEL_LABELS.get(m, m),
            "kind": "design", "voice_id": None, "speaker": None,
            "voice": "声音设计", "status": "queued", "id": None, "file": None,
            "duration": 0, "elapsed": 0, "size": 0, "error": None} for m in models]
    job = {"id": uuid.uuid4().hex[:12], "status": "queued", "created": time.time(),
           "owner": owner, "kind": "design", "grp": uuid.uuid4().hex[:6],
           "text": text, "language": req.language, "description": description,
           "items": out}
    return _tts_job_submit(job, owner)


@app.post("/api/tts/clone_job")
async def api_tts_clone_job(request: Request, text: str = Form(""),
                            language: str = Form("Auto"),
                            ref_text: str = Form(""),
                            x_vector_only_mode: str = Form("false"),
                            models: str = Form("[]"), apikey: str = Form(""),
                            ref_audio: UploadFile = File(...)):
    """声音克隆（多模型）：上传参考音频，逐模型克隆合成一条。"""
    if not _tts_authed(apikey, request):
        raise HTTPException(401, "需要登录或 API Key")
    text = (text or "").strip()
    if not text:
        raise HTTPException(400, "text 不能为空")
    if len(text) > 2000:
        raise HTTPException(400, "text 不能超过 2000 字")
    if not (language or "").strip():
        raise HTTPException(400, "language 不能为空")
    xv = (x_vector_only_mode or "").lower() in ("1", "true", "yes", "on")
    if not xv and not (ref_text or "").strip():
        raise HTTPException(400, "克隆需要 ref_text，或启用 x_vector_only_mode")
    if len(ref_text or "") > 2000:
        raise HTTPException(400, "ref_text 不能超过 2000 字")
    try:
        mlist = json.loads(models)
    except Exception:
        mlist = [x.strip() for x in (models or "").split(",") if x.strip()]
    if not isinstance(mlist, list):
        raise HTTPException(400, "models 必须是字符串数组")
    mlist = list(dict.fromkeys(str(m) for m in mlist if m))
    if not mlist:
        raise HTTPException(400, "请至少选择一个模型")
    for m in mlist:
        if not _tts_model_enabled(m):
            raise HTTPException(400, f"模型 {m} 未启用")
    data = ref_audio.file.read(TTS_MAX_UPLOAD + 1)
    if len(data) > TTS_MAX_UPLOAD:
        raise HTTPException(400, f"参考音频超过 {TTS_MAX_UPLOAD // (1024 * 1024)}MB")
    suffix = os.path.splitext(ref_audio.filename or "ref.wav")[1].lower()
    if not re.fullmatch(r"\.[a-z0-9]{1,8}", suffix):
        suffix = ".wav"
    fd, tmp = tempfile.mkstemp(prefix="imagehub-clonejob-", suffix=suffix)
    converted = tmp + ".wav"
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        _convert_ref_to_wav(tmp, converted)
        with open(converted, "rb") as f:
            ref_bytes = f.read()
    finally:
        for p in (tmp, converted):
            try:
                os.remove(p)
            except OSError:
                pass
    owner = _tts_caller(request, apikey)
    if not owner:
        raise HTTPException(401, "API Key 无效")
    out = [{"model": m, "model_label": TTS_MODEL_LABELS.get(m, m),
            "kind": "clone", "voice_id": None, "speaker": None,
            "voice": "声音克隆", "status": "queued", "id": None, "file": None,
            "duration": 0, "elapsed": 0, "size": 0, "error": None} for m in mlist]
    job = {"id": uuid.uuid4().hex[:12], "status": "queued", "created": time.time(),
           "owner": owner, "kind": "clone", "grp": uuid.uuid4().hex[:6],
           "text": text, "language": language, "ref_bytes": ref_bytes,
           "ref_text": ref_text or "", "xv": xv, "items": out}
    return _tts_job_submit(job, owner)


@app.get("/api/tts/synth_job/{job_id}")
def api_tts_synth_job_get(job_id: str, request: Request,
                          apikey: Optional[str] = None):
    if not _tts_authed(apikey, request):
        raise HTTPException(401, "需要登录或 API Key")
    caller = _tts_caller(request, apikey)
    if not caller:
        raise HTTPException(401, "API Key 无效")
    with _tts_synth_jobs_lock:
        job = _tts_synth_jobs.get(job_id)
        if job and job.get("owner") != caller:
            job = None                      # 归属不符按不存在处理，不泄露他人任务
        if job:
            pub = {k: v for k, v in job.items() if k != "ref_bytes"}   # 二进制不外传
            view = json.loads(json.dumps(pub, ensure_ascii=False))
        else:
            view = None
    if not view:
        raise HTTPException(404, "任务不存在或已过期")
    view["done"] = sum(1 for x in view["items"]
                       if x["status"] in ("ok", "error"))
    return view


@app.get("/api/tts/groups")
def api_tts_groups(request: Request, limit: int = 50,
                   apikey: Optional[str] = None):
    """语音库批次列表（最近 limit 个组）。"""
    if not _tts_authed(apikey, request):
        raise HTTPException(401, "需要登录或 API Key")
    limit = max(1, min(int(limit), 200))
    conn = db(readonly=True)
    try:
        rows = conn.execute(
            "SELECT grp, COUNT(*), MIN(created), GROUP_CONCAT(DISTINCT model), "
            "GROUP_CONCAT(DISTINCT voice) FROM tts_audio WHERE grp IS NOT NULL "
            "AND grp<>'' GROUP BY grp ORDER BY MIN(created) DESC LIMIT ?",
            (limit,)).fetchall()
    finally:
        conn.close()
    return {"groups": [{"grp": r[0], "count": r[1], "created": r[2],
                        "models": r[3] or "", "voices": r[4] or ""} for r in rows]}


@app.post("/v1/audio/speech")
def v1_audio_speech(req: TTSSpeechReq, request: Request):
    if not _tts_authed(req.apikey, request):
        raise HTTPException(401, "需要 API Key（网页登录状态可直接调用）")
    if req.response_format not in ("wav",):
        raise HTTPException(400, "只支持 response_format=wav")
    if not (req.input or "").strip():
        raise HTTPException(400, "input 不能为空")
    if len(req.input) > 2000:
        raise HTTPException(400, "input 不能超过 2000 字")
    # 统一经 TTS 网关（5576）调度：队列/切换/互斥由网关负责，
    # 网关代理 worker 再回调 BFF /api/tts/speak（那里负责生成与语音库落库）。
    gw = os.environ.get("TTS_GATEWAY_URL", "http://127.0.0.1:5576")
    key = os.environ.get("TTS_GATEWAY_KEY", "")
    body = json.dumps({"model": "qwen3-tts", "text": req.input,
                       "language": req.language, "speaker": req.voice}).encode()
    hdrs = {"Content-Type": "application/json", "X-Api-Key": key}
    if not _api_store("voice"):
        hdrs["X-Store-Library"] = "0"
    rq = urllib.request.Request(
        f"{gw}/api/speak", data=body, method="POST", headers=hdrs)
    try:
        with urllib.request.urlopen(rq, timeout=1800) as r:
            audio = r.read()
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "ignore")[:300]
        raise HTTPException(e.code if e.code >= 400 else 503, detail)
    except Exception:
        logger.warning("TTS 网关不可达", exc_info=True)
        raise HTTPException(503, "TTS 网关不可达")
    return _tts_audio_response(audio)


@app.get("/api/asr/models")
def api_asr_models():
    """ASR 网关模型与 worker 状态（设置页 / 前端选择用）。"""
    try:
        rq = urllib.request.Request(ASR_GATEWAY_URL + "/api/models")
        with urllib.request.urlopen(rq, timeout=10) as r:
            data = json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raise HTTPException(e.code, e.read().decode("utf-8", "ignore")[:200])
    except Exception:
        raise HTTPException(503, "ASR 网关不可达")
    return data


def _do_preload_asr(model):
    model = (model or "").strip()
    if model not in ASR_CFG_MODELS:
        raise HTTPException(400, "未知 ASR 模型")
    with _asr_resource_session():
        body = json.dumps({"model": model}).encode()
        rq = urllib.request.Request(ASR_GATEWAY_URL + "/api/load", data=body,
                                    method="POST",
                                    headers={"Content-Type":
                                             "application/json",
                                             "X-Api-Key": ASR_GATEWAY_KEY})
        try:
            with urllib.request.urlopen(rq, timeout=1800) as r:
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            raise HTTPException(e.code if e.code >= 400 else 503,
                                e.read().decode("utf-8", "ignore")[:300])
        except Exception:
            raise HTTPException(503, "ASR 网关不可达")


@app.post("/api/asr/preload")
def api_asr_preload(req: dict, request: Request):
    _require_admin(request)
    return _do_preload_asr((req or {}).get("model"))


@app.post("/api/internal/preload")
def api_internal_preload(req: dict, request: Request):
    """内部接口：中心经 Agent 请求节点预热指定域的模型。

    节点角色要求 X-Node-Token；单机/中心要求管理员。与 UI 的
    「预热」按钮共用同一套实现，避免中心重复维护调度逻辑。
    """
    _internal_node_auth(request)
    dom = str((req or {}).get("domain") or "").strip().upper()
    model = str((req or {}).get("model") or "").strip()
    if dom in ("IMG", "VID"):
        return _do_preload_model(model)
    if dom == "TTS":
        return _do_preload_tts(model)
    if dom == "ASR":
        return _do_preload_asr(model)
    raise HTTPException(400, "domain 必须是 IMG/VID/TTS/ASR")


def _asr_transcribe_blocking(model, language, prompt, response_format,
                             filename, data, content_type):
    """同步线程内占用 ASR 资源窗口并调用网关。

    资源窗口包含等待图像空闲、排队拿票、停图像后端和长时间轮询；放在 async
    端点里会阻塞整个 BFF 事件循环，令并发请求端到端串行化。
    """
    with _asr_resource_session():
        body, ctype = _multipart_encode(
            {"model": model, "language": language or "auto",
             "prompt": prompt or "", "response_format": response_format},
            {"file": (filename, data, content_type)})
        rq = urllib.request.Request(
            ASR_GATEWAY_URL + "/v1/audio/transcriptions", data=body,
            method="POST", headers={"Content-Type": ctype,
                                    "X-Api-Key": ASR_GATEWAY_KEY})
        try:
            with urllib.request.urlopen(rq, timeout=1800) as r:
                return (r.read(),
                        r.headers.get_content_type() or "application/json")
        except urllib.error.HTTPError as e:
            raise HTTPException(e.code if e.code >= 400 else 503,
                                e.read().decode("utf-8", "ignore")[:300])
        except Exception:
            logger.warning("ASR 网关不可达", exc_info=True)
            raise HTTPException(503, "ASR 网关不可达")


@app.post("/v1/audio/transcriptions")
async def v1_audio_transcriptions(
        request: Request,
        file: UploadFile = File(...),
        model: str = Form("qwen3-asr-1.7b"),
        language: str = Form("auto"),
        prompt: str = Form(""),
        response_format: str = Form("json"),
        apikey: str = Form("")):
    """OpenAI 兼容语音转文字；实际由 ASR 网关（5577）调度。"""
    if not _tts_authed(apikey, request):
        raise HTTPException(401, "需要 API Key（网页登录状态可直接调用）")
    if model not in ASR_CFG_MODELS:
        raise HTTPException(400, f"model 必须是 {list(ASR_CFG_MODELS)}")
    if response_format not in ("json", "text"):
        raise HTTPException(400, "response_format 仅支持 json / text")
    data = await file.read(200 * 1024 * 1024 + 1)
    if len(data) > 200 * 1024 * 1024:
        raise HTTPException(400, "音频文件超过 200MB")
    out, mt = await run_in_threadpool(
        _asr_transcribe_blocking, model, language, prompt,
        response_format, file.filename or "audio.wav", data,
        file.content_type or "audio/wav")
    if _api_store("asr"):
        try:
            text = ""
            meta = {}
            if mt == "application/json":
                meta = json.loads(out.decode("utf-8"))
                text = str(meta.get("text") or "")
            else:
                text = out.decode("utf-8", "ignore")
            conn = db()
            try:
                conn.execute(
                    "INSERT INTO asr_results(id,created,model,language,text,chars,"
                    "duration,elapsed,rtf,owner) VALUES(?,?,?,?,?,?,?,?,?,?)",
                    (uuid.uuid4().hex, time.time(), model, language or "auto",
                     text, len(text), meta.get("duration"),
                     meta.get("elapsed"), meta.get("rtf"),
                     _request_identity(request, apikey)))
                conn.commit()
            finally:
                conn.close()
        except Exception:
            logger.warning("ASR 结果入库失败", exc_info=True)
    return Response(content=out, media_type=mt)


@app.get("/api/asr/history")
def api_asr_history(request: Request, limit: int = 20, offset: int = 0):
    if not _tts_authed(None, request):
        raise HTTPException(401, "需要登录或 API Key")
    limit = max(1, min(int(limit), 100))
    offset = max(0, int(offset))
    admin = _is_admin(request)
    ident = _request_identity(request)
    where, params = ("", ()) if admin else (" WHERE owner=?", (ident,))
    conn = db(readonly=True)
    try:
        total = conn.execute("SELECT COUNT(*) FROM asr_results" + where,
                             params).fetchone()[0]
        rows = conn.execute(
            "SELECT id,created,model,language,text,chars,duration,elapsed,rtf "
            "FROM asr_results" + where +
            " ORDER BY created DESC LIMIT ? OFFSET ?",
            (*params, limit, offset)).fetchall()
    finally:
        conn.close()
    keys = ["id", "created", "model", "language", "text", "chars",
            "duration", "elapsed", "rtf"]
    return {"rows": [dict(zip(keys, r)) for r in rows], "total": total,
            "limit": limit, "offset": offset}


class ASRHistoryReq(BaseModel):
    ids: List[str] = []
    apikey: Optional[str] = None


@app.post("/api/asr/history/batch-delete")
def api_asr_history_batch_delete(req: ASRHistoryReq, request: Request):
    if not _tts_authed(req.apikey, request):
        raise HTTPException(401, "需要登录或 API Key")
    ids = list(dict.fromkeys(req.ids or []))[:200]
    if not ids:
        return {"ok": True, "deleted": 0}
    conn = db()
    try:
        q = ",".join("?" * len(ids))
        if _is_admin(request):
            cur = conn.execute(f"DELETE FROM asr_results WHERE id IN ({q})", ids)
        else:
            ident = _request_identity(request)
            cur = conn.execute(
                f"DELETE FROM asr_results WHERE owner=? AND id IN ({q})",
                (ident, *ids))
        conn.commit()
        n = cur.rowcount
    finally:
        conn.close()
    return {"ok": True, "deleted": n}


@app.post("/api/asr/history/clear")
def api_asr_history_clear(request: Request):
    _require_admin(request)
    conn = db()
    try:
        cur = conn.execute("DELETE FROM asr_results")
        conn.commit()
        n = cur.rowcount
    finally:
        conn.close()
    return {"ok": True, "deleted": n}


@app.get("/api/tts/history")
def api_tts_history(request: Request, limit: int = 10, offset: int = 0,
                    grp: Optional[str] = None, model: Optional[str] = None,
                    apikey: Optional[str] = None):
    if not _tts_authed(apikey, request):
        raise HTTPException(401, "需要登录或 API Key")
    limit = max(1, min(int(limit), 50))
    offset = max(0, int(offset))
    where, params = [], []
    if grp:
        where.append("grp=?")
        params.append(grp)
    if model:
        where.append("model=?")
        params.append(model)
    wsql = (" WHERE " + " AND ".join(where)) if where else ""
    conn = db(readonly=True)
    try:
        total = conn.execute("SELECT COUNT(*) FROM tts_audio" + wsql,
                             params).fetchone()[0]
        rows = conn.execute(
            "SELECT id,created,variant,text,language,speaker,instruct,file,"
            "duration,elapsed,size,model,grp,voice FROM tts_audio" + wsql +
            " ORDER BY created DESC LIMIT ? OFFSET ?",
            (*params, limit, offset)).fetchall()
    finally:
        conn.close()
    keys = ["id", "created", "variant", "text", "language", "speaker", "instruct",
            "file", "duration", "elapsed", "size", "model", "grp", "voice"]
    return {"rows": [dict(zip(keys, r)) for r in rows], "total": total,
            "limit": limit, "offset": offset}


@app.get("/api/tts/audio/{filename}")
def api_tts_audio(filename: str, request: Request,
                  apikey: Optional[str] = None):
    if not _tts_authed(apikey, request):
        raise HTTPException(401, "需要登录或 API Key")
    path = _tts_history_audio(filename)
    if not path:
        raise HTTPException(404, "音频不存在")
    return FileResponse(path, media_type="audio/wav")


@app.delete("/api/tts/history/{jid}")
def api_tts_history_delete(jid: str, request: Request,
                           apikey: Optional[str] = None):
    if not _tts_authed(apikey, request):
        raise HTTPException(401, "需要登录或 API Key")
    conn = db()
    try:
        row = conn.execute("SELECT file FROM tts_audio WHERE id=?", (jid,)).fetchone()
        if not row:
            raise HTTPException(404, "记录不存在")
        conn.execute("DELETE FROM tts_audio WHERE id=?", (jid,))
        conn.commit()
    finally:
        conn.close()
    path = _tts_history_audio(row[0])
    if path:
        try:
            os.remove(path)
        except OSError:
            pass
    return {"ok": True}


class TTSDeleteReq(BaseModel):
    ids: List[str] = []
    apikey: Optional[str] = None


@app.post("/api/tts/history/batch-delete")
def api_tts_history_batch_delete(req: TTSDeleteReq, request: Request):
    if not _tts_authed(req.apikey, request):
        raise HTTPException(401, "需要登录或 API Key")
    ids = list(dict.fromkeys(req.ids or []))[:200]
    if not ids:
        return {"ok": True, "deleted": 0}
    conn = db()
    try:
        q = ",".join("?" * len(ids))
        rows = conn.execute(f"SELECT file FROM tts_audio WHERE id IN ({q})",
                            ids).fetchall()
        conn.execute(f"DELETE FROM tts_audio WHERE id IN ({q})", ids)
        conn.commit()
    finally:
        conn.close()
    for row in rows:
        path = _tts_history_audio(row[0])
        if path:
            try:
                os.remove(path)
            except OSError:
                pass
    return {"ok": True, "deleted": len(rows)}

@app.post("/api/tts/history/clear")
def api_tts_history_clear(request: Request):
    _require_admin(request)
    conn = db()
    try:
        rows = conn.execute("SELECT file FROM tts_audio").fetchall()
        conn.execute("DELETE FROM tts_audio")
        conn.commit()
    finally:
        conn.close()
    for row in rows:
        path = _tts_history_audio(row[0])
        if path:
            try:
                os.remove(path)
            except OSError:
                pass
    return {"ok": True, "deleted": len(rows)}


@app.post("/api/tts/history/batch-download")
def api_tts_history_batch_download(req: TTSDeleteReq, request: Request):
    """把选中的语音打包成 zip；单条请直接用 /api/tts/audio/{file}。"""
    if not _tts_authed(req.apikey, request):
        raise HTTPException(401, "需要登录或 API Key")
    ids = list(dict.fromkeys(req.ids or []))[:200]
    if not ids:
        raise HTTPException(400, "请选择要下载的记录")
    conn = db(readonly=True)
    try:
        q = ",".join("?" * len(ids))
        rows = conn.execute(
            f"SELECT id,created,variant,file FROM tts_audio WHERE id IN ({q})",
            ids).fetchall()
    finally:
        conn.close()
    buf = io.BytesIO()
    count = 0
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for jid, created, variant, name in rows:
            path = _tts_history_audio(name)
            if not path:
                continue
            ts = time.strftime("%Y%m%d-%H%M%S", time.localtime(created or 0))
            arc = f"{ts}_{variant or 'tts'}_{jid[:8]}.wav"
            z.write(path, arcname=arc)
            count += 1
    if not count:
        raise HTTPException(404, "没有可下载的音频")
    fn = f"tts-audio-{time.strftime('%Y%m%d-%H%M%S')}.zip"
    return Response(content=buf.getvalue(), media_type="application/zip",
                    headers={"Content-Disposition": f'attachment; filename="{fn}"'})


@app.get("/api/docs")
def api_docs():
    """下载完整的 API 调用说明（Markdown）。"""
    path = os.path.join(BASE_DIR, "docs", "ImageHub调用说明.md")
    if not os.path.isfile(path):
        raise HTTPException(404, "说明文档不存在")
    return FileResponse(path, media_type="text/markdown; charset=utf-8",
                        filename="ImageHub-API.md")


@app.get("/api/tls/cert")
def api_tls_cert():
    """下载 HTTPS 公钥证书；私钥永远不对外。"""
    path = os.environ.get("IMAGEHUB_TLS_CERT") or "/etc/imagehub/tls/imagehub.crt"
    if not os.path.isfile(path):
        raise HTTPException(404, "证书不存在")
    return FileResponse(path, media_type="application/x-x509-ca-cert",
                        filename="imagehub.crt")


@app.get("/api/version")
def api_version():
    return {"name": "Aster", "name_cn": "星枢", "version": APP_VERSION,
            "build": APP_BUILD}


def _busy():
    with _cond:
        active = _state.get("active", 0)
        switching = _state.get("switching", False)
        image_pending = _state.get("image_pending", 0)
    with _lock:
        running_job = any(j.get("status") == "running" for j in _jobs.values())
    with _dq["lock"]:
        dq_running = _dq.get("running")
        dq_queued = bool(_dq.get("queue"))
    tts_busy = (_tts.get("state") == "loading" or _tts.get("active", 0) > 0
                or _tts.get("pending", 0) > 0)
    queue_waiting = 0
    if _sched is not None:
        try:
            queue_waiting = int(_sched.snapshot().get("waiting", 0) or 0)
        except Exception:
            queue_waiting = 0
    with _arbiter_lock:
        switch_waiting = bool(_arbiter_q)
    return bool(
        active or switching or image_pending or running_job or dq_running or dq_queued
        or _comfy_lock.locked() or tts_busy or switch_waiting or queue_waiting
    )


def _image_release_core():
    """停掉 ComfyUI + 直连服务，释放图像后端占用的显存。"""
    if _image_busy():
        raise HTTPException(409, "图像后端正在忙，拒绝释放")
    if not _comfy_lock.acquire(timeout=60):
        raise HTTPException(409, "图像后端切换中，请稍后重试")
    try:
        stopped = []
        for k in SERVICES:
            try:
                stop_service(k)
                stopped.append(k)
            except Exception:
                pass
        try:
            _stop_comfy()
            stopped.append("comfyui")
        except Exception:
            pass
        with _cond:
            _state["loaded"] = None
            _state["comfy_loaded"] = None
        try:
            _save_state(None)
        except Exception:
            pass
        logger.info(f"TTS 请求释放图像后端: {stopped}")
        return {"ok": True, "stopped": stopped}
    finally:
        _comfy_lock.release()


def _require_local(request):
    host = getattr(getattr(request, "client", None), "host", "") or ""
    if host not in ("127.0.0.1", "::1", "localhost"):
        raise HTTPException(403, "仅允许本机调用")


@app.post("/api/internal/image/release")
def api_internal_image_release(request: Request):
    """内部接口：节点网关（TTS/ASR）请 BFF 停掉图像后端。

    节点角色要求 X-Node-Token（网关与 BFF 同机），单机/中心要求管理员。
    仅接受本机回环调用；图像忙时拒绝（409），避免打断在途生成。
    """
    _internal_node_auth(request)
    _require_local(request)
    return _image_release_core()


@app.post("/api/image/release")
def api_image_release(request: Request):
    """兼容旧路径：仅管理员（中心/单机）本机调用。"""
    _require_admin(request)
    _require_local(request)
    return _image_release_core()


@app.post("/api/servers/{sid}/preload")
def api_server_preload(sid: str, req: dict, request: Request):
    """管理员：为某台服务器的指定域预热模型（经 Agent 到节点内部接口）。"""
    _require_admin(request)
    dom = str((req or {}).get("domain") or "").strip().upper()
    model = str((req or {}).get("model") or "").strip()
    if dom not in ("IMG", "VID", "TTS", "ASR"):
        raise HTTPException(400, "domain 必须是 IMG/VID/TTS/ASR")
    if sid == "local":
        if dom in ("IMG", "VID"):
            return _do_preload_model(model)
        if dom == "TTS":
            return _do_preload_tts(model)
        return _do_preload_asr(model)
    s = _server_cfg_by_id(sid)
    if not s:
        raise HTTPException(404, "服务器不存在")
    tok = str(_agent_plain_tokens().get(sid) or "")
    host = _agent_host(s)
    if not tok or not host:
        raise HTTPException(503, "缺少 Agent 令牌或地址")
    url = (f"http://{host}:{_agent_port(s)}"
           "/agent/proxy/5569/api/internal/preload")
    body = json.dumps({"domain": dom, "model": model}).encode()
    try:
        rq = urllib.request.Request(
            url, data=body, method="POST",
            headers={"X-Agent-Token": tok, "Content-Type": "application/json"})
        # 禁止自动跟随重定向，避免 X-Agent-Token 被转发到第三方地址
        with _AGENT_OPENER.open(rq, timeout=1800) as r:
            raw = r.read(65536)
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "ignore")[:300]
        raise HTTPException(502 if e.code >= 500 else e.code,
                            f"节点预热失败 HTTP {e.code}: {detail}")
    except Exception as e:
        raise HTTPException(502, f"代理预热失败：{str(e)[:200]}")
    try:
        out = json.loads(raw.decode("utf-8") or "{}")
    except Exception:
        out = {}
    if not isinstance(out, dict):
        out = {}
    out.setdefault("ok", True)
    return out


@app.get("/api/servers/{sid}/availability")
def api_server_availability(sid: str, request: Request):
    """管理员：读取某台服务器的模型可用性（当前提供 ASR available）。"""
    _require_admin(request)
    if sid == "local":
        try:
            rq = urllib.request.Request(
                ASR_GATEWAY_URL + "/api/models",
                headers={"X-Api-Key": ASR_GATEWAY_KEY})
            with _AGENT_OPENER.open(rq, timeout=5) as r:
                d = json.loads(r.read().decode("utf-8"))
        except Exception:
            return {"ok": True, "asr": {}}
        models = d.get("models") if isinstance(d, dict) else None
        avail = {m: bool((v or {}).get("available"))
                 for m, v in (models or {}).items() if isinstance(v, dict)}
        return {"ok": True, "asr": avail}
    s = _server_cfg_by_id(sid)
    if not s:
        raise HTTPException(404, "服务器不存在")
    tok = str(_agent_plain_tokens().get(sid) or "")
    host = _agent_host(s)
    if not tok or not host:
        raise HTTPException(503, "缺少 Agent 令牌或地址")
    url = (f"http://{host}:{_agent_port(s)}"
           "/agent/proxy/5569/api/asr/models")
    try:
        d = _agent_get_json(url, tok, timeout=8)
    except Exception:
        return {"ok": True, "asr": {}}
    models = d.get("models") if isinstance(d, dict) else None
    avail = {m: bool((v or {}).get("available"))
             for m, v in (models or {}).items() if isinstance(v, dict)}
    return {"ok": True, "asr": avail}


@app.get("/api/queue")
def api_queue():
    if _sched is None:
        return {"current": None, "hot": None, "waiting": 0, "limit": 0,
                "debounce_ms": 0, "targets": {}}
    return _sched.snapshot()


def _gateway_queue_snapshot(timeout=2):
    """TTS 网关队列快照（供 UI 展示），不可达返回 None。"""
    gw = os.environ.get("TTS_GATEWAY_URL", "http://127.0.0.1:5576")
    key = os.environ.get("TTS_GATEWAY_KEY", "")
    try:
        rq = urllib.request.Request(f"{gw}/api/queue",
                                    headers={"X-Api-Key": key})
        with urllib.request.urlopen(rq, timeout=timeout) as r:
            return json.loads(r.read())
    except Exception:
        return None


@app.get("/api/status")
async def api_status():
    backend = _settings.get("backend", "comfy")
    with _cond:
        direct = _state["loaded"]
        comfy = _state["comfy_loaded"]
        if direct and _svc_alive_cached(direct):
            loaded = direct          # 直连服务确实在跑，优先如实报告
            backend_now = "direct"
        elif comfy:
            loaded = comfy
            backend_now = "comfy"
        else:
            loaded = None
            backend_now = backend
        img_pending = _state.get("image_pending", 0)
        payload = {"loaded": loaded, "active": _state["active"],
                   # ComfyUI 路径不走 active 计数，用待办/锁补一个「确实在跑」的信号
                   "img_running": bool(_state["active"] > 0 or _state["switching"]
                                       or img_pending > 0 or _comfy_lock.locked()),
                   "switching": _state["switching"], "target": _state["target"],
                   "backend": backend_now, "version": APP_VERSION,
                   "tls": _tls_enabled(),
                   "tts": {"state": _tts["state"], "active": _tts["active"],
                           "pending": _tts["pending"],
                           "error": _tts.get("error")}}
    payload["queue"] = _sched.snapshot() if _sched is not None else None
    payload["pools"] = {"tela": _TELA_POOL.snapshot()}
    # 预留态：拿到调度票但还没开始加载的视频任务，单列 reserved
    _resv = {}
    with _VIDEO_JOBS_LOCK:
        for _j in _VIDEO_JOBS.values():
            if _j.get("status") in ("waiting", "starting"):
                _svc = {"tela": "h3v", "raylight": "h3ray",
                        "k6": "k6"}.get(_j.get("model"))
                if _svc:
                    _t = "direct:" + _svc
                    _resv[_t] = _resv.get(_t, 0) + 1
    _tg = (payload.get("queue") or {}).get("targets")
    if isinstance(_tg, dict):
        for _t, _n in _resv.items():
            _node = _tg.setdefault(_t, {"active": 0, "waiting": 0,
                                        "concurrency": 1,
                                        "oldest_wait_s": 0.0})
            _node["reserved"] = _n
        # IMG 两阶段：拿到票但目标还没加载好 = starting（加载中，不算运行中）
        _loaded_svc = _state.get("loaded")
        _comfy_now = _comfy_state.get("model")
        for _t, _node in _tg.items():
            if not isinstance(_node, dict):
                continue
            _act = int(_node.get("active") or 0)
            if not _act:
                continue
            if _t.startswith("direct:"):
                _mk = _t.split(":", 1)[1]
                _svc = (MODELS.get(_mk) or {}).get("svc")
                if _svc and (_svc != _loaded_svc
                             or not _svc_alive_cached(_svc)):
                    _node["starting"] = _act
            elif _t.startswith("comfy:"):
                _mk = _t.split(":", 1)[1]
                if _comfy_now != _mk:
                    _node["starting"] = _act
    payload["busy"] = _busy()
    payload["tts_queue"] = await run_in_threadpool(_gateway_queue_snapshot)
    payload["domains"] = await run_in_threadpool(_domain_state)
    return payload


_jobs_stats_cache = {"ts": 0.0, "data": None}
_jobs_stats_lock = threading.Lock()


def _jobs_stats():
    """全站任务统计（30s 缓存，面板轮询不打表）。"""
    now = time.time()
    with _jobs_stats_lock:
        c = _jobs_stats_cache
        if c["data"] is not None and now - c["ts"] < 30:
            return c["data"]
    st = {"total": 0, "done": 0, "interrupted": 0, "images": 0}
    try:
        conn = db(readonly=True)
        try:
            st["total"] = conn.execute("SELECT COUNT(*) FROM jobs").fetchone()[0]
            st["done"] = conn.execute(
                "SELECT COUNT(*) FROM jobs WHERE status='done'").fetchone()[0]
            st["interrupted"] = conn.execute(
                "SELECT COUNT(*) FROM jobs WHERE status='interrupted'").fetchone()[0]
            try:
                if _pg_enabled():
                    _img = conn.execute(
                        "SELECT COUNT(*) FROM jobs, jsonb_array_elements(results::jsonb) e "
                        "WHERE e->>'status'='ok'").fetchone()[0]
                else:
                    _img = conn.execute(
                        "SELECT COUNT(*) FROM jobs, json_each(jobs.results) "
                        "WHERE json_extract(json_each.value,'$.status')='ok'").fetchone()[0]
                st["images"] = int(_img or 0)
            except Exception:
                st["images"] = 0
        finally:
            conn.close()
    except Exception:
        logger.warning("任务统计查询失败", exc_info=True)
    with _jobs_stats_lock:
        _jobs_stats_cache.update(ts=now, data=st)
    return st


@app.get("/api/status/detail")
def api_status_detail():
    """供 /opt/vLLM/model-status 面板详情抽屉使用（HyperInkling 风格字段）。

    结构对应该面板：model/version/boot/time、live{running,waiting,kv}、
    counters{finished{stop,length},generated,prompt}、settings；完整原始数据
    另放在 queue/tts_queue/backend 里，面板升级后可继续取用。
    """
    now = time.time()
    with _cond:
        direct = _state["loaded"]
        comfy = _state["comfy_loaded"]
        loaded = direct if (direct and _svc_alive_cached(direct)) else comfy
        switching = _state["switching"]
    q = _sched.snapshot() if _sched is not None else {}
    targets = q.get("targets") or {}
    img_running = sum(int(v.get("active") or 0) for v in targets.values())
    img_waiting = int(q.get("waiting") or 0)
    tq = _gateway_queue_snapshot() or {}
    tt = tq.get("targets") or {}
    tts_running = sum(int(v.get("active") or 0) for v in tt.values())
    tts_waiting = sum(int(v.get("waiting") or 0) for v in tt.values())
    st = _jobs_stats()
    kv = 0.0
    try:
        gpus = api_gpu()
        if gpus and gpus[0].get("total"):
            kv = gpus[0].get("used", 0) / gpus[0]["total"]
    except Exception:
        kv = 0.0
    return {
        "model": "ImageHub" + (f" · {loaded}" if loaded else ""),
        "version": APP_VERSION,
        "boot": _BOOT_TS,
        "time": now,
        "max_model_len": 2048,            # 单边最大出图尺寸
        "live": {"running": img_running, "waiting": img_waiting,
                 "decode": 0, "prefill": 0, "kv": round(kv, 3),
                 "acceptance": 0},
        "counters": {"finished": {"stop": st.get("done", 0),
                                  "length": st.get("interrupted", 0)},
                     "generated": st.get("images", 0),
                     "prompt": st.get("total", 0),
                     "ttft_s": 0, "queue_s": 0, "itl_s": 0},
        "settings": {"max_seqs": 1},      # 直连/ComfyUI 图像并发固定 1
        "backend": _settings.get("backend", "comfy"),
        "switching": switching,
        "loaded": loaded,
        "queue": q,
        "tts": {"hot": tq.get("hot"), "loading": tq.get("loading_total", 0),
                "running": tts_running, "waiting": tts_waiting},
        "tts_queue": tq,
    }


@app.get("/api/history")
def api_history(response: Response, limit: int = 30, offset: int = 0):
    limit = max(1, min(int(limit), 200))
    offset = max(0, int(offset))
    conn = db(readonly=True)
    total = conn.execute("SELECT COUNT(*) FROM jobs").fetchone()[0]
    rows = conn.execute("SELECT id,prompt,models,created,results,status FROM jobs "
                        "ORDER BY created DESC LIMIT ? OFFSET ?",
                        (limit, offset)).fetchall()
    conn.close()
    response.headers["X-Total-Count"] = str(total)
    out = []
    for r in rows:
        try:
            results = json.loads(r[4]) if r[4] else []
        except Exception:
            results = []
        out.append({"id": r[0], "prompt": r[1], "models": json.loads(r[2]),
                    "created": r[3], "status": r[5] or "done",
                    "images": [{"model": x.get("model"), "image": x.get("image"),
                                "duration": x.get("duration"), "size": x.get("size"),
                                "seed": x.get("seed")}
                               for x in results if x.get("status") == "ok" and x.get("image")]})
    return out


@app.delete("/api/history")
def api_clear_history():
    """清空全部历史记录及其图片"""
    conn = db()
    rows = conn.execute("SELECT results FROM jobs").fetchall()
    conn.execute("DELETE FROM jobs")
    conn.commit()
    conn.close()
    removed = 0
    for (raw,) in rows:
        try:
            results = json.loads(raw or "[]")
        except Exception:
            continue
        for r in results:
            img = r.get("image") if isinstance(r, dict) else None
            if img:
                path = os.path.join(OUTPUT_DIR, os.path.basename(img))
                try:
                    os.remove(path)
                    removed += 1
                except Exception:
                    pass
    with _lock:
        _jobs.clear()
    logger.info(f"清空历史：{len(rows)} 条记录，{removed} 张图片")
    return {"ok": True, "deleted_jobs": len(rows), "deleted_images": removed}


class BatchDeleteReq(BaseModel):
    ids: List[str]


@app.post("/api/history/batch-delete")
def api_batch_delete(req: BatchDeleteReq):
    """批量删除选中的历史记录及图片"""
    conn = db()
    removed = 0
    deleted = 0
    for jid in req.ids:
        row = conn.execute("SELECT results FROM jobs WHERE id=?", (jid,)).fetchone()
        if not row:
            continue
        try:
            results = json.loads(row[0] or "[]")
        except Exception:
            results = []
        conn.execute("DELETE FROM jobs WHERE id=?", (jid,))
        deleted += 1
        for r in results:
            img = r.get("image") if isinstance(r, dict) else None
            if img:
                path = os.path.join(OUTPUT_DIR, os.path.basename(img))
                try:
                    os.remove(path)
                    removed += 1
                except Exception:
                    pass
        with _lock:
            _jobs.pop(jid, None)
    conn.commit()
    conn.close()
    logger.info(f"批量删除：{deleted} 条记录，{removed} 张图片")
    return {"ok": True, "deleted_jobs": deleted, "deleted_images": removed}


@app.delete("/api/history/{job_id}")
def api_delete_history(job_id: str):
    """删除一条对比记录（同时删除其生成的图片文件）"""
    conn = db()
    row = conn.execute("SELECT results FROM jobs WHERE id=?", (job_id,)).fetchone()
    if not row:
        conn.close()
        raise HTTPException(404, "记录不存在")
    try:
        results = json.loads(row[0] or "[]")
    except Exception:
        results = []
    conn.execute("DELETE FROM jobs WHERE id=?", (job_id,))
    conn.commit()
    conn.close()
    removed = 0
    for r in results:
        img = r.get("image") if isinstance(r, dict) else None
        if img:
            path = os.path.join(OUTPUT_DIR, os.path.basename(img))
            try:
                os.remove(path)
                removed += 1
            except Exception:
                pass
    with _lock:
        _jobs.pop(job_id, None)
    logger.info(f"删除记录 {job_id}，图片 {removed} 张")
    return {"ok": True, "deleted_images": removed}


@app.get("/thumb/{filename}")
def thumb(filename: str, w: int = 160):
    """缩略图：服务端缩放并缓存，避免浏览器解码几十 MB 原图"""
    try:
        out = _ensure_thumb(filename, w)
    except Exception as e:
        raise HTTPException(500, f"缩略图生成失败: {str(e)[:120]}")
    if not out:
        raise HTTPException(404, "not found")
    return FileResponse(out, media_type="image/jpeg",
                        headers={"Cache-Control": "public, max-age=86400"})


@app.get("/image/{filename}")
def image(filename: str):
    name = os.path.basename(filename)
    for d in [OUTPUT_DIR] + LEGACY_DIRS:
        path = os.path.join(d, name)
        if os.path.isfile(path):
            return FileResponse(path)
    raise HTTPException(404, "not found")


def _verify_ticket(ticket: str):
    """调用 yz-login 验证 ticket（带应用身份）"""
    url = (f"{YZ_LOGIN_URL}/api/ticket/verify?ticket={quote(ticket)}"
           f"&app_id={YZ_APP_ID}&app_secret={quote(YZ_APP_SECRET)}")
    try:
        with urllib.request.urlopen(url, timeout=10) as r:
            data = json.loads(r.read())
        if data.get("ok"):
            return {"id": data.get("id"), "username": data.get("username"),
                    "display_name": data.get("display_name"),
                    "is_admin": data.get("is_admin")}
    except Exception as e:
        logger.warning(f"ticket 验证失败: {e}")
    return None


def _do_login(request: Request):
    user = _verify_ticket(request.query_params.get("ticket", ""))
    if not user:
        return HTMLResponse("<h3>登录验证失败，请重试</h3><a href='/'>返回</a>", status_code=403)
    is_admin = _upsert_user(user)
    user["is_admin"] = bool(is_admin)
    request.session["user"] = user
    return RedirectResponse("/")


@app.get("/callback")
def callback(request: Request):
    """yz-login 回调（兼容注册 URL 配成 / 或 /callback）"""
    return _do_login(request)


@app.get("/logout")
def logout(request: Request):
    request.session.clear()
    return RedirectResponse(f"{YZ_LOGIN_URL}/logout?from=id:{YZ_APP_ID}")


@app.get("/api/whoami")
def whoami(request: Request):
    """当前登录用户（网页用，API 无需登录）"""
    return {"sso_enabled": SSO_ENABLED, "user": request.session.get("user")}


@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    # 陷阱一：注册 URL 可能是 / 或 /callback，这里都处理 ticket
    if request.query_params.get("ticket"):
        return _do_login(request)
    user = request.session.get("user")
    # 陷阱二：只在页面入口做登录跳转，/api 与 /image 完全放行
    if SSO_ENABLED and not user:
        return RedirectResponse(f"{YZ_LOGIN_URL}/login?from=id:{YZ_APP_ID}")
    with open(os.path.join(BASE_DIR, "index.html"), encoding="utf-8") as f:
        html = f.read()
    if user:
        import hashlib as _hl
        _uid = _hl.sha256(str(user.get("id") or user.get("username") or "")
                          .encode()).hexdigest()[:16]
        chip = (f'<span id="ihUser" data-uid="{_uid}" style="display:none"></span>'
                f'<span class="userchip">👤 {user.get("display_name") or user.get("username")}'
                f' · <a href="/logout">退出</a></span>')
    else:
        chip = '<span id="ihUser" data-uid="anon" style="display:none"></span>'
    html = html.replace("<!--VERSION-->", APP_VERSION)
    html = html.replace("<!--USER-->", chip)
    return HTMLResponse(html, headers={
        "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
        "Pragma": "no-cache",
        "Expires": "0",
    })
