# TTS 多模型 API 调用说明

> 网关：`http://127.0.0.1:5576`（71 本机回环；跨机入口见 §3.0）
> 支持模型：Qwen3-TTS（BFF 托管代理）、CosyVoice3、IndexTTS2、MOSS-TTS、MOSS-VG、MOSS-TTS v1.5 系列（bf16/q8/q6/q4/8B）
>
> 所有模型统一用 `model` 参数加载与调用；`/api/models` 只返回设置页启用的模型，并带 `capabilities`。

## 1. 架构

```
客户端 → 网关 :5576
            ├── qwen3-tts  worker :5940  (代理转发到 BFF 本地 Qwen3-TTS)
            ├── cosyvoice3 worker :5580  (conda: cosyvoice)
            ├── indextts2 worker :5650  (/opt/vLLM/indextts-test/.venv)
            ├── indextts2-5 worker :5660  (同环境，indextts.infer_v2_5，0.8B bf16)
            ├── breeze-tts worker :5680  (conda: qwen-tts，/opt/vLLM/breeze-tts，eager)
            ├── fish-s2-pro worker :5690 (fish-speech .venv，官方 API server :5691)
            ├── gpt-sovits worker :5700 (GPT-SoVITS .venv，官方 api_v2.py :5701)
            ├── voxcpm2    worker :5740  (/opt/vLLM/VoxCPM2/.venv，48kHz，设计/克隆/风格)
            ├── moss       worker :5720  (conda: moss-tts)
            ├── moss-vg    worker :5800  (conda: moss-tts，文字描述设计音色)
            ├── moss15     worker :5900  (转发 audio.cpp server :5901，Local v1.5 GGUF bf16)
            └── moss15-8b  worker :5920  (转发 audio.cpp server :5921，8B GGUF q8_0)
```

各模型依赖不同的 torch/运行时，各自跑在独立环境里；网关只做进程管理和转发。
每个模型的总实例 = 设置页勾选卡数 × 每卡 worker 数，每实例独占一张卡；audio.cpp 系列每卡固定 1 个。
qwen3-tts 由 BFF 托管，代理 worker 负责转发 speak/design/clone。
moss15 系列由 worker 管理常驻 `audiocpp_server`（/opt/vLLM/audiocpp，CUDA 编译），
启动即注册、`/load` 用短合成预热加载。

- 模型目录（按 `/opt/models/<厂商>/<模型>` 规范）：
  - `/opt/models/FunAudioLLM/Fun-CosyVoice3-0.5B`
  - `/opt/models/IndexTeam/IndexTTS-2`
  - `/opt/models/OpenMOSS/MOSS-TTS-Local-Transformer`
  - `/opt/models/OpenMOSS/MOSS-TTS-Local-Transformer-v1.5-GGUF/`（audio.cpp 官方单文件包 q8_0 + spec 配套 config/tokenizer）
  - `/opt/models/OpenMOSS/MOSS-TTS-v1.5-GGUF/moss_tts_v15_q8_0_codec_f16.gguf`
- 音色库：`/opt/vLLM/imagehub/tts_voices/<voice_id>/`（`ref.wav` + `meta.json`），三个模型共享

## 2. 模型对比（RTX 3090 24GB 实测）

| 模型 | 参数量 | 加载显存 | 280 字 RTF | 2841 字 RTF | 2841 字耗时 | 24G 可跑 |
|---|---:|---:|---:|---:|---:|---:|
| **cosyvoice3** | 0.5B | 3.8G | 0.371 | 0.379 | 239s | 5 个 |
| **indextts2** | 1.5B | 8.1G | 0.713 | 0.696 | 377s | 2 个 |
| **indextts2-5** | 0.8B bf16 | 实测约 8G | 官方 0.20~0.29 | — | — | 2 个（22.05kHz） |
| **breeze-tts** | 3B bf16 | 实测约 8.7~8.9G | 官方 0.32（H100 fast） | — | — | 2 个（24kHz，权重非商用） |
| **gpt-sovits** | V5 bf16 | 实测约 2.5G | 实测 RTF 1.32（3090） | — | — | 3 个（48kHz，MIT） |
| **voxcpm2** | 2B bf16 | 实测约 5.4~6.0G | 实测 RTF 0.79~0.88（3090） | — | — | 2 个（48kHz，Apache-2.0） |
| **fish-s2-pro** | 4.56B bf16 | 实测约 20.1G | 实测 RTF 1.15~1.28（3090）；官方 0.195（H200） | — | — | 1 个（44.1kHz，权重非商用） |
| **moss** | 1.7B | 13.4G | 1.314 | 1.393 | 1367s | 1 个 |
| **moss-vg** | 1.7B | 21.2G | — | — | — | 1 个（独占） |
| **moss15** | 4B bf16（官方包） | 约 20G | 0.417（短句稳态） | — | — | 1 个（audio.cpp，每卡 1） |
| **moss15-8b** | 8B q8_0 | 13.2G | 0.319（短句稳态） | — | — | 1 个 |
| qwen3-tts（现用） | 1.7B×3 | 12.4G | — | 1.180 | 1158s | 1 个 |

RTF = 生成耗时 / 音频时长，越低越快。

**能力矩阵**（`/api/models` 与 `/api/tts/voice_library` 返回 `capabilities`）：

| 模型 | 预置 preset | 设计 design（造音色） | 风格 style（情绪/语气） | 克隆 clone |
|---|---|---|---|---|
| qwen3-tts | ✅ 9 个 speaker | ✅ VoiceDesign | ❌ | ✅ |
| cosyvoice3 | ❌ | ✅ instruct 设计 | ✅ instruct2 | ✅ |
| moss-vg | ❌ | ✅ 音色描述 | ❌ | ✅ |
| indextts2 | ❌ | ❌ | ✅ emo_text + emo_alpha | ✅ |
| indextts2-5 | ❌ | ❌ | ✅ emo_text + emo_alpha + duration_factor | ✅ |
| breeze-tts | ❌ | ✅ instruction | ✅ instruction（direction） | ✅ voice_id + ref_text |
| voxcpm2 | ❌ | ✅ 描述生成 | ✅ 可控克隆（描述前缀） | ✅ voice_id；带 ref_text 为极致克隆 |
| fish-s2-pro | ❌ | ❌ | ✅ 行内 [tag] | ✅ voice_id + ref_text |
| gpt-sovits | ❌ | ❌ | ❌（仅语速） | ✅ voice_id + ref_text |
| moss / moss15 系列 | ❌ | ❌ | ❌ | ✅ |

GPT-SoVITS V5 的接入、参考音频限制与字典实测见 `docs/GPT-SoVITS-V5接入与字典测试-2026-12-08.md`；其发音控制为 `homophone_only`，需用 `tts_text` 传同音字。

VoxCPM2 的安装、显存/RTF 实测与 API 示例见 `docs/VoxCPM2接入与实测-2026-12-08.md`；其发音控制为 `homophone_only`。

`design` 和 `style` 是两种不同能力：Qwen 的 `instruct` 是造音色（与 `voice_id` 互斥，同时传返回 400）；CosyVoice3 / IndexTTS2 的 `instruct` 是情绪/风格，可与 `voice_id` 同时使用。

**Qwen 三个子模型的路由**（同一服务内同时驻留）：

| 请求字段 | 子模型 |
|---|---|
| `speaker`（无 instruct/voice_id） | CustomVoice 预置 |
| `instruct`（无 voice_id） | VoiceDesign 造音色 |
| `voice_id`（无 instruct） | Base 克隆 |
| `voice_id` + `instruct` | 400（互斥） |
| `speaker` + voice_id/instruct | speaker 忽略 |

## 3. 接口

### 3.0 通用契约（所有模型共用，先读这一节）

**入口**（2026-12-12 起 TTS 域在 71）：

| 调用方 | 地址 | 说明 |
|---|---|---|
| 71 本机脚本 | `http://127.0.0.1:5576` | tts-multi 网关，仅回环，不对外 |
| 08 / 其他机器 | `https://192.168.0.50:8443/api/tts/*` | 中心按 `domain_targets` 路由到 71 BFF |
| 运维代理 | `http://192.168.0.71:5578/agent/proxy/5569/...` | Agent 单端口，需 Agent 令牌 |

- 网关只监听 71 回环；**不要把 5576 开放到 0.0.0.0**，外部调用走中心或 Agent。
- 直连 5576 **不经过 TTS 租约**；经 71 BFF `/api/tts/*` 的请求才由 BFF 申请/释放
  `(srv-d314847b, TTS)` 租约（见 `docs/TTS上71部署-2026-12-12.md` §三之二）。
- 所有模型共用一个 `model` 参数；`/api/models` 只列设置页启用的模型并带 `capabilities`。
- `/api/speak` 在模型未加载时自动拉起并加载；同一张卡同时只驻留一个模型，切换会卸载其他模型。
- 合成为 WAV 二进制，元数据在响应头（`X-Audio-Seconds`/`X-Elapsed`/`X-RTF`/`X-Sample-Rate`）；
  错误统一为 JSON `{"ok":false,"error":"..."}`；排队上限/超时返回 429/504（见 §4.4）。
- 模型之间的差异**只写在各自小节**，通用契约不再重复：

| 差异项 | 位置 |
|---|---|
| 合成参数与适用模型 | §3.4 参数表 |
| 发音控制（拼音/音素） | §3.4.1 |
| 克隆音色 | §3.5 |
| 设计音色 / 风格 | §3.6，模型专属格式见 §3.6.1–§3.6.3 |
| 能力矩阵（preset/design/style/clone） | §2 |
| 显存/RTF/并发 | §2、§4.2 |

### 3.0.1 鉴权

所有 `/api/*` 复用 **ImageHub 的 API Key**（管理页「API Key」里生成的那些，`enabled=1` 有效）：

```bash
curl -H 'X-Api-Key: ih-...' http://127.0.0.1:5576/api/models
# 或 ?apikey=ih-... ，或 Authorization: Bearer ih-...
```

网关直接读 `imagehub.db` 的 `api_keys` 表校验（sha256），按角色分级：

| 接口 | 要求 |
|---|---|
| `POST /api/speak`、`GET /api/models`、`GET /api/voices`、`/api/voices/clone`、`/api/voices/design` | 任意有效 Key（user） |
| `POST /api/load`、`/api/unload`、`/api/train` | **admin** Key 或 `TTS_GATEWAY_KEY` |

`/api/speak` 在模型未加载时会**自动拉起并加载**，外部程序（VoiceHub 等）无需调用 `/api/load`。

### 3.1 健康检查

```bash
curl http://127.0.0.1:5576/health
# {"ok":true,"active":"cosyvoice3","workers":{"cosyvoice3":true,...}}
```

### 3.2 模型列表

```bash
curl http://127.0.0.1:5576/api/models
```

返回设置页启用的模型（未勾选 GPU / 未配置 worker 的不返回）、每个 worker 的运行/加载状态与能力：

```json
{
  "ok": true,
  "models": {
    "cosyvoice3": {
      "desc": "...", "sample_rate": 24000,
      "capabilities": {"preset": false, "clone": true, "design": true},
      "configured": 10, "running": 0, "workers": [...]
    }
  }
}
```

OpenAI 兼容模型列表（供 model-status 等面板探活；需带 API Key）：

```bash
curl http://127.0.0.1:5576/v1/models
# {"object":"list","data":[{"id":"cosyvoice3","object":"model","owned_by":"tts-multi"},...]}
```

### 3.2.1 状态详情（供监控面板）

```bash
curl http://127.0.0.1:5576/api/status/detail
```

须带 `X-Api-Key`（或 `Authorization: Bearer`）；model-status 面板在服务配置里填 `api_key` 即可。
字段与 ImageHub `/api/status/detail` 一致：`model`（含驻留模型）、`version`、
`boot`/`time`、`live.running/waiting/kv`（运行、排队、GPU 显存占用率）、
`counters.finished.stop/length`（任务 done/interrupted）、`generated`（累计字符）、
`prompt`（累计请求）、`workers`、`queue`（完整队列快照）。统计 30s 缓存。

### 3.3 加载模型（按参数）

```bash
curl -X POST http://127.0.0.1:5576/api/load \
  -H 'Content-Type: application/json' \
  -d '{"model":"cosyvoice3"}'
```

- `model`：`cosyvoice3` | `indextts2` | `moss`
- 会先卸载其他已加载模型（24G 卡同时只驻留一个）
- 返回 `load_s`（加载耗时）和 `mem`（显存）

### 3.4 合成语音

```bash
curl -X POST http://127.0.0.1:5576/api/speak \
  -H 'Content-Type: application/json' \
  -d '{"model":"cosyvoice3","text":"你好，这是测试。","language":"auto"}' \
  -o out.wav
```

参数：

| 字段 | 说明 | 适用模型 |
|---|---|---|
| `model` | 模型 ID（必填；需在设置页启用） | 全部 |
| `text` | 要合成的文本 | 全部 |
| `language` | `auto` / `chinese` / `english` / `French` 等 | 全部 |
| `voice_id` | 克隆音色 ID（/api/voices/clone 返回） | 全部 clone=true 模型（含 qwen3-tts） |
| `speaker` | 预置音色（CustomVoice） | qwen3-tts；名单见 `/api/models` 的 capabilities.preset |
| `instruct` | 设计/风格指令：qwen3-tts 为 VoiceDesign（造新音色，与 voice_id 互斥，同时传返回 400）；cosyvoice3/indextts2 为风格/情绪，可与 voice_id 同用；breeze-tts 无 voice_id 时为无参考设计，有 voice_id 时为 direction（保留音色改情绪/语速）；voxcpm2 无 voice_id 时为描述设计，有 voice_id 时为可控克隆（描述前缀） | 见能力表 |
| `speed` | 语速 | cosyvoice3 |
| `emo_audio` | 情感参考音频路径 | indextts2 |
| `emo_alpha` | 情感强度 0~1 | indextts2 |
| `max_text_tokens_per_segment` | 分段上限 | indextts2 |
| `tokens` | 精确时长控制（预留） | moss |

### 3.4.1 发音控制（发音词典由 VoiceHub 维护，网关只做转换）

能力查询：

```bash
curl -H 'X-Api-Key: ih-...' http://127.0.0.1:5576/api/pronunciation/capabilities
# {"indextts2-5":"inline_annotation","indextts2":"mixed_pinyin",
#  "moss15":"mixed_pinyin","moss15-8b":"mixed_pinyin",
#  "cosyvoice3":"homophone_only", ...}
```

`/api/speak` 新增两个可选字段，二选一：

1. **`tts_text`（推荐）**：VoiceHub 直接给出每个模型要读的文本，网关按 `model` 取值：

```json
{"model":"indextts2-5","text":"银行行长来了。","voice_id":"v_xxx",
 "tts_text":{"indextts2-5":"银<行|HANG2>行<长|ZHANG3>来了。",
             "cosyvoice3":"银行航掌来了。"}}
```

2. **`pronunciations`**：网关按模型能力自动转换：

```json
{"model":"indextts2-5","text":"银行行长来了。","voice_id":"v_xxx",
 "pronunciations":[
   {"text":"行","pinyin":"HANG2","occurrence":1},
   {"text":"行","pinyin":"HANG2","occurrence":2},
   {"text":"长","pinyin":"ZHANG3"}]}
```

| 模型 | 模式 | 网关处理 |
|---|---|---|
| indextts2-5 | `inline_annotation` | 单字/词 → `<字|PINYIN>`，只标注命中的字 |
| indextts2 | `mixed_pinyin` | 命中字词替换为大写拼音 token（`HANG2`），不追加原字 |
| moss15 / moss15-8b | `mixed_pinyin` | 替换为小写带调拼音（`hang2 zhang3 `） |
| fish-s2-pro | `fish_phoneme` | 命中字替换为 `<\|phoneme_start\|>hang2<\|phoneme_end\|>` |
| voxcpm2 | `brace_pinyin` | 命中字替换为 `{hang2}`（替换原字） |
| cosyvoice3 / qwen3-tts / breeze-tts / gpt-sovits / moss / moss-vg | `homophone_only` | 不改文本；同音字替换由 VoiceHub 负责，或直接用 `tts_text` |

- UI 模型名后的「拼」徽章表示该模型能直接读拼音：IndexTTS-2.5 用 `<字|PINYIN>`、IndexTTS-2 用大写 token（`HENG4ZAO1`）、MOSS15 用小写带调（`heng4 zao1`）、Fish S2 Pro 用音素标签、VoxCPM2 用 `{hang2}`；其它模型只能走同音字 `tts_text`；
- `occurrence` 从 1 开始，省略表示文本中所有出现；
- 限制：`pronunciations` 最多 512 条，单条 `text` ≤32 字、`pinyin` ≤64 字符；`text` ≤20000 字；
- 响应头：`X-Pronunciation-Mode`（实际模式）、`X-Pronunciation-Applied`（生效条数）；
- 各模型拼音能力的完整实测、未接入原因和建议见 `docs/TTS拼音能力实测-2026-12-08.md`。

预置音色示例（只有 qwen3-tts 有）：

```bash
curl -X POST http://127.0.0.1:5576/api/speak \
  -H 'X-Api-Key: ih-...' -H 'Content-Type: application/json' \
  -d '{"model":"qwen3-tts","text":"你好，这是预置音色。","language":"Chinese","speaker":"Vivian"}' \
  -o preset.wav
```

响应头携带：

- `X-Audio-Seconds`：音频时长
- `X-Elapsed`：生成耗时
- `X-RTF`：实时率
- `X-Sample-Rate`：采样率

### 3.5 克隆音色

```bash
curl -X POST http://127.0.0.1:5576/api/voices/clone \
  -H 'X-Api-Key: ih-...' \
  -F 'model=cosyvoice3' -F 'file=@ref.wav' -F 'name=我的音色' -F 'ref_text=参考音频的文字'
# {"ok":true,"id":"v_xxx","duration":6.1,...}
```

之后在 `/api/speak` 里传 `"voice_id": "v_xxx"` 即可用该音色：

```bash
curl -X POST http://127.0.0.1:5576/api/speak \
  -H 'X-Api-Key: ih-...' -H 'Content-Type: application/json' \
  -d '{"model":"cosyvoice3","text":"你好，这是克隆音色。","language":"Chinese","voice_id":"v_xxx"}' \
  -o clone.wav
```

- 所有 clone=true 的模型都支持（qwen3-tts 也可，注册时 `model=qwen3-tts`）；
- 网关按 `voice_id` 自动取已注册音色并合成，不需要每次重传参考音频；
- 先查 `GET /api/models` 的 `capabilities.clone` 可确认模型是否支持。

### 3.6 设计音色（文字描述生成声音）

```bash
curl -X POST http://127.0.0.1:5576/api/voices/design \
  -H 'Content-Type: application/json' \
  -d '{"model":"cosyvoice3","description":"年轻女性，温柔，语速偏慢","text":"你好，这是设计出来的声音。"}'
```

- **qwen3-tts**（VoiceDesign）、**cosyvoice3**（instruct2）、**moss-vg**（MOSS-VoiceGenerator）、**breeze-tts**（instruction，reference-free）和 **voxcpm2**（描述前缀）支持
- `model: "moss-vg"` 时走 MOSS-VoiceGenerator，无需参考音频，纯文字描述生成音色
- `model: "breeze-tts"` 时按 instruction 直接生成新音色（不传 voice_id），无需参考音频；设计/方向默认 `cfg_scale=4.0`
- Breeze 的三种用法：`instruct`（无 voice_id）= 无参考设计；`voice_id + instruct` = direction（保留音色改情绪/语速）；`voice_id + ref_text`（无 instruct）= 纯克隆
- Breeze 支持行内发声标签：英文 `(laugh)` / `(sigh)` / `(cough)`，中文 `[笑]` / `[叹气]` / `[咳嗽]`
- 返回 `voice_id`，后续可直接用
- 不具备设计能力的模型（indextts2 / moss / moss15 系列）收到设计请求时，网关按 `tts_fallback` 改写为可设计模型；没有可用兜底则返回 400

实测（2026-12-08，3090）：Breeze 设计接口 6.4s 生成 2.72s 样本（24kHz）；`voice_id + instruct` 的 direction 带 `[笑]` 标签合成 2.48s；ImageHub `POST /api/tts/voices/design`（`model=breeze-tts`）可保存为设计音色并复用。

### 3.6.1 VoxCPM2（48kHz，设计/克隆/风格）

VoxCPM2 用「文本开头的括号描述」表达设计和风格，网关的 `instruct` 会自动加上括号前缀：

音色设计（无 `voice_id`）：

```json
{"model":"voxcpm2","text":"你好，这是设计测试。","instruct":"年轻女性，声音温柔清澈，语速稍慢"}
```

可控克隆（`voice_id` + `instruct`）：

```json
{"model":"voxcpm2","text":"你好，这是风格控制测试。","voice_id":"v_xxx","instruct":"轻松愉快，语速稍快"}
```

极致克隆（`voice_id` 对应的音色带 `ref_text` 时，worker 自动同时传 prompt + reference）：

```json
{"model":"voxcpm2","text":"你好，这是极致克隆测试。","voice_id":"v_xxx"}
```

- 输出 **48kHz**，参考音频由 worker 规范化为 16kHz 单声道（≤60 秒）；
- 单次文本建议 ≤5000 字，更长请分段；
- `cfg_value` 默认 2.0，`inference_timesteps` 默认 10；
- 有 `instruct` 时 worker 强制走 reference-only 可控克隆；极致克隆（prompt + 转写）只在无 `instruct` 时使用，避免把括号描述当正文读出来；
- 实测 3090：加载 10.9s、单实例峰值约 5.65GB、RTF 0.79~0.88；2 个/卡。

### 3.6.2 VoxCPM2 LoRA（原生格式）

- 能力：`GET /api/models` 的 `voxcpm2.capabilities.lora=true`；
- adapter 列表：`GET /api/lora?model=voxcpm2`；
- 上传（admin）：

```bash
curl -X POST http://127.0.0.1:5576/api/lora/upload \
  -H 'X-LoRA-Key: <LORA_WRITE_KEY>' \
  -F model=voxcpm2 -F adapter_id=myvoice \
  -F owner=alice -F visibility=private \
  -F file=@lora_weights.safetensors -F config=@lora_config.json
```

- 删除：`DELETE /api/lora/{adapter_id}`（`X-LoRA-Key`）；使用中返回 409；
- 合成：`/api/speak` 传 `adapter_id`，可只传 adapter，不传 voice_id/instruct；
- 响应头 `X-LoRA-Adapter`；
- 支持原生和可转换的 PEFT adapter；写接口用 `X-LoRA-Key`；
- 完整说明见 `docs/VoxCPM2-LoRA试接说明-2026-12-09.md`。

### 3.6.3 Qwen3-TTS LoRA（PEFT + speaker embedding）

只作用于 Base（clone）子模型；CustomVoice / VoiceDesign 不受影响。

- 能力：`GET /api/models` 的 `qwen3-tts.capabilities.lora_peft=true`
  （`lora=false` 是给 VoiceHub 现有单文件上传流程的兼容标记）；
- adapter 列表：`GET /api/lora?model=qwen3-tts`；
- 上传（admin）：

```bash
curl -X POST http://127.0.0.1:5576/api/lora/upload \
  -H 'X-LoRA-Key: <LORA_WRITE_KEY>' \
  -F model=qwen3-tts -F adapter_id=yuna \
  -F owner=service:voicehub -F visibility=public \
  -F lora_scale=0.3 \
  -F file=@adapter_model.safetensors \
  -F config=@adapter_config.json \
  -F speaker_embedding=@speaker_embedding.safetensors \
  -F tts_config=@tts_config.json
```

- 必须：`adapter_model.safetensors`、`adapter_config.json`、`speaker_embedding.safetensors`；
  `tts_config.json` 可选（提供 `talker_config.spk_id`）；
- `speaker` / `speaker_id` 可显式指定，缺省取 `tts_config.json` 或 3000；
- `lora_scale` 默认 0.3，范围 0.05~1.0；
- 删除：`DELETE /api/lora/{adapter_id}?model=qwen3-tts`；使用中 409；
- 预热：`POST /api/lora/preload {"model":"qwen3-tts","adapter_id":"yuna"}`；
- 卸载：`POST /api/lora/unload {"model":"qwen3-tts","adapter_id":"yuna"}`；
- 合成：

```bash
curl -X POST http://127.0.0.1:5576/api/speak \
  -H 'X-Api-Key: ih-...' -H 'Content-Type: application/json' \
  -d '{"model":"qwen3-tts","adapter_id":"yuna",
       "text":"こんにちは、今日はいい天気ですね。","language":"Japanese"}' \
  -o out.wav
```

- `adapter_id` 与 `voice_id` / `instruct` 互斥；
- 响应头 `X-LoRA-Adapter`；
- ACL 与 VoxCPM2 一致：private 仅 owner/admin，public 所有有效 Key；
- 完整说明见 `docs/Qwen3-TTS-LoRA接入与实测-2026-12-09.md`。

### 3.7 音色列表 / 删除

```bash
curl http://127.0.0.1:5576/api/voices
curl -X DELETE http://127.0.0.1:5576/api/voices/v_xxx
```

### 3.8 训练

```bash
curl -X POST http://127.0.0.1:5576/api/train \
  -H 'Content-Type: application/json' \
  -d '{"model":"cosyvoice3","dataset_dir":"/path/to/data","name":"my-ft"}'
```

worker 的 `/train` 目前返回 501（训练不在常驻 worker 里跑）。CosyVoice3 微调已实测跑通，
流程如下（测试目录 `/opt/vLLM/cosyvoice-test/CosyVoice`）：

```bash
# 1. 准备 Kaldi 风格数据：data/train-clean-100/
#    wav.scp  text  utt2spk  spk2utt  instruct
#    （instruct 是 CosyVoice3 必需字段，格式 "You are a helpful assistant. ...<|endofprompt|>"）
# 2. 提取特征
python tools/extract_embedding.py    --dir data/train-clean-100 --onnx_path $M/campplus.onnx
python tools/extract_speech_token.py --dir data/train-clean-100 --onnx_path $M/speech_tokenizer_v3.onnx
# 3. 生成 parquet
mkdir -p data/train-clean-100/parquet
python tools/make_parquet_list.py --src_dir data/train-clean-100 --des_dir data/train-clean-100/parquet
# 4. 训练（conf/cosyvoice3.yaml 里 max_epoch 可改小便于验证）
export PYTHONPATH=/opt/vLLM/cosyvoice-test/CosyVoice:/opt/vLLM/cosyvoice-test/CosyVoice/third_party/Matcha-TTS
torchrun --nproc_per_node=1 cosyvoice/bin/train.py --train_engine torch_ddp \
  --config conf/cosyvoice3.yaml \
  --train_data data/train-clean-100/parquet/data.list \
  --cv_data data/train-clean-100/parquet/data.list \
  --qwen_pretrain_path $M/CosyVoice-BlankEN --onnx_path $M \
  --checkpoint $M/llm.pt --model llm --model_dir exp/test-ft \
  --use_amp --num_workers 2 --prefetch 4
```

实测（3 条 6 秒样本，1 epoch）：CV loss 2.84 / acc 0.278，产物 `exp/test-ft/epoch_0_whole.pt`（1.9G）。

训练过程中处理的兼容问题（均已在生产修复）：

| 问题 | 修复 |
|---|---|
| `ModuleNotFoundError: cosyvoice` | 设 `PYTHONPATH` 指向仓库根 |
| `No module named 'deepspeed' / 'tensorboard'` | pip 安装 |
| `matcha.utils.audio.mel_spectrogram` 不存在 | 新增兼容层 `matcha/utils/audio.py` |
| `info_dict['tag']` KeyError | `train.py` 初始化时补 `tag` |
| `librosa.filters.mel` 位置参数报错 | 改关键字参数调用 |
| `KeyError: 'instruct_token'` | 数据目录补 `instruct` 文件 |
| parquet 相对路径找不到 | `examples/libritts/cosyvoice3/data` 软链到仓库 `data/` |

### 3.8.1 MOSS-TTS 微调（实测跑通）

```bash
cd /opt/vLLM/moss-tts-test/MOSS-TTS   # 必须从仓库根运行
# train_raw.jsonl 用绝对路径：{"audio":"/abs/path.wav","text":"...","language":"zh"}
export MODEL_PATH=/opt/models/OpenMOSS/MOSS-TTS-Local-Transformer
export CODEC_PATH=/opt/models/OpenMOSS/MOSS-Audio-Tokenizer   # ModelScope 下载到本地
export RAW_JSONL=/abs/train_raw.jsonl
export OUTPUT_DIR=/abs/output/test-sft
export TRAIN_EXTRA_ARGS_STR="--per-device-batch-size 1 --gradient-accumulation-steps 1 \
  --learning-rate 1e-5 --num-epochs 1 --mixed-precision bf16 \
  --channelwise-loss-weight 1,32 --gradient-checkpointing"
bash moss_tts_local/finetuning/run_train.sh
```

实测（3 条样本，1 epoch）：3 步 loss 4.99 → 4.81 → 4.96，产物 `output/test-sft/checkpoint-epoch-0`。

踩坑：

| 问题 | 修复 |
|---|---|
| HF 下载 audio tokenizer 卡住 | 改用 ModelScope `openmoss/MOSS-Audio-Tokenizer` 下到本地 |
| jsonl 相对路径找不到文件 | 用绝对路径 |
| AdamW 优化器状态 OOM | `sft.py` 改用 `transformers.optimization.Adafactor` |
| 数据准备需从仓库根运行 | `cd MOSS-TTS` 后执行 `moss_tts_local/finetuning/run_train.sh` |

IndexTTS2 仓库未提供训练/微调脚本（仅推理），微调需联系官方或自行实现。

### 3.8.2 实测验证结果

API 全流程自动化测试（`/tmp/test_tts_api.py`）：**20/20 通过**

| 模型 | load | speak | clone | clone+speak | instruct/emo | voices | train |
|---|---|---|---|---|---|---|---|
| cosyvoice3 | ✅ 10.9s / 3771MiB | ✅ RTF 0.67 | ✅ | ✅ RTF 0.54 | ✅ design → speak RTF 0.53 | ✅ | 501（见上） |
| indextts2 | ✅ 18.2s / 6092MiB | ✅ RTF 1.25 | ✅ | ✅ RTF 0.92 | ✅ RTF 1.95 | ✅ | 501（见上） |
| moss | ✅ 9.0s / 14321MiB | ✅ RTF 1.57 | ✅ | ✅ RTF 1.44 | — | ✅ | 501（见上） |

clone = 上传参考音频注册音色；design 仅 cosyvoice3 支持（instruct2 生成样本存为音色）。

## 3.9 VoiceHub 客户端接入

> TTS 域已于 2026-12-12 迁到 71。下表地址是 70 时期的默认值，仅作历史参考；
> 跨机入口以 §3.0 为准。`http://...:5576` 只适用于 VoiceHub 与网关同机
> （71 本机），其它机器需经中心或 Agent 代理，不能直连回环端口。

VoiceHub 的 TTS 模式：

| 模式 | 地址 | 模型 | 说明 |
|---|---|---|---|
| `imagehub` | `VOICEHUB_IMAGEHUB_URL`（默认 `https://192.168.0.70:5569`） | Qwen3-TTS | 旧 ImageHub 接口，批量 `/api/tts/batch` |
| `gateway` | 配置项 `tts.gateway_url`（默认 `http://192.168.0.70:5576`） | `cosyvoice3` / `indextts2` / `moss` | 本网关，单条 `/api/speak`，串行生成 |

VoiceHub UI 中：

- TTS Mode 选「多模型网关 · 70:5576」
- TTS Gateway URL：默认 `http://192.168.0.70:5576`
- TTS Model：CosyVoice3 / IndexTTS2 / MOSS-TTS

网关模式说明：

- 请求需带 `X-Api-Key`（或 `?apikey=`），直接使用 ImageHub UI 里生成的 API Key；VoiceHub 侧配置 `tts.gateway_key` 填同一个 Key
- 首次合成会调用 `/api/load`，按 `tts.model` 加载对应 worker
- 同一时间只驻留一个模型；切换模型会卸载其他 worker
- 克隆音色通过 `/api/voices/clone` 注册；设计音色仅 `cosyvoice3` 支持
- 当前 VoiceHub 网关批量按分段串行调用 `/api/speak`，不使用旧 `/api/tts/batch`

## 4. 启动方式

节点（`IMAGEHUB_ROLE=node`）上的网关 unit 必须包含：

```ini
EnvironmentFile=-/etc/imagehub/session.env
```

网关用它读取 `IMAGEHUB_NODE_TOKEN`，访问同机 BFF 的 `/api/status`、
`/api/tts/status`、`/api/tts/unload` 和 `/api/internal/image/release`。
缺失时上述调用全部 401，网关会把“图像忙”误判为空闲，导致 ComfyUI 与 TTS
共卡并 CUDA OOM（2026-12-13 并发测试定位，0.39.43 修复）。

```bash
# 网关（systemd，开机自启）
systemctl enable --now tts-multi
# 查看状态/日志
systemctl status tts-multi
journalctl -u tts-multi -f

# Worker 由网关按需拉起，日志：/tmp/tts_cosyvoice3.log 等
```

### 4.1 生成文件与清理

| 接口 | 文件去向 | 清理 |
|---|---|---|
| `/api/speak`（cosyvoice3 / moss） | 字节流直接返回，不落盘 | — |
| `/api/speak`（indextts2） | `/opt/vLLM/tts_out/idx_<uuid>.wav` | 响应后立即删除 |
| `/api/voices/clone`、`/design` | `/opt/vLLM/imagehub/tts_voices/<voice_id>/ref.wav` | 持久（音色库） |
| `/api/train` | 训练目录 `exp/` | 手动管理 |

兜底清理：systemd timer `tts-multi-cleanup.timer` 每天 00:09 执行，
删除 `/opt/vLLM/tts_out/` 中超过 24 小时的文件，以及无 `meta.json` 的孤儿音色目录。

```bash
systemctl list-timers tts-multi-cleanup.timer
systemctl start tts-multi-cleanup.service   # 手动触发
```

## 4.2 按模型配置（settings.json）

设置页「模型运行配置」是一张表：每行 = 启用 / 模型 / GPU 勾选 / 卡数 / worker 数 / 并发 / 兜底 / 预热 / 设计（TTS 行）。

- **GPU 勾选**：这个模型跑在哪几张卡上（勾选数 = N）；
- **卡数**：TTS 固定 1，不可改（每个实例只占一张卡）；
- **worker 数**：**每卡 worker 数 k**，不是总数；总实例 = N × k，按卡均分（前 k 个落第一张卡，再 k 个落第二张卡）；
- **并发**：只读显示 N × k，即实例总数，也是 BFF 队列并发；
- audio.cpp 系列（moss15 / q8 / q6 / q4 / 8b）每卡固定 1 个、输入框不可调；
- 其它模型每卡上限：qwen3-tts 1、cosyvoice3 5、indextts2 2、voxcpm2 2、moss 1、moss-vg 1；超出按上限截断；
- **兜底**：TTS 四选一、IMG 单选，备用模型；
- **预热**：每行按钮，或「预热选中的 IMG 模型」批量；
- **设计**：由能力表驱动（qwen3-tts / cosyvoice3 / moss-vg）。

```json
"tts_models": {
  "qwen3-tts": {"gpus": [0, 1], "cards": 1, "workers": 1, "concurrency": 2},
  "cosyvoice3": {"gpus": [0, 1], "cards": 1, "workers": 5, "concurrency": 10},
  "indextts2":  {"gpus": [0, 1], "cards": 1, "workers": 2, "concurrency": 4},
  "moss":       {"gpus": [0, 1], "cards": 1, "workers": 1, "concurrency": 2},
  "moss-vg":    {"gpus": [0, 1], "cards": 1, "workers": 1, "concurrency": 2},
  "voxcpm2":    {"gpus": [0, 1], "cards": 1, "workers": 1, "concurrency": 2}
},
"img_models": {"qwen": {"gpus": [0,1], "workers": 1}},
"tts_fallback": "cosyvoice3",
"img_fallback": "qwen"
```

- `workers` 存**每卡** worker 数；网关启动实例数 = `len(gpus) × workers`；
- 网关按此配置启动 worker 池：cosyvoice3 从 5580、indextts2 从 5650、indextts2-5 从 5660、breeze-tts 从 5680、fish-s2-pro 从 5690（stride 2，内置 API server 5691）、gpt-sovits 从 5700（stride 2，内置 API 5701）、moss 从 5720、moss-vg 从 5800、moss15 从 5900（stride 2）、moss15-8b 5920、qwen3-tts 5940、voxcpm2 5740；
- 每个 worker 通过 `CUDA_VISIBLE_DEVICES` 绑定一张卡；
- 请求派活「谁空谁接」：读各 worker `/health` 的 `active`，优先空闲，全忙选最闲、平票轮询；
- Qwen3-TTS 仍用 `tts_gpu_workers`（ImageHub 自管），新 UI 同步维护。

并发建议（按显存）：

| 模型 | 单实例 | 24G 卡 | 48G 卡 |
|---|---:|---:|---:|
| Qwen3-TTS | 12~18G | 1 | 2 |
| CosyVoice3 | 3.9G | 5 | 11 |
| IndexTTS2 | 8.1G | 2 | 5 |
| MOSS | 13.4~22G | 1（独占） | 2 |

## 4.3 预热接口

```bash
# TTS 模型预热（管理员）：qwen3-tts 走本地加载，其余走网关 /api/load
POST /api/tts/preload    {"model": "cosyvoice3"}

# IMG 模型预热（管理员）：直连模型 acquire/release，ComfyUI-only 模型直接确保 ComfyUI
POST /api/models/preload {"model": "qwen"}
```

## 4.4 请求调度与队列观测（v1.9.57 起）

网关与 ImageHub 图像调度共用 `queue_sched.py`（号牌队列）：

- speak / design / train / 预热统一拿票进**按目标分开的队列**，单调度线程统一放行
- 当前已加载目标优先可插队；当前目标 `active=0` 且 `waiting=0` 才切换
- 空闲后选**等待人数最多**的目标（平票取最早），同目标请求攒批做完再切
- 切换前防抖 `switch_debounce_ms`，窗口内当前目标来请求则取消切换
- 每目标并发 = worker 数；排队超 `queue_limit` 返 429，等待超 `queue_timeout` 返 504
- indextts2 / moss 的 design 请求**进队列前**目标直接改写为 `tts_fallback`

```bash
# 队列观测：当前目标、各目标 active/waiting、防抖剩余
# 71 本机；跨机请走 §3.0 的中心/Agent 入口
curl -s -H "X-Api-Key: $KEY" http://127.0.0.1:5576/api/queue
```

注意：**严格串行**的「moss 合成 ↔ moss 设计」交替调用仍会来回切换
（每个请求到达时队列里只有它自己；且 moss+moss-vg 显存之和超过 24G，单卡无法共存），
调用方应把设计请求集中批量发送。详见 `docs/TTS调度逻辑说明.md`。

## 5. 错误码

| 状态 | 含义 |
|---|---|
| 400 | 参数错误（model 不存在、缺 text 等） |
| 429 | 排队已满（queue_limit，响应带 Retry-After） |
| 501 | 该模型不支持该功能（如 design / train），或未配置可用设计兜底 |
| 503 | worker 未运行或加载失败 |
| 504 | 排队超时（queue_timeout）或推理超时 |

## 5.1 已知问题：audio.cpp 模型失控生成（2026-12-04 记录）

**现象**：moss15 偶发「不停止」——一次 7 字文本生成 327.68s 音频（顶满 max_tokens
默认 4096 帧上限），随后 server 显存膨胀至 22.4G，新请求 backbone graph 分配失败，
speak 连续 500（`failed to allocate MOSS-TTS-Local backbone step graph`）。

**分析**：与 vllm-omni issue #9952 的失效模式一致（FULL CUDA graph replay 下
MOSS-TTS-Local 的 stop head 不触发 audio_end，PIECEWISE/V2 正常）。audio.cpp 为独立
ggml 实现，尚无同类报告，未实锤同因，但 graph replay 与该模型 stop head 存在已知兼容风险。

**现有防护**：
- max_tokens 默认上限（server 4096 帧 ≈ 327s）+ tokens 显式 clamp ≤7500 + text ≤20000 字
  + [pause] 单段 ≤60s 总 ≤300s
- worker 自愈：speak 连接失败 → 自动重启 server + 加载 + 重试一次
- 网关加载前自清残留、aux 端口纳入卸载

**可选缓解**（未开启）：worker server 进程加 `GGML_CUDA_DISABLE_GRAPHS=1`
（audio.cpp 识别该 ggml 开关），牺牲少量速度换稳定；失控偶发难复现，是否开启待定。

**排查口诀**：moss15 批量 500 → 先 `nvidia-smi` 看显存是否 >20G → 若是，杀掉该模型
audiocpp_server（worker 下次请求自动重建）即可恢复。


## 6. 调用示例（Python）

```python
import requests

B = "http://127.0.0.1:5576"

# 1. 加载
requests.post(f"{B}/api/load", json={"model": "cosyvoice3"}).raise_for_status()

# 2. 克隆音色
with open("ref.wav", "rb") as f:
    vid = requests.post(f"{B}/api/voices/clone",
                        files={"file": f},
                        data={"name": "旁白", "ref_text": "参考文字"}).json()["id"]

# 3. 合成
r = requests.post(f"{B}/api/speak", json={
    "model": "cosyvoice3",
    "text": "这是一段使用克隆音色合成的测试。",
    "voice_id": vid,
})
open("out.wav", "wb").write(r.content)
print(r.headers.get("X-RTF"))
```
