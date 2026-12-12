# PaddleOCR（VL 1.8 / PP-OCRv6）部署与调度方案

日期：2026-12-11（2026-12-12 修订）  
状态：**已实施（2026-12-12）：5562 PaddleOCR 网关上线**；剩余见文末“实施记录”  
关联：[OCR 网关](OCR网关-2026-12-11.md) · [调度模型总览](调度模型总览-2026-12-11.md) · [PaddleOCR UI 接入要求](PaddleOCR-UI接入要求-2026-12-11.md)

> **2026-12-12 用户定稿，替代上一版“一个 OCR 租约 + 三引擎内部互斥”的写法：**
>
> 1. 71 只有 **1 张 RTX 3090 24GB**；
> 2. MinerU 与 PaddleOCR-VL 都是大引擎（VL 1.8 实测约 6.7G，MinerU 以实测为准）；按各域整卡互斥策略**不并发**；
> 3. **MinerU 已经有自己的 Aster 租约**，我们不管理它的 load/unload/control；
> 4. **PP-OCRv6 + VL 是我们自己的一个租约/服务**，Aster 视同我们是一个租约；
>   租约内部加载几个模型、几个 worker、同时/先后/按需加载，全部由我们自己管理；
> 5. 我们正用 VL 时，如果要用 MinerU，**直接调 MinerU 的 5555 API**；
>   MinerU 会自己向 Aster 申请，看到我们占着卡就等我们释放；
> 6. 我们空闲/释放租约时，VL + PP-OCRv6 一起或分别卸载，做到 **GPU 0**。
>
> 与 [PaddleOCR UI 接入要求](PaddleOCR-UI接入要求-2026-12-11.md) 的关系：该文档 §8 的
> “PP-OCRv6 继续 5561、不纳入”是**阶段一**；本方案是**阶段二目标**，PP-OCRv6 改走 5562，
> 旧 5561 停用。UI 的 MinerU 路径不受影响。

## 一、现状（2026-12-11 / 12-12 实测）

### 08（UI，只连本机后端）

- UI 1.3.11，引擎：`mineru`（默认）、`vl16`/`vl18`（PaddleOCR-VL 1.8）、`ppocrv6`；
- 生产 `.env` 实际地址：

  ```
  MINERU_SERVICE_URL=http://192.168.0.71:5555
  OCR_SERVICE_URL=http://192.168.0.70:5564      # VL/HPS，当前停用
  PPOCRV6_SERVICE_URL=http://192.168.0.71:5562  # PP-OCRv6（已切网关）
  ```

- 代码事实：
  - `backend/services/ocr_client.py:17`：VL 用 `ocr_service_url` + `/layout-parsing`
  - `backend/services/ocr_client.py:195`：PP-OCRv6 用 `ppocrv6_service_url` + `/ocr`
  - `backend/config.py:20`：`ocr_service_url`；`:27`：`ppocrv6_service_url`
  - `backend/api/admin_settings_router.py:41-43`：管理面板只可编辑 `ocr_service_url` / `mineru_service_url` / `acad_service_url`；**`ppocrv6_service_url` 不在管理面板，只在 `.env`**
- 浏览器只访问 `192.168.0.8:5553`；08 后端去调 71。

### 71（模型与服务）

- **1 张 RTX 3090 24GB**；
- 2026-12-12 实测空闲状态：PP-OCRv6 约 480 MiB，MinerU 模型未加载，GPU 空闲约 23.6 GiB；
- 工作时：MinerU 以实测为准（3.4.5 约 11.4–11.7G；4.4.4 待复测），PaddleOCR-VL 1.8 **约 6.7G**，PP-OCRv6 **约 0.5G**；
- 端口实测：

| 服务 | 宿主端口 | 说明 |
|---|---|---|
| MinerU 业务 | `0.0.0.0:5555` → `127.0.0.1:7860` | 已有 Aster 接入 |
| MinerU 控制 | `127.0.0.1:5557` → 容器 7861 | 只给本机 Agent |
| PP-OCRv6（旧） | `0.0.0.0:5561` | 旧 `paddleocr-gpu`，host 网络 |
| 我们的网关 | `5562`（已上线） | 对外一个入口 |
| PP-OCRv6（新） | `127.0.0.1:7861`（规划，未部署） | 容器内部 |
| VL 1.8 | `127.0.0.1:7862`（已上线） | 容器内部 |

- 容器：`mineru-web:1.0.0`（MinerU 4.4.4）；Aster Agent 0.7.2，5578。

### 08 → 71 的真实调用链

```text
浏览器 → 192.168.0.8:5553
  08 后端按 engine 选择：
    engine=mineru   → 71:5555（MinerU，Aster 已有租约）
    engine=vl16     → 71:5562（我们的网关，本方案新增）
    engine=ppocrv6  → 71:5562（我们的网关，本方案新增）
```

> 2026-12-12：`PPOCRV6_SERVICE_URL` 已改为 5562；旧 `paddleocr-gpu`（5561）仍保留作回滚，待 v6 新容器落地后停用。

## 二、目标架构

```text
Aster 中心 50
  └─ GPU 租约队列（同一张卡同一时刻一个 active 租约）
       ├─ MinerU 租约（已有）  → 71:5555  MinerU，内部 ~11–12G（3.4.5 实测）
       └─ PaddleOCR 租约（我们）→ 71:5562  我们的网关
                                    ├─ /layout-parsing → VL 1.8   ~6–7G
                                    ├─ /ocr            → PP-OCRv6  ~0.5G
                                    └─ /health
```

要点：

1. **租约是“域/服务”级，不是模型级**。Aster 给一个租约，等于把这段时间的 GPU 交给我们；我们内部加载几个模型、几个 worker，由我们决定。
2. MinerU 和我们的 PaddleOCR 网关**各自持有自己的租约**，同一张卡同一时刻只能有一个 active 租约；谁拿到谁用，另一个等。
3. TTS 的先例：**一个 TTS 租约可以加载 2 个模型，最多 16 个模型 / 16 个 worker**；说明租约内部模型/worker 数量由域自己管理，Aster 不管。
4. 我们和 MinerU **互不管理**：
   - 我们不调用 MinerU 的 control/load/unload；
   - MinerU 不调用我们的控制口；
   - 我们正用 VL 时，如果业务要 MinerU，UI 直接调 `71:5555`，MinerU 自己向 Aster 申请并等我们释放；
   - 反过来，MinerU 正用卡时，我们的网关向 Aster 申请并等待。

## 三、GPU 与租约账

| 状态 | GPU 占用 |
|---|---|
| 我们的租约：只加载 PP-OCRv6 | ~0.5G |
| 我们的租约：VL + PP-OCRv6 | **~7.2G** |
| 我们的租约：VL（单独） | ~6.7G |
| 我们的网关（0 GPU） | 0 |
| 我们释放/空闲 | **0G** |
| MinerU 工作 | ~11–12G（3.4.5 实测；4.4.4 待复测） |

约束：

```text
按用户定稿策略：MinerU 与 PaddleOCR 整卡互斥（即使 VL 6.7G + MinerU ~11G ≈ 18G 能放下，也不共存；内存切片租约属于策略变更）
```

所以 MinerU 和我们的 VL **不能同时工作**；Aster 的租约队列会串行化。PP-OCRv6 0.5G 可以和 VL 共存（约 7.2G），因为它在同一个 PADDLEOCR 租约内。

## 四、我们网关的内部策略

用户 2026-12-12 明确：**加载策略由我们自己定**，以下都允许：

- VL + PP-OCRv6 同时加载；
- 用什么加载什么（按需）；
- 同时加载 / 先后加载；
- 卸载时一起卸载，或分别卸载。

推荐默认策略（可配置）：

```text
拿到租约：
  1. 先起 PP-OCRv6（0.5G，快）
  2. 有 VL 请求时再起 VL（约 6.7G）
     或按配置两个一起起

处理：
  /layout-parsing → VL
  /ocr            → PP-OCRv6
  两个引擎可同时在内部服务

释放/空闲：
  VL + PP-OCRv6 一起卸载
  GPU 0
  网关继续跑（0G），等下一次租约
```

- 网关本身不占 GPU；
- `unload` 后必须实测 GPU 归零（或低于约定阈值）；
- VL 的加载/卸载为数十秒级，网关队列和 UI 轮询要覆盖。

## 五、阻塞点（历史记录，已解决）

### 5.1 跨机租约

我们的网关在 71，中心在 50。跨机租约**已启用**（`/api/cluster/lease/*`，X-Agent-Token 映射 server_id）；71 的实际 server id 是 **`srv-d314847b`**，PADDLEOCR 租约已上线。

已解决：租约 API 为 `/api/cluster/lease/{acquire,release,renew}`（`X-Agent-Token`，server_id 由令牌映射）；
71 的 Agent token 在 `/etc/imagehub/agent.env`；租约域名 **`PADDLEOCR`** 已上线。

### 5.2 VL 接口兼容性

UI 的 `vl16` 是 HPS API：

- 路径：`/layout-parsing`
- payload：`useLayoutDetection` / `mergeTables` / `relevelTitles` / `maxPixels` / `maxNewTokens` / `vlmExtraArgs`

本方案用 PaddleX `PaddleOCR-VL` 作为后端（7862）。**必须先验证 PaddleX VL 是否接受这套路径/字段**；不兼容则网关做字段翻译，不能假设“UI 只改地址”。

> 不要用抓包判断 vl16：当前 `OCR_SERVICE_URL` 指向 `.70:5564`（HPS 已停），不在 71 的抓包范围内；vl16 的契约以 `ocr_client.py` 为准。

### 5.2.1 多页 PDF 的页数上限与超时（必须写进部署配置）

**输入形态**

- `/layout-parsing` 一次请求只接受**一个文件**；
- 该文件可以是**多页 PDF**（`fileType=0`），服务端按页处理，返回 `layoutParsingResults` 按页展开；
- **不支持**一次请求传多张独立图片；多图靠并发请求 + Triton 动态批处理。

**页数上限**

- 当前 70 HPS 的 `pipeline_config.yaml` 已配置：
  ```yaml
  Serving:
    extra:
      max_num_input_imgs: null
  ```
  `null` = 不限制页数；
- PaddleOCR-VL / PaddleX 新版本默认可能只处理前 **10 页或 100 页**；
- **VL-1.8 部署必须显式设置 `Serving.extra.max_num_input_imgs: null`（或 ≥ 实际页数）**，
  否则 195 页招标文件会被截断。

**超时**

- UI `recognize_pdf` 的超时：
  ```python
  timeout = max(300, (num_pages or 50) * ocr_pdf_page_timeout + 60)
  if high_precision: timeout = int(timeout * 1.5)
  ```
  默认 `ocr_pdf_page_timeout=30`：
  - 195 页未传 `num_pages` 时约 **1560s**（高精度 **2340s**）；
  - 如果调用方传入 195 页，则约 **5910s**（高精度 **8865s**）；
- UI 当前调用 `recognize_pdf` 时没有传 `num_pages`，按 50 页估算；建议 `task_engine`
  先用 pypdf 读取实际页数并传入，让超时按 195 页计算。
- 当前 70 HPS 的 `HPS_INFERENCE_TIMEOUT=600`，长 PDF 可能在 UI 之前先超时；
- **VL-1.8 部署必须把服务/网关超时调到 ≥ UI 超时**（建议 ≥ 3600s，或按 195 页实测值）；
- **5562 网关不得设置比 UI 更短的超时**；等租约/加载 VL 的时间要单独计入，或先返回 `task_id/queued`。

**验收**

- 195 页 PDF 全量返回，不能被 `max_num_input_imgs` 截断；
- 服务端/网关不能先于 UI 超时；
- 多页 PDF 的 `restructurePages` / `mergeTables` / `relevelTitles` 仍然生效。

### 5.3 UI 地址是两条，不是一条

要让我们一个网关同时服务 VL 和 PP-OCRv6，UI 需要改 **两个地址**：

| 配置 | 切换后 |
|---|---|
| `MINERU_SERVICE_URL` | `http://192.168.0.71:5555`（不变） |
| `OCR_SERVICE_URL` | `http://192.168.0.71:5562`（VL） |
| `PPOCRV6_SERVICE_URL` | `http://192.168.0.71:5562`（PP-OCRv6） |

- `ppocrv6_service_url` 当前不在管理面板，只在 `.env`；改它需要重启，或把它加入管理面板。
- 旧 `paddleocr-gpu` 在切换后停用，5561 不再对外。

### 5.4 上传等待与超时

- UI 上传超时 600s；
- 网关可能在等 Aster 租约或加载 VL（约 6.7G，数十秒）；
- 建议网关 **先返回 `task_id/queued`，再异步等租约/加载**，不要让 upload 请求挂到 600s 边界；
- 队列等待上限、加载超时、UI 轮询 1800s 要对齐。

### 5.5 网关归属与 SPOF

- 网关是 71 上新增的 0-GPU 进程，负责两个入口、租约申请/释放、引擎 start/stop、健康检查；
- 需要明确：谁实现、谁部署、谁重启；
- 网关挂掉时，VL/PP-OCRv6 两个引擎都不可用；需要 systemd/docker 重启和回滚方案。

### 5.6 VL 部署路线

本方案是 **PaddleX VL-1.8 on 71**（约 6–7G）。另有 **HPS VL on .70 GPU0** 的旧计划。两者是不同运行时/API，需二选一：

- 选 71 PaddleX：跟 MinerU 串行，走本方案；
- 选 .70 HPS：UI 的 `ocr_service_url` 指回 .70:5564，本方案的 VL 部分不实施；但 .70 GPU0/1 是 Aster 受管池，需注册成域或移出。

## 六、部署步骤（71）

### 6.1 模型

- PP-OCRv6：PaddleX 官方检测/识别/方向模型，落到 `/opt/models/PaddlePaddle/PP-OCRv6/`；
- VL 1.8：`PaddlePaddle/PaddleOCR-VL` 及 PP-DocLayout 版面模型，落到 `/opt/models/PaddlePaddle/PaddleOCR-VL/`；
- 只放权重，不放代码；下载校验后原子改名。

### 6.2 容器

| 容器 | 镜像 | 启动 | 端口 |
|---|---|---|---|
| `paddle-ppocrv6` | `paddleocr-v6:gpu`（现有可复用） | `paddlex --serve --pipeline OCR --host 127.0.0.1 --port 7861` | `127.0.0.1:7861` |
| `paddle-vl16` | PaddleX 3.6 镜像（新） | `paddlex --serve --pipeline PaddleOCR-VL --host 127.0.0.1 --port 7862` | `127.0.0.1:7862` |
| `paddle-gateway` | 新（0 GPU） | 监听 `0.0.0.0:5562`，管理租约和引擎 | `0.0.0.0:5562` |

- `paddle-ppocrv6` / `paddle-vl16` 由网关按需 start/stop；`restart=no`；
- 旧 `paddleocr-gpu` 在切换前保持不动，切换后停用；
- MinerU 的 5555/5557 不动。

### 6.3 网关

- 外部 5562：
  - `/layout-parsing` → VL（HPS 兼容或翻译）
  - `/ocr` → PP-OCRv6
  - `/health`
- 向 Aster `acquire` 一个租约（我们是一个租约）；
- 拿到租约后按策略 start/load 引擎；
- 空闲/释放：stop/unload 引擎，`release`；
- **不调用 MinerU 的任何 control/API**（业务上需要 MinerU 的请求由 UI 直接走 5555）。

### 6.4 UI 配置

见 5.3；只改 `.env` 的两个地址，MinerU 不变。

## 七、调度规则

1. Aster 的互斥单位是**租约/域**，不是模型；同一张卡同一时刻一个 active 租约。
2. MinerU 和我们的网关各自申请租约；谁先拿到谁用，另一个等。
3. 我们的租约内部：
   - VL + PP-OCRv6 可同时加载；
   - 可同时/先后/按需加载；
   - 空闲一起或分别卸载；
   - 不做“模型级租约”，也不向 Aster 拆 VL/v6。
4. 不抢占：当前有在途任务时不卸载；切换/让卡等任务自然结束。
5. 失败：
   - 租约等待超时 → `504 queue_timeout`；
   - VL/v6 启动失败 → `503 engine_unavailable`；
   - 租约释放失败 → 重试并告警，不能假装已释放。
6. 空闲 TTL 到期 → 卸载引擎 → 释放租约 → GPU 0。

## 八、风险

- **VL 约 6.7G、加载数十秒**：UI 上传/轮询超时要覆盖；网关先返回 task_id 更稳。
- **VL 页数上限/超时**：默认可能只处理前 10/100 页；必须设 `max_num_input_imgs: null`。
  当前 HPS 超时 600s 可能先于 UI 超时，VL-1.8 要调大。
- **VL API 兼容性未知**：PaddleX VL 与 UI 的 HPS `/layout-parsing` 可能不一致，必须先 PoC。
- 跨机租约已启用（历史风险，已解决）。
- **网关 SPOF**：0 GPU 网关挂了，VL/v6 都不可用。
- **PaddleX 版本**：VL 1.8 需对应 PaddleX 版本（以现网镜像为准）；PP-OCRv6 需 3.7+；镜像/模型要锁版本。
- **旧 5561**：切换后必须停 `paddleocr-gpu`，否则绕过网关。
- **.70 HPS 与本方案二选一**：不要同时维护两条 VL 路线。

## 九、验收清单

- [ ] 71 同一时刻最多一个大引擎（MinerU 或我们的 VL）；
- [ ] 我们的网关只持有一个 PaddleOCR 租约；VL + PP-OCRv6 可在同一租约内同时/按需加载；
- [ ] 我们释放租约后，VL + v6 卸载，GPU 0；
- [ ] UI 的 `mineru`、`vl16`、`ppocrv6` 三个引擎各跑一份 PDF，结果正确；
- [ ] MinerU 和我们的网关互不调用 control；MinerU 需要卡时自己向 Aster 申请并等待；
- [ ] `PPOCRV6_SERVICE_URL` 已切到 5562，旧 5561 已停；
- [ ] VL 的 `/layout-parsing` 兼容性或网关翻译已验证；
- [ ] `max_num_input_imgs: null` 已配置，195 页 PDF 不被截断；
- [ ] 服务端/网关超时 ≥ UI `recognize_pdf` 超时（195 页约 1560s/2340s），不会先于 UI 超时；
- [ ] 上传/排队/加载超时与 UI 600s/1800s 对齐；
- [ ] 回滚：`OCR_SERVICE_URL`/`PPOCRV6_SERVICE_URL` 改回旧地址，启动旧容器，UI 无感。


## 十、Aster 实施记录（2026-12-12 02:10）

- 中心 **0.37.0**：新增 `PADDLEOCR` 域；节点租约接口支持 `PADDLEOCR`；
- Agent 0.7.2 服务清单新增 `paddleocr-vl`（paddle-vl18）、`paddleocr-vlm`
  （paddle-vlm-server）、`ppocrv6`（paddleocr-gpu），可按白名单 docker start/stop；
- 71 新增 `paddleocr-gateway.service`（ocr_gateway 0.3.2），监听 **5562**：
  - `POST /layout-parsing` → `127.0.0.1:7862`（VL），容器 `paddle-vlm-server` + `paddle-vl18`，
    就绪要求 `7862/health` 与 `8118/health` 同时通过；
  - `POST /ocr` → `127.0.0.1:5561`（旧 v6，过渡期常驻，不随空闲停）；
  - `GET /health` → 网关自身；
- 实测：
  - `/ocr` 200（2.2s）；
  - `/layout-parsing` 冷启动 73s 200（vLLM 加载 + 推理）；
  - 空闲 20s 后停 VL 容器、释放 PADDLEOCR 租约（`released=1`），v6 保持运行；
  - 网关 stats：acquire/release 正常，无超时；
- 租约：`PADDLEOCR` 独立租约，与 MinerU 的 `OCR` 租约整卡互斥，由中心串行；
- 剩余：
  - **UI 把 `PPOCRV6_SERVICE_URL` 改到 5562**（`.env`，需重启）；
  - v6 切到新容器（7861）后再把 `/ocr` 指向 7861 并纳入启停，停旧 5561；
  - 50 `local` GPU 账本按无卡修正（settings）；
  - VL 的 195 页上限/超时按 UI 文档配置（`max_num_input_imgs: null`）。


## 十一、2026-12-12 定稿：PADDLEOCR 域边界与 MinerU 范围

- **5562 纯转发、PaddleOCR 侧保活**：PADDLEOCR 域的租约与 VL/v6 生命周期由 PaddleOCR 侧
  的域控制器负责；Aster 的 5562 只做转发与 health，不 acquire/release、不启停容器。
  该形态与分析见 [PaddleOCR-UI接入要求](PaddleOCR-UI接入要求-2026-12-11.md) §十四、§十五。
- **当前实现仍是过渡态**：5562 网关（0.3.x）仍在申请 PADDLEOCR 租约并按 ROUTES 启停 VL 容器；
  在没有明确指令前不改，避免影响现有业务。
- **MinerU 只保留结果展示**：不做 MinerU 的调度，也不做块级（元素级）联动；OCR 的调度
  与生命周期仍按本文已有的 OCR 域规则执行。
- 本次仅文档记录，未修改任何服务/容器/网关配置。


## 十二、Aster 侧控制器模式（2026-12-12，代码完成、未部署）

按 PaddleOCR 侧 §18（选择 B：71 域控制器持租约/保活，5562 纯转发）：

- `ocr_gateway.py` **0.4.0** 新增控制器模式：
  - 配置 `OCR_GATEWAY_CONTROLLER_URL`（仅回环 http）后启用；
  - 业务请求：`POST /ensure{engine,request_id,wait_s}` → `POST /touch(start)` → 转发 →
    每 10s `touch(heartbeat)` → `touch(end)`；
  - ensure 失败：控制器 HTTP 504 / 超时 → 504，其它 → 503，**不直接转发引擎**；
  - `/health` 白名单聚合 controller/engines（只透出 ok/state/ready），返回
    `lifecycle_owner=paddleocr-controller`、`lease_management=false`、
    `container_management=false`；控制器不可达时 `engines_state=unknown`；
  - token 从 `/etc/paddleocr/controller.token`（0600）读取，仅发给回环控制器，
    不跟随重定向、不写日志。
- 审查后收紧（2026-12-12）：
  - 控制器模式只服务 `/layout-parsing`（vl）与 `/ocr`（v6）；其它路径 404，
    不再有“未命中引擎 → 回落本地租约/containers”的入口；ROUTES 键不对应引擎拒绝启动；
  - `touch(start)` 失败 → 503 且不转发；heartbeat 失败写日志；结束前 join heartbeat
    线程，保证 `touch(end)` 是该 `request_id` 的最后一次 touch；
  - 控制器 URL 校验拒绝 userinfo/path/query/fragment；`WAIT_S` 限 1~9000，非法值拒绝启动；
  - 令牌不在建连时立即发送：先按 `/proc/net/tcp{,6}` 的 ESTABLISHED 条目确认本次连接的
    服务端 socket 属主为 `OCR_GATEWAY_CONTROLLER_UID`（默认 0=root），确认失败返回
    `controller_verify_unavailable`/`controller_untrusted`，不发送令牌（防本机端口抢占/冒名）；
    控制器若以非 root 运行，双方需把该变量设为控制器的实际 uid；
  - heartbeat 调用超时 3s；heartbeat 与 `touch(end)` 由同一工作线程顺序发出，
    `end` 失败重试 3 次并写日志，停止请求时等待该线程完成（最多 15s），
    保证 `end` 之后不会再有落后 heartbeat 重新登记活动。
- **默认关闭**：未配置 `OCR_GATEWAY_CONTROLLER_URL` 时，5562 行为完全不变
  （本地租约 + ROUTES containers）。
- 已用 mock 控制器验证：ensure/touch/heartbeat/end 顺序、ensure 503/504 映射、
  start 失败不转发、控制器 socket 属主不符时 503 且不转发、health 白名单
  （不泄漏内部 request_id）、未知路径 404；**未部署到 71，未切换生产**。
- **脱敏日志示例**（P2 联调时用于对照；日志只含 `request_id` 前 8 位，
  不出现令牌、完整 request_id 或控制器内部活动表）：

  ```text
  # 启动（开启控制器模式时多一行；不含令牌）
  ocr-gateway listening on 0.0.0.0:5562 -> http://127.0.0.1:7862 mode=cluster server=srv-d314847b gpu=0
  controller mode: http://127.0.0.1:7870 wait_s=180 uid=0

  # heartbeat 抖动：请求继续，单条告警
  controller heartbeat failed engine=vl request=3f2a9c1d err=timeout

  # end 三次重试仍失败：活动会由控制器按 stale 上限回收
  controller touch(end) failed engine=vl request=3f2a9c1d

  # worker 15s 未结束（异常路径）
  controller touch worker stuck request=3f2a9c1d
  ```

  对客户端只返回 `{"ok": false, "error": "<控制器 error 或 fail-closed 原因>"}`，
  不夹带控制器地址、令牌或活动 ID。
- 已知差距（不假装已满足）：08 UI 发往 5562 之前的全局排队数（`pending_count`）
  未上报，§18.5 的“控制器可见队列”当前不含这部分；`/health` 中的
  `waiting_lease/loading/ready/draining/lease_lost/error` 等状态由控制器返回，
  网关只白名单截断透传，不做取值校验。
- 待 PaddleOCR 侧 P1 完成并提供联调 token 后，再按 §18.7 做 P2 切换；
  当前未创建 `takeover.ok`，未改任何容器/网关配置。

## 十三、P2 并行开发边界与切换条件（PaddleOCR 侧要求，2026-12-12）

PaddleOCR 侧明确：Aster 现在可按 §十八 并行开发，但**只限开发和自测**。本节把该要求
原样落到文档，作为联调与切换的判据；与 §十二 的“未部署”状态一致。

### 13.1 允许（开发 + 自测）

| 项 | Aster 实现 | 状态 |
|---|---|---|
| 5562 纯转发 | 控制器模式只服务 `/layout-parsing`、`/ocr`，其余 404 | 代码完成，默认关闭 |
| 调 `127.0.0.1:7870` 的 `ensure`/`touch` | ensure → touch(start) → 转发 → 10s heartbeat → touch(end) | 代码完成 |
| health 聚合及三个 owner 字段 | `lifecycle_owner`、`lease_management`、`container_management` | 代码完成 |
| 控制器 token 读取与 `X-Controller-Token` | `/etc/paddleocr/controller.token`（0600），仅回环、校验对端 uid | 代码完成 |
| 失败时不绕过 ensure | ensure/start 失败直接 503/504，无回落引擎入口 | 代码完成 |
| 单元测试与脱敏日志示例 | mock 控制器/上游 9 项 + 路由 4 项；日志示例见 §十二 | 完成 |

### 13.2 禁止（2026-12-12 起，直到维护窗口明确授权）

- 不得删除或停用现网旧租约/启停逻辑；
- 不得重启并切换生产网关；
- 不得创建 `/etc/paddleocr/takeover.ok`；
- 不得让网关与 PaddleOCR 控制器同时管理生命周期（双管理）。

现状：71 的 5562 仍是已部署的 0.3.2（本地 PADDLEOCR 租约 + containers），
0.4.0 未部署；上述禁止项均未发生。

### 13.3 切换前置条件

1. PaddleOCR 侧 Task 4/5 完成；
2. 71 DRY_RUN 验证通过；
3. 双方约定维护窗口后整体切换（配置 diff + 回滚路径就位）。

### 13.4 v6 边界

- `/ocr` 上游继续使用 `127.0.0.1:5561`；Aster 不迁移、不管理旧 v6 容器；
- 控制器模式不改变该上游，只在其前面加 ensure/touch 门控。

### 13.5 只读/失败路径联调结果（2026-12-12，未切换）

在 71 上用临时实例（127.0.0.1:15562，非生产 5562）连真实控制器 `127.0.0.1:7870`，
上游用 mock；未创建 takeover.ok，未改控制器状态（前后 `/health` 一致：`lease=null`、
`inflight.total=0`）。

| 检查项 | 结果 |
|---|---|
| `/health` 可达 | 200，controller 0.1.0，`state=idle` |
| `/status` 要求 `X-Controller-Token` | 无令牌 401 `unauthorized`；带令牌 200 |
| `enabled/dry_run/takeover/write_operations_available` | `true/true/false/false` |
| DRY_RUN 下 ensure | 503 `{"error":"write_unavailable"}`，状态不变 |
| DRY_RUN 下 touch | 503 `write_unavailable`，状态不变 |
| 5562 在 ensure 失败时不转发 | 503；mock 上游 0 次命中 |
| 控制器不可达时不转发 | 503 `controller_unreachable`；0 次命中 |
| health 三个 owner 字段 | `lifecycle_owner=paddleocr-controller`，`lease_management=false`，`container_management=false` |
| 日志无 token | 完整 token 字符串未出现在网关日志中 |

联调发现并修正（0.4.0 内，未部署）：

- 控制器 200 响应体不带 `ok`，网关原按 `r.get("ok")` 判成功会误判。
  现以 **HTTP 2xx 即成功**（仅在缺省时补 `ok=true`），避免真实 ensure 成功后仍 503。
- 控制器 `/health` 的引擎字段是 `loaded`（无 `ready`/`state`）。聚合时
  `loaded→ready`，无 `state` 时给 `ready/stopped`。
- 控制面布尔位（`enabled/dry_run/takeover/write_operations_available`）
  **不透出到 5562 `/health`**：该端点免鉴权且对 `0.0.0.0:5562` 暴露；
  联调/运维需查这些值时，直连控制器 `GET /status` 并带 `X-Controller-Token`。
- 修正后实测 `/health`：
  `controller={"ok":true,"state":"idle"}`，`engines={"vl":{"ready":false,"state":"stopped"},
  "v6":{"ready":true,"state":"ready"}}`。

## 二十、生产切换包与回滚（2026-12-12，已准备、未应用）

按 `PaddleOCR-UI接入要求` §十九 准备，**未重启 5562、未创建 takeover.ok**。

### 20.1 包位置（71）

`/root/paddleocr-switch-20261212/`（0700）：

| 路径 | 内容 |
|---|---|
| `backup/ocr_gateway.py.0.3.2` | 现网网关代码（回滚） |
| `backup/paddleocr-gateway.env.0.3.2` | 现网配置（回滚） |
| `backup/paddleocr-gateway.service.0.3.2` | systemd unit |
| `staged/ocr_gateway.py.0.4.0` | 待切换的控制器模式网关 |
| `staged/paddleocr-gateway.env.controller` | 现网 env + 控制器四行 |
| `switch.sh` / `rollback.sh` / `verify.sh` | 切换、回滚、健康检查 |
| `env.diff` / `SHA256SUMS` / `README.md` | 脱敏 diff、校验和、说明 |

### 20.2 配置 diff（脱敏）

```diff
+# ---- Aster controller mode (staged 2026-12-12, not applied) ----
+OCR_GATEWAY_CONTROLLER_URL=http://127.0.0.1:7870
+OCR_GATEWAY_CONTROLLER_TOKEN_FILE=/etc/paddleocr/controller.token
+OCR_GATEWAY_CONTROLLER_UID=0
+OCR_GATEWAY_CONTROLLER_WAIT_S=180
```

旧租约/containers 配置保留在 env 中，控制器模式下代码路径不可达；回滚直接使用备份 env。

### 20.3 两阶段门禁（prepare / activate）

旧 `switch.sh` 单阶段先要求控制器真实接管，而控制器启动对账又要求新 5562 的
owner 三字段，形成循环依赖；已禁用并保留为
`switch.single-stage.sh.disabled`。现行流程见 `PaddleOCR-UI接入要求` §19.8。

**prepare.sh（阶段一）**

1. 包 `SHA256SUMS` 校验通过；
2. `/etc/paddleocr/controller.token` 存在、root 属主、0600/0400、非空，
   且用该 token 调 `GET /status` 返回 200（token 走 0600 curl 配置，不进 argv）；
3. `takeover.ok` 不存在（除非显式 `--allow-existing-ok`）；
4. 控制器 `/health`：`enabled=true`、`dry_run=true`、`takeover=false`、
   `write_operations_available=false`、`inflight.total=0`、
   `ensure_waiters=0`、`state=idle|ready`；
5. 当前 5562 为 idle 0.3.x（`serving=0`、`lease=false`），或已经是正确的
   0.4.0（幂等退出）；
6. 安装 0.4.0 + controller env，重启 5562；
7. 新 `/health`：`ok=true`、`gateway=0.4.0`、
   `lifecycle_owner=paddleocr-controller`、`lease_management=false`、
   `container_management=false`、`controller.ok=true`、`engines_state=known`；
8. 默认发一个 `POST /layout-parsing` 空请求，要求 503/504，证明 DRY_RUN 下
   业务 fail-closed、不命中上游（可用 `--skip-failclosed-probe` 跳过）；
9. 安装/重启/健康/探针任一失败，自动恢复 prepare 前备份并记录
   `state=rolled_back`。

**activate.sh（阶段二）**

1. `state=prepared`；
2. `takeover.ok` 存在、root 属主、非 group/world 可写；
3. 控制器：`enabled=true`、`dry_run=false`、`takeover=true`、
   `write_operations_available=true`、`inflight.total=0`、
   `ensure_waiters=0`、`state=idle|ready|serving`；token 经 `/status` 返回 200；
4. 5562：owner 三字段 + `gateway=0.4.0` + `controller.ok=true` +
   `engines_state=known`；
5. 可选 `--probe-cmd` 真实冷/热业务探针；失败自动调用 `rollback.sh`。

**rollback.sh（顺序固定）**

1. 先移除 `takeover.ok`；
2. 轮询控制器，直到 `takeover=false`、`write_operations_available=false`、
   `inflight.total=0`、`ensure_waiters=0`、`lease=null`；或控制器不可达且
   `paddleocr-controller` unit 不是 active；
3. 只有第 2 步通过才恢复 0.3.2、重启 5562、校验
   `/health` 为 `gateway=0.3.2`；
4. 控制器仍在 takeover（或不可达但 active）时**拒绝恢复**并退出 3，
   避免旧网关与控制器双管理。

脚本不修改 `/etc/paddleocr/controller.env`、不重启控制器、不创建
`takeover.ok`；控制器配置由 PaddleOCR 侧负责。

### 20.4 执行顺序（维护窗口）

1. 双方确认无活跃任务；PaddleOCR 控制器处于 `enabled=true,dry_run=true`；
2. 执行 `/root/paddleocr-switch-20261212/prepare.sh`；
3. PaddleOCR 侧设置 `DRY_RUN=0/TAKEOVER=1`，创建 `takeover.ok`，重启控制器；
4. 执行 `/root/paddleocr-switch-20261212/activate.sh`；联合验收时可加
   `--probe-cmd '...'` 跑真实 VL/v6 请求；
5. `verify.sh` 留证；按 §19.6 第 6 步做 VL/v6 冷/热、长请求、单引擎空闲与
   GPU 校验/release 联合验收；
6. 回写 §19.7：版本、脱敏 diff、health、ensure/touch 日志、回滚说明。

### 20.5 回滚

```bash
/root/paddleocr-switch-20261212/rollback.sh --reason "manual rollback"
```

先移除 `takeover.ok`，等控制器 `takeover=false/write=false/inflight=0/
lease=null`，再恢复 0.3.2 代码 + env + unit、重启 `paddleocr-gateway`、
检查 `/health`。控制器仍接管时脚本拒绝恢复（exit 3）；请 PaddleOCR 侧先
切回 `DRY_RUN=1/TAKEOVER=0` 并重启。08 地址与 MinerU 不动。

### 20.6 当前状态

- 生产 5562：0.3.2，仍走旧租约/容器管理；**未重启、未切换**；
- 控制器：`enabled=true, dry_run=true, takeover=false, write_operations_available=false`
  （2026-12-12 23:43 只读复核）；
- `takeover.ok`：不存在；
- 切换包：`2026.12.12-2-two-stage`，已准备、未应用；
- 旧单阶段 `switch.sh` 已替换为拒绝入口，旧脚本留作
  `switch.single-stage.sh.disabled`。

### 20.7 门禁实测与测试（2026-12-12 23:43）

**真实环境只读门禁**（未重启 5562、未改控制器）：

| 输入 | 门禁 | 结果 |
|---|---|---|
| 控制器当前 `/health`（dry_run=true） | `prepare-controller` | ok |
| 控制器 `/status` + 0600 token | token 鉴权 | HTTP 200 |
| 控制器当前 `/health` | `rollback-controller` | ok |
| 控制器当前 `/health`（dry_run=true） | `activate-controller` | 预期失败：`dry_run!=false`、`takeover!=true`、`write_operations_available!=true` |
| 5562 当前 `/health`（0.3.2） | `prepare-old-gateway` | ok |
| 5562 当前 `/health`（0.3.2） | `prepare-gateway` | 预期失败：缺 owner 三字段、版本非 0.4.0 |

**沙箱测试**（临时目录 + stub curl/systemctl，不碰生产）：

- `python3 -m unittest discover -s tests -p 'test_*.py'`：30 项通过；
- `bash tests/run.sh`：13 项通过，覆盖：
  prepare 成功/幂等/owner 缺失自动回滚/篡改包拒绝/token 被拒拒绝；
  activate 成功/缺 takeover.ok 拒绝/write 不可用拒绝；
  rollback 仍接管时拒绝、退出接管后恢复、控制器不可达且 inactive 时恢复；
  verify 脱敏；旧单阶段脚本拒绝执行。

**prepare 阶段 5562 `/health` 契约示例**（沙箱夹具，未在生产激活）：

```json
{
  "ok": true,
  "gateway": "0.4.0",
  "domain": "PADDLEOCR",
  "lifecycle_owner": "paddleocr-controller",
  "lease_management": false,
  "container_management": false,
  "controller": {"ok": true, "state": "idle"},
  "engines": {
    "vl": {"ready": false, "state": "stopped"},
    "v6": {"ready": true, "state": "ready"}
  },
  "engines_state": "known"
}
```

**脱敏配置 diff**（仍只新增控制器四行，无 token/密码）：

```diff
+# ---- Aster controller mode (staged 2026-12-12, not applied) ----
+OCR_GATEWAY_CONTROLLER_URL=http://127.0.0.1:7870
+OCR_GATEWAY_CONTROLLER_TOKEN_FILE=/etc/paddleocr/controller.token
+OCR_GATEWAY_CONTROLLER_UID=0
+OCR_GATEWAY_CONTROLLER_WAIT_S=180
```

**旧管理路径关闭证明**：0.4.0 在 `OCR_GATEWAY_CONTROLLER_URL` 配置后只走
`_serve_controller`（ensure/touch + 转发 7862/5561），`/health` 固定返回
`lease_management=false`、`container_management=false`；旧租约/containers
代码路径不可达，旧 env 仅保留给回滚。生产 0.3.2 未变更，因此当前仍由旧路径
管理；上述关闭证明在 prepare 部署后生效。

**未执行**：未重启生产 5562、未创建 `takeover.ok`、未修改控制器 env/重启
控制器、未执行真实 acquire/start/stop/release，08 UI 地址与 MinerU 未动。
