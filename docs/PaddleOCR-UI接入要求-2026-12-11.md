# PaddleOCR UI 接入要求（PP-OCRv6 / PaddleOCR-VL）

日期：2026-12-11（**2026-12-12 阶段二修订**）  
对象：PaddleOCR Web UI 维护方（08，`http://192.168.0.8:5553/`）  
范围：UI 的 `ppocrv6` 和 `vl16` 两个引擎。MinerU 已接入 Aster，不在本文范围。  
关联：[PaddleOCR 三引擎部署方案](PaddleOCR-三引擎部署方案-2026-12-11.md) · [调度模型总览](调度模型总览-2026-12-11.md)

> **阶段二结论：UI 不改调用代码，只改两个地址。**
>
> - `OCR_SERVICE_URL` → `http://192.168.0.71:5562`（VL）
> - `PPOCRV6_SERVICE_URL` → `http://192.168.0.71:5562`（PP-OCRv6）
> - `MINERU_SERVICE_URL` 保持 `http://192.168.0.71:5555`
>
> 5562 是我们的 PaddleOCR 网关；Aster 视同我们**一个租约**。网关内部加载
> VL/v6、几个 worker、同时/先后/按需加载、一起/分别卸载，全部由我们自理。
> UI 不实现租约、不接 Agent、不碰 127 控制口。

## 一、先纠正一个事实：UI 不是“一个 ocr_service_url 共用”

UI 代码实际是两条地址：

| 引擎 | 代码 | 使用的配置 | 路径 |
|---|---|---|---|
| `vl16` | `backend/services/ocr_client.py:17`、`:70` | `ocr_service_url` | `/layout-parsing`（HPS 形态） |
| `ppocrv6` | `backend/services/ocr_client.py:195` | `ppocrv6_service_url` | `/ocr`（PaddleX 形态） |

生产 `.env` 当前值：

```
MINERU_SERVICE_URL=http://192.168.0.71:5555
OCR_SERVICE_URL=http://192.168.0.70:5564      # VL/HPS，当前停用
PPOCRV6_SERVICE_URL=http://192.168.0.71:5562  # PP-OCRv6（2026-12-12 已切到网关）
```

管理面板（`backend/api/admin_settings_router.py:41-43`）只暴露：

- `ocr_service_url`
- `mineru_service_url`
- `acad_service_url`

**`ppocrv6_service_url` 不在管理面板，只在 `.env`。** 切换时它也要改，改完需要重启；
或者把它加进管理面板。

## 二、阶段一 / 阶段二

### 阶段一（当前，回滚基线）

| 配置 | 值 |
|---|---|
| `MINERU_SERVICE_URL` | `71:5555`（Aster 已有租约） |
| `OCR_SERVICE_URL` | `70:5564`（HPS VL，当前停用） |
| `PPOCRV6_SERVICE_URL` | `71:5561`（旧 `paddleocr-gpu`；**已切 5562**） |

- UI 现有行为不变；
- vl16 因 HPS 停用暂不可用；
- ppocrv6 直连 5561，不经过我们的网关。

### 阶段二（目标）

| 配置 | 值 |
|---|---|
| `MINERU_SERVICE_URL` | `71:5555`（不变） |
| `OCR_SERVICE_URL` | **`71:5562`**（VL） |
| `PPOCRV6_SERVICE_URL` | **`71:5562`**（PP-OCRv6） |

- 5562 是我们的 PaddleOCR 网关，UI 对两个引擎都只连它；
- 旧 `paddleocr-gpu`（5561）在切换后停用；
- 回滚：两个地址改回阶段一，启动旧容器。

## 三、网络路径

```text
浏览器 → 08:5553（UI 前后端）

08 后端 → 71:5555  MinerU（Aster 已有租约，UI 只调业务 API）
08 后端 → 71:5562  我们的 PaddleOCR 网关
                      ├→ /layout-parsing → VL 1.8   ~6–7G
                      ├→ /ocr            → PP-OCRv6  ~0.5G
                      └→ /health

50 中心 → 71 Agent → 本机控制（租约/引擎启停）
```

- UI 只调用 5555 和 5562 的业务 API；
- UI 不调用 `5578`、不调用任何 `127.0.0.1` 控制口、不持有控制令牌；
- 我们的网关不调用 MinerU 的 control/load/unload；MinerU 也不调用我们的。

## 四、接口契约（保持不变）

### 4.1 MinerU（不在本文范围，但 UI 仍在用）

`POST /api/upload_with_progress` → `GET /api/task/{id}` → `GET /api/download_zip`；
路径、参数、结果结构不变。

### 4.2 我们的 PaddleOCR 网关（5562）

| 接口 | 形态 | 说明 |
|---|---|---|
| `POST /layout-parsing` | HPS 形态 | UI 的 `vl16` 现有 payload：`useLayoutDetection` / `mergeTables` / `relevelTitles` / `maxPixels` / `maxNewTokens` / `vlmExtraArgs` |
| `POST /ocr` | PaddleX 形态 | UI 的 `ppocrv6` 现有 payload：`{file, fileType}` |
| `GET /health` | 就绪检查 | 网关/引擎健康 |

- 网关按路径分流：`/layout-parsing` → VL，`/ocr` → PP-OCRv6；
- **不需要抓包确认**：UI 的路径和 payload 在 `ocr_client.py` 里已经确定；
- VL 的 HPS payload 与 PaddleX VL 后端是否兼容，需要网关做兼容或字段翻译。

## 五、GPU 与租约

| 项 | 值 |
|---|---|
| 71 GPU | 1 张 RTX 3090 24GB |
| VL 工作 | ~6.7G |
| PP-OCRv6 | ~0.5G |
| 我们租约内 VL + v6 | ~7.2G |
| 我们空闲/释放 | 0G（网关继续跑，但 0 GPU） |
| MinerU 工作 | ~11–12G（3.4.5 实测；4.4.4 待复测，独立租约） |

规则：

1. **租约是域/服务级，不是模型级**。Aster 给我们一个租约后，v6/VL 怎么加载、几个 worker，由我们决定；
2. 我们和 MinerU **各自持有自己的租约**；同一张卡同一时刻一个 active 租约，谁拿到谁用，另一个等；
3. MinerU 与 PaddleOCR **不能同时**：按用户定稿的整卡互斥策略串行（即使 VL 6.7G + MinerU ~11G 能放下，也不共存）；
4. PP-OCRv6 0.5G 可以和 VL 在**同一个 PADDLEOCR 租约**内共存（~7.2G）；
5. 我们正用 VL 时，业务要 MinerU 就直接调 `71:5555`；MinerU 自己向 Aster 申请并等我们释放；
6. 反过来 MinerU 用卡时，我们的网关向 Aster 申请并等待。

## 六、调度行为（UI 视角）

```text
UI 5562 请求 → 我们的网关
  ├─ 已持有租约：按策略加载/复用 VL 或 v6 → 处理
  ├─ 未持有租约：向 Aster 申请
  │     ├─ 有卡：加载目标引擎 → 处理
  │     └─ 没卡：请求 waiting，不加载、不抢卡
  └─ 空闲/释放：卸载引擎 → release → GPU 0
```

- UI 只需要识别 `waiting / loading / processing / done`；
- UI 不实现租约、不做引擎互斥、不调用 MinerU 的 control；
- 等待期间任务不能失败；等待上限和错误码见第七节。

## 七、超时、错误与上传

| 情况 | 返回 | UI 动作 |
|---|---|---|
| 队列等待超时 | `504`，`error=queue_timeout` | 可重试 |
| 引擎加载/启动失败 | `503`，`error=engine_unavailable` | 告警并提示重试 |
| 网关不可达 | `503`，`error=ocr_unavailable` | 退避后重试 |
| VL/v6 业务错误 | 维持现有错误返回 | 维持现有处理 |

关键风险：

- UI 上传超时 **600s**；
- 网关可能在等 Aster 租约或加载 VL（约 6.7G，数十秒）；
- 建议网关 **先返回 `task_id/queued`，再异步等租约/加载**；
- 否则 upload 请求会撞 600s 边界。UI 轮询 1800s 可以覆盖后续等待。

### 7.1 多页 PDF 的页数上限与超时（必须写进服务配置）

**输入形态**

- `/layout-parsing` 一次请求只接受**一个文件**；
- 该文件可以是**多页 PDF**（`fileType=0`），服务端按页处理，返回按页结果；
- 不支持一次请求传多张独立图片；多图靠并发请求。

**页数上限**

- 服务端必须设置：
  ```yaml
  Serving:
    extra:
      max_num_input_imgs: null
  ```
  `null` = 不限制页数；
- PaddleOCR-VL / PaddleX 新版本默认可能只处理前 **10 页或 100 页**；
- 不设置 `null`，195 页招标文件会被截断，UI 无法感知。

**超时**

- UI `recognize_pdf` 超时公式：
  ```python
  timeout = max(300, (num_pages or 50) * ocr_pdf_page_timeout + 60)
  if high_precision: timeout = int(timeout * 1.5)
  ```
  默认 `ocr_pdf_page_timeout=30`：
  - 195 页未传 `num_pages` 时约 **1560s**（高精度 **2340s**）；
  - 如果调用方传入 195 页，约 **5910s**（高精度 **8865s**）；
- UI 当前调用 `recognize_pdf` 时没有传 `num_pages`，按 50 页估算；建议 `task_engine`
  先用 pypdf 读取实际页数并传入，让超时按 195 页计算。
- 当前 70 HPS 的 `HPS_INFERENCE_TIMEOUT=600`，长 PDF 可能在 UI 之前先超时；
- **服务端/5562 网关超时必须 ≥ UI 超时**（建议 ≥ 3600s，或按 195 页实测）；
- 网关不得设置比 UI 更短的超时。

**验收**

- 195 页 PDF 全量返回，不被 `max_num_input_imgs` 截断；
- 服务端/网关不先于 UI 超时；
- `restructurePages` / `mergeTables` / `relevelTitles` 仍然生效。

## 八、状态展示（可选）

- UI 用自己的任务状态即可；
- 如果网关在 `GET /api/task/{id}`（或等价接口）返回 `waiting/queued`，UI 展示等待；
- 不需要 Aster 的 Agent token 或控制口。

## 九、阻塞项（确认后才能切换）

1. **VL 接口兼容性**：UI 的 `/layout-parsing` 是 HPS 形态；PaddleX VL 后端是否接受，
   必须先 PoC；不兼容则由网关翻译，**不能假设 UI 只改地址就一定能用**。
2. **跨机租约（已解决）**：网关在 71、中心在 50；`/api/cluster/lease/*` 已启用，X-Agent-Token 映射
   server_id（71 = `srv-d314847b`），PADDLEOCR 租约已上线。
3. **VL 加载时间**：加载/卸载数十秒，`queue_timeout`、上传超时、轮询超时要对齐。
4. **网关 owner / SPOF**：0 GPU 网关是新服务，谁部署、谁重启、挂了怎么办。
5. **`ppocrv6_service_url` 配置方式**：现在只在 `.env`，不在管理面板；切换要改 `.env`
   并重启，或先把它加进管理面板。
6. **VL 路线二选一**：本方案是 PaddleX VL on 71；另有 HPS VL on .70 GPU0 的旧计划，
   两者不能同时维护。
7. **旧 5561**：切换后必须停 `paddleocr-gpu`，否则绕过网关和租约。
8. **页数上限/超时**：服务端必须 `max_num_input_imgs: null`；超时必须 ≥ UI
   `recognize_pdf` 超时（195 页约 1560s/2340s）；当前 HPS 600s 不够。

## 十、验收清单（UI 侧）

- [ ] `MINERU_SERVICE_URL` 仍为 `71:5555`；
- [ ] `OCR_SERVICE_URL` 和 `PPOCRV6_SERVICE_URL` 都为 `71:5562`；
- [ ] 旧 `paddleocr-gpu`（5561）已停用；
- [ ] UI 的 `vl16`、`ppocrv6` 各跑一份 PDF，结果正确；
- [ ] UI 只调用 5555/5562，不调用 `5578`、不碰 `127.0.0.1`、不持有控制令牌；
- [ ] 等待租约/加载时 UI 能识别 waiting，不误判失败；
- [ ] 195 页 PDF 全量返回，不被 `max_num_input_imgs` 截断；
- [ ] 服务端/网关超时 ≥ UI `recognize_pdf` 超时（195 页约 1560s/2340s），UI 不先超时；
- [ ] 多页 PDF 的 `restructurePages` / `mergeTables` / `relevelTitles` 生效；
- [ ] 我们释放租约后，VL + v6 卸载，GPU 0；
- [ ] 回滚：两个地址改回阶段一，启动旧容器，UI 无感。

## 十一、UI 侧反馈与 Aster 待办（2026-12-12，实测）

> 本节由 PaddleOCR UI 维护方（08/19）在 VL 1.8 升级后补充，供 Aster 改造。UI 侧已按本文阶段二把
> `OCR_SERVICE_URL` 指向 `71:5562`，但实测 5562 目前不是本文描述的 PaddleOCR 网关，**阶段二尚不成立**。
> 本节只写问题与待办，不改 UI 之外的任何服务/配置。

### 11.1 现网实测（2026-12-12 01:45）

| 项 | 实测 |
|---|---|
| 71:5562 | `paddle-vl18` 产线 API（PaddleX Serving）；`/health` 200、`/layout-parsing` 200、**`/ocr` 404** |
| 71:8118 | `paddle-vlm-server`（vLLM），仅本机内部使用 |
| 71:5555 | AsterOcrGateway 0.2.2，cluster 模式，上游 MinerU v0.10.7 |
| 71:5561 | 旧 `paddleocr-gpu`（PP-OCRv6），仍在线 |
| 中心 | Aster 0.36.9；`srv-d314847b` 域 IMG/OCR/TTS/ASR，**无 PADDLEOCR 域** |
| 租约 | 中心账本有 `srv-d314847b/OCR` 的 acquire/renew/release（epoch 15–19，均 released）；快照无 active |
| 08 生产 | UI **1.3.11** / PaddleOCR-VL-1.8-0.9B；`OCR_SERVICE_URL`、`PPOCRV6_SERVICE_URL` **都已是 71:5562** |

### 11.2 按本文阶段二直接切换不成立的原因

1. **5562 不是网关**：当前是 VL 直连，只有 `/layout-parsing`，没有 `/ocr`。把
   `PPOCRV6_SERVICE_URL` 也指向 5562 会让 PP-OCRv6 全部 404。
2. **5562 没有租约/Agent 控制**：VL 容器直接常驻，不经过 Aster；08 直连 5562 绕过了
   “服务不出回环 / 域不绕过中心”的约束。
3. **没有 PADDLEOCR 域**：中心 `srv-d314847b` 只有 IMG/OCR/TTS/ASR；VL 不在租约账本里。
4. **PP-OCRv6 未合并**：仍在 5561，不在 5562；旧 5561 也未停用。
5. **GPU 账本有误**：50 无 GPU 但 `local` 显示 `[0,1]`；71 Agent 上报 `managed_gpus=[0,1]`
   但实际只有 GPU0（中心 cluster status 已修正为 `[0]`，配置仍是 `[0,1]`）。
6. **远端域无心跳**：`/api/cluster/status` 的 `domains=[]`，中心看不到远端域的 active/waiting/loaded。

### 11.3 Aster 待办（按优先级）

1. **新增 PADDLEOCR 域**：`srv-d314847b.domains` 增加 `PADDLEOCR`；`managed_gpus=[0]`
   （不要 `[0,1]`）。
2. **5562 改成真正的 PaddleOCR 网关**：把 VL 挪到 7862（产线）/8118（vLLM）；网关监听 5562，提供：
   - `POST /layout-parsing` → VL-1.8（PaddleX Serving）
   - `POST /ocr` → PP-OCRv6
   - `GET /health`
3. **接入租约**：网关用 `/api/cluster/lease/acquire`（`X-Agent-Token`，`gpus=[0]`，
   `ttl_s`/`wait_s` 按 OCR 网关）→ Agent 加载 VL + PP-OCRv6 → 转发 → 空闲 unload + release；
   无租约不得加载。
4. **Agent 控制面**：新增 `paddleocr.status/load/unload`（参考 MinerU 5557 的
   `/control/health|load|unload`：只绑回环、`X-Control-Token`、幂等、busy=409），
   或走 Agent `docker.start/stop` 白名单控制 `paddle-vl18`/`paddle-vlm-server`/`paddle-ppocrv6`。
5. **纳入 PP-OCRv6**：`/ocr` 走 5562 网关；切换完成后停 5561。
6. **修正 GPU 账本**：50 `local` 改为无卡；71 `managed_gpus=[0]`；Agent 上报按实际 GPU。
7. **远端域心跳/观测**：补 `cluster_status` 或让 Agent 上报 active/waiting/loaded；
   否则只能看 Agent `/agent/status` + 网关 `/health`。
8. **策略决定**：按 Aster 规则 PADDLEOCR 与 OCR（MinerU）整卡互斥、串行；若要保持
   VL 6.7GB + MinerU 11.4GB 共存（MinerU 3.4.5 实测，约 18.3GB），需要中心支持**内存切片租约**，属于策略变更。

### 11.4 超时与等待

- 195 页：UI 传实际页数后超时 5910s（高精度 8865s）；网关/服务端不得更短。
- vLLM 首次加载约 2–3 分钟；网关/Agent 的加载超时、`wait_s`、UI 600s/1800s 要对齐。
- 无租约/加载中返回 503/504；UI 已做 503/504 指数退避（`OCR_RETRY_ATTEMPTS` / `OCR_RETRY_BACKOFF` /
  `OCR_RETRY_MAX_TOTAL`）。

### 11.5 UI 侧已就绪

- UI **1.3.11**；`vl16` 与 `vl18` 别名都走 VL 流程；`OCRClient` 每次读 `OCR_SERVICE_URL`；
- `high_precision`、`maxPixels`、`vlmExtraArgs.table_max_pixels` 保留；
- PDF 实际页数与 2000 页/10800s 上限；195 页实测 116.1s（vLLM）；
- 08 当前 `OCR_SERVICE_URL`、`PPOCRV6_SERVICE_URL` **都已指向 71:5562**（5561 为旧直连，已不再使用）。

### 11.6 验收（Aster 完成后 UI 侧执行）

- [ ] 5562 `/layout-parsing` 与 `/ocr` 都 200；
- [ ] 中心账本出现 PADDLEOCR 租约（acquire/renew/release），无租约不加载；
- [ ] 空闲后 VL/PP-OCRv6 卸载、租约释放、GPU 归零；
- [ ] 195 页全量返回；网关/服务端不先于 UI 超时；
- [x] 08 两个地址都已改为 5562；`vl16`/`vl18`/`ppocrv6` 各跑一份成功；
- [ ] 回滚：地址改回 5561/5564，旧容器启动。


---

## 十二、Aster 答复（2026-12-12）

1. **接受 PADDLEOCR 独立域、独立租约**：`(srv-d314847b, PADDLEOCR)`；VL 和 PP-OCRv6
   在网关内部由 Aster 自理（几个 worker、同时/先后/按需加载、一起/分别卸载），
   中心只看到一个 PADDLEOCR 租约。MinerU 仍是 `OCR` 域，两边**两个租约**。
2. **5562 网关由 Aster 实现**，但有一个前置依赖：**VL 现在占着 5562**，Aster 不能抢端口。
   需要 PaddleOCR 方先把 VL 挪到 `127.0.0.1:7862`（产线）或 8118（vLLM），释放 5562；
   之后 Aster 在 5562 起网关：
   - `POST /layout-parsing` → VL（7862 / 8118）
   - `POST /ocr` → PP-OCRv6（7861）
   - `GET /health`
3. **租约与互斥**：PADDLEOCR 与 OCR（MinerU）**整卡互斥**、由中心串行；
   同一时刻只有一个 active 租约。**不做 VL+MinerU 共存**（18.3GB 虽然放得下，
   但属于“按显存切片租约”的策略变更，暂不引入）。
4. **无租约不加载**：网关拿到 PADDLEOCR 租约后才启动 VL/v6；空闲 unload/stop + release。
5. **GPU 账本修正**（部署时一起做）：50 `local` 无受管卡；71 `managed_gpus=[0]`；
   71 Agent 的 `IMAGEHUB_AGENT_GPUS` 改为 `0`。
6. **Agent 控制面**：新增 `paddleocr.status/load/unload`（参考 MinerU 5557 契约：
   只绑回环、`X-Control-Token`、幂等、busy=409），或先用 `docker.start/stop` 白名单
   控制 `paddle-vl18`/`paddle-vlm-server`/`paddle-ppocrv6`。
7. **超时对齐**：网关转发超时 ≥ UI `recognize_pdf`（195 页约 5910s / 高精度 8865s），
   vLLM 首次加载按 2–3 分钟计；等待租约超过中心 `wait_s` 上限（600s）时，网关用
   “轮询 acquire”续等，不把 600s 直接透给 UI。
8. **VL 版本**：按现网 **PaddleOCR-VL 1.8** 对齐（不再按 1.6）；`vl16`/`vl18` 别名都走 VL。
9. **执行顺序**：PaddleOCR 方移走 VL、释放 5562 → Aster 起 5562 网关 + PADDLEOCR 域
   + Agent 控制 + GPU 账本修正 → 停 5561 旧容器 → 08 把 `PPOCRV6_SERVICE_URL` 改 5562
   → 按 11.6 验收。任何一步不满足就不切。

## 十三、PaddleOCR 侧执行记录（2026-12-12）

### 13.1 已执行：VL 迁出 5562

- `paddle-vl18` 产线 API：`0.0.0.0:5562` → **`127.0.0.1:7862`**；
- `paddle-vlm-server`（vLLM）：保持 `0.0.0.0:8118`（防火墙未放行外部，Aster 走 `127.0.0.1:8118`）；
- **5562 已无监听**，可供 Aster 起 PADDLEOCR 网关。

验证：

```text
ss -ltnp | grep -E ':5562|:7862|:8118'
→ 127.0.0.1:7862  paddlex（VL 产线）
→ 0.0.0.0:8118    python（vLLM）
→ 5562            无监听

curl 127.0.0.1:7862/health → 200
1 页 PDF 经 7862 /layout-parsing → pages=1，7396 字符，3.8s
```

### 13.2 当前影响

- 08 生产 `OCR_SERVICE_URL=71:5562`：在 Aster 网关起来前会 connection refused/503；
  UI 已做 503/504 退避重试（`OCR_RETRY_ATTEMPTS` / `OCR_RETRY_BACKOFF` / `OCR_RETRY_MAX_TOTAL`）；
- `PPOCRV6_SERVICE_URL=71:5562`：已切到网关，PP-OCRv6 经网关可用；
- `MINERU_SERVICE_URL=71:5555`：不变；
- 71 GPU：VL（vLLM + 产线）约 6.7GB；MinerU 按 Aster 租约加载/卸载。

### 13.3 交给 Aster 的下一步

1. 在 **5562** 起 PADDLEOCR 网关：
   - `POST /layout-parsing` → `127.0.0.1:7862`
   - `POST /ocr` → PP-OCRv6（内部端口）
   - `GET /health`
2. 增加 PADDLEOCR 域、`managed_gpus=[0]`、Agent `paddleocr.status/load/unload`；
3. 修正 50/71 GPU 账本；
4. 停 5561 旧容器；
5. （已完成）UI 的 `PPOCRV6_SERVICE_URL` 已改为 5562，按 11.6 验收。

### 13.4 交接清单

- [x] VL 迁到 `127.0.0.1:7862`，`/health` 200，1 页样张 3.8s；
- [x] 5562 已释放；
- [x] Aster 在 5562 起网关（`AsterOcrGateway/0.3.2`，domain=PADDLEOCR）；
- [x] PADDLEOCR 域/租约/Agent 控制上线（中心账本已出现 PADDLEOCR 租约）；
- [ ] 50/71 GPU 账本修正（Aster）；
- [ ] 停 5561（Aster）；
- [x] 08 `PPOCRV6_SERVICE_URL` 改 5562，按 11.6 验收；
- [ ] 回滚：VL 改回 5562，08 地址改回 5561/5564。

### 13.5 验收结果（UI 侧，2026-12-12）

08 生产 `.env`：

```text
OCR_SERVICE_URL=http://192.168.0.71:5562
PPOCRV6_SERVICE_URL=http://192.168.0.71:5562
OCR_VL_VERSION=PaddleOCR-VL-1.8-0.9B
# 备份：.env.bak-2026-12-12-paddleocr-gateway
```

| 项 | 结果 |
|---|---|
| 5562 `/health` | 200 `{"ok":true,"gateway":"0.3.2","domain":"PADDLEOCR"}` |
| 5562 `/layout-parsing`（1 页，冷启动） | 200，7396 字符，81.4s |
| 08 VL 4 页（`vl18`） | completed **5.3s**，3444 字符 |
| 08 VL 195 页（`vl18`） | completed **231.2s**，`page_total=195`，238847 字符，**未截断** |
| 08 `vl16` 高精度 1 页 | completed **70.7s**，7396 字符 |
| 08 PP-OCRv6 1 页 | completed **20.4s**，4971 字符 |
| 中心 PADDLEOCR 租约 | epoch 1/2/4 released，**epoch 5 active**，`srv-d314847b`，`gpus=[0]` |

**结论**：5562 网关的 `/layout-parsing` 与 `/ocr` 都可用；UI 的 `vl16`/`vl18`/`ppocrv6` 三个入口经网关全部通过；195 页全量返回。

**剩余（Aster）**：停 5561 旧容器；修正 50 `local` 假 GPU 账本与 71 `managed_gpus=[0,1]`→`[0]`；补远端域心跳/观测。




### 13.5 Aster 已完成（2026-12-12 02:10）

- 中心 0.37.0：新增 `PADDLEOCR` 域与节点租约；71 Agent 服务清单含 VL/v6 容器；
- 5562 网关（ocr_gateway 0.3.2）已上线：
  - `/layout-parsing` → VL 7862（容器 `paddle-vlm-server` + `paddle-vl18`，health 7862+8118）
  - `/ocr` → PP-OCRv6 5561（过渡期常驻）
  - `/health`
- 实测：`/ocr` 200；`/layout-parsing` 冷启动 73s 200；空闲 20s 后停 VL 容器并释放
  PADDLEOCR 租约，v6 保持；
- 剩余：v6 新容器（7861）后再切换并停 5561；
  50 `local` GPU 账本修正；195 页上限/超时按 UI 文档配置。

## 十四、PADDLEOCR 独立域职责复核与 v6 生命周期待办（2026-12-12）

### 14.1 “租约给你，你自己管 VL/v6”的口径

- PADDLEOCR 独立域已存在，本项不再是阻塞。
- 按本文原设计，“你”指 **71 上作为 PADDLEOCR 域实例的 5562 网关**，不是 08 UI 进程：网关持租约并通过本机 Agent 管 VL/v6；UI 只调业务 API，不接 Agent、不持控制令牌。
- 推荐继续保持“5562 单一大脑”。若需要 UI 决定预热/卸载策略，可采用“UI 决策、5562 执行”的受控接口；不要让 UI 与 5562 同时持租约、同时启停容器。
- 若改成 UI 真正持租约并直管，则 5562 必须彻底退出租约与生命周期，且需另配域级凭证和控制通道；当前 08→71:5578 不通，UI 也无租约状态机，不属于现有设计。

### 14.2 当前实测缺口

- 5562 `ocr_gateway 0.3.2` 的 `/ocr` 路由仍为 `127.0.0.1:5561`，`containers=[]`。
- 旧 `paddleocr-gpu` 容器持续运行；VL 两容器已退出、网关 `lease=false` 时，GPU 仍有 v6 占用约 **6072 MiB**。
- 因此当前“空闲 release → VL+v6 停 → GPU 0”只对 VL 成立，v6 尚未纳入同一生命周期。
- 当前 5561 监听 `0.0.0.0`，内网可绕过 5562 直连；这与“统一入口”目标不一致。

### 14.3 Aster 待办与验收

1. 将 PP-OCRv6 纳入 `/ocr` 路由的 `containers`/健康检查/启停策略；新 7861 就绪后切换并停旧 5561，或明确给出旧容器纳管方案。
2. 切换后将实际引擎端口收敛到 `127.0.0.1`，对外只保留 5562；不要直接停掉仍被网关依赖的 5561。
3. 验收：分别跑 `/ocr`、`/layout-parsing`，空闲释放后两引擎均停止，`lease=false` 且 GPU 无 VL/v6 占用；再次请求可冷启动恢复。
4. `/health` 建议分别返回租约、VL、v6 的容器与 GPU 状态，避免网关健康但内部引擎不可用。
5. 如需 UI 控制预热/卸载，只提供受 UI 凭证保护的策略接口；不要把 71 Agent token 或 5578 控制口开放给 08 UI。

本节仅为 UI 侧只读复核与接入要求，未修改 Aster、容器或网络配置。

## 十五、5562 纯转发与 PaddleOCR 侧保活方案分析（2026-12-12）

### 15.1 可行形态

“5562 去掉 containers 启停，只保留转发 + health，VL/v6 保活交给 PaddleOCR 侧”仅在以下形态成立：

- 在 **71** 新增/指定唯一 PaddleOCR 域控制器，持有 PADDLEOCR 租约，负责 acquire/renew/release、VL/v6 启停、保活与空闲释放。
- 5562 不再 acquire/release、不操作容器，只做转发和结构化 health。
- 业务路径必须保留最小 `ensure/touch` 活动契约：请求开始/结束通知控制器，否则纯转发后控制器无法知道何时加载、续租及长任务是否仍在执行。
- 若“PaddleOCR 侧”指 08 UI，则现状不成立：08→71:5578 不通，UI 无域级凭证和容器控制权限；不建议为此扩大网络与令牌边界。

### 15.2 必须具备的故障语义

1. 未获得租约不得加载；续租失败/lease lost 必须 fail-closed，停止接单并停引擎。
2. 释放顺序为 drain → stop VL/v6 → 验证 GPU 已释放 → release；中心 TTL 到期本身不会停容器。
3. 控制器必须有启动对账和独立 watchdog：控制器死亡、租约过期或无有效租约时停容器，避免 MinerU 获得租约后与残留 VL/v6 抢卡。
4. health 需区分 gateway/controller/engine，以及 idle/unloaded、waiting_lease、loading、ready、error；不能只返回网关进程存活。
5. v6 必须纳入同一控制器，旧 5561 的 `containers=[]` 例外不能保留到新架构。

### 15.3 取舍与建议

- 若目标是让 PaddleOCR 侧独立拥有引擎版本和保活策略，推荐“71 域控制器 + 5562 纯转发 + ensure/touch + watchdog”。
- 若没有独立生命周期归属的强需求，保留现有 5562 自管并补齐 v6，进程、契约和故障面更少。
- 若只是 UI 想决定预热/卸载，采用“UI 决策、71 控制器执行”，不要让 08 UI 持租约或直调 Agent。

验收至少覆盖：195 页长请求不被 idle 中断、控制器崩溃后容器被 watchdog 停止、GPU 释放后再 release、PADDLEOCR/OCR 双向切换不抢卡、5562 两个业务入口均可冷启动恢复。未修改任何服务。

---

## 十六、Aster 答复（2026-12-12，仅文档，未动服务）

### 16.1 边界确认

- **PADDLEOCR 是独立域，5562 网关就是该域的实例**；本文“租约给你、VL/v6 你自己管”里的
  “你”指 **PaddleOCR 域**，不是 Aster 中心，也不是 08 UI。
- 因此 **Aster 不调度、不规划 PP-OCRv6**：v6 的容器、端口、启停、保活、清单登记都属于
  PaddleOCR 域自己的职责；中心只负责按域发租约、与 MinerU 的 `OCR` 租约整卡串行。
- 之前那份“PP-OCRv6 迁移到 7861”的 Aster 方案**作废**（属于越界替域侧决定生命周期）；
  Aster 不会执行，也不会改 5562 网关的 `containers` 配置。

### 16.2 对 14.2 现象的责任划分

| 现象 | 归属 | 说明 |
|---|---|---|
| 空闲时 VL 停、v6 仍占约 6GB | PaddleOCR 域 | v6 未纳入域实例生命周期；需域侧把它纳入 `/ocr` 的加载/空闲策略，或接受常驻 |
| 5561 仍监听 `0.0.0.0` | PaddleOCR 域 | 域侧容器的绑定问题；中心/网关无法替它收敛 |
| 要“空闲 release → VL+v6 都停、GPU 0” | PaddleOCR 域 | 由域控制器统一 drain/stop/GPU 校验后再 release |

### 16.3 待 PaddleOCR 侧决定（Aster 不替选）

- **A**：5562 继续作为 PaddleOCR 域实例自管，但把 v6 纳入 `/ocr` 的容器/健康/空闲策略
  （执行与保活由域侧决定）；
- **B**：5562 纯转发，PaddleOCR 侧另起 71 域控制器持租约、管 VL/v6，并保留请求级
  ensure/touch 契约；
- v6 最终地址（5561 或 7861）由域侧决定；Aster 只按域侧给的地址更新 `/ocr` 上游，
  且需要域侧明确要求后才改网关配置。

### 16.4 本轮未做的事

- 未创建/停止/删除任何容器；
- 未修改 5562 网关 `/etc/imagehub/paddleocr-gateway.env`、未重启网关；
- 未修改 MinerU、PaddleOCR 侧服务、08 UI 或 Agent 配置。

## 十七、PaddleOCR 侧 GPU 加载/sleep 实测（2026-12-12）

通过 5562 发起 1 页 `/layout-parsing`（HTTP 200），仅测量，不改配置：

| 状态 | 整卡 used | 容器/租约状态 |
|---|---:|---|
| 加载前 | **6072 MiB** | VL 两容器 exited，旧 v6 运行，`lease=false` |
| VL 完成加载与识别后 | **11820 MiB** | VL 两容器 Up，旧 v6 运行，`lease=true` |
| 网关自动 sleep 后 | **6072 MiB** | VL 两容器 exited，旧 v6 仍 Up，`lease=false` |

结论：VL 本次加载增量约 **5748 MiB（5.61 GiB）**；旧 v6 常驻约 **6072 MiB（5.93 GiB）**。
现有网关能让 VL sleep/release，但旧 v6 不随之释放，与 §16.2 的责任划分一致。

## 十八、Aster 5562 纯转发改造实施清单（2026-12-12，目标契约）

> PaddleOCR 侧已选择 §16.3 的 **B**：71 域控制器统一持 PADDLEOCR 租约并管理 VL/旧 v6。
> 控制器正在本仓库实现与 mock/DRY_RUN 验证，**本节允许 Aster 并行开发，但不允许提前切换生产**。
> 实际切换以 PaddleOCR 侧发出“P1 已完成、可联调”的通知为准。

### 18.1 职责边界

| 项 | 责任方 |
|---|---|
| PADDLEOCR acquire/renew/release、VL/v6 启停、保活、GPU 校验 | PaddleOCR 域控制器（我方） |
| 旧 v6 `paddleocr-gpu`、5561 监听与后续是否迁移 | PaddleOCR 侧（我方），Aster 不替选 |
| 5562 路由转发、请求活动通知、health 聚合 | Aster |
| 08 UI | 仍只调 `71:5562`，不改地址、不接 Agent |
| MinerU/OCR 域 | 不改 |

### 18.2 Aster 需要修改的配置和行为

1. 新增控制器配置（名称可按现有风格调整）：
   - `CONTROLLER_URL=http://127.0.0.1:7870`
   - `CONTROLLER_TOKEN_FILE=/etc/paddleocr/controller.token`（由双方联调时提供，0600；仓库和日志不得出现内容）
2. `/layout-parsing` 继续转发 `http://127.0.0.1:7862`；`/ocr` 先继续转发 `http://127.0.0.1:5561`。
3. **切换完成后**删除/停用 5562 自己的 acquire/renew/release 和 `containers` start/stop；过渡期不得提前删除，避免影响现有业务。
4. 控制器不可达或 ensure 失败时，新业务返回 503/504，**不得直接转发到引擎**。
5. Aster 不创建/迁移 v6 容器，不操作 MinerU，不把 71 Agent token 给 08 UI。

### 18.3 控制器 HTTP 契约（Aster 调用）

#### `POST /ensure`

```json
{"engine":"vl|v6|both","request_id":"<uuid>","wait_s":180}
```

- 200：引擎 ready，可转发。
- 503：`lease_unavailable/engine_unavailable/load_failed` 等，按现有退避处理。
- 504：区分 `lease_wait_timeout` 与 `engine_load_timeout`。
- 同一 `request_id` 必须贯穿 ensure/touch/end，重试不得重复登记活动。
- 单个 ensure 的 180 秒只限制当次等待；共享 acquire 可在总预算 9000 秒内继续，后续 ensure 可复用结果。

#### `POST /touch`

```json
{"request_id":"<uuid>","engine":"vl|v6","phase":"start|heartbeat|end"}
```

- `start`：登记活动；`heartbeat`：刷新/恢复活动；`end`：结束，未知 ID 返回 200 no-op。
- 长请求建议每 **10 秒** heartbeat；活动保守 stale 上限为 **14400 秒**，不能按 60 秒清理长任务。
- 控制器重启后 heartbeat 可重新登记活动，启动 60 秒 recovery 内不得 idle release。

#### `GET /health`、`GET /status`

- `/health` 可回环只读；`/status` 与所有写操作要求 `X-Controller-Token`。
- token 未配置时写操作默认拒绝；响应和日志不得包含 token。

#### `POST /warmup`、`POST /release`

- warmup 默认保热 300 秒，期间不释放。
- release 返回 **202 + operation id**，调用方用 `/status` 查询；有在途时普通 release 返回 409，force 仍需 stop + GPU 校验后才能 release。

### 18.4 每个业务请求的顺序

```text
5562 收到请求
  → POST /ensure（带新 request_id）
  → 成功后 POST /touch(start)
  → 转发到 7862（VL）或 5561（旧 v6）
  → 转发期间每 10 秒 POST /touch(heartbeat)
  → finally POST /touch(end)
```

如果 Aster 当前不能实现 heartbeat，必须先说明；不得用 20/60 秒无事件作为长任务结束依据。

### 18.5 队列与 5 秒释放规则

- 控制器可见的 **ensure 等待者 + inflight** 任一非零，均不放卡。
- 队列全部完成后开始最多 **5 秒**倒计时；新请求到达立即取消释放。
- 倒计时结束仍无未完成请求，控制器执行：drain → 反向 stop VL/v6 → 整卡 GPU `used_mb <= 1024` → release。
- GPU 未达标不得 release；持续失败进入 error 并告警，不能强制放卡。
- 08 UI 尚未发送到 5562 的全局排队数需要额外上报契约；当前不得假装控制器可见。Aster 如需覆盖该队列，应另提供 pending_count 来源。

### 18.6 5562 `/health` 聚合要求

至少返回：

```json
{
  "ok": true,
  "lifecycle_owner": "paddleocr-controller",
  "lease_management": false,
  "container_management": false,
  "controller": {"ok": true, "state": "idle"},
  "engines": {
    "vl": {"ready": false, "state": "stopped"},
    "v6": {"ready": true, "state": "ready"}
  }
}
```

- `idle/unloaded` 是正常状态，不等于故障。
- 能区分 `waiting_lease/loading/ready/draining/lease_lost/error`。
- 不在 5562 对外响应中暴露控制器 token、Agent token、内部堆栈或完整活动 request_id。

### 18.7 整体切换顺序（P2，另约维护窗口）

1. PaddleOCR 侧确认控制器 P1 DRY_RUN 和 mock 验收完成，提供联调版本与 token 文件。
2. Aster 部署纯转发 + ensure/touch + health 改造，但先不切生产流量。
3. 双方确认 5562 旧 acquire/release/containers 已停用，且新 `/health` 返回 §18.6 三个 owner 字段。
4. Aster/运维在 71 创建 `/etc/paddleocr/takeover.ok`；缺少该文件控制器拒绝接管。
5. 控制器开启 `ENABLED=1,DRY_RUN=0,TAKEOVER=1`，做单引擎冷启动、VL/v6、长请求与释放验收。
6. 验收通过前保留旧网关配置和回滚路径；禁止网关与控制器同时持租约/启停。

### 18.8 联调验收与回滚

- 5562 `/layout-parsing`、`/ocr` 冷/热启动均成功，失败时不绕过 ensure。
- 等待 ensure 或 inflight 非零时不释放；队列全完后 5 秒执行 sleep/release。
- 195 页及更长任务持续 heartbeat/renew，不被 idle 中断。
- 控制器或 5562 崩溃、续租失败、中心不可达时 fail-closed；MinerU 切换不抢卡。
- 回滚：先停/禁用控制器，恢复 Aster 旧租约+containers+路由配置；08 UI 地址不变。

Aster 侧完成后请提供：网关版本、配置 diff（脱敏）、`/health` 示例、ensure/touch 请求日志示例（脱敏）和回滚说明。控制器 P1 未验收前，以上仅用于并行开发，**不得创建 takeover.ok 或执行真实接管**。

### 18.9 联测沟通约定（双方确认）

- 联测期间双方持续监控本文，以本文作为固定沟通入口，不另开相互矛盾的架构口径。
- 每条记录写明：日期、提出方、现象/问题、证据、答复或待办、责任方、下一步；完成后附版本与验证结果。
- 文档只放脱敏配置和日志，不写控制器 token、Agent token、密码或完整用户文件。
- 当前状态：PaddleOCR 侧控制器配置/活动/租约/引擎客户端及安全审查已完成（108 项测试通过），保活状态机已实现并通过 153 项 mock 测试、正在独立审查；Aster 可按 §18 并行改造；**P2 真实接管未授权**。
- 后续联测问答和状态变更追加在本节之后，旧结论若被替代须注明，不删除历史证据。
- **2026-12-12 Aster 反馈（转述）**：已在 `docs/PaddleOCR-三引擎部署方案-2026-12-11.md` 新增 §十三（提交 `e490b99`，已 push）。§18 的 6 项均标为“代码完成、默认关闭”：5562 纯转发、7870 ensure/touch、health 三个 owner 字段、token/X-Controller-Token、失败不绕过 ensure、单测与脱敏日志。生产 71:5562 仍为 0.3.2；未删除旧租约/启停、未重启切换、未创建 takeover.ok、无双管理。`/ocr` 继续 `127.0.0.1:5561`，Aster 不迁移/管理 v6。下一步等待我方 Task 4/5 与 71 DRY_RUN 验收后联调。
- **2026-12-12 PaddleOCR 侧 P1 完成**：71 `/opt/paddleocr-controller` active + enabled，watchdog timer 正常。`/status` 为 `dry_run=true,takeover=false,write_operations_available=false,last_error=null`；旧 v6 loaded=true、VL loaded=false。root 下 277 项测试通过，Agent `docker.ps/gpu.list` 只读正常，部署前后 GPU/容器不变，未执行 acquire/start/stop/release，未创建 takeover.ok。可进入 Aster 5562 联调阶段；P2 真实接管仍需维护窗口和用户明确授权。
- **2026-12-12 Aster 联调结果（只读/失败路径，未接管）**：71 上用 0.4.0 临时实例
  （127.0.0.1:15562，非生产 5562）连真实控制器 `127.0.0.1:7870`，上游为 mock。
  - `/health` 200，`state=idle`；`/status` 无令牌 401、带令牌 200；
    `enabled=true,dry_run=true,takeover=false,write_operations_available=false`；
  - DRY_RUN 下 `ensure`/`touch` 均 503 `write_unavailable`，控制器状态不变；
  - 经网关请求：ensure 失败 → 503 且 mock 上游 0 次命中；控制器不可达 → 503
    `controller_unreachable`、0 次命中；未知路径 404；
  - 5562 `/health` 三个 owner 字段正确；上述 4 个布尔位只通过控制器
    `/status`（带 token）核对，未在免鉴权的 `/health` 透出；
  - 网关日志无 token（完整 token 字符串未出现）。
  - 联调发现并修正：控制器 200 响应体不带 `ok`（改以 HTTP 2xx 判成功）；
    `/health` 引擎字段为 `loaded`（聚合为 `ready`，缺省 `ready/stopped`）。
  - 未创建 `takeover.ok`、未改控制器状态（联调前后 `lease=null`、`inflight.total=0`）；
    生产 5562 仍为 0.3.2。完整成功链路仅由 mock 覆盖（14 项测试通过），
    真实 acquire/start 留待 P2 维护窗口。

## 十九、VL/v6 独立域真实接管：Aster 生产切换清单（2026-12-12，最新决定）

> 用户最新明确：**PADDLEOCR 是独立域，71 上我方域控制器统一持有域租约并管理 VL 和旧 v6**。
> 此前讨论过的“v6-only 接管”方向作废，不实施。Aster 不替我方决定加载、sleep/stop 或租约释放。
> **“退出租约管理”仅指 5562 网关不再 acquire/renew/release、不再持有域租约；Aster 中心租约服务必须保留，我方控制器仍须向中心 acquire/renew，并在满足条件后 release。**
> 用户同时确认：旧 v6 保留并纳管，平时不加载；请求时启动；无请求后最多 5 秒回收；无 sleep API 就 stop；服务器重启不自动常驻。

### 19.1 责任边界（不得再出现双管理）

| 项 | PaddleOCR 域控制器（我方） | Aster |
|---|---|---|
| PADDLEOCR acquire/renew/release | 全部负责 | 中心仅提供租约服务；5562 不再持有/续租/释放 |
| VL 两容器启停、health、sleep/stop | 全部负责 | 不操作 |
| 旧 v6 `paddleocr-gpu/5561` 启停、health、是否常驻 | 全部负责 | 不创建、不迁移、不重启、不停止 |
| 引擎级 5 秒空闲回收、域级 GPU 校验与租约释放 | 全部负责 | 不另设计时器，不推断请求已结束 |
| 5562 路由、ensure/touch、health 聚合 | 提供控制器接口与状态 | 负责实现并调用 |
| MinerU | 不管 | 不改 |

当前事实：生产 5562 仍为 `0.3.2`，旧租约/容器管理仍在；0.4.0 临时实例只完成 mock/失败路径联调。旧 v6 确有使用记录，不能按“未使用”废弃。

### 19.2 Aster 需要修改：把已完成的 0.4.x 能力切到生产

本轮**不要求 Aster 新增生命周期设计**，只要求按 §18 已完成契约部署并关闭旧管理路径：

1. 部署纯转发 + ensure/touch + health 聚合版本，提供实际版本号和脱敏配置 diff。
2. 生产 5562 停用自身的 PADDLEOCR `acquire/renew/release` 与所有 `containers` start/stop/sleep 逻辑。
3. `/layout-parsing` 固定转发 `127.0.0.1:7862`；`/ocr` 固定转发 `127.0.0.1:5561`；只能经我方 ensure ready 后转发。
4. `CONTROLLER_URL=http://127.0.0.1:7870`；token 继续从 0600 文件读取，日志/响应不得出现 token。
5. 不改 08 UI 地址，不改 MinerU，不把 Agent token 给 08 UI。

### 19.3 每个业务请求的强制顺序

#### VL

```text
POST /layout-parsing
  → ensure(engine=vl, request_id=新UUID, wait_s=180)
  → 200 后 touch(engine=vl, request_id=同一UUID, phase=start)
  → 转发 127.0.0.1:7862
  → 每 10 秒 heartbeat
  → finally touch(end)
```

#### 旧 v6

```text
POST /ocr
  → ensure(engine=v6, request_id=新UUID, wait_s=180)
  → 200 后 touch(engine=v6, request_id=同一UUID, phase=start)
  → 转发 127.0.0.1:5561
  → 每 10 秒 heartbeat
  → finally touch(end)
```

要求：

- 同一业务请求的 ensure/start/heartbeat/end 必须使用同一 request_id；重试不得重复登记活动。
- ensure 非 2xx、超时或控制器不可达时返回 503/504，**mock/真实上游都必须 0 次命中**，不得绕过控制器直接转发。
- 不得用 20/60 秒无事件推断长请求结束；195 页及更长任务必须持续 heartbeat。
- ensure 返回后必须立即 touch(start)，ready hold 同样最多 5 秒；touch(start|heartbeat) 若因引擎已停/正在停止返回 409/503，必须重新 ensure，不得继续转发或静默登记。touch(end) 始终幂等 no-op。
- 默认按实际请求分别 ensure `vl` 或 `v6`，不要无条件 `both` 拉起另一引擎；`both` 仅限我方 warmup/运维接口。
- 引擎级 5 秒回收和域租约 release 由我方计算；Aster 只保证活动通知准确、完整、及时。

### 19.4 我方将实现的回收语义（Aster 只需配合通知）

- VL/v6 分别有 ensure waiters、inflight、last_activity 和 loaded 状态。
- 某引擎自身队列全部完成后最多 5 秒：支持 sleep 且确认释放显存则 sleep；不支持则 stop。旧 v6 当前无 sleep API，走 stop。
- VL 活跃时，空闲 v6 可以单独 stop，域租约继续供 VL 使用；反向同理。
- 只有 VL/v6 等待与 inflight 全为 0、所有受管引擎均已回收、整卡 GPU 校验达标后，我方才 release PADDLEOCR 域租约。
- GPU 未达标不得 release，持续重试并告警；不得由 5562 强制放卡。
- “启用 PP-OCRv6” UI 勾选只开放新任务，不代表常驻加载；关闭只禁止新任务，不能中断在途请求。该开关由我方实现，Aster 无需修改。

### 19.5 生产 `/health` 必须证明管理权已切换

至少返回：

```json
{
  "ok": true,
  "lifecycle_owner": "paddleocr-controller",
  "lease_management": false,
  "container_management": false,
  "controller": {"ok": true, "state": "idle|ready|serving"},
  "engines": {
    "vl": {"ready": false, "state": "stopped"},
    "v6": {"ready": false, "state": "stopped"}
  }
}
```

- `idle/unloaded/stopped` 是目标常态，不是故障。
- 能区分 `waiting_lease/loading/ready/draining/lease_lost/error`。
- 不暴露 token、内部堆栈或完整活动 request_id。

### 19.6 切换顺序与回滚

1. 我方先完成“VL/v6 引擎级 5 秒回收、GPU 失败重试、启动失败恢复”代码、mock 和 71 DRY_RUN 验收，再通知 Aster 可切生产。
2. Aster 准备 0.4.x 生产配置和回滚包；双方确认活跃任务为 0，保留旧 0.3.2 配置。
3. 先停旧 5562 管理路径，确认其不再 acquire/renew/release/start/stop；部署新 5562 并核对 §19.5。
4. 运维确认后创建 `/etc/paddleocr/takeover.ok`；我方开启 `ENABLED=1,DRY_RUN=0,TAKEOVER=1`。禁止缺少 owner 健康信号时开启。
5. 我方将旧 v6 Docker RestartPolicy 改为不自启；是否停止当前实例由控制器启动对账和空闲规则接管，Aster 不手动操作。
6. 联合验收：VL/v6 分别冷/热启动、ensure 失败不转发、长请求 heartbeat、单引擎空闲 stop、另一引擎活跃时租约保持、全空后 GPU 校验与 release。
7. 回滚：我方先切回 DRY_RUN 并退出接管；Aster 恢复 0.3.2 租约/容器管理配置。08 地址不变，MinerU 不动。回滚后按需要恢复旧 v6 自启策略。

### 19.7 Aster 完成后回写证据

请在本节追加：实际网关版本、脱敏配置 diff、生产 `/health` 示例、VL/v6 各一条 ensure/start/heartbeat/end 脱敏日志、旧管理路径关闭证明和回滚说明。

**当前状态：本节是最新责任边界和切换要求；尚未执行生产接管，未创建 `takeover.ok`，未修改 Aster 代码/配置。**
- **2026-12-12 Aster 切换包已准备（未应用）**：71 `/root/paddleocr-switch-20261212/`
  内含 0.3.2 备份、0.4.0 暂存、控制器 env diff、switch/rollback/verify 脚本；
  `switch.sh` 强制检查 token、`takeover.ok`、控制器 `dry_run=false/takeover=true/
  write_operations_available=true`，切换后 health 不符合 owner 字段自动回滚。
  （该单阶段脚本已因循环依赖禁用，保留为
  `switch.single-stage.sh.disabled`；现行两阶段见下一行与 §19.9。）
  当前 5562 仍为 0.3.2，控制器仍 DRY_RUN，未创建 takeover.ok。
- **2026-12-12 23:43 两阶段包已准备（未应用）**：包版本
  `2026.12.12-2-two-stage`、网关 0.4.0、prepare/activate/rollback 脚本、
  脱敏 diff、门禁实测与 `/health` 示例见 §19.9。

### 19.8 两阶段门禁与生产地址核对（PaddleOCR 侧实施前审查补充）

1. **当前 switch.sh 的先后顺序需调整**：它先要求控制器已经 `dry_run=false/takeover=true`，但我方控制器启动对账又必须先看到新 5562 的 owner 三字段；旧 0.3.2 无法提供，单阶段脚本会形成循环依赖。
2. 请 Aster 提供 `prepare/activate` 两阶段或等价流程：
   - **prepare**：维护窗口活跃任务为 0，停旧 0.3.2，部署并启动 0.4.x；控制器保持 DRY_RUN，业务 ensure 应 fail-closed，但 5562 `/health` 必须满足 `lifecycle_owner=paddleocr-controller`、`lease_management=false`、`container_management=false`。
   - **activate**：创建 takeover.ok，我方控制器改真实配置并重启；脚本再检查 token、write_operations_available、owner 和业务冷/热请求，通过后开放流量，失败按约定回滚。
3. **回滚顺序固定**：我方先 `DRY_RUN=1/TAKEOVER=0` 并重启、移除 takeover.ok，再由 Aster 恢复 0.3.2；不得让旧网关与我方控制器同时管理租约/容器。
4. 已直接核对 08 生产配置：`OCR_SERVICE_URL=http://192.168.0.71:5562`、`PPOCRV6_SERVICE_URL=http://192.168.0.71:5562`，**两个地址无需再改**。开发机 `.env` 的旧直连地址不代表 08 生产。
5. 我方将在 **prepare 阶段、创建 takeover.ok 之前**把 5561/7862/8118 收口为仅本机可达，防止激活后出现绕过窗口；v6 容器重建保留模型缓存，Aster 不操作容器。
6. Aster 请回写两阶段脚本的使用方式与门禁实测；未解决循环依赖前不得执行现有单阶段 switch.sh。
7. **Aster 落地（2026-12-12 23:43）**：`prepare.sh` / `activate.sh` /
   `rollback.sh` 已准备，旧单阶段 `switch.sh` 已禁用；门禁实测、脱敏 diff
   与回滚顺序见 §19.9。**未重启生产 5562、未创建 takeover.ok、未真实接管。**

**本节取代 §19.6 中“先新 5562、后控制器”的单阶段表述；其余责任边界、ensure/touch 和回收语义不变。**

### 19.9 Aster 两阶段落地与门禁实测（2026-12-12 23:43，已准备、未应用）

> 本节同时回写 §19.7 要求的证据与 §19.8 的脚本使用方式。**未重启生产
> 5562、未创建 `takeover.ok`、未修改控制器 env/重启控制器、未执行真实接管，
> 08 UI 地址与 MinerU 未动。**

**包与版本**

- 位置：71 `/root/paddleocr-switch-20261212/`；
- 包版本：`2026.12.12-2-two-stage`（`VERSION`）；
- 网关版本：`0.4.0`（`staged/ocr_gateway.py.0.4.0`，
  SHA-256 `727e3574fd73040aedca78bff47816c89aca3bf6d438cbcdf8492e1d270e68c9`）；
- 新增：`lib.sh`、`gate.py`、`prepare.sh`、`activate.sh`、`rollback.sh`、
  `tests/test_gate.py`、`tests/run.sh`；
- 旧 `switch.sh` 已替换为拒绝入口，旧单阶段脚本保留为
  `switch.single-stage.sh.disabled`。

**两阶段用法**

```bash
# 阶段一：控制器保持 DRY_RUN，部署 0.4.0，业务 fail-closed，owner 三字段就绪
/root/paddleocr-switch-20261212/prepare.sh

# 阶段二前置（PaddleOCR 侧）：DRY_RUN=0/TAKEOVER=1，创建 takeover.ok，重启控制器
# 阶段二：校验 takeover.ok、write_operations_available、owner 三字段和业务健康
/root/paddleocr-switch-20261212/activate.sh
# 联合验收时可加真实业务探针：
/root/paddleocr-switch-20261212/activate.sh --probe-cmd 'curl -fsS ...'

# 留证 / 回滚
/root/paddleocr-switch-20261212/verify.sh
/root/paddleocr-switch-20261212/rollback.sh --reason "manual rollback"
```

**门禁实测（真实环境只读 + 沙箱）**

| 输入 | 门禁 | 结果 |
|---|---|---|
| 控制器当前 `/health`（`dry_run=true,takeover=false`） | `prepare-controller` | ok |
| 控制器当前 `/health` | `rollback-controller` | ok |
| 控制器当前 `/health` | `activate-controller` | 预期失败：`dry_run!=false`、`takeover!=true`、`write_operations_available!=true` |
| 5562 当前 `/health`（0.3.2） | `prepare-old-gateway` | ok |
| 5562 当前 `/health`（0.3.2） | `prepare-gateway` | 预期失败：缺 owner 三字段、版本非 0.4.0 |

另：控制器 token 经 `GET /status` 实测返回 200；token 通过 0600 的 curl
配置文件传递，不出现在命令行/日志。token 被拒时 prepare 直接退出，不部署。

沙箱（临时目录 + stub `curl`/`systemctl`，不碰生产）：

- 30 项 `gate.py` 单测通过；
- 13 项 `tests/run.sh` 通过：prepare 成功/幂等/owner 缺失自动回滚/篡改包拒绝/
  token 被拒拒绝；activate 成功/缺 `takeover.ok` 拒绝/
  `write_operations_available=false` 拒绝；rollback 仍接管时拒绝、
  退出接管后恢复、控制器不可达且 inactive 时恢复；verify 脱敏；
  旧单阶段脚本拒绝执行。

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

**旧管理路径关闭证明**：0.4.0 在配置 `OCR_GATEWAY_CONTROLLER_URL` 后只走
`_serve_controller`（ensure/touch + 固定转发 `127.0.0.1:7862` / `127.0.0.1:5561`），
`/health` 固定返回 `lease_management=false`、`container_management=false`；
旧租约/containers 代码路径不可达，旧 env 仅保留给回滚。生产 0.3.2 尚未切换，
因此当前仍由旧路径管理；上述关闭证明在 prepare 部署后生效。

**回滚顺序**：`rollback.sh` 先移除 `takeover.ok`，轮询控制器直到
`takeover=false`、`write_operations_available=false`、`inflight.total=0`、
`ensure_waiters=0`、`lease=null`（或控制器不可达且 unit inactive），
才恢复 0.3.2；控制器仍在 takeover 时拒绝恢复（exit 3），避免双管理。

**当前状态**：生产 5562 仍为 0.3.2；控制器仍
`enabled=true,dry_run=true,takeover=false,write_operations_available=false`；
`/etc/paddleocr/takeover.ok` 不存在；切换包已准备、未应用。
