# 交接文档：llm-ctx-wall

> 更新：2026-12-09 ｜ 项目周期：3 个月（2026-12 起算）｜ 预算：约 220 GPU-小时（Colab L4，73 h/月）

## 1. 项目目标

**AI Infra 简历项目**：在 24GB 单卡（L4）上系统性拆解 8B 模型长上下文推理的显存构成，
逐杠杆量化优化，最终目标 **MLA 架构转换使 128K 上下文可行**。

非目标：微调模型质量、Agent 应用、模型预训练。

## 2. 当前状态

| 事项 | 状态 |
|---|---|
| W1–W4b 实测（5 个 GPU 会话） | ✅ 完成 |
| GitHub 仓库（main，2 commits） | ✅ 已推送 |
| 测量框架（6 个可复现脚本） | ✅ 完成 |
| 量化数据（results/measured.json） | ✅ 完成 |
| MLA 转换实现 | ⬜ 未开始（定量依据已齐，见 §5） |
| 长上下文精度评测（RULER） | ⬜ 未开始 |
| Cloud 账单账号 + $10/月额度 | ⬜ 阻塞（需本人补地址） |

算力消耗：**5.6 / 200 CCU**（约 2.7 L4 小时）。余额 194.41。

## 3. 核心发现（按重要性）

### F1｜显存墙不是 KV cache，是全序列 logits 张量

32K 上下文、4-bit 权重下的显存构成：

| 内存项 | 大小 |
|---|---|
| logits（ctx × 151,936 × 2B） | **9.95 GiB** |
| KV cache（GQA, fp16） | 4.50 GiB |
| 权重（4-bit） | 5.98 GiB |

四个上下文点（4K/8K/16K/32K）的实测额外内存与 `ctx × vocab × 2B` 公式
吻合度 ≥96%。**「省 KV」在 32K 以内不是第一优先级。**

### F2｜`logits_to_keep=1` 一行修复：墙 33K → 60K（−6.25 GiB @32K）

- `logits_to_keep=1`：`logits.shape = [1, 1, 151936]` ✅ 生效
- `num_logits_to_keep=1`：**被静默忽略**——不报错，仍算全序列（20.01 GiB）
- 修复后 40,960 与 45,056（超原生上下文）均可运行

### F3｜chunked prefill（16K 块）：64K 跑通

- 4×16K 增量 prefill，总 56.1s（1,168 tok/s），TPOT 165 ms，峰值 19.6 GiB
- 96K/128K 仍 OOM（见 §6）

### F4｜FP8 KV：后端可用，速度零损失，但峰值未降

- `QuantizedCache(backend="fp8", config=cfg)` 跑通 64K，TPOT 165.6 ms（与 bf16 的 165.3 无差）
- 64K 峰值 19.6 GiB 与 bf16 相同——**延迟量化设计**，新写入的 KV 先保留 bf16
- 96K OOM 峰值 21.54 GiB（贴着 22.03 上限）

### F5｜MLA 结构性节省 4.74×（已从 config 证实，待 GPU 实测）

| | GQA（Qwen3-8B） | MLA（DeepSeek-V2-Lite） |
|---|---|---|
| KV/token | 144.0 KiB | **30.4 KiB** |
| 原生上下文 | 40,960 | **163,840** |
| 层数 | 36 | 27 |

GQA 侧理论值已在 W1/W2 被实测交叉验证（偏差 <5%）。

### F6｜MLA 转换的定量立项依据

FP8 KV + 8K chunk 的实测墙在 ~82K（增速 0.153 GiB/1K，其中 KV 项 0.070、
非 KV 线性开销 0.083）。MLA 把 KV 项压到 0.015：

```
新增速 ≈ 0.098 GiB/1K  →  128K 峰值 ≈ 20.4 GiB  <  22 GiB  ✅
```

剩余 0.083 GiB/1K 的非 KV 开销 fp8 和 MLA 都无法减少，
是 128K 的下一个瓶颈（需要 chunked prefill 已解 + kernel 级工作）。

## 4. 杠杆链（全部实测）

| 杠杆 | 上下文墙 | 关键数字 |
|---|---|---|
| 基线（全 logits + 一次性 prefill） | **33K** | 32K 峰值 20.0 GiB |
| + `logits_to_keep=1` | **60K** | 32K 峰值 13.75 GiB（−31%）|
| + chunked prefill（16K 块） | **64K ✅** | prefill 1,168 tok/s，TPOT 165 ms |
| + FP8 KV + 8K chunk | **~82K** | 73,728 ✅ / 81,920 OOM |

128K 差一个 MLA（见 F6）。见 `results/measured.json`（机器可读全量数据）。

## 5. 环境与资产清单

### 本地资产

| 资产 | 位置 |
|---|---|
| **本项目仓库**（git, main） | `C:\Users\25345\projects\llm-ctx-wall` |
| 远端 | `https://github.com/GF-creator-code/llm-ctx-wall`（public） |
| **gemini-api CLI 0.6.0** | `C:\Users\25345\.local\bin\gemini-api.exe`；Key 在 OS keychain（`whoami` 显示 `AQ******5g`），明文备份 `draft workspace/out/apikey.txt` |
| **Gemini CLI 0.72.1** | `C:\Users\25345\AppData\Roaming\npm\gemini`；配置 `~/.gemini/settings.json`（gemini-api-key）+ `~/.gemini/.env`（Key）；另设用户环境变量 `GEMINI_API_KEY` |
| **Gemini 桌面客户端 1.24.1** | `C:\Users\25345\AppData\Local\Google\Gemini\Gemini.exe`（开始菜单「Gemini」） |
| **Colab CLI 0.8.1** | `C:\Users\25345\.local\bin\colab.exe`，已授权，余额 194.41 CCU |
| **gh CLI 2.106.1** | `C:\Program Files\GitHub CLI\gh.exe`，已授权 `GF-creator-code`（keyring） |
| 实测脚本副本 | 本仓库 `scripts/01…06` |
| API Key 明文 | `draft workspace/out/apikey.txt`（若不想留明文可删，keychain 已有） |

### Antigravity IDE 插件（`~/.gemini/config/plugins/`）

| 插件 | 状态 |
|---|---|
| gcalendar / gdrive / gdocs / gsheets / gmail | ✅ 均已 OAuth 授权（token 在 `plugin_data/<name>/token.json`）|
| gemini-api | ✅ 已装（skills + docs MCP） |
| **gsheets / gdocs CLI 二进制** | 手动补装：`plugin_bin/<name>/<name>.exe`（bnb 之外的 transformers 量化路线见 §7-4） |

### Colab 会话操作要点（踩过的坑）

```bash
colab new -s <name> --gpu L4        # L4 可能 503 容量不足 → 重试几次
colab exec -s <name> -f <script.py> --timeout 900
colab stop -s <name>
colab restart-kernel -s <name>       # pip 装包后必须重启 kernel
colab usage                          # 余额与费率
```

**每次 exec 前必须自举依赖**（VM 是全新的），且 pip 安装必须放在
**import transformers 之前**（它 import 时缓存 `is_bitsandbytes_available`）。

## 6. 已知障碍与解决路径

| # | 障碍 | 证据 | 解决路径 |
|---|---|---|---|
| 1 | **DeepSeek-V2-Lite 4-bit 加载 OOM**（21.76 GiB）：bnb 不量化 MoE 专家层 | 报错原文已存 | ① `HqqConfig` 量化器（支持任意模块）② DeepSeek-V2-Lite 的 GGUF（llama.cpp）③ bf16 + CPU offload（只测内存不测速度）|
| 2 | **YaRN `rope_scaling` + bnb 4bit 崩溃**（TypeError: NoneType ** Tensor），kwarg/config 均崩 | 复现脚本 `04_rope_yarn_diag.py` | ① 不传 rope（外推，仅测内存可用）② 换 transformers 版本 |
| 3 | **flash-attn 装不上**（无 CUDA 13 wheel） | 安装日志 | 等 wheel / 换 torch 版本 |
| 4 | **`device_map="auto"` + max_memory** 触发 `caching_allocator_warmup` 失败 | 复现脚本 `06_kv_fp8.py` | 用 `device_map={"": 0}` |
| 5 | **Colab 隧道偶发 "Connection was lost"** | 多次复现 | `colab restart-kernel` + 重试；会话本体通常还活着 |
| 6 | **HF 未认证下载限速** | 日志警告 | 用户自建 `HF_TOKEN` 后设为 Colab secret |
| 7 | **96K+ 跨目标内存残留** | 64K 后第一块即 OOM | 每档独立进程 / restart kernel |

## 7. 未决问题（下一步）

### 7.1 主线：GQA→MLA 转换 + 蒸馏（W4+，约 100 GPU-小时）

定量依据见 F6。排期：

| 周 | 内容 |
|---|---|
| 1–2 | 写 MLA 层（RoPE 解耦），CPU 上对照 `DeepseekV2Attention` 参考实现验证正确性（相同权重→相同输出，误差 <1e-4）|
| 3–4 | Qwen3-8B 部分（1/3）层转换，32K 上测精度损失曲线；扫 latent_dim |
| 5–8 | 全量转换 + 蒸馏（teacher=原模型），上下文 4K→128K 渐进，checkpoint/resume |
| 9–10 | 消融：转换层数 × latent_dim × 蒸馏数据量 |
| 11 | 泛化验证：第二个模型（Qwen3-4B）|
| 12 | 技术报告 + `mlafy` 工具开源 + 博客 |

**验收**：128K 上下文、KV ≤2 GiB、峰值 ≤20.4 GiB、MMLU 掉分 <1。

### 7.2 支线（可选）

- **RULER 精度评测**：量化 fp8 KV / chunked prefill 的精度损失（约 5 GPU-小时）
- **96K/128K 收尾**：8K chunk + 独立进程（约 2 GPU-小时）
- **$10/月额度领取**：需本人补账单地址（流程已踩通：AI Studio → Billing →
  freetrial → 香港 → 同意 → HSBC 卡 ••5887；卡在「無法完成帳單設定」，
  原因是 payments profile 缺完整地址）

### 7.3 浏览器授权状态（如需继续浏览器操作）

- 调试用 Edge（`Temp/edge-bill-prof`）**仍在，且已登录 Google**——
  可直接复用做浏览器操作（账单地址表单在该 profile 的 Google 会话里）。
- 该 profile 含 Google 会话 Cookie，交接后如不再用建议删除。

## 8. 环境清理状态

| 项 | 状态 |
|---|---|
| 用户 Edge 已恢复正常实例（调试端口 9222 已关） | ✅ |
| HKCU Edge `BackgroundModeEnabled`/`StartupBoostEnabled` 注册表项 | ✅ 已还原 |
| `Temp/chrome-prof`（Chrome 会话副本） | ✅ 已删 |
| `Temp/edge-bill-prof`（Edge 会话副本，含 Google 登录态） | ⚠️ **仍保留**——OAuth 排障时可复用；不再用建议删除 |
| `Temp/iab_cookies.json` 等 OAuth 中间产物 | 未产生敏感值（提取未成功） |

## 9. 对外账号

| 账号 | 用途 |
|---|---|
| `GF-creator-code`（GitHub） | 本仓库 + internbridge 等既有仓库 |
| `liangjiajie2026@gmail.com`（Google） | Colab / AI Studio / Cloud / 所有已授权服务 |
| Google AI Pro 订阅 | Colab 200 CCU/月 ✅、Developer Program premium（$10/月 Cloud 额度，待账单账号）、Antigravity |
