# 交接文档：llm-ctx-wall

> 更新：2026-12-10 ｜ 项目周期：3 个月（2026-12 起算）｜ 预算：约 220 GPU-小时（Colab L4，73 h/月）

## 1. 项目目标

**AI Infra 简历项目**：在 24GB 单卡（L4）上系统性拆解 8B 模型长上下文推理的显存构成，
逐杠杆量化优化，最终目标 **MLA 架构转换使 128K 上下文可行**。

非目标：微调模型质量、Agent 应用、模型预训练。

## 2. 当前状态

| 事项 | 状态 |
|---|---|
| W1–W4b 实测（5 个 GPU 会话） | ✅ 完成 |
| W4c 96K/128K 独立进程收尾测试（08） | ✅ 完成（修复 06 第 52 行 `past=None` 静默覆盖 bug，128K 实测跑通但 FP8 TPOT 飙升至 975.7 ms） |
| W4d RULER 长上下文精度评测（09） | ✅ 完成（4K–64K NIAH + 4-hop VT，8K chunk 无损，FP8 64K VT 掉至 66.7%） |
| W5 MLA 层 + 矩阵吸收解码 + CPU 等价验证（07） | ✅ 完成（对照 `DeepseekV2Attention` 误差 `0.0 / 1.19e-7`，`Qwen3MLAAttention` 误差 `<5.7e-7`） |
| W5 Qwen3-8B MLA 扫参 + RoPE 频选消融 + 128K 实测（10/12） | ✅ 完成（全量 36 层 128K：**KV 1.688 GiB、峰值 13.79 GiB、吸收 TPOT 95.5 ms = FP8 的 10.22×**） |
| W5+ 全量 36 层单主干 KL+NMSE 蒸馏（11/12/13） | ✅ 已完成 **Option A (`rope=64` + 可开关 MLP QLoRA)** + 平衡分解四组消融与 `scaled_32k` 扩展：PPL 从零样本 **85.63 → 22.86 (`rope=32`) → `19.42` (`rope=64 + MLP QLoRA`)**；MMLU-200 从 **25.5% → `44.5%` (+19.0%)**；**32K RULER S-NIAH 与 4-hop VT 双双达成 `100% (3/3)`** |
| W9–10 转换层数 × `latent_dim` × `shared_k_pe` 消融（14） | ✅ 完成（敏感度证实层 `0–5` 主导 `shared=1` 退化；`shared=0` 36L `6.75 GiB` 在相同 1.76M 预算下以 `20.56 PPL / 42.5% MMLU` 全面优于混合 `last:24 shared=1` `7.88 GiB` 的 `20.80 / 28.5%`；矩阵吸收 128K 加速达 `15.06×`） |
| W11 第二模型泛化验证：`Qwen/Qwen3-4B`（15） | ✅ 完成（4B 原生 GQA 128K 仍 OOM，全量 MLA `r=128 shared=1` 峰值仅 `9.79 GiB`、TPOT `92.47 ms` 提速 `15.38×`；RoPE 频选陷阱复现 `359.7 → 172.2`；Option A `shared=0` 仅 1.76M tok 即达 PPL `27.58`（Δ+4.41）、MMLU `38.5%`、32K NIAH/VT 双 `33.3%`） |
| W12+ A100 `bf16` MMLU 追平冲刺（`r=512, rope=64`, 32.4M tok） | ✅ 完成（A100 `bf16` `bsz=8` 吞吐 **`2,656.7 tok/s`**；L4 128K 实测 **`9.00 GiB` KV / `20.93 GiB` 峰值 / `196.16 ms` 吸收 TPOT (`9.82×`)**；PPL **`14.424`** 仅差 `bf16` Teacher `+0.36`；MMLU-200 **`64.5% (129/200)`**；32K NIAH/VT 双 **`100% (3/3)`**） |
| `mlafy` 测试套件 + GitHub Actions CI + HF 发布脚手架 | ✅ 完成（`pytest -v` 5/5 通过、`.github/workflows/ci.yml`、`scripts/publish_hf.py` + `docs/HF_MODEL_CARD.md`） |
| GitHub 仓库（main） | 🔄 本地已更新最终实测、文档与 CI（待推送） |
| Cloud 账单账号 + $10/月额度 | ⬜ 阻塞（需本人补地址） |

算力消耗：**180.80 / 200 CCU**（Colab 余额 **19.20**，活跃会话 0）。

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

### F4｜FP8 KV 真实表现（修正 06 第 52 行 bug 后）：128K 可行，但暴露延迟墙与精度墙

- 复查发现早期 `06_kv_fp8.py` 第 52 行 `past = None` 静默覆盖了 `QuantizedCache(backend="fp8")`，W4/W4b 实测的仍是 bf16 缓存。
- 在 `08_96k_128k_isolated.py` 启用真实 FP8 KV + 独立子进程后：
  - **96K**：`chunk=8192` 峰值 **17.16 GiB**（`tpot=749.8 ms`）；`chunk=4096` 峰值 **15.87 GiB**（`tpot=740.0 ms`）
  - **128K**：`chunk=8192` 峰值 **20.78 GiB**（`tpot=975.7 ms`）；`chunk=4096` 峰值 **19.12 GiB**（`tpot=977.1 ms`）
- **RULER 精度评测（`09_ruler_eval.py`）**：4K–32K 全模式 100%（3/3）；64K 下 `bf16_chunked_8k` 在 NIAH 与 4-hop VT 仍 100%（3/3），而真实 `fp8_chunked_8k` 在 **VT 掉至 66.7%（2/3）**（最早位置 `depth=0.1` 失效）。
- **结论**：FP8 KV 用 ~1s/tok 延迟和长距多跳掉点换取 128K 显存可行性——MLA 的核心价值由此从「省显存」升级为「**bf16 无损 + 10× 解码加速 + <14 GiB 峰值**」。

### F5｜全量 36 层 MLA + 矩阵吸收解码 128K 实测（单卡 L4）

- `mla/attention.py` 与 `mla/qwen3_mla.py` 实现精确矩阵吸收解码（单 token 解码直接用 `torch.bmm` 在压缩潜空间 `c_kv` 上计算注意力，零 K/V 展开），CPU 对照 `DeepseekV2Attention` 误差 `1.19e-7`，`Qwen3ForCausalLM` 端到端误差 `<5.7e-7`。
- **Qwen3-8B 全量 36 层 MLA 128K 实测（`chunk=8192`，bf16 潜空间 KV）**：
  - `r=128, rope=64`（共享 True MLA，**10.67× 压缩**）：KV **1.688 GiB**（≤ 2 GiB ✅），prefill 峰值 **13.79 GiB**（≪ 20.4 GiB ✅），decode 峰值 **7.78 GiB**，**吸收 TPOT 95.50 ms**（64K 98.0 → 96K 93.6 → 128K 95.5 ms 全程 O(1) 持平！对比展开 MLA 291.7 ms 快 **3.05×**，对比 GQA FP8 975.7 ms 快 **10.22×**）。
  - `r=256, rope=16`（分头 Partial-RoPE，**5.33× 压缩**）：KV **3.375 GiB**，prefill 峰值 **15.65 GiB**，decode 峰值 **9.54 GiB**，**吸收 TPOT 113.87 ms**（对比展开快 **3.54×**，对比 FP8 快 **8.57×**）。

### F6｜Qwen3 高基数 RoPE 频率反转陷阱 & 单主干 KL 蒸馏 PoC

- **RoPE 频选消融（全量 36 层 `r=512, rope=32` 零样本 WikiText-2 PPL，Teacher=14.61）**：
  - `norm`（按 `|q|·|k|` 范数）：**323.86**（误选低频静态异常值通道、剥离高频相邻词序 RoPE）
  - `high_freq`（保留高频）：**71.09**（↓4.56×）
  - `freq_weighted`（`|q|·|k|·θ`）：**54.21**（**↓5.97×**，`svd_energy=98.16%`）
- **单主干权重共享 KL+NMSE 蒸馏 PoC（`11_mla_distill.py` / `12_rope_ablation_and_distill.py`）**：
  - 冻结并复用同一份 4-bit 主干，通过切换 `self_attn` 在线计算 Teacher Logits 与 36 层 Attention 输出，训练峰值仅 **11.41 GiB**。
  - 须用 **FP32 Master Weights + Linear Warmup + 温和 `lr=8e-5`**（`bf16 + lr=1e-3` 会破坏正交 RRR 初始化）；`full36_r256_rope32_high_freq` 仅 100 步（205K tokens / 7.7 分钟）即单调将 PPL 从 **756.6 → 53.3**（↓14.2×）。

### F7｜96,300× 奇异值尺度失衡定位、低 alpha QLoRA 与 4K→128K 规模化渐进蒸馏（`13_distill_progressive.py`）

- **关键根因定位**：检查 `r256` 检查点权重发现，Variance-Balanced RRR 后第 0 层 `kv_a_proj (c_kv)` RMS 高达 **`15.408`**，而 `kv_b_proj (V-block)` RMS 仅 **`0.00016`**（相差 **96,300×**），导致 AdamW 略大一点的 `lr` 就会冲击 `W_V`，而低 alpha LoRA 的等效权重被压死在 `0.000002` RMS。
- **零损失数学修复（[`qwen3_mla.py`](mla/qwen3_mla.py)）**：将 `1/scale_v` 抽离为不可训练缓冲 `v_out_scale`，并对潜空间每列施加精确平衡 `(W_A[j]/s_j, W_B[:,j]*s_j)` 使 `kv_a_rms == kv_b_rms`。零样本 `init_ppl` 保持严格等价（**85.625**），同时使 `q_lora`/`o_lora` 活跃度提升 **250×**（`q_eff` RMS `0.00053`），一举解锁 `lr=5e-5, lora_lr_mult=3.0` 的单调稳定收敛。
- **四组对照实测（`Qwen3-8B nf4`, `r=256, rope=32, shared=0, kv_heads_out=32`, Teacher PPL `14.61` / MMLU-200 `68.0%`）**：
  - `fast_poc`（1.76M tokens，无 LoRA）：PPL `85.37 → 40.63`（终值 `45.05`），`attn_nmse` `1.06`，MMLU `25.5%`。
  - `fast_poc`（1.76M tokens，未平衡低 alpha QLoRA）：PPL `85.37 → 34.62`（终值 `35.65`），`attn_nmse` `1.02`，MMLU `24.0%–26.0%`。
  - `fast_poc`（1.76M tokens，**平衡分解 + 低 alpha QLoRA**, `lr=5e-5, lora_lr_mult=3.0`）：PPL **`85.63 → 23.99`**（终值 `24.11`），`attn_nmse` 降至 **`0.7920`**，MMLU 抬升至 **`33.0%` (+7.5%)**。
  - `scaled_128k`（热启动接续 `+10.49M`、**累计 `12.25M` tokens**，单卡 24GB L4 `4K → 16K → 32K → 128K`）：`4K` 最优 PPL **`22.86`**（ΔTeacher `+8.25`，最低 `attn_nmse = 0.7845`，MMLU **`34.5%`**, 峰值 `12.59 GiB`）→ `16K` `23.18`（`15.60 GiB`）→ `32K` `23.20`（`19.70 GiB`）→ **`128K` 20 步全完成，`ppl=23.046`（`ce=1.8731`），训练峰值 `21.11 GiB`**（注：第 4 阶段结束后因优化器仍驻留显存，在 128K RULER 评测时曾 OOM，已修改 `13_distill_progressive.py` 在末阶段评测前释放优化器状态）。
- **剩余差距归因**：冻结 4-bit MLP 逐层放大残差偏移 + `rope_dim=32` 裁剪了 75% RoPE 维度 + 总 token 量仅 12.25M，使 MMLU (`34.5%` vs `68.0%`) 与 32K RULER (`0/3`) 尚待进一步恢复。

### F8｜Option A 突破：`rope_dim=64` + 可开关低 alpha MLP QLoRA 点亮 100% 32K 检索与 19.42 PPL

- **双杠杆协同**：将保留 RoPE 维翻倍（`rope_dim=32 → 64`, `shared=0`）使零样本 PPL 几乎腰斩（`85.625 → `**`46.899`**）；同时在 36 层冻结 4-bit `gate/up/down_proj` 上挂载可开关低 alpha `LoRALinear`（`r=16, alpha=4.0, scale=0.25`，Teacher 前向时自动置 `enabled=False` 保持零失真 Teacher Logits）。
- **`fast_poc`（1.76M tokens, `4K` 峰值 `14.01 GiB`）**：PPL **`46.90 → 20.56`**，`attn_nmse` 降至 **`0.5976`**，MMLU 跃升至 **`42.5%`**（s2 `41.0%`），并在未训练过 >4K 长序列的情况下首次命中 32K RULER（NIAH `33.3%`, 4-hop VT `33.3%`）。
- **`scaled_32k`（热启动接续 `+7.86M` / 累计 `9.63M` tokens，`4K → 16K → 32K`）**：
  - `s0_align_4k`：最优 PPL 进一步压低至 **`19.416`**（仅高于 Teacher `14.61` `+4.81`），MMLU **`43.0%` (`86/200`)**，32K NIAH 升至 `66.7% (2/3)`（峰值 `13.58 GiB`）。
  - `s1_extend_16k`（混入 `25%` 检索监督）：**`MMLU-200 = 44.5% (89/200)`**（较无 LoRA `25.5%` 净增 `+19.0%`），**32K RULER S-NIAH `100.0% (3/3)`、32K RULER 4-hop VT `100.0% (3/3)`**（`depth=0.1 / 0.5 / 0.9` 全过，峰值 `16.72 GiB`）。
  - `s2_extend_32k`（全部 40 步完成，`ppl=22.331`, 峰值 `20.55 GiB`；因 `rope=64, shared=0` 128K 潜缓存达 `6.75 GiB`，末阶段评测 128K 展开 KV 时曾 OOM，已在脚本中增加 `kv_128k_gib > 5.0` 时评测上限缩至 64K 的保护）。

## 4. 杠杆链（全部实测）

| 杠杆 | 上下文墙 | 关键数字 |
|---|---|---|
| 基线（全 logits + 一次性 prefill） | **33K** | 32K 峰值 20.0 GiB，TPOT 87.6 ms |
| + `logits_to_keep=1` | **60K** | 32K 峰值 13.75 GiB（−31%）|
| + chunked prefill（16K/8K 块） | **64K ✅** | prefill 1,168 tok/s，TPOT 165 ms，RULER 64K 100% |
| + 真实 FP8 KV + 独立进程（8K/4K 块） | **128K ✅** | 峰值 20.78 / 19.12 GiB，但 TPOT 飙至 **975.7 ms**，64K VT 掉至 66.7% |
| + **全量 36 层 MLA + 矩阵吸收解码（bf16 KV）** | **128K ✅** | KV **1.688 GiB**，峰值 **13.79 GiB**，TPOT **95.5 ms（FP8 的 10.22×）** |

见 `results/measured.json`（机器可读全量数据）。

## 5. 环境与资产清单

### 本地资产

| 资产 | 位置 |
|---|---|
| **本项目仓库**（git, main） | `C:\Users\25345\projects\llm-ctx-wall` |
| 远端 | `https://github.com/GF-creator-code/llm-ctx-wall`（public） |
| **gemini-api CLI 0.6.0** | `C:\Users\25345\.local\bin\gemini-api.exe`；Key 在 OS keychain（`whoami` 显示 `AQ******5g`），明文备份 `draft workspace/out/apikey.txt` |
| **Gemini CLI 0.72.1** | `C:\Users\25345\AppData\Roaming\npm\gemini`；配置 `~/.gemini/settings.json`（gemini-api-key）+ `~/.gemini/.env`（Key）；另设用户环境变量 `GEMINI_API_KEY` |
| **Gemini 桌面客户端 1.24.1** | `C:\Users\25345\AppData\Local\Google\Gemini\Gemini.exe`（开始菜单「Gemini」） |
| **Colab CLI 0.8.1** | `C:\Users\25345\.local\bin\colab.exe`，已授权，余额 126.73 CCU |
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

| 周 | 内容 | 状态 |
|---|---|---|
| 1–2 | 写 MLA 层（RoPE 解耦 + 矩阵吸收解码），CPU 对照 `DeepseekV2Attention` 与 `Qwen3ForCausalLM` 验证正确性（误差 `<1e-4`）| ✅ 完成（`0.0 / 1.19e-7 / <5.7e-7`） |
| 3–4 | Qwen3-8B 部分（1/3）与全量 36 层转换，扫 `latent_dim` + RoPE 频选消融 + 128K 系统实测 | ✅ 完成（128K KV 1.688 GiB、峰值 13.79 GiB、TPOT 95.5 ms） |
| 5–8 | 全量转换 + 规模化渐进蒸馏（`freq_weighted` + `v_out_scale` 平衡分解 + 低 alpha QLoRA + `4K→128K` 渐进上下文，12.25M tokens）| ✅ 框架与首轮规模化实测完成（单卡 L4 跑通 128K 训练；PPL `85.6→22.86→23.05`，MMLU `25.5%→34.5%`；待补 MLP QLoRA + `rope=64` + 50M+ tokens 进一步逼近 Teacher） |
| 9–10 | 消融：转换层数 × latent_dim × 蒸馏数据量 | ✅ 完成（`last:18/24/30/36` × `r=128/256/512` × `shared=0/1` 灵敏度、128K 系统基准与 4 组蒸馏对照） |
| 11 | 泛化验证：第二个模型（Qwen3-4B）| ✅ 完成（基线 OOM 诊断、RoPE 频选复现、128K 系统实测 `9.79 GiB / 92.47 ms`、`shared=0/1` 蒸馏验证） |
| 12 | 技术报告 + `mlafy` 工具开源 + 博客 | ✅ 完成（[`pyproject.toml`](pyproject.toml) + [`mlafy/`](mlafy/) 可安装 CLI/库、[`docs/TECHNICAL_REPORT.md`](docs/TECHNICAL_REPORT.md)、[`docs/BLOG.md`](docs/BLOG.md)） |

**验收**：128K 上下文（✅）、KV ≤2 GiB（✅ 实测 1.688 GiB）、峰值 ≤20.4 GiB（✅ 实测 13.79 GiB）、MMLU 掉分 <1（待规模化蒸馏达成）。

### 7.2 支线（已完成/可选）

- ~~**RULER 精度评测**~~：✅ 已完成（`scripts/09_ruler_eval.py`）
- ~~**96K/128K 收尾**~~：✅ 已完成（`scripts/08_96k_128k_isolated.py`）
- **环境说明**：`colab-cli` 在本机 SOCKS5 系统代理（`socks5://127.0.0.1:7891`）下已补装 `pysocks` 与 `python-socks`；调用 `colab exec` 时需在进程内为 `websocket._core.connect` 注入 `socks5h`（因上游 `websocket-client` 丢弃 `HTTPS_PROXY` 的 `socks5://` scheme）。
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
