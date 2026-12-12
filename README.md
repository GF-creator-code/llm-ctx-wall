# llm-ctx-wall

**在 24GB 单卡（NVIDIA L4）上，把 Qwen3-8B 的可用上下文从 33K 推到 128K——每个杠杆单独量化，并实现精确矩阵吸收解码的 GQA→MLA 转换。**

这是一个 AI 基础设施项目：不是训练一个模型，而是回答一个具体问题——
**长上下文推理的显存到底花在哪里？每一个优化杠杆值多少？**

## 动机

大家默认长上下文推理的显存瓶颈是 **KV cache**。
我们在 24GB 单卡上实测发现：**不是**。

在 32K 上下文、4-bit 权重的条件下：

| 内存项 | 大小 | 占比 |
|---|---|---|
| **logits 张量**（ctx × vocab × 2B） | **9.95 GiB** | **≈ 50%** |
| KV cache（GQA, fp16） | 4.50 GiB | ≈ 22% |
| 权重（4-bit） | 5.98 GiB | ≈ 27% |

logits 是 KV 的 **2.2 倍**。这个发现直接改变了优化的优先级。

## 杠杆链（全部实测，单卡 L4，Qwen3-8B nf4）

| # | 杠杆 | 做法 | 上下文墙 | 关键数字 |
|---|---|---|---|---|
| 0 | 基线 | 全序列 logits + 一次性 prefill | **33K** | 32K 峰值 20.0 GiB，TPOT 87.6 ms |
| 1 | **logits 裁剪** | `logits_to_keep=1` | **60K**（57,344 实测 ✅） | 32K 峰值 −6.25 GiB（−31%）|
| 2 | **chunked prefill** | 16K/8K 分块增量 prefill | **64K ✅** | prefill 1,168 tok/s，TPOT 165 ms，RULER 64K 100% |
| 3 | **真实 FP8 KV** | `QuantizedCache(backend="fp8")` + 独立进程 + 8K/4K 块 | **128K ✅** | 峰值 **20.78 / 19.12 GiB**，但 128K TPOT 飙至 **975.7 ms**，64K VT 掉至 66.7% |
| 4 | **全量 36 层 MLA + 矩阵吸收解码** | `Qwen3MLAAttention`（`r=128, rope=64`, bf16 KV）+ 8K 块 | **128K ✅** | KV **1.688 GiB**（10.67×），峰值 **13.79 GiB**，TPOT **95.5 ms（FP8 的 10.22×）** |

累计消耗：180.80 / 200 CCU（Colab 算力单元，余额 **19.20 / 200**，活跃会话 0）。

## GQA→MLA 渐进蒸馏与低 alpha QLoRA 消融（`r=256`, 单卡 L4）

| 实验配置 | Token 量 | WikiText-2 PPL (Teacher=14.61) | 最低 `attn_nmse` | MMLU-200 (Teacher=68.0%) | 32K RULER (NIAH / VT) | 训练峰值 VRAM |
|---|---|---|---|---|---|---|
| 仅 `kv_a/kv_b` (`rope=32`, 无 LoRA) | 1.76M | `40.63`（终 `45.05`） | `1.0598` | `25.5%` | `0% / 0%` | `12.64 GiB` (`4K`) |
| 未平衡分解 + 低 alpha QLoRA (`rope=32`) | 1.76M | `34.62`（终 `35.65`） | `1.0209` | `26.0%` | `0% / 0%` | `12.59 GiB` (`4K`) |
| 平衡分解 (`v_out_scale`) + 低 alpha Q/O (`rope=32`) | 1.76M | `23.99`（终 `24.11`） | `0.7920` | `33.0%` | `0% / 0%` | `12.59 GiB` (`4K`) |
| `scaled_128k` (`rope=32`, `4K→16K→32K→128K`) | **12.25M** | `22.86` (`4K`) / `23.05` (`128K`) | `0.7845` | `34.5%` | `0% / 0%` | `12.59 → 21.11 GiB` |
| **平衡分解 + `rope=64` + MLP QLoRA (`fast_poc`)** | 1.76M | `20.56`（终 `20.82`） | **`0.5976`** | `42.5%` | `33.3% / 33.3%` | `14.01 GiB` (`4K`) |
| **`scaled_32k` (`rope=64` + MLP QLoRA, `4K→16K→32K`)** | **9.63M** | **`19.42`** (`4K`) / `22.33` (`32K`) | `0.6026` | **`44.5%`** | **`100% / 100%`** (`16K` 末) | `13.58 → 16.72 → 20.55 GiB` |

> **关键工程发现**：
> 1. **尺度平衡修复**：方差平衡 SVD 会把 `96,300×` 尺度失衡留给 `W_A/W_V`（第 0 层 `kv_a=15.41` vs `W_V=0.00016`）；将 `1/scale_v` 抽离到不可训练缓冲 `v_out_scale` 并做列均方根平衡后，零样本精度不变而 LoRA 等效更新量放大 **250×**。
> 2. **Option A 长距检索突破**：将 `rope_dim` 扩至 `64` 并结合可开关 MLP QLoRA（Teacher 前向自动禁用）后，PPL 压低至 **`19.42`**、MMLU-200 达 **`44.5%`**（`+19.0%`），且 **32K RULER S-NIAH 与 4-hop VT 双双达成 `100% (3/3)`**。

## Week 9–10 转换层数 × `latent_dim` × `shared_k_pe` 消融（Qwen3-8B, 单卡 L4）

| 配置 (`rope=64`) | 128K KV | 压缩比 | 128K 峰值 | 128K 吸收 TPOT（提速） | 零样本 PPL | 1.76M 蒸馏 `best_ppl` | MMLU-200 | 32K RULER (NIAH / VT) |
|---|---|---|---|---|---|---|---|---|
| `36/36, r=128, shared=1` | **`1.688 GiB`** | **10.67×** | **`13.79 GiB`** | **`95.50 ms`** (`3.05×`) | `1141.13` | `183.42` | `24.0%` | `0% / 0%` |
| `36/36, r=256, shared=1` | **`2.812 GiB`** | **6.40×** | **`14.42 GiB`** | **`96.49 ms`** (**`15.06×`**) | `719.31` | `107.84` | `26.0%` | `33.3% / 0%` |
| `last:30, r=256, shared=1` | `5.344 GiB` | `3.37×` | `16.92 GiB` | `119.58 ms` (`10.50×`) | `168.68` | `27.59` | `23.5%` | `0% / 66.7%` |
| **`36/36, r=256, shared=0`** | `6.750 GiB` | `2.67×` | `18.50 GiB` | `154.52 ms` (`10.91×`) | **`46.90`** | **`20.56`** | **`42.5%`** | `33.3% / 33.3%` |
| `last:24, r=256, shared=1` | `7.875 GiB` | `2.29×` | `19.42 GiB` | `149.41 ms` (`7.12×`) | `102.10` | `20.80` | `28.5%` | `33.3% / 0%` |

- **敏感度定位**：在 `shared_k_pe=1` 下，仅前 6 层（`0–5`）零样本 PPL 就达 **`125.25`**（第 0 层单层即 **`26.58`**），而中后端 6 层块仅 `16.71–24.96`；但保留分头 RoPE（`shared=0, 36/36, 6.75 GiB`）在更低 128K KV 下全面优于跳过前 12 层的混合 `shared=1`（`last:24, 7.88 GiB`）。

## Week 11 第二模型泛化验证（`Qwen/Qwen3-4B`, 单卡 L4）

- **4B 一样撞 128K KV 墙**：`Qwen3-4B` 4-bit 权重仅 **`2.628 GiB`**，但 36 层 × 8 KV 头在 128K 下 KV 仍达 **`18.0 GiB`**，原生 GQA 在 128K **OOM（21.35 GiB）**；全量 MLA（`r=128, rope=64, shared=1`）将 128K 峰值压至 **`9.79 GiB`**（decode 仅 `4.47 GiB`），吸收 TPOT **`92.47 ms`**（相对展开提速 **`15.38×`**）。
- **RoPE 频选陷阱跨规模复现**：`norm` (`359.72`) → `high_freq` (`201.21`) → `freq_weighted` (**`172.23`**, ↓2.09×)。
- **Option A 跨模型蒸馏（Teacher PPL=`23.18`, MMLU=`62.0%`）**：`shared=0` 仅 1.76M tokens 将 PPL 从 `93.04 → `**`27.58`**（Δ`+4.41`），MMLU 升至 **`38.5%`**，32K RULER S-NIAH 与 4-hop VT 均达 **`33.3%`**（训练峰值 `9.64 GiB`）。

**关键发现升级**：
- 复查修复 `06_kv_fp8.py` 第 52 行 `past=None` 静默覆盖 bug 后，真实 FP8 KV 确实能把 128K 装进 24GB L4（19.1–20.8 GiB），但每步反量化导致 128K decode 退化到 **~1 tok/s（975.7 ms）** 且 64K 多跳变量追踪精度从 100% 降至 66.7%。
- 全量 36 层 MLA + **矩阵吸收解码（Matrix-Absorbed Decode）** 在 64K→96K→128K 全程保持 **93.6–98.0 ms** 近似 O(1) 的 TPOT，相对展开 MLA 快 **3.05×**，相对 FP8 KV 快 **10.22×**，且保留 bf16 潜空间精度与 8+ GiB 显存余量。

## 关键发现

### 1. 显存墙不是 KV cache，是 logits 张量

prefill 时 transformers 会为**所有位置**计算 logits。这个张量的大小是
`ctx × vocab_size × 2 bytes`——在 Qwen3（vocab 151,936）上：

```
 4K  ctx  →  1.24 GiB      16K ctx  →  4.97 GiB
 8K  ctx  →  2.49 GiB      32K ctx  →  9.95 GiB   ← KV 只有 4.5 GiB
```

四个点的实测值与该公式吻合度 96% 以上。生成只需要最后一个位置的 logits，
加一个 `logits_to_keep=1` 就能砍掉它。

### 2. `num_logits_to_keep` 会被静默忽略

transformers 5.23 接受这个参数、不报错，但**仍然计算全序列 logits**
（实测 `logits.shape = [1, 32768, 151936]`、峰值 20.01 GiB）。
正确的参数名是 `logits_to_keep`。只看"没报错"会得出完全错误的结论。

### 3. decode 在 16K 以内不是带宽瓶颈

TPOT 在 4K/8K/16K 几乎恒定（≈70 ms），32K 才升到 87.6 ms。
**4-bit 反量化开销主导了 decode**，KV 读取在 16K 以内是小头。
这决定了 MLA 这类「省 KV」的优化，价值集中在 32K 以上的区间。

### 4. 环境坑（都踩过，已记录）

| 问题 | 现象 |
|---|---|
| YaRN `rope_scaling` + bitsandbytes 4-bit | kwarg/config 两种传法均 `TypeError`，40960 以上只能外推 |
| flash-attn | CUDA 13 无预编译 wheel，源码编译失败，只能用 SDPA |
| `num_logits_to_keep` | 静默失效（见上） |
| bnb 4-bit 不量化 DeepSeek-V2 的 MoE 专家 | 加载 21.76 GiB OOM |
| `device_map="auto"` | 触发 `caching_allocator_warmup` 失败 |

## 复现

每张 L4（或同级 24GB 卡）上：

```bash
# 安装开源工具 mlafy（支持 GQA->MLA 转换、KV 估算与吸收解码数值校验）
pip install -e .
mlafy info --rank 128 --rope-dim 64 --shared-k-pe
mlafy convert --synthetic --convert-layers last:2 --shared-k-pe --output tmp_mlafy.pt
mlafy verify --synthetic --ckpt tmp_mlafy.pt

# 依赖：torch + transformers 5.x + accelerate + bitsandbytes>=0.46.1 + datasets
python scripts/01_baseline.py                # 4K→32K 基线（全 logits）
python scripts/02_wall_naive.py              # 找 naive 模式的 OOM 点
python scripts/03_logits_to_keep.py          # 验证 logits 裁剪的收益
python scripts/05_chunked_prefill.py         # chunked prefill 推 64K
python scripts/07_verify_mla_cpu.py          # CPU 验证 MLA 与矩阵吸收解码数值等价性
python scripts/08_96k_128k_isolated.py       # 独立子进程真实 FP8 KV 96K/128K 实测
python scripts/09_ruler_eval.py              # 4K–64K RULER (NIAH + 4-hop VT) 精度评测
python scripts/10_mla_qwen3_sweep.py         # Qwen3-8B MLA 转换扫参 + 128K 吸收解码基准
python scripts/12_rope_ablation_and_distill.py # RoPE 频选消融 + 单主干 KL+NMSE 蒸馏验证
python scripts/13_distill_progressive.py --preset smoke --mlp-lora-r 8 --mlp-lora-alpha 2.0  # CPU 全链路渐进蒸馏与可开关 MLP QLoRA 自检
python scripts/14_week9_ablation_diag.py        # Week 9-10 敏感度、零样本网格与混合 128K 系统基准
python scripts/15_qwen3_4b_bench.py             # Week 11 Qwen3-4B 泛化基线、RoPE 消融与 128K 基准
python scripts/colab_launch_distill.py --new-session --preset scaled_32k --rank 256 --rope-dim 64 --shared 0 --kv-heads-out 32 --q-lora-r 32 --q-lora-alpha 8.0 --o-lora-r 16 --o-lora-alpha 4.0 --mlp-lora-r 16 --mlp-lora-alpha 4.0 --lr 5.0e-5 --lora-lr-mult 2.0 --prefill-chunk 2048 --resume  # Colab L4 Option A 平衡分解 + MLP QLoRA 渐进蒸馏
```

脚本自举依赖，输出逐行 flush 的 JSON，可中断后重跑。
实测数据在 `results/measured.json`。

## 局限（诚实清单）

- **MLA 知识精度仍在收敛途中**：引入 `v_out_scale` 平衡分解、`rope_dim=64` 与可开关低 alpha Q/O/MLP QLoRA 后，PPL 已从 `85.63` 压低至 **`19.42`**、MMLU 从 `25.5%` 升至 **`44.5%`**，且 **32K RULER S-NIAH 与 4-hop VT 双双达成 `100% (3/3)`**；但 MMLU（vs Teacher `68.0%`）仍受限于 9.6M 较短训练预算，且 `rope_dim=64, shared=0` 下 `128K` 潜缓存 `6.75 GiB` 在评测 128K 展开激活时会逼近 L4 22GB 上限（已加入 `kv_128k_gib > 5.0` 评测保护）。
- **RULER 评测规模精简**：`09_ruler_eval.py` 覆盖 4K–64K 的 NIAH 与 4-hop 变量追踪（每档 3 深度），已量化验证 8K chunk 无损及 FP8 KV 在 64K VT 的精度下降（100% → 66.7%），更细粒度子任务需扩大样本量。
- **模型已跨规模泛化（8B + 4B）**：已完成第二个模型 `Qwen3-4B` 的全套系统、RoPE 消融与蒸馏泛化验证；Week 12 剩余工作为整理技术报告与打包开源 `mlafy` 工具。
- **A100/H100 不可得**：Colab Pro 层级下全部数据来自单卡 L4（24GB）。不同硬件绝对延迟会有差异，但「logits 主导」「FP8 反量化瓶颈」与「矩阵吸收 O(1) 延迟」的架构规律与具体卡无关。

## 下一步

1. **项目 12 周路线已全部收口**：可根据需要将现有 `4b04c9c..HEAD` 改动推送至 GitHub，或基于 `mlafy` 开展更大 token 预算（50M–200M tokens）的后续蒸馏实验。

- **A100 `bf16` MMLU 追平冲刺与 32K RULER 拉满（`r=512, rope=64, shared=0`, `9.00 GiB` @ 128K, 32.4M tokens）**：在 Colab Pro **NVIDIA A100-SXM4-40GB** 上启用纯 `bf16`（`--no-4bit --batch-size 8`）后，吞吐从 L4 的 `546 tok/s` 跃升至 **`2,656.7 tok/s`**（提速 `4.87×`，单位 CCU 产出反超 `1.44×`）；L4 单卡 128K 实测峰值 **`20.93 GiB`**、吸收 TPOT **`196.16 ms`**（相对展开提速 `9.82×`）；WikiText-2 PPL 压低至 **`14.424`**（仅高于 `bf16` Teacher `14.064` **`+0.36`**），MMLU-200 达 **`64.5% (129/200)`**（距 `bf16` Teacher `69.0%` 差 `4.5%`），且 **`16K→32K` 检索收口后 32K RULER S-NIAH 与 4-hop VT 双双达成 `100% (3/3)`**（64K VT `33.3%`）。

## 文档与开源成果

- **技术报告**：[`docs/TECHNICAL_REPORT.md`](docs/TECHNICAL_REPORT.md)（完整方法论、显存拆解、矩阵吸收、96,300× 平衡修复与 8B/4B 消融报告）
- **工程博客**：[`docs/BLOG.md`](docs/BLOG.md)（三个隐形深坑拆解与 `mlafy` 上手指南）
- **`mlafy` 包、CI 与 HF 发布**：[`pyproject.toml`](pyproject.toml)、[`mlafy/converter.py`](mlafy/converter.py)、[`mlafy/cli.py`](mlafy/cli.py)、[`tests/test_mlafy.py`](tests/test_mlafy.py)、[`.github/workflows/ci.yml`](.github/workflows/ci.yml)、[`scripts/publish_hf.py`](scripts/publish_hf.py)

## 数据

`results/measured.json` — 全部实测数字与环境发现，机器可读。
