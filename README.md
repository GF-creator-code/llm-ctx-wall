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

累计消耗：73.27 / 200 CCU（Colab 算力单元，余额 **126.73 / 200**，活跃会话 0）。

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
python scripts/colab_launch_distill.py --new-session --preset scaled_32k --rank 256 --rope-dim 64 --shared 0 --kv-heads-out 32 --q-lora-r 32 --q-lora-alpha 8.0 --o-lora-r 16 --o-lora-alpha 4.0 --mlp-lora-r 16 --mlp-lora-alpha 4.0 --lr 5.0e-5 --lora-lr-mult 2.0 --prefill-chunk 2048 --resume  # Colab L4 Option A 平衡分解 + MLP QLoRA 渐进蒸馏
```

脚本自举依赖，输出逐行 flush 的 JSON，可中断后重跑。
实测数据在 `results/measured.json`。

## 局限（诚实清单）

- **MLA 知识精度仍在收敛途中**：引入 `v_out_scale` 平衡分解、`rope_dim=64` 与可开关低 alpha Q/O/MLP QLoRA 后，PPL 已从 `85.63` 压低至 **`19.42`**、MMLU 从 `25.5%` 升至 **`44.5%`**，且 **32K RULER S-NIAH 与 4-hop VT 双双达成 `100% (3/3)`**；但 MMLU（vs Teacher `68.0%`）仍受限于 9.6M 较短训练预算，且 `rope_dim=64, shared=0` 下 `128K` 潜缓存 `6.75 GiB` 在评测 128K 展开激活时会逼近 L4 22GB 上限（已加入 `kv_128k_gib > 5.0` 评测保护）。
- **RULER 评测规模精简**：`09_ruler_eval.py` 覆盖 4K–64K 的 NIAH 与 4-hop 变量追踪（每档 3 深度），已量化验证 8K chunk 无损及 FP8 KV 在 64K VT 的精度下降（100% → 66.7%），更细粒度子任务需扩大样本量。
- **模型单一**：目前实测集中在 Qwen3-8B，第二个模型（Qwen3-4B）泛化验证排在 Week 11。
- **A100/H100 不可得**：Colab Pro 层级下全部数据来自单卡 L4（24GB）。不同硬件绝对延迟会有差异，但「logits 主导」「FP8 反量化瓶颈」与「矩阵吸收 O(1) 延迟」的架构规律与具体卡无关。

## 下一步

1. **Week 9–11 消融与泛化 / 开源收口**：做转换层数（后 18/24 层 vs 全 36 层）× `latent_dim` × `shared_k_pe` 消融以兼顾 `KV ≤ 2–3 GiB` 与无损 MMLU，并在第二个模型（`Qwen3-4B`）上泛化验证、打包开源 `mlafy` 工具与技术报告。
2. 在第二个模型（Qwen3-4B）上做泛化验证并开源 `mlafy` 转换工具。

## 数据

`results/measured.json` — 全部实测数字与环境发现，机器可读。
