# llm-ctx-wall

**在 24GB 单卡（NVIDIA L4）上，把 Qwen3-8B 的可用上下文从 33K 推到 64K——每个杠杆单独量化。**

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
| 0 | 基线 | 全序列 logits + 一次性 prefill | **33K** | 32K 峰值 20.0 GiB |
| 1 | **logits 裁剪** | `logits_to_keep=1` | **60K**（57,344 实测 ✅） | 32K 峰值 −6.25 GiB（−31%）|
| 2 | **chunked prefill** | 16K 分块增量 prefill | **64K ✅** | prefill 1,168 tok/s，TPOT 165 ms |
| 3 | **FP8 KV** | `QuantizedCache(backend="fp8")` + 8K chunk | **~82K**（73,728 实测 ✅，81,920 OOM） | 增速 0.237→0.153 GiB/1K（KV 项减半）|

累计消耗：约 5.6 CCU（Colab 算力单元，不到总配额的 3%）。

**关键外推**：非 KV 线性开销约 0.083 GiB/1K token——这部分 fp8 和 MLA 都不会减少，
是 128K 的剩余瓶颈（需要 kernel 级优化或 CPU offload）。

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
# 依赖：torch + transformers 5.x + accelerate + bitsandbytes>=0.46.1
python scripts/01_baseline.py           # 4K→32K 基线（全 logits）
python scripts/02_wall_naive.py         # 找 naive 模式的 OOM 点
python scripts/03_logits_to_keep.py     # 验证 logits 裁剪的收益
python scripts/05_chunked_prefill.py    # chunked prefill 推 64K
python scripts/06_kv_fp8.py             # FP8 KV cache
```

脚本自举依赖，输出逐行 flush 的 JSON，可中断后重跑。
实测数据在 `results/measured.json`。

## 局限（诚实清单）

- **精度未评估**：所有测量只覆盖显存/延迟。`logits_to_keep` 对精度无损
  （数学上等价），但 FP8 KV、chunked prefill 的质量损失需要长上下文评测
  （如 RULER）来量化——这是下一步。
- **模型单一**：只测了 Qwen3-8B。Llama-3.1-8B（GQA 同构）预期结论一致，但未验证。
- **A100/H100 不可得**：Colab Pro 层级下 L4/A100 多次尝试均无库存（H100 无权限），
  全部数据来自 L4。其他卡上的绝对数字会不同，但「logits 主导」的结论与模型/精度相关，
  与具体卡无关。
- **96K 的 OOM 有残留噪声**：跨目标运行时分配器残留会污染峰值读数，
  严格测量需要每档独立进程。

## 下一步

1. 8K chunk + 独立进程重试 96K/128K（FP8 KV 峰值只差 0.5 GiB）
2. MLA 转换（GQA→MLA）+ 蒸馏，把 KV 再降 4.74×
3. 长上下文精度评测（RULER）

## 数据

`results/measured.json` — 全部实测数字与环境发现，机器可读。
