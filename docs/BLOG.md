# 在单张 24GB 显卡上把 8B 模型上下文从 33K 推到 128K：我们踩过的三个隐形深坑与 `mlafy` 开源

> 在 24GB 单卡（NVIDIA L4）上做长上下文推理，大家默认第一瓶颈是 **KV Cache**。但实测下来，真正卡死 33K 的是 `9.95 GiB` 的全序列 `logits`；真正把 128K FP8 拖垮的是 `975.7 ms/token` 的反量化延迟；而把 GQA 压成 MLA 时，阻拦收敛的则是高基数 RoPE 频率反转与 **96,300×** 的奇异值尺度失衡。

本文总结我们在 [`llm-ctx-wall`](https://github.com/GF-creator-code/llm-ctx-wall) 项目中历时 12 周、覆盖 `Qwen3-8B` 与 `Qwen3-4B` 的全部实测数据，以及开源工具 **`mlafy`** 的核心设计。

---

## 坑一：33K OOM 的元凶不是 KV Cache，而是 `num_logits_to_keep` 的静默失效

在 `Qwen3-8B`（4-bit NF4 权重 `5.98 GiB`）上跑 32K 上下文时，很多人以为 `4.50 GiB` 的 KV Cache 占了大头。实测显存拆解却完全相反：

- **全序列 `logits`（`32768 × 151,936 × 2B`）**：**`9.95 GiB`**（占比 ~50%）
- **KV Cache（GQA-8, bf16）**：`4.50 GiB`
- **4-bit 权重**：`5.98 GiB`

更隐蔽的是 `transformers 5.23` 的参数陷阱：传入 `num_logits_to_keep=1` **不会报错，但会被静默忽略**——模型依然算出 `[1, 32768, 151936]` 全部 logits，峰值 `20.01 GiB`。换成正确的 **`logits_to_keep=1`** 后，32K 峰值立降 **`6.25 GiB`（−31%）**，上下文墙直接从 **33K → 60K**，配合 16K/8K chunked prefill 稳过 **64K**（RULER NIAH 与 4-hop VT 双 `100%`）。

---

## 坑二：FP8 KV 能塞进 128K，但代驾了 1 秒/token 延迟与多跳掉点

在修正早期脚本第 52 行 `past = None` 静默覆盖 `QuantizedCache(backend="fp8")` 的 bug 并改用独立子进程后，真实 FP8 KV 确实能把 128K 装进 24GB L4（峰值 `20.78 / 19.12 GiB`）。但它暴露了双重新墙：
1. **延迟墙**：每步 decode 反量化 FP8 KV 导致 128K TPOT 飙升至 **`975.7 ms`**（约 1 tok/s）；
2. **精度墙**：64K RULER 4-hop 变量追踪（VT）从 bf16 的 `100%` 掉至 **`66.7% (2/3)`**（最早位置 `depth=0.1` 失效）。

这意味着我们需要的是 **bf16 无损潜空间 + O(1) 延迟 + <15 GiB 峰值**——也就是 **MLA + 矩阵吸收解码（Matrix-Absorbed Decode）**。

在 `Qwen3MLAAttention` 中，单 token decode 直接通过 `torch.bmm` 在压缩潜向量 `c_kv` 上计算注意力，完全不展开 K/V：
- `Qwen3-8B` 全量 36 层（`r=128, rope=64, shared=1`）：128K KV 仅 **`1.688 GiB`（10.67× 压缩）**，prefill 峰值 **`13.79 GiB`**，TPOT 全程稳定在 **`95.50 ms`**（比 FP8 快 **`10.22×`**，比展开 MLA 快 `3.05×`；在 `r=256, shared=1` 下相对 32 头展开提速更是高达 **`15.06×`**）。
- 这一架构收益在 `Qwen3-4B` 上完全复现：虽然 4B 权重只有 `2.628 GiB`，但 128K 原生 GQA KV 仍达 `18.0 GiB` 并 OOM；MLA `r=128, shared=1` 将 128K 峰值压到 **`9.79 GiB`**，TPOT **`92.47 ms`**（提速 **`15.38×`**）。

---

## 坑三：高基数 RoPE 频率反转 & 96,300× 奇异值尺度失衡

把现成 GQA 模型直接 SVD 压缩成 MLA 会遇到两个非直观障碍：

1. **RoPE 频率反转陷阱**：Qwen3 的 `rope_theta = 1,000,000`。若按常见的激活范数 `|q|·|k|` 挑选保留的 Partial-RoPE 通道，会误选被静态异常值主导的低频通道、丢弃高频词序通道（`8B` 零样本 PPL 炸到 **`323.86`**）。改用频率加权 **`|q|·|k|·θ`**（`freq_weighted`）后，零样本 PPL 降至 **`54.21`（↓5.97×）**；在 `Qwen3-4B` 上也复现了 `359.72 → 172.23`（↓2.09×）。
2. **96,300× 尺度失衡**：在方差平衡 SVD 中，若直接把缩放因子 `1/scale_v` 乘回 `kv_b_proj`，第 0 层 `kv_a_proj` RMS 会高达 `15.41`，而 `kv_b_proj` V-block 仅 `0.00016`，直接压死低 alpha LoRA 的等效更新。我们将 `1/scale_v` 抽离为不可训练缓冲 `v_out_scale` 并做逐列 RMS 平衡后，零样本 PPL 严格不变（`85.625`），LoRA 等效更新放大 **250×**。

在此基础上，配合**单主干权重共享**（`set_mode` 切换 attention 与可开关 MLP QLoRA `enabled`）、**分块 LM-Head KL+CE**（消除训练 logits OOM）和 **`ReadOnlyPrefixCache`**，**Option A**（`rope_dim=64` + MLP QLoRA）仅用 9.63M tokens 就将 `Qwen3-8B` PPL 压至 **`19.42`**，MMLU-200 提升 **`+19.0%`**（`25.5% → 44.5%`），并让 **32K RULER S-NIAH 与 4-hop VT 双双达成 `100% (3/3)`**。

---

## 消融启示：层数裁剪 vs 保留分头 RoPE

Week 9–10 的敏感度剖析表明，在 `shared_k_pe=1` 下，仅前 6 层（尤其第 0 层）就贡献了绝大部分零样本退化（`0–5` 块 PPL `125.25` vs 中后端 `16.7–24.9`）。但在相同 1.76M 蒸馏预算下，**保留分头 RoPE（`36/36, shared=0, 6.75 GiB`）全面优于跳过前 12 层的混合 `shared=1`（`last:24, 7.88 GiB`）**：前者用更小的 128K KV 拿到了更好的 PPL（`20.56` vs `20.80`）和更高的 MMLU（`42.5%` vs `28.5%`）。

---

## 加餐冲刺：在 Colab A100 40GB 上用纯 `bf16` 把 PPL 追平至 `+0.36`、MMLU 拉到 `64.5%` + 32K RULER 双 `100%`

在 L4 上跑 4-bit 蒸馏时，4-bit 反量化把吞吐卡死在 **`546 tok/s`**。探测发现 Colab Pro 同样能分配 **NVIDIA A100-SXM4-40GB**（`9.59 CCU/hr`）：切换到纯 **`bf16`（`--no-4bit --batch-size 8`）** 后，实测吞吐跃升至 **`2,656.7 tok/s`**（提速 **`4.87×`**，单位 CCU 产出的 token 数反而比 L4 多 **`1.44×`**！）。

在 **`r=512, rope=64, shared=0`**（128K KV **`9.00 GiB`**, L4 128K 实测峰值 **`20.93 GiB`**, 吸收 TPOT **`196.16 ms`** 提速 `9.82×`）上累计蒸馏 32.4M tokens 并经 `16K→32K` 检索收口后：
- **WikiText-2 PPL**：`23.680 → `**`14.424`**，距纯 `bf16` Teacher（`14.064`）仅差 **`+0.36`**；
- **MMLU-200**：从零样本 `40.0%` 跃升至 **`64.5% (129/200)`**（距 `bf16` Teacher `69.0%` 仅差 `4.5%`）；
- **32K RULER**：S-NIAH 与 4-hop VT 双双达成 **`100% (3/3)`**，64K VT 命中 `33.3% (1/3)`。

---

## 开源工具：`mlafy` 快速上手与 CI 校验

我们将整套 Variance-Balanced RRR 转换、部分层混合转换、矩阵吸收解码与校验工具打包为 `mlafy`：

```bash
pip install -e .

# 1. 估算任意 GQA->MLA 几何的 128K KV 占用与压缩比
mlafy info --rank 128 --rope-dim 64 --shared-k-pe

# 2. 一键零下载合成模型自检（或指定 --model Qwen/Qwen3-8B --load-in-4bit）
mlafy convert --synthetic --convert-layers last:2 --shared-k-pe --output ckpt.pt
mlafy verify --synthetic --ckpt ckpt.pt
```

全部实测脚本、16 份原始 JSONL 日志与机器可读数据 [`results/measured.json`](../results/measured.json) 均已开源在 [`GF-creator-code/llm-ctx-wall`](https://github.com/GF-creator-code/llm-ctx-wall)。
