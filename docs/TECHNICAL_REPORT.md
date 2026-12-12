# Technical Report: Breaking the Single-GPU Long-Context Wall (33K → 128K) via Memory Anatomy, Matrix-Absorbed MLA, and Balanced Progressive Distillation

> **Author**: `GF-creator-code` ｜ **Repository**: `llm-ctx-wall` ｜ **Hardware**: Single 24 GB NVIDIA L4 (Colab Pro) ｜ **Date**: December 2026

## Abstract

Serving 8B-class Large Language Models at 128K context on a single 24 GB GPU is commonly assumed to be blocked solely by KV cache capacity. Through systematic, per-lever empirical profiling on `Qwen/Qwen3-8B` (4-bit NF4, 36 layers, GQA-8, native 128K KV = 18.0 GiB), we show that **naive inference hits OOM at 33K because of the full-sequence `logits` tensor (`9.95 GiB` @ 32K, 2.2× larger than the KV cache)**. After stripping full-sequence logits (`logits_to_keep=1`, extending the wall to 60K), applying chunked prefill (`64K`), and diagnosing true FP8 KV cache (`QuantizedCache(backend="fp8")` after fixing a silent `past=None` bug), we demonstrate that FP8 KV fits 128K (`19.1–20.8 GiB`) only at the cost of a **975.7 ms/token decode latency cliff** and **64K multi-hop Variable Tracking accuracy degradation (`100% → 66.7%`)**.

To achieve lossless bf16-precision 128K inference under 14 GiB with real-time decoding, we build and open-source **`mlafy`**, a drop-in GQA→MLA architecture conversion and distillation pipeline featuring:
1. **Exact Matrix-Absorbed Latent Decode** (`torch.bmm` directly on compressed latent cache `c_kv`), holding 128K TPOT flat at **`95.50 ms`** (**`10.22×`** faster than FP8 KV and **`3.05×–15.06×`** faster than expanded MLA) with **`1.688 GiB`** KV cache (`10.67×` compression) and **`13.79 GiB`** peak VRAM.
2. **Frequency-Weighted Partial-RoPE Selection** (`|q|·|k|·θ`), resolving a **5.97×** zero-shot PPL trap (`323.86 → 54.21`) caused by low-frequency static outlier channels in high-base (`θ = 1,000,000`) Qwen3 models.
3. **Variance-Balanced RRR + `v_out_scale` Factoring**, eliminating a **96,300×** singular-value scale imbalance between `kv_a_proj` (`15.41` RMS) and `kv_b_proj` V-blocks (`0.00016` RMS), amplifying effective LoRA updates by **250×** without changing zero-shot initialization (`85.625` PPL).
4. **Option A Single-Backbone Progressive Distillation** (`rope_dim=64`, toggleable low-alpha Q/O/MLP QLoRA, `Chunked LM-Head KL+CE`, and `ReadOnlyPrefixCache`), compressing WikiText-2 PPL to **`19.42`** (Teacher `14.61`), raising MMLU-200 from **`25.5% → 44.5%`**, and achieving **`100% (3/3)`** on both 32K RULER S-NIAH and 4-hop Variable Tracking.
5. **Cross-Scale Generalization** on `Qwen/Qwen3-4B` (2.63 GiB weights, still hitting 128K GQA OOM at `21.35 GiB`), where MLA reduces 128K peak VRAM to **`9.79 GiB`**, delivers **`92.47 ms`** TPOT (`15.38×` absorption speedup), replicates the RoPE trap (`359.72 → 172.23`), and distills to `27.58` PPL (`+4.41` vs Teacher) in 1.76M tokens.

---

## 1. Anatomy of the Single-GPU Long-Context Wall

On a 24 GB NVIDIA L4 (`22.03 GiB` usable CUDA memory), profiling `Qwen/Qwen3-8B` (4-bit NF4 weights = `5.98 GiB`) reveals four distinct bottlenecks:

| Lever | Optimization | Context Wall | Key Measurement (L4 24 GB) |
|---|---|---|---|
| 0 | Baseline (full logits + one-shot prefill) | **33K** | 32K peak `20.0 GiB` (`logits` = **`9.95 GiB`** vs KV `4.50 GiB`), TPOT `87.6 ms` |
| 1 | `logits_to_keep=1` | **60K** (`57,344` OK) | 32K peak `13.75 GiB` (`−6.25 GiB`, `−31%`) |
| 2 | Chunked prefill (`16K` / `8K` chunks) | **64K** | Prefill `1,168 tok/s`, TPOT `165 ms`, RULER 64K `100% (3/3)` |
| 3 | True FP8 KV (`QuantizedCache`, isolated process) | **128K** | 128K peak `20.78 / 19.12 GiB`, TPOT **`975.7 ms`**, 64K VT drops to **`66.7%`** |
| 4 | **Full 36-layer MLA + Matrix Absorption (`bf16` KV)** | **128K** | KV **`1.688 GiB`** (`10.67×`), peak **`13.79 GiB`**, TPOT **`95.50 ms` (`10.22×` vs FP8)** |

### Two Silent Framework Traps Uncovered
1. **`num_logits_to_keep=1` vs `logits_to_keep=1`**: `transformers 5.23` accepts `num_logits_to_keep=1` without raising an error, yet silently ignores it and still materializes `[1, 32768, 151936]` logits (`20.01 GiB` peak). Switching to `logits_to_keep=1` drops 32K peak by `6.25 GiB`.
2. **FP8 KV `past=None` Overwrite & True FP8 Cost**: An early script (`06_kv_fp8.py` line 52) silently overwrote `QuantizedCache(backend="fp8")` with `past=None`. After fixing this in isolated child processes (`08_96k_128k_isolated.py`), real FP8 KV fits 128K (`20.78 GiB` @ 8K chunk, `19.12 GiB` @ 4K chunk) but per-step dequantization inflates 128K TPOT to **`975.7 ms`** (~1 tok/s) and drops 64K 4-hop Variable Tracking (`09_ruler_eval.py`) from `100%` to **`66.7% (2/3)`** (failing at earliest `depth=0.1`).

---

## 2. Drop-In MLA Architecture, Balanced RRR, and Matrix Absorption

### 2.1 Preserving Qwen3 `q_norm` & Matrix-Absorbed Decode
Unlike DeepSeek-V2/V3, Qwen3 applies per-head `RMSNorm` (`q_norm`, `k_norm`) before RoPE. In `mla/qwen3_mla.py`, `Qwen3MLAAttention`:
- Preserves the frozen `q_norm` module intact on `q_proj` outputs before splitting into `[q_nope, q_pe]`.
- Performs SVD-based Reduced-Rank Regression on **post-`k_norm`** `[K_nope, V]` targets.
- Implements exact **Matrix-Absorbed Latent Decode** (`_absorbed_decode_forward`) when `seq_len == 1`: projecting `q_nope` into latent space via `W_UK` (`einsum`), computing attention scores directly against cached `c_kv` via `torch.bmm`, pooling `c_kv`, and projecting back via `W_UV` without ever expanding `K` or `V` across the sequence length.
- CPU numerical parity (`scripts/07_verify_mla_cpu.py`): `0.0 / 1.19e-7` max abs diff vs `DeepseekV2Attention`, and `< 5.7e-7` (`5.36e-7` shared, `4.77e-7` per-head) between absorbed and expanded decode inside `Qwen3ForCausalLM`.

### 2.2 Fixing the 96,300× Singular-Value Scale Imbalance
When applying Variance-Balanced RRR (`scale_v = (||K_nope|| / ||V||) * sqrt(1.5)`), unscaling `W_B` directly by `1 / scale_v` creates a **96,300× RMS ratio** at layer 0 (`kv_a_proj` = `15.408` RMS vs `kv_b_proj` V-block = `0.00016` RMS). Under AdamW, this causes tiny updates to destabilize `W_V` while crushing low-alpha LoRA updates (`0.000002` effective RMS).

Our zero-loss fix in `Qwen3MLAAttention.from_qwen3_attention`:
1. Factors `1 / scale_v` out into a non-trainable buffer `v_out_scale`.
2. Applies exact per-column RMS balancing `(W_A[j] / s_j, W_B[:, j] * s_j)` where `s_j = sqrt(rms(W_A[j]) / rms(W_B[:, j]))`, enforcing `kv_a_rms == kv_b_rms`.
- Result: zero-shot `init_ppl` remains mathematically invariant (`85.625`), while effective `q_lora`/`o_lora` step magnitude rises **250×**, cutting 1.76M-token distilled PPL from `34.62 → 23.99` and lifting MMLU-200 from `26.0% → 33.0%`.

---

## 3. The Qwen3 RoPE Frequency-Inversion Trap

Qwen3 uses `rope_theta = 1,000,000`. Magnitude-based RoPE pair selection (`|q_pair| · |k_pair|`, `"norm"`) preferentially keeps **low-frequency** channels dominated by static activation outliers while discarding high-frequency channels essential for local token ordering.

| RoPE Selection Mode | `Qwen3-8B` (`r=512, rope=32`) PPL | `Qwen3-4B` (`r=256, rope=32`) PPL |
|---|---|---|
| Teacher (`bf16` GQA) | `14.61` | `23.18` |
| `norm` (`\|q\|·\|k\|`) | `323.86` | `359.72` |
| `high_freq` (top-ω pairs) | `71.09` (↓4.56×) | `201.21` (↓1.79×) |
| **`freq_weighted` (`\|q\|·\|k\|·θ`)** | **`54.21` (↓5.97×)** | **`172.23` (↓2.09×)** |

This finding replicates cleanly across both 8B and 4B scales.

---

## 4. Single-Backbone Progressive Distillation & Option A Breakthrough

To distill all 36 layers on a single 24 GB GPU without loading a second 8B Teacher:
- **Single-Backbone Weight Sharing**: Frozen 4-bit weights stay resident once; `set_mode(use_mla)` swaps `self_attn` and toggles `LoRALinear.enabled` (`False` for Teacher, `True` for Student).
- **Exact Chunked LM-Head KL + CE** (`chunked_lm_head_kl_ce`): Computes exact hidden-state gradients in 128-token slices (`5.09e-11` max diff vs full logits), eliminating the 10–40 GiB logits OOM wall during 4K–128K training.
- **`ReadOnlyPrefixCache` + Hybrid Gradient Checkpointing**: Prefills `[0 : seq_len - grad_window]` under `no_grad`, wraps the cache in an immutable view so backward recomputation never double-appends, and sets `_can_checkpoint_with_cache = True` on decoder layers during prefix-cached forward so hybrid GQA+MLA models train up to 128K in `21.11 GiB`.

### Option A (`rope_dim=64` + Toggleable MLP QLoRA) Results on `Qwen3-8B`
Doubling retained RoPE dims (`32 → 64`, `shared=0`) cuts zero-shot PPL nearly in half (`85.625 → 46.899`). Adding toggleable `r=16, alpha=4.0` LoRA on frozen 4-bit `gate/up/down_proj` (`scaled_32k`, `9.63M` cumulative tokens across `4K → 16K → 32K`) yields:
- **WikiText-2 PPL**: **`19.416`** (`+4.81` vs Teacher `14.61`)
- **MMLU-200**: **`44.5% (89/200)`** (`+19.0 pts` over `25.5%` no-LoRA baseline)
- **32K RULER**: **`100.0% (3/3)` S-NIAH** and **`100.0% (3/3)` 4-hop Variable Tracking** across all three depths (`0.1, 0.5, 0.9`).

---

## 5. Week 9–10 Sensitivity & Pareto Ablation (`Qwen3-8B`)

### 5.1 Layer Sensitivity Profile (`r=256, rope=64`)
Under `shared_k_pe=True`, converting 6-layer blocks in isolation shows that **layers `0–5` dominate initialization sensitivity** (`125.25` PPL vs `16.71–24.96` for blocks `6–35`), with **layer 0 alone** causing `26.58` PPL (`14.70–15.14` for single layers `1..35`).

### 5.2 Controlled 1.76M-Token Option A Matrix & 128K Systems Frontier

| Config (`rope=64`) | 128K KV (Comp.) | 128K Peak | 128K Absorbed TPOT (vs Expanded) | Zero-Shot PPL | 1.76M `best_ppl` | MMLU-200 | 32K RULER (NIAH / VT) |
|---|---|---|---|---|---|---|---|
| `36/36, r=128, shared=1` | **`1.688 GiB`** (`10.67×`) | **`13.79 GiB`** | **`95.50 ms`** (`3.05×`) | `1141.13` | `183.42` | `24.0%` | `0% / 0%` |
| `36/36, r=256, shared=1` | **`2.812 GiB`** (`6.40×`) | **`14.42 GiB`** | **`96.49 ms`** (**`15.06×`**) | `719.31` | `107.84` | `26.0%` | `33.3% / 0%` |
| `last:30, r=256, shared=1` | `5.344 GiB` (`3.37×`) | `16.92 GiB` | `119.58 ms` (`10.50×`) | `168.68` | `27.59` | `23.5%` | `0% / 66.7%` |
| **`36/36, r=256, shared=0`** | `6.750 GiB` (`2.67×`) | `18.50 GiB` | `154.52 ms` (`10.91×`) | **`46.90`** | **`20.56`** | **`42.5%`** | `33.3% / 33.3%` |
| `last:24, r=256, shared=1` | `7.875 GiB` (`2.29×`) | `19.42 GiB` | `149.41 ms` (`7.12×`) | `102.10` | `20.80` | `28.5%` | `33.3% / 0%` |

**Takeaway**: Keeping per-KV-head RoPE (`shared=0, 36/36`) strictly dominates dropping early layers under `shared=1` (`last:24`) — achieving better PPL (`20.56` vs `20.80`), higher MMLU (`42.5%` vs `28.5%`), and **smaller** 128K KV cache (`6.75 GiB` vs `7.88 GiB`). Meanwhile, `shared=1` (`r=128/256`) occupies the extreme memory/speed corner (`1.69–2.81 GiB` KV, `<97 ms` O(1) TPOT, up to **`15.06×`** absorption speedup) and requires larger distillation budgets (>10–50M tokens) to recover from collapsing 8 RoPE heads into 1.

---

## 6. Week 11 Cross-Model Generalization (`Qwen/Qwen3-4B`)

`Qwen/Qwen3-4B` has 36 layers, `hidden_size=2560`, 32 Q heads, 8 KV heads, `head_dim=128`. Even though 4-bit weights shrink to **`2.628 GiB`**, its 128K GQA KV cache remains **`18.0 GiB`**:
- **Native GQA Systems**: `64K` (`14.38 GiB`), `96K` (`20.13 GiB`), **`128K` OOM (`21.35 GiB`)**.
- **Full 36-Layer MLA Systems**:
  - `r=128, rope=64, shared=1` (`1.688 GiB` KV, `10.67×`): 128K prefill peak **`9.79 GiB`**, decode peak **`4.47 GiB`**, absorbed TPOT **`92.47 ms`** (**`15.38×`** over expanded `1422.24 ms`).
  - `r=256, rope=64, shared=1` (`2.812 GiB` KV, `6.40×`): 128K prefill peak **`10.99 GiB`**, decode peak **`5.67 GiB`**, absorbed TPOT **`93.24 ms`** (**`16.87×`** over expanded `1572.59 ms`).
- **Distillation Transfer (`W11-A`, `shared=0`, `1.76M` tokens)**: PPL `93.04 → 27.58` (`+4.41` vs Teacher `23.18`), MMLU-200 `23.5% → 38.5%`, 32K RULER `33.3%` NIAH / `33.3%` 4-hop VT at `9.64 GiB` peak training VRAM.

---

## 7. A100 `bf16` High-Throughput MMLU Chase & `r=512, rope=64, shared=0` 128K Benchmark

To push MMLU toward Teacher parity without being bottlenecked by 4-bit `bnb` dequantization on L4 (`546.0 tok/s` at `bsz=8`), we probed and switched to Colab Pro **NVIDIA A100-SXM4-40GB** (`9.59 CCU/hr`) in pure `bf16` (`--no-4bit --batch-size 8`):

| Hardware & Precision | Throughput (`seq=1024, bsz=8`) | CCU Rate | Speedup vs L4 | Tokens per CCU |
|---|---|---|---|---|
| L4 24 GB (`4-bit nf4`) | `546.0 tok/s` (`17.82 GiB`) | `2.73 CCU/hr` | `1.00×` | `~720K tok/CCU` |
| **A100 40 GB (`bf16`)** | **`2,656.7 tok/s` (`31.52 GiB`)** | `9.59 CCU/hr` | **`4.87×`** | **`~997K tok/CCU` (`1.44×`)** |

Using `r=512, rope=64, shared=0` (`9.00 GiB` @ 128K, `2.00×` compression, `q_lora r=64/a=32`, `o/mlp_lora r=32/a=16`):
- **L4 4-bit 128K Systems Benchmark (`chunk=8192`)**: Fits 128K cleanly on single 24 GB L4 (`20.93 GiB` prefill peak, `15.59 GiB` decode peak) with **`196.16 ms`** absorbed TPOT (**`9.82×`** over `1926.21 ms` expanded MLA, **`4.97×`** faster than GQA FP8 `975.7 ms`).
- **Distillation Quality (`32.4M` cumulative tokens)**:
  - **WikiText-2 PPL**: `23.680 → `**`14.424`** (`+0.360` vs pure `bf16` Teacher `14.064`)
  - **MMLU-200**: `40.0% → `**`64.5% (129/200)`** (`-4.5%` vs `bf16` Teacher `69.0%`, `-3.5%` vs `nf4` Teacher `68.0%`)
  - **32K RULER (after `16K→32K` retrieval polish)**: **`100.0% (3/3)` S-NIAH** and **`100.0% (3/3)` 4-hop VT**, plus **`33.3% (1/3)`** 64K 4-hop VT.

---

## 8. Open-Source `mlafy` Package, CI, & Limitations

`mlafy` is packaged in `pyproject.toml` (`pip install -e .`) with Python API (`mlafy.convert_qwen3_to_mla`, `MLAConfig`, `save_mlafy_checkpoint`, `load_mlafy_checkpoint`), CLI (`mlafy info`, `mlafy convert`, `mlafy verify`), Hugging Face publisher (`scripts/publish_hf.py` + `docs/HF_MODEL_CARD.md`), and automated CPU `pytest` + GitHub Actions CI (`tests/test_mlafy.py`, `.github/workflows/ci.yml`).

**Honest Limitations**:
1. **Final 4.5% MMLU Gap**: Under `r=512, rope=64, shared=0` (`2.00×` KV compression), `WikiText-2 PPL` matches the `bf16` Teacher within `+0.36` (`14.424` vs `14.064`) and 32K RULER hits `100%`, while `MMLU-200` reaches `64.5%` vs `69.0%` (`bf16` Teacher) at `32.4M` tokens; closing the last ~3.5–4.5 pts requires either full-parameter / larger-rank MLP adaptation or 100M+ token distillation.
2. **Hardware Scope**: GPU system numbers are measured on Colab Pro NVIDIA L4 (24 GB, `sdpa`) and A100-SXM4-40GB (`bf16` training); `H100` was unavailable on our tier.
