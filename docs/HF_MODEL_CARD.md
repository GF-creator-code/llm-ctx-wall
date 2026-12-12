---
license: mit
base_model: Qwen/Qwen3-8B
tags:
  - mla
  - multi-head-latent-attention
  - long-context
  - distillation
  - mlafy
---

# Qwen3-8B-MLA (`r=512, rope=64, shared=0`)

Drop-in Multi-Head Latent Attention (MLA) conversion + LoRA adapter weights for `Qwen/Qwen3-8B`, produced by [`llm-ctx-wall`](https://github.com/GF-creator-code/llm-ctx-wall) (`mlafy`).

## Summary Metrics

| Metric | `Qwen3-8B` Teacher (`bf16`) | `Qwen3-8B` MLA (`r=512, rope=64, shared=0`) |
|---|---|---|
| **128K KV Cache (`bf16`)** | `18.00 GiB` | **`9.00 GiB`** (`2.00×` compression) |
| **128K L4 Peak / Absorbed TPOT** | OOM | **`20.93 GiB` / `196.16 ms`** (`9.82×` vs expanded) |
| **WikiText-2 PPL** | `14.064` | **`14.424`** (`+0.360`) |
| **MMLU-200 (0-shot)** | `69.0%` (`68.0%` nf4) | **`64.5%`** (up from `40.0%` zero-shot) |
| **32K RULER (S-NIAH / 4-hop VT)** | `100% / 100%` | **`100% (3/3)` / `100% (3/3)`** |

## Usage

```bash
git clone https://github.com/GF-creator-code/llm-ctx-wall.git
cd llm-ctx-wall && pip install -e .
```

Load `mla_adapter_weights.pt` onto `Qwen/Qwen3-8B` using `mlafy.load_mlafy_checkpoint` (or `mla.distill.load_mla_state`).
