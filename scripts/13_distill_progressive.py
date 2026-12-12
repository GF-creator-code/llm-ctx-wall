"""Week 5-8: Scaled Progressive-Context (4K -> 16K -> 32K -> 128K) GQA -> MLA Distillation.

Single-backbone, memory-engineered distillation pipeline for 24GB single-GPU (NVIDIA L4):
- Variance-Balanced Activation-Aware RRR initialization (`freq_weighted` Partial-RoPE).
- Optional 32-head `kv_b_proj` expansion (4x MLA expressivity at 0 extra KV cache cost)
  + FP32 master-weight LoRA adapters on frozen 4-bit `q_proj` / `o_proj`.
- Exact Chunked LM-Head KL + CE backward (eliminates the full-sequence logits OOM wall
  at 4K-128K training; bit-for-bit gradient equivalent to full-sequence loss).
- Immutable `ReadOnlyPrefixCache` for gradient-checkpointed Prefix-Cached long-context
  distillation at 16K / 32K / 128K (attends over full compressed MLA cache in <16 GiB).
- Atomic checkpoint/resume (MLA weights + LoRA + optimizer + scheduler + stage + cursor)
  with persistent JSONL telemetry and automated PPL / RULER / MMLU gating.

Presets:
- `smoke`     : Tiny 2-layer synthetic Qwen3 model (CPU/GPU, ~15s) verifying all stages,
                prefix-cached grad checkpointing, and exact checkpoint save/resume.
- `fast_poc`  : ~30 min on L4 (~3M tokens across 512 -> 2K -> 4K) on Qwen3-8B.
- `full_128k` : Full Week 5-8 5-stage progressive curriculum (~27M tokens across
                1K warmstart -> 4K -> 16K -> 32K -> 128K), resumable across Colab runs.

Usage (local or Colab):
  python scripts/13_distill_progressive.py --preset smoke --ckpt-dir ./tmp_smoke
  python scripts/13_distill_progressive.py --preset full_128k --kv-lora-rank 160 \
      --rope-dim 64 --shared-k-pe --kv-heads-out 32 --q-lora-r 32 --o-lora-r 16 \
      --ckpt-dir /content/drive/MyDrive/llm-ctx-wall/ckpts/r160_s1 --resume
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import subprocess
import sys
import time
import zipfile
from typing import Optional

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

# Bootstrap packages only when running on Colab GPU runtime (skipped for local CPU smoke)
if os.path.exists("/content"):
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "-q", "-U",
         "bitsandbytes>=0.46.1", "transformers", "accelerate", "datasets"]
    )
    if os.path.exists("/content/mla.zip"):
        with zipfile.ZipFile("/content/mla.zip", "r") as zf:
            zf.extractall("/content")
    sys.path.insert(0, "/content")

if "__file__" in globals():
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def build_stage_presets(preset: str):
    from mla.distill import StageConfig

    if preset == "smoke":
        return [
            StageConfig(
                name="s0_warmstart_32",
                seq_len=32,
                steps=2,
                grad_accum=1,
                lr=5e-4,
                kl_weight=0.0,
                mse_weight=1.0,
                ce_weight=0.0,
                grad_window=0,
                use_teacher_kl=True,
                eval_every=2,
                save_every=2,
            ),
            StageConfig(
                name="s1_fullseq_64",
                seq_len=64,
                steps=2,
                grad_accum=2,
                lr=3e-4,
                kl_weight=1.0,
                mse_weight=1.0,
                ce_weight=0.1,
                grad_window=0,
                use_teacher_kl=True,
                eval_every=2,
                save_every=2,
            ),
            StageConfig(
                name="s2_prefix_128",
                seq_len=128,
                steps=2,
                grad_accum=1,
                lr=1e-4,
                kl_weight=1.0,
                mse_weight=0.5,
                ce_weight=0.1,
                grad_window=48,
                use_teacher_kl=True,
                niah_mix_prob=0.5,
                eval_every=2,
                save_every=2,
            ),
            StageConfig(
                name="s3_long_ce_160",
                seq_len=160,
                steps=2,
                grad_accum=1,
                lr=5e-5,
                kl_weight=0.0,
                mse_weight=0.0,
                ce_weight=1.0,
                grad_window=48,
                use_teacher_kl=False,
                niah_mix_prob=0.5,
                eval_every=2,
                save_every=2,
            ),
        ]

    if preset == "fast_poc":
        return [
            StageConfig(
                name="s0_align_1k",
                seq_len=1024,
                steps=150,
                grad_accum=4,
                lr=1.5e-5,
                kl_weight=1.0,
                mse_weight=1.0,
                ce_weight=0.1,
                grad_window=0,
                use_teacher_kl=True,
                eval_every=30,
                save_every=30,
            ),
            StageConfig(
                name="s1_align_2k",
                seq_len=2048,
                steps=100,
                grad_accum=4,
                lr=1.0e-5,
                kl_weight=1.0,
                mse_weight=0.5,
                ce_weight=0.1,
                grad_window=0,
                use_teacher_kl=True,
                niah_mix_prob=0.10,
                eval_every=25,
                save_every=25,
            ),
            StageConfig(
                name="s2_extend_4k",
                seq_len=4096,
                steps=40,
                grad_accum=2,
                lr=5.0e-6,
                kl_weight=1.0,
                mse_weight=0.25,
                ce_weight=0.1,
                grad_window=0,
                use_teacher_kl=True,
                niah_mix_prob=0.20,
                eval_every=20,
                save_every=20,
            ),
        ]

    if preset == "scaled_32k":
        return [
            # Stage 0: Bulk 4K alignment (~3.28M tokens) via Chunked LM-Head KL + light NMSE
            StageConfig(
                name="s0_align_4k",
                seq_len=4096,
                steps=200,
                grad_accum=4,
                lr=2.0e-5,
                kl_weight=1.0,
                mse_weight=0.3,
                ce_weight=0.1,
                grad_window=0,
                use_teacher_kl=True,
                niah_mix_prob=0.0,
                eval_every=25,
                save_every=25,
            ),
            # Stage 1: 16K prefix-cached KL + retrieval extension (~1.97M tokens; 12K prefix + 4K grad window)
            StageConfig(
                name="s1_extend_16k",
                seq_len=16384,
                steps=60,
                grad_accum=2,
                lr=1.0e-5,
                kl_weight=1.0,
                mse_weight=0.15,
                ce_weight=0.1,
                grad_window=4096,
                use_teacher_kl=True,
                niah_mix_prob=0.25,
                eval_every=30,
                save_every=20,
            ),
            # Stage 2: 32K prefix-cached KL + retrieval extension (~2.62M tokens; 28K prefix + 4K grad window)
            StageConfig(
                name="s2_extend_32k",
                seq_len=32768,
                steps=40,
                grad_accum=2,
                lr=5.0e-6,
                kl_weight=1.0,
                mse_weight=0.1,
                ce_weight=0.1,
                grad_window=4096,
                use_teacher_kl=True,
                niah_mix_prob=0.40,
                eval_every=20,
                save_every=20,
            ),
        ]

    if preset == "scaled_128k":
        return [
            # Stage 0: Bulk 4K alignment (~3.28M tokens) across golden lr=8.0e-6 -> 2.7e-6 band
            StageConfig(
                name="s0_align_4k",
                seq_len=4096,
                steps=200,
                grad_accum=4,
                lr=8.0e-6,
                kl_weight=1.0,
                mse_weight=0.4,
                ce_weight=0.1,
                grad_window=0,
                use_teacher_kl=True,
                niah_mix_prob=0.0,
                eval_every=25,
                save_every=25,
            ),
            # Stage 1: 16K prefix-cached KL extension (~1.97M tokens; 12K prefix + 4K grad window)
            StageConfig(
                name="s1_extend_16k",
                seq_len=16384,
                steps=60,
                grad_accum=2,
                lr=5.0e-6,
                kl_weight=1.0,
                mse_weight=0.2,
                ce_weight=0.1,
                grad_window=4096,
                use_teacher_kl=True,
                niah_mix_prob=0.15,
                eval_every=30,
                save_every=20,
            ),
            # Stage 2: 32K prefix-cached KL extension (~2.62M tokens; 28K prefix + 4K grad window)
            StageConfig(
                name="s2_extend_32k",
                seq_len=32768,
                steps=40,
                grad_accum=2,
                lr=3.0e-6,
                kl_weight=1.0,
                mse_weight=0.1,
                ce_weight=0.1,
                grad_window=4096,
                use_teacher_kl=True,
                niah_mix_prob=0.25,
                eval_every=20,
                save_every=20,
            ),
            # Stage 3: 128K long-context continuation + NIAH/VT retrieval (~2.62M tokens; 126K MLA cache + 2K grad)
            StageConfig(
                name="s3_extend_128k",
                seq_len=131072,
                steps=20,
                grad_accum=1,
                lr=2.0e-6,
                kl_weight=0.0,
                mse_weight=0.0,
                ce_weight=1.0,
                grad_window=2048,
                use_teacher_kl=False,
                niah_mix_prob=0.50,
                eval_every=10,
                save_every=10,
            ),
        ]

    if preset == "full_128k":
        return [
            # Stage 0: 1K Joint KL + Attention-NMSE alignment (~1.2M tokens, gentle lr=1.5e-5)
            StageConfig(
                name="s0_align_1k",
                seq_len=1024,
                steps=300,
                grad_accum=4,
                lr=1.5e-5,
                kl_weight=1.0,
                mse_weight=1.5,
                ce_weight=0.1,
                grad_window=0,
                use_teacher_kl=True,
                eval_every=50,
                save_every=50,
            ),
            # Stage 1: Bulk 4K alignment (~13.1M tokens) via Chunked LM-Head KL + NMSE
            StageConfig(
                name="s1_align_4k",
                seq_len=4096,
                steps=800,
                grad_accum=4,
                lr=1.2e-5,
                kl_weight=1.0,
                mse_weight=0.5,
                ce_weight=0.1,
                grad_window=0,
                use_teacher_kl=True,
                niah_mix_prob=0.05,
                eval_every=100,
                save_every=50,
            ),
            # Stage 2: 16K prefix-cached KL extension (~4.9M tokens; 12K prefix + 4K grad window)
            StageConfig(
                name="s2_extend_16k",
                seq_len=16384,
                steps=150,
                grad_accum=2,
                lr=8.0e-6,
                kl_weight=1.0,
                mse_weight=0.25,
                ce_weight=0.1,
                grad_window=4096,
                use_teacher_kl=True,
                niah_mix_prob=0.15,
                eval_every=50,
                save_every=25,
            ),
            # Stage 3: 32K prefix-cached KL extension (~5.2M tokens; 28K prefix + 4K grad window)
            StageConfig(
                name="s3_extend_32k",
                seq_len=32768,
                steps=80,
                grad_accum=2,
                lr=5.0e-6,
                kl_weight=1.0,
                mse_weight=0.15,
                ce_weight=0.1,
                grad_window=4096,
                use_teacher_kl=True,
                niah_mix_prob=0.25,
                eval_every=40,
                save_every=20,
            ),
            # Stage 4: 128K long-context continuation + NIAH/VT retrieval (~3.9M tokens; 126K MLA cache + 2K grad)
            StageConfig(
                name="s4_extend_128k",
                seq_len=131072,
                steps=30,
                grad_accum=1,
                lr=3.0e-6,
                kl_weight=0.0,
                mse_weight=0.0,
                ce_weight=1.0,
                grad_window=2048,
                use_teacher_kl=False,
                niah_mix_prob=0.50,
                eval_every=15,
                save_every=10,
            ),
        ]

    if preset == "mmlu_chase":
        return [
            # Stage 0: High-throughput 1K bulk alignment (with --batch-size 4 -> 16,384 tok/step; 1200 steps = 19.66M tok)
            StageConfig(
                name="s0_bulk_1k",
                seq_len=1024,
                steps=1200,
                grad_accum=4,
                lr=5.0e-5,
                kl_weight=1.0,
                mse_weight=0.5,
                ce_weight=0.1,
                grad_window=0,
                use_teacher_kl=True,
                niah_mix_prob=0.0,
                eval_every=50,
                save_every=50,
            ),
            # Stage 1: Mid-context 2K alignment (with --batch-size 4, grad_accum=2 -> 16,384 tok/step; 400 steps = 6.55M tok)
            StageConfig(
                name="s1_mid_2k",
                seq_len=2048,
                steps=400,
                grad_accum=2,
                lr=2.0e-5,
                kl_weight=1.0,
                mse_weight=0.25,
                ce_weight=0.1,
                grad_window=0,
                use_teacher_kl=True,
                niah_mix_prob=0.15,
                eval_every=50,
                save_every=50,
            ),
            # Stage 2: 16K prefix-cached retrieval polish (40 steps = 1.31M tok)
            StageConfig(
                name="s2_polish_16k",
                seq_len=16384,
                steps=40,
                grad_accum=2,
                lr=5.0e-6,
                kl_weight=1.0,
                mse_weight=0.15,
                ce_weight=0.1,
                grad_window=4096,
                use_teacher_kl=True,
                niah_mix_prob=0.35,
                eval_every=20,
                save_every=20,
            ),
        ]

    if preset == "mmlu_polish":
        return [
            # Stage 0: MMLU auxiliary_train + FineWeb-Edu 1K KL alignment (300 steps x 32K tok = 9.83M tok @ bsz=8)
            StageConfig(
                name="s0_mmlu_1k",
                seq_len=1024,
                steps=300,
                grad_accum=4,
                lr=3.0e-5,
                kl_weight=1.0,
                mse_weight=0.4,
                ce_weight=0.1,
                grad_window=0,
                use_teacher_kl=True,
                niah_mix_prob=0.0,
                eval_every=100,
                save_every=100,
            ),
            # Stage 1: 16K prefix-cached retrieval polish (30 steps = 0.98M tok)
            StageConfig(
                name="s1_polish_16k",
                seq_len=16384,
                steps=30,
                grad_accum=2,
                lr=5.0e-6,
                kl_weight=1.0,
                mse_weight=0.15,
                ce_weight=0.1,
                grad_window=4096,
                use_teacher_kl=True,
                niah_mix_prob=0.35,
                eval_every=15,
                save_every=15,
            ),
        ]

    if preset == "mmlu_final":
        return [
            # Stage 0: High-density 512-tok MMLU auxiliary_train + FineWeb KL alignment (60 steps @ bsz=8 -> 0.98M tok)
            StageConfig(
                name="s0_mmlu_512",
                seq_len=512,
                steps=60,
                grad_accum=4,
                lr=2.0e-5,
                kl_weight=1.0,
                mse_weight=0.4,
                ce_weight=0.1,
                grad_window=0,
                use_teacher_kl=True,
                niah_mix_prob=0.0,
                eval_every=30,
                save_every=30,
            ),
            # Stage 1: 16K prefix-cached retrieval polish at effective LR=1.5e-5 (60 steps -> 1.97M tok)
            StageConfig(
                name="s1_polish_16k",
                seq_len=16384,
                steps=60,
                grad_accum=2,
                lr=1.5e-5,
                kl_weight=1.0,
                mse_weight=0.2,
                ce_weight=0.1,
                grad_window=4096,
                use_teacher_kl=True,
                niah_mix_prob=0.35,
                eval_every=30,
                save_every=30,
            ),
        ]

    if preset == "ruler_polish_32k":
        return [
            # Stage 0: 16K prefix-cached retrieval polish (50 steps -> 1.64M tok)
            StageConfig(
                name="s0_polish_16k",
                seq_len=16384,
                steps=50,
                grad_accum=2,
                lr=1.5e-5,
                kl_weight=1.0,
                mse_weight=0.2,
                ce_weight=0.1,
                grad_window=4096,
                use_teacher_kl=True,
                niah_mix_prob=0.40,
                eval_every=25,
                save_every=25,
            ),
            # Stage 1: 32K prefix-cached retrieval polish (30 steps -> 1.97M tok)
            StageConfig(
                name="s1_polish_32k",
                seq_len=32768,
                steps=30,
                grad_accum=2,
                lr=8.0e-6,
                kl_weight=1.0,
                mse_weight=0.15,
                ce_weight=0.1,
                grad_window=4096,
                use_teacher_kl=True,
                niah_mix_prob=0.50,
                eval_every=15,
                save_every=15,
            ),
        ]

    raise ValueError(f"Unknown preset: {preset}")


def parse_args():
    env = os.environ
    parser = argparse.ArgumentParser(description="Progressive-context GQA -> MLA distillation")
    parser.add_argument("--preset", choices=["smoke", "fast_poc", "scaled_32k", "scaled_128k", "full_128k", "mmlu_chase", "mmlu_polish", "mmlu_final", "ruler_polish_32k"], default=env.get("DISTILL_PRESET", "scaled_128k"))
    parser.add_argument("--model", type=str, default=env.get("MLA_MODEL", "Qwen/Qwen3-8B"))
    parser.add_argument("--convert-layers", type=str, default=env.get("MLA_CONVERT_LAYERS", "all"))
    parser.add_argument("--kv-lora-rank", type=int, default=int(env.get("MLA_RANK", "256")))
    parser.add_argument("--rope-dim", type=int, default=int(env.get("MLA_ROPE", "32")))
    parser.add_argument("--shared-k-pe", action="store_true", default=(env.get("MLA_SHARED", "0") == "1"))
    parser.add_argument("--per-head-k-pe", action="store_true", default=False)
    parser.add_argument("--kv-heads-out", type=int, default=int(env.get("MLA_KV_HEADS_OUT", "32")))
    parser.add_argument("--rope-select", choices=["freq_weighted", "high_freq", "norm"], default=env.get("MLA_ROPE_SELECT", "freq_weighted"))
    parser.add_argument("--no-balance-kv", action="store_true", default=(env.get("MLA_NO_BALANCE_KV", "0") == "1"))
    parser.add_argument("--no-4bit", action="store_true", default=(env.get("MLA_NO_4BIT", "0") == "1"))
    parser.add_argument("--v-weight", type=float, default=float(env.get("MLA_V_WEIGHT", "1.5")))
    parser.add_argument("--q-lora-r", type=int, default=int(env.get("MLA_QLORA_R", "0")))
    parser.add_argument("--o-lora-r", type=int, default=int(env.get("MLA_OLORA_R", "0")))
    parser.add_argument("--q-lora-alpha", type=float, default=float(env.get("MLA_QLORA_ALPHA", "4.0")))
    parser.add_argument("--o-lora-alpha", type=float, default=float(env.get("MLA_OLORA_ALPHA", "4.0")))
    parser.add_argument("--mlp-lora-r", type=int, default=int(env.get("MLA_MLPLORA_R", "0")))
    parser.add_argument("--mlp-lora-alpha", type=float, default=float(env.get("MLA_MLPLORA_ALPHA", "4.0")))
    parser.add_argument("--lora-lr-mult", type=float, default=float(env.get("MLA_LORA_LR_MULT", "2.0")))
    parser.add_argument("--logit-chunk", type=int, default=int(env.get("MLA_LOGIT_CHUNK", "128")))
    parser.add_argument("--prefill-chunk", type=int, default=int(env.get("MLA_PREFILL_CHUNK", "4096")))
    parser.add_argument("--batch-size", type=int, default=int(env.get("MLA_BATCH_SIZE", "1")))
    parser.add_argument("--dataset", choices=["fineweb_edu", "wikitext", "local_jsonl", "synthetic"], default=env.get("MLA_DATASET", "fineweb_edu"))
    parser.add_argument("--local-jsonl", type=str, default=env.get("MLA_LOCAL_JSONL", None))
    parser.add_argument("--ckpt-dir", type=str, default=env.get("MLA_CKPT_DIR", "/content/mla_progressive_ckpts"))
    parser.add_argument("--init-from", type=str, default=env.get("MLA_INIT_FROM", ""))
    parser.add_argument("--skip-docs", type=int, default=int(env.get("MLA_SKIP_DOCS", "0")))
    parser.add_argument("--resume", action="store_true", default=(env.get("MLA_RESUME", "0") == "1"))
    parser.add_argument("--max-steps-override", type=int, default=int(env.get("MLA_MAX_STEPS", "0")))
    parser.add_argument("--only-stage", type=int, default=int(env.get("MLA_ONLY_STAGE", "-1")))
    parser.add_argument("--mmlu-every", type=int, default=int(env.get("MLA_MMLU_EVERY", "0")))
    parser.add_argument("--mmlu-mix-prob", type=float, default=float(env.get("MLA_MMLU_MIX_PROB", "0.0")))
    parser.add_argument("--base-lr", type=float, default=float(env.get("MLA_LR", "0")))
    parser.add_argument("--skip-mmlu", action="store_true", default=(env.get("MLA_SKIP_MMLU", "0") == "1"))
    parser.add_argument("--skip-ruler", action="store_true", default=(env.get("MLA_SKIP_RULER", "0") == "1"))
    parser.add_argument("--mmlu-n", type=int, default=int(env.get("MLA_MMLU_N", "200")))
    parser.add_argument("--seed", type=int, default=2026)
    args, _ = parser.parse_known_args()
    if args.per_head_k_pe:
        args.shared_k_pe = False
    return args


class DummyTokenizer:
    """Zero-download tokenizer used exclusively by `--preset smoke`."""

    vocab_size = 512
    eos_token_id = 0

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [(abs(hash(w)) % (self.vocab_size - 2)) + 1 for w in text.split()]

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return " ".join(f"t{i}" for i in ids)

    def __call__(self, text: str, return_tensors: str = "pt"):
        import torch

        ids = self.encode(text) or [1]
        return type("TokOut", (), {"input_ids": torch.tensor([ids], dtype=torch.long)})()


def load_model_and_data(args, device: str):
    import torch

    if args.preset == "smoke":
        from transformers.models.qwen3.configuration_qwen3 import Qwen3Config
        from transformers.models.qwen3.modeling_qwen3 import Qwen3ForCausalLM

        torch.manual_seed(args.seed)
        cfg = Qwen3Config(
            vocab_size=512,
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=32,
            max_position_embeddings=512,
        )
        cfg._attn_implementation = "sdpa"
        model = Qwen3ForCausalLM(cfg).to(device).eval()
        tok = DummyTokenizer()
        calib_chunks = torch.randint(1, cfg.vocab_size, (4, 64))
        eval_chunks = torch.randint(1, cfg.vocab_size, (2, 64))
        return model, tok, calib_chunks, eval_chunks

    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tok = AutoTokenizer.from_pretrained(args.model)
    if args.no_4bit:
        model = AutoModelForCausalLM.from_pretrained(
            args.model, dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa"
        ).eval()
    else:
        bnb = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_quant_type="nf4"
        )
        model = AutoModelForCausalLM.from_pretrained(
            args.model, quantization_config=bnb, device_map={"": 0}, attn_implementation="sdpa"
        ).eval()

    ds_train = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    ds_test = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    t_ids = tok.encode("\n\n".join(x for x in ds_train["text"] if len(x.strip()) > 40), add_special_tokens=False)
    e_ids = tok.encode("\n\n".join(x for x in ds_test["text"] if len(x.strip()) > 40), add_special_tokens=False)
    calib_chunks = torch.tensor(t_ids[: 8 * 512], dtype=torch.long).view(8, 512)
    eval_chunks = torch.tensor(e_ids[: 8 * 512], dtype=torch.long).view(8, 512)
    return model, tok, calib_chunks, eval_chunks


def collect_calib_inputs(model, calib_chunks, device: str) -> dict:
    import torch

    n_layers = len(model.model.layers)
    layer_inputs = {i: [] for i in range(n_layers)}
    hooks = []
    for i, layer in enumerate(model.model.layers):
        def _make_hook(idx):
            def fn(_mod, args, kwargs):
                x = args[0] if args else kwargs["hidden_states"]
                store_dtype = torch.bfloat16 if device == "cuda" else torch.float32
                layer_inputs[idx].append(x.detach().to("cpu", dtype=store_dtype).reshape(-1, x.shape[-1]))
            return fn
        hooks.append(layer.self_attn.register_forward_pre_hook(_make_hook(i), with_kwargs=True))

    with torch.no_grad():
        for b in range(calib_chunks.shape[0]):
            model(calib_chunks[b : b + 1].to(device), use_cache=False, logits_to_keep=1)
    for h in hooks:
        h.remove()
    return {i: torch.cat(v, dim=0) for i, v in layer_inputs.items()}


def prefill_prefix_cache(model, prefix_ids, chunk_size: int, device: str):
    import torch
    from transformers.cache_utils import DynamicCache

    cache = DynamicCache(config=model.config)
    pos = 0
    total = prefix_ids.shape[1]
    ctx_mgr = torch.amp.autocast("cuda", dtype=torch.bfloat16) if device == "cuda" else torch.no_grad()
    with torch.no_grad(), ctx_mgr:
        while pos < total:
            ch = prefix_ids[:, pos : pos + chunk_size]
            cpos = torch.arange(pos, pos + ch.shape[1], device=device)
            model.model(ch, past_key_values=cache, use_cache=True, cache_position=cpos)
            pos += ch.shape[1]
            del ch
    return cache


def append_jsonl(path: str, record: dict) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def parse_convert_layers(spec: str, n_layers: int) -> list[int]:
    spec = spec.strip().lower()
    if spec in ("", "all"):
        return list(range(n_layers))
    if spec.startswith("last:"):
        k = int(spec.split(":", 1)[1])
        return list(range(max(0, n_layers - k), n_layers))
    if spec.startswith("first:"):
        k = int(spec.split(":", 1)[1])
        return list(range(min(n_layers, k)))
    if spec.startswith("skip:"):
        k = int(spec.split(":", 1)[1])
        return list(range(min(n_layers, k), n_layers))
    if spec == "odd":
        return [i for i in range(n_layers) if i % 2 == 1]
    if spec == "even":
        return [i for i in range(n_layers) if i % 2 == 0]
    idxs = sorted({int(x.strip()) for x in spec.split(",") if x.strip()})
    valid = [i for i in idxs if 0 <= i < n_layers]
    if not valid:
        raise ValueError(f"No valid layer indices parsed from --convert-layers={spec!r} (n_layers={n_layers})")
    return valid


def main():
    import torch
    from mla.distill import (
        ReadOnlyPrefixCache,
        StreamingTokenPacker,
        build_synthetic_retrieval_sample,
        chunked_lm_head_kl_ce,
        eval_mmlu_subset,
        eval_ruler_suite,
        eval_wikitext_ppl,
        load_checkpoint,
        load_mla_state,
        save_checkpoint,
        stage_configs_to_dicts,
    )
    from mla.qwen3_mla import LoRALinear, Qwen3MLAAttention

    args = parse_args()
    device = "cuda" if (torch.cuda.is_available() and args.preset != "smoke") else "cpu"
    if args.preset == "smoke":
        args.kv_lora_rank = min(args.kv_lora_rank, 32)
        args.rope_dim = min(args.rope_dim, 8)
        args.kv_heads_out = min(args.kv_heads_out, 4)
        args.q_lora_r = min(args.q_lora_r, 8)
        args.o_lora_r = min(args.o_lora_r, 8)
        args.mlp_lora_r = min(args.mlp_lora_r, 8)
        args.dataset = "synthetic"
        args.prefill_chunk = 32
        args.logit_chunk = 16
        args.skip_mmlu = True
        args.skip_ruler = True

    stages = build_stage_presets(args.preset)
    if args.max_steps_override > 0:
        for st in stages:
            st.steps = min(st.steps, args.max_steps_override)

    os.makedirs(args.ckpt_dir, exist_ok=True)
    log_path = os.path.join(args.ckpt_dir, "train_log.jsonl")
    latest_ckpt = os.path.join(args.ckpt_dir, "latest.pt")
    best_weights_path = os.path.join(args.ckpt_dir, "best_mla_weights.pt")

    print(f"[init] preset={args.preset} device={device} model={args.model} ckpt_dir={args.ckpt_dir}", flush=True)
    model, tok, calib_chunks, eval_chunks = load_model_and_data(args, device)
    for p in model.parameters():
        p.requires_grad_(False)

    n_layers = len(model.model.layers)
    orig_attns = [layer.self_attn for layer in model.model.layers]

    # Measure teacher baselines
    teacher_ppl = eval_wikitext_ppl(model, eval_chunks, device=device)
    teacher_mmlu = None if args.skip_mmlu else eval_mmlu_subset(model, tok, max_questions=args.mmlu_n, device=device)
    print(f"[teacher] ppl={teacher_ppl} mmlu={teacher_mmlu}", flush=True)

    # Convert selected layers to Qwen3MLAAttention with Variance-Balanced RRR (FP32 master weights)
    converted_indices = parse_convert_layers(args.convert_layers, n_layers)
    converted_set = set(converted_indices)
    num_attn_heads = int(model.config.num_attention_heads)
    num_kv_heads = int(model.config.num_key_value_heads)
    effective_kv_heads_out = min(args.kv_heads_out, num_attn_heads)
    if num_attn_heads % effective_kv_heads_out != 0:
        effective_kv_heads_out = num_kv_heads

    layer_inputs = collect_calib_inputs(model, calib_chunks, device=device)
    mla_attns: list[Optional[Qwen3MLAAttention]] = []
    kv_params = []
    lora_params = []
    conv_stats = []
    for i, orig in enumerate(orig_attns):
        if i not in converted_set:
            mla_attns.append(None)
            continue
        x_dtype = torch.bfloat16 if device == "cuda" else torch.float32
        x_c = layer_inputs[i].to(device, dtype=x_dtype)
        mla, st = Qwen3MLAAttention.from_qwen3_attention(
            orig,
            calib_x=x_c,
            kv_lora_rank=args.kv_lora_rank,
            qk_rope_head_dim=args.rope_dim,
            shared_k_pe=args.shared_k_pe,
            ridge_lambda=1e-3,
            absorbed_decode=True,
            compute_dtype=torch.float32,
            rope_select=args.rope_select,
            balance_kv=(not args.no_balance_kv),
            v_weight=args.v_weight,
            kv_heads_out=effective_kv_heads_out,
            q_lora_r=args.q_lora_r,
            o_lora_r=args.o_lora_r,
            q_lora_alpha=args.q_lora_alpha,
            o_lora_alpha=args.o_lora_alpha,
        )
        mla.kv_a_proj.weight.requires_grad_(True)
        mla.kv_b_proj.weight.requires_grad_(True)
        kv_params.extend([mla.kv_a_proj.weight, mla.kv_b_proj.weight])
        if hasattr(mla.q_proj, "lora_a"):
            mla.q_proj.lora_a.requires_grad_(True)
            mla.q_proj.lora_b.requires_grad_(True)
            lora_params.extend([mla.q_proj.lora_a, mla.q_proj.lora_b])
        if hasattr(mla.o_proj, "lora_a"):
            mla.o_proj.lora_a.requires_grad_(True)
            mla.o_proj.lora_b.requires_grad_(True)
            lora_params.extend([mla.o_proj.lora_a, mla.o_proj.lora_b])
        mla_attns.append(mla)
        conv_stats.append(st)
        del x_c

    mlp_modules = [layer.mlp for layer in model.model.layers]
    mlp_loras = []
    if args.mlp_lora_r > 0:
        for mlp in mlp_modules:
            for proj_name in ("gate_proj", "up_proj", "down_proj"):
                base_proj = getattr(mlp, proj_name)
                wrapped = LoRALinear(
                    base_proj, rank=args.mlp_lora_r, alpha=args.mlp_lora_alpha, dtype=torch.float32
                )
                wrapped.lora_a.requires_grad_(True)
                wrapped.lora_b.requires_grad_(True)
                setattr(mlp, proj_name, wrapped)
                mlp_loras.append(wrapped)
                lora_params.extend([wrapped.lora_a, wrapped.lora_b])

    trainable = kv_params + lora_params
    del layer_inputs
    if device == "cuda":
        gc.collect()
        torch.cuda.empty_cache()

    def set_mode(use_mla: bool):
        for idx in converted_indices:
            model.model.layers[idx].self_attn = mla_attns[idx] if use_mla else orig_attns[idx]
        for ml in mlp_loras:
            ml.enabled = use_mla

    # Warm-start from prior checkpoint weights if `--init-from` is supplied and not resuming
    will_resume = bool(args.resume and os.path.exists(latest_ckpt))
    init_from_used = None
    if args.init_from and os.path.exists(args.init_from) and not will_resume:
        init_ckpt = torch.load(args.init_from, map_location="cpu", weights_only=False)
        load_mla_state(mla_attns, init_ckpt["layers"], mlp_modules=mlp_modules)
        init_from_used = args.init_from
        print(f"[init_from] loaded weights from {args.init_from}", flush=True)
        del init_ckpt

    # Compute exact KV footprint of this MLA geometry (averaged across converted vs unconverted layers)
    cfg = model.config
    head_dim = getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)
    gqa_elems = 2 * cfg.num_key_value_heads * head_dim
    pe_cache_elems = args.rope_dim if args.shared_k_pe else cfg.num_key_value_heads * args.rope_dim
    mla_elems = args.kv_lora_rank + pe_cache_elems
    n_converted = len(converted_indices)
    avg_elems = (n_converted * mla_elems + (n_layers - n_converted) * gqa_elems) / n_layers
    kv_128k_gib = round(n_layers * avg_elems * 2 * 131072 / 2**30, 3)
    n_trainable_m = round(sum(p.numel() for p in trainable) / 1e6, 2)
    n_kv_m = round(sum(p.numel() for p in kv_params) / 1e6, 2)
    n_lora_m = round(sum(p.numel() for p in lora_params) / 1e6, 2)

    set_mode(True)
    ppl_init = eval_wikitext_ppl(model, eval_chunks, device=device)
    n_conv_denom = max(1, len(conv_stats))
    mean_k_err = round(sum(s["k_nope_rel_err"] for s in conv_stats) / n_conv_denom, 4)
    mean_v_err = round(sum(s["v_rel_err"] for s in conv_stats) / n_conv_denom, 4)
    mean_pe_err = round(sum(s["k_pe_rel_err"] for s in conv_stats) / n_conv_denom, 4)
    init_report = {
        "event": "init",
        "model": args.model,
        "convert_layers": args.convert_layers,
        "n_converted": n_converted,
        "n_layers": n_layers,
        "converted_indices": converted_indices,
        "kv_compression_ratio": round(gqa_elems / avg_elems, 2),
        "kv_128k_gib": kv_128k_gib,
        "kv_heads_out": effective_kv_heads_out,
        "trainable_params_m": n_trainable_m,
        "kv_params_m": n_kv_m,
        "lora_params_m": n_lora_m,
        "q_lora_r": args.q_lora_r,
        "q_lora_alpha": args.q_lora_alpha,
        "q_lora_scale": round(args.q_lora_alpha / args.q_lora_r, 4) if args.q_lora_r > 0 else 0.0,
        "o_lora_r": args.o_lora_r,
        "o_lora_alpha": args.o_lora_alpha,
        "o_lora_scale": round(args.o_lora_alpha / args.o_lora_r, 4) if args.o_lora_r > 0 else 0.0,
        "mlp_lora_r": args.mlp_lora_r,
        "mlp_lora_alpha": args.mlp_lora_alpha,
        "mlp_lora_scale": round(args.mlp_lora_alpha / args.mlp_lora_r, 4) if args.mlp_lora_r > 0 else 0.0,
        "lora_lr_mult": args.lora_lr_mult,
        "init_from": init_from_used,
        "teacher_ppl": teacher_ppl,
        "teacher_mmlu": teacher_mmlu,
        "init_ppl": ppl_init,
        "mean_k_nope_rel_err": mean_k_err,
        "mean_v_rel_err": mean_v_err,
        "mean_k_pe_rel_err": mean_pe_err,
        "stages": stage_configs_to_dicts(stages),
    }
    print("[init_report] " + json.dumps(init_report), flush=True)
    append_jsonl(log_path, init_report)

    # Restore resume state if requested and checkpoint exists
    start_stage = 0
    start_step_in_stage = 0
    global_step = 0
    tokens_seen = 0
    best_ppl = ppl_init
    skip_docs = args.skip_docs
    resume_opt_state = None
    resume_sched_state = None

    if args.resume and os.path.exists(latest_ckpt):
        meta = load_checkpoint(latest_ckpt, mla_attns, mlp_modules=mlp_modules)
        start_stage = int(meta.get("stage_idx", 0))
        start_step_in_stage = int(meta.get("step_in_stage", 0))
        global_step = int(meta.get("global_step", 0))
        tokens_seen = int(meta.get("tokens_seen", 0))
        best_ppl = float(meta.get("best_ppl", ppl_init))
        skip_docs = int(meta.get("docs_consumed", 0))
        raw_ckpt = torch.load(latest_ckpt, map_location="cpu", weights_only=False)
        resume_opt_state = raw_ckpt.get("optimizer")
        resume_sched_state = raw_ckpt.get("scheduler")
        del raw_ckpt
        print(
            f"[resume] stage={start_stage} step_in_stage={start_step_in_stage} "
            f"global_step={global_step} tokens={tokens_seen} best_ppl={best_ppl} docs={skip_docs}",
            flush=True,
        )

    packer = StreamingTokenPacker(
        tok,
        source=args.dataset,
        local_jsonl=args.local_jsonl,
        seed=args.seed,
        skip_docs=skip_docs,
        mmlu_mix_prob=args.mmlu_mix_prob,
    )
    rng = random.Random(args.seed + global_step)

    # Per-layer attention-output capture hooks
    teacher_outs: list[Optional[torch.Tensor]] = [None] * n_layers
    student_outs: list[Optional[torch.Tensor]] = [None] * n_layers
    cap_mode = {"mode": None}
    hook_handles = []
    for i in converted_indices:
        def _th(idx):
            def fn(_m, _in, out):
                if cap_mode["mode"] == "teacher":
                    teacher_outs[idx] = out[0].detach()
            return fn
        def _sh(idx):
            def fn(_m, _in, out):
                if cap_mode["mode"] == "student":
                    student_outs[idx] = out[0]
            return fn
        hook_handles.append(orig_attns[i].register_forward_hook(_th(i)))
        hook_handles.append(mla_attns[i].register_forward_hook(_sh(i)))

    t_global = time.perf_counter()
    model.enable_input_require_grads()

    # Single persistent AdamW + monotonic cosine schedule across all stages
    # (avoids inter-stage Adam momentum reset & LR re-spike observed in early PoC)
    total_all_steps = sum(s.steps for s in stages)
    base_lr = args.base_lr if args.base_lr > 0 else stages[0].lr
    param_groups = [{"params": kv_params, "lr": base_lr}]
    if lora_params:
        param_groups.append({"params": lora_params, "lr": base_lr * args.lora_lr_mult})
    opt = torch.optim.AdamW(param_groups, weight_decay=0.01)
    global_warmup = max(2, min(30, total_all_steps // 15))

    def _global_lr_fn(cur_s: int) -> float:
        if cur_s < global_warmup:
            return float(cur_s + 1) / float(global_warmup)
        prog = float(cur_s - global_warmup) / float(max(1, total_all_steps - global_warmup))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _global_lr_fn)
    if resume_opt_state is not None:
        if len(resume_opt_state.get("param_groups", [])) == len(opt.param_groups):
            opt.load_state_dict(resume_opt_state)
            if resume_sched_state is not None:
                sched.load_state_dict(resume_sched_state)
        else:
            print(
                f"[resume] optimizer param_groups mismatch "
                f"({len(resume_opt_state.get('param_groups', []))} vs {len(opt.param_groups)}); "
                f"re-initializing AdamW and fast-forwarding scheduler to step {global_step}",
                flush=True,
            )
            if resume_sched_state is not None:
                sched.load_state_dict(resume_sched_state)
        resume_opt_state = None
        resume_sched_state = None

    for stage_idx in range(start_stage, len(stages)):
        if args.only_stage >= 0 and stage_idx != args.only_stage:
            continue
        stage = stages[stage_idx]
        first_step = start_step_in_stage + 1 if stage_idx == start_stage else 1
        if first_step > stage.steps:
            continue

        print(
            f"[stage_start] idx={stage_idx} name={stage.name} seq_len={stage.seq_len} "
            f"grad_window={stage.grad_window} steps={first_step}..{stage.steps} cur_lr={sched.get_last_lr()[0]:.2e}",
            flush=True,
        )

        use_amp = device == "cuda"
        for step in range(first_step, stage.steps + 1):
            opt.zero_grad(set_to_none=True)
            acc_kl, acc_mse, acc_ce = 0.0, 0.0, 0.0
            use_prefix = stage.grad_window > 0 and stage.seq_len > stage.grad_window
            micro_bsz = 1 if use_prefix else max(1, args.batch_size)

            for _micro in range(stage.grad_accum):
                if stage.niah_mix_prob > 0.0 and rng.random() < stage.niah_mix_prob:
                    if micro_bsz == 1:
                        ids_cpu, labels_cpu = build_synthetic_retrieval_sample(tok, stage.seq_len, rng)
                    else:
                        seq_list, lbl_list = [], []
                        for bi in range(micro_bsz):
                            if bi == 0 or rng.random() < stage.niah_mix_prob:
                                si, sl = build_synthetic_retrieval_sample(tok, stage.seq_len, rng)
                            else:
                                si = packer.next_sequence(stage.seq_len)
                                sl = si.clone()
                            seq_list.append(si)
                            lbl_list.append(sl)
                        ids_cpu = torch.cat(seq_list, dim=0)
                        labels_cpu = torch.cat(lbl_list, dim=0)
                else:
                    ids_cpu = packer.next_batch(micro_bsz, stage.seq_len)
                    labels_cpu = ids_cpu.clone()

                ids = ids_cpu.to(device)
                labels = labels_cpu.to(device)
                need_mse = stage.mse_weight > 0.0 and stage.use_teacher_kl
                need_lm = (stage.kl_weight > 0.0 and stage.use_teacher_kl) or (stage.ce_weight > 0.0)

                if use_prefix:
                    prefix_len = stage.seq_len - stage.grad_window
                    prefix_ids = ids[:, :prefix_len]
                    win_ids = ids[:, prefix_len:]
                    win_labels = labels[:, prefix_len:]
                    win_cpos = torch.arange(prefix_len, stage.seq_len, device=device)
                else:
                    prefix_len = 0
                    win_ids = ids
                    win_labels = labels
                    win_cpos = None

                # 1. Teacher forward (optional — disabled for 128K stage where teacher bf16 KV OOMs)
                t_hidden = None
                if stage.use_teacher_kl:
                    set_mode(False)
                    model.eval()
                    model.gradient_checkpointing_disable()
                    cap_mode["mode"] = None
                    t_cache = prefill_prefix_cache(model, prefix_ids, args.prefill_chunk, device) if use_prefix else None
                    cap_mode["mode"] = "teacher" if need_mse else None
                    ctx_mgr = torch.amp.autocast("cuda", dtype=torch.bfloat16) if use_amp else torch.no_grad()
                    with torch.no_grad(), ctx_mgr:
                        if use_prefix:
                            t_out = model.model(win_ids, past_key_values=t_cache, use_cache=True, cache_position=win_cpos)
                        else:
                            t_out = model.model(win_ids, use_cache=False)
                        t_hidden = t_out.last_hidden_state.detach()
                    cap_mode["mode"] = None
                    if t_cache is not None:
                        del t_cache
                        if use_amp:
                            torch.cuda.empty_cache()

                # 2. Student prefix prefill (if prefix-cached) -> immutable ReadOnlyPrefixCache
                set_mode(True)
                s_prefix_ro = None
                if use_prefix:
                    model.eval()
                    model.gradient_checkpointing_disable()
                    cap_mode["mode"] = None
                    s_base_cache = prefill_prefix_cache(model, prefix_ids, args.prefill_chunk, device)
                    s_prefix_ro = ReadOnlyPrefixCache(s_base_cache)
                    del s_base_cache

                # 3. Student gradient-checkpointed forward on window (or full seq)
                model.train()
                model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                cap_mode["mode"] = "student" if need_mse else None
                prev_ckpt_flags = [getattr(ly, "_can_checkpoint_with_cache", False) for ly in model.model.layers]
                if use_prefix:
                    for ly in model.model.layers:
                        ly._can_checkpoint_with_cache = True
                for m in mla_attns:
                    if m is not None:
                        m._prefix_cache_override = s_prefix_ro
                try:
                    ctx_mgr = torch.amp.autocast("cuda", dtype=torch.bfloat16) if use_amp else torch.enable_grad()
                    with ctx_mgr:
                        if use_prefix:
                            s_out = model.model(win_ids, past_key_values=s_prefix_ro, use_cache=False, cache_position=win_cpos)
                        else:
                            s_out = model.model(win_ids, use_cache=False)
                        s_hidden = s_out.last_hidden_state
                    cap_mode["mode"] = None

                    # 4. Per-layer normalized attention-output MSE loss
                    mse_tensor = None
                    if need_mse:
                        mse_acc = torch.zeros((), device=device, dtype=torch.float32)
                        for l_idx in converted_indices:
                            sh = student_outs[l_idx].float()
                            th = teacher_outs[l_idx].float()
                            mse_acc = mse_acc + (sh - th).pow(2).mean() / th.pow(2).mean().clamp(min=1e-4)
                            student_outs[l_idx] = None
                            teacher_outs[l_idx] = None
                        mse_tensor = mse_acc / max(1, len(converted_indices))
                        acc_mse += mse_tensor.item() / stage.grad_accum

                    # 5. Exact Chunked LM-Head KL + CE backward combined with MSE in ONE backward call
                    bwd_tensors = []
                    bwd_grads = []
                    if need_lm:
                        s_shift = s_hidden[:, :-1, :]
                        t_shift = t_hidden[:, :-1, :] if t_hidden is not None else None
                        tgt_shift = win_labels[:, 1:]
                        ctx_lm = torch.amp.autocast("cuda", dtype=torch.bfloat16) if use_amp else torch.enable_grad()
                        with ctx_lm:
                            grad_s_shift, kl_val, ce_val = chunked_lm_head_kl_ce(
                                model.lm_head,
                                s_shift,
                                t_shift,
                                tgt_shift,
                                temp=stage.temp,
                                kl_weight=stage.kl_weight if stage.use_teacher_kl else 0.0,
                                ce_weight=stage.ce_weight,
                                chunk_tokens=args.logit_chunk,
                                loss_scale=1.0 / stage.grad_accum,
                            )
                        acc_kl += kl_val / stage.grad_accum
                        acc_ce += ce_val / stage.grad_accum
                        bwd_tensors.append(s_shift)
                        bwd_grads.append(grad_s_shift)

                    if mse_tensor is not None:
                        bwd_tensors.append(mse_tensor)
                        bwd_grads.append(
                            torch.tensor(stage.mse_weight / stage.grad_accum, device=device, dtype=mse_tensor.dtype)
                        )

                    if bwd_tensors:
                        torch.autograd.backward(bwd_tensors, bwd_grads)
                finally:
                    for ly, flg in zip(model.model.layers, prev_ckpt_flags):
                        ly._can_checkpoint_with_cache = flg
                    for m in mla_attns:
                        if m is not None:
                            m._prefix_cache_override = None

                del ids, labels, win_ids, win_labels, s_out, s_hidden, t_hidden, s_prefix_ro, bwd_tensors, bwd_grads
                if mse_tensor is not None:
                    del mse_tensor
                if use_amp:
                    torch.cuda.empty_cache()

            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            sched.step()
            global_step += 1
            tokens_seen += stage.seq_len * micro_bsz * stage.grad_accum

            do_eval = (step % stage.eval_every == 0) or (step == stage.steps)
            do_save = (step % stage.save_every == 0) or (step == stage.steps)
            lrs_now = sched.get_last_lr()
            lr_kv_now = lrs_now[0]
            lr_lora_now = lrs_now[1] if len(lrs_now) > 1 else None
            if (step % 10 == 0 or step == 1) and not do_eval:
                lora_msg = f" lr_lora={lr_lora_now:.2e}" if lr_lora_now is not None else ""
                print(
                    f"[prog] stage={stage.name} step={step}/{stage.steps} "
                    f"kl={acc_kl:.4f} nmse={acc_mse:.4f} ce={acc_ce:.4f} "
                    f"lr={lr_kv_now:.2e}{lora_msg} t={time.perf_counter()-t_global:.0f}s",
                    flush=True,
                )
            if do_eval or do_save:
                model.eval()
                model.gradient_checkpointing_disable()
                set_mode(True)
                ppl_now = eval_wikitext_ppl(model, eval_chunks, device=device) if do_eval else None
                peak_gib = round(torch.cuda.max_memory_allocated() / 2**30, 2) if use_amp else 0.0
                meta = {
                    "event": "step",
                    "stage_idx": stage_idx,
                    "stage_name": stage.name,
                    "step_in_stage": step,
                    "global_step": global_step,
                    "tokens_seen": tokens_seen,
                    "docs_consumed": packer.docs_consumed,
                    "kl": round(acc_kl, 4),
                    "attn_nmse": round(acc_mse, 4),
                    "ce": round(acc_ce, 4),
                    "ppl": ppl_now,
                    "ppl_delta": round(ppl_now - teacher_ppl, 3) if ppl_now is not None else None,
                    "best_ppl": min(best_ppl, ppl_now) if ppl_now is not None else best_ppl,
                    "lr": round(lr_kv_now, 7),
                    "lr_lora": round(lr_lora_now, 7) if lr_lora_now is not None else None,
                    "peak_gib": peak_gib,
                    "elapsed_s": round(time.perf_counter() - t_global, 1),
                }
                improved = ppl_now is not None and ppl_now < best_ppl
                if improved:
                    best_ppl = ppl_now
                if do_eval:
                    if (not args.skip_mmlu) and args.mmlu_every > 0 and (step % args.mmlu_every == 0):
                        meta["mmlu"] = eval_mmlu_subset(model, tok, max_questions=args.mmlu_n, device=device)
                        if teacher_mmlu is not None:
                            meta["mmlu_delta"] = round(meta["mmlu"]["acc_pct"] - teacher_mmlu["acc_pct"], 2)
                    print("[step] " + json.dumps(meta), flush=True)
                    append_jsonl(log_path, meta)
                if do_save:
                    save_checkpoint(
                        latest_ckpt,
                        mla_attns,
                        meta=meta,
                        optimizer=opt,
                        scheduler=sched,
                        weights_only_path=(best_weights_path if improved else None),
                        mlp_modules=mlp_modules,
                    )

        # Save stage-completion checkpoint BEFORE long-context RULER gating (and free optimizer on final >=64K stage)
        save_checkpoint(
            latest_ckpt,
            mla_attns,
            meta={
                "stage_idx": stage_idx + 1,
                "step_in_stage": 0,
                "global_step": global_step,
                "tokens_seen": tokens_seen,
                "docs_consumed": packer.docs_consumed,
                "best_ppl": best_ppl,
            },
            optimizer=opt,
            scheduler=sched,
            weights_only_path=(best_weights_path if not os.path.exists(best_weights_path) else None),
            mlp_modules=mlp_modules,
        )

        # End-of-stage gating report (MMLU + RULER on real runs)
        model.eval()
        model.gradient_checkpointing_disable()
        set_mode(True)
        is_final_long_stage = (stage_idx == len(stages) - 1) and (stage.seq_len >= 32768)
        if is_final_long_stage:
            for p in trainable:
                p.grad = None
            del opt, sched
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()

        stage_summary = {
            "event": "stage_end",
            "stage_idx": stage_idx,
            "stage_name": stage.name,
            "tokens_seen": tokens_seen,
            "ppl": eval_wikitext_ppl(model, eval_chunks, device=device),
            "best_ppl": best_ppl,
        }
        do_gate = (stage_idx >= 1) or (stage.seq_len >= 4096) or (stage.steps >= 200)
        if not args.skip_mmlu and do_gate:
            stage_summary["mmlu"] = eval_mmlu_subset(model, tok, max_questions=args.mmlu_n, device=device)
            if teacher_mmlu is not None:
                stage_summary["mmlu_delta"] = round(
                    stage_summary["mmlu"]["acc_pct"] - teacher_mmlu["acc_pct"], 2
                )
        if not args.skip_ruler and do_gate:
            if is_final_long_stage:
                eval_ctxs = (32768, 65536, 131072) if kv_128k_gib <= 5.0 else (32768, 65536)
            else:
                eval_ctxs = (32768,)
            stage_summary["ruler"] = eval_ruler_suite(
                model,
                tok,
                contexts=eval_ctxs,
                depths=(0.1, 0.5, 0.9),
                tasks=("niah", "vt"),
                chunk_size=args.prefill_chunk,
                device=device,
            )
        print("[stage_end] " + json.dumps(stage_summary), flush=True)
        append_jsonl(log_path, stage_summary)

    for h in hook_handles:
        h.remove()

    print(
        "[done] "
        + json.dumps({
            "model": args.model,
            "convert_layers": args.convert_layers,
            "n_converted": n_converted,
            "n_layers": n_layers,
            "preset": args.preset,
            "global_step": global_step,
            "tokens_seen": tokens_seen,
            "teacher_ppl": teacher_ppl,
            "best_ppl": best_ppl,
            "kv_128k_gib": kv_128k_gib,
            "ckpt_dir": args.ckpt_dir,
        }),
        flush=True,
    )


if __name__ == "__main__":
    main()
