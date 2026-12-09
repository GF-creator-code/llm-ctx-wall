"""W1 baseline: where does GQA's KV cache hit the 24GB wall on a single L4?

For each context length measures:
  - prefill latency (TTFT) and prefill throughput
  - decode TPOT / throughput with a REAL KV cache (past_key_values reuse)
  - peak GPU memory after prefill and after decode
  - theoretical KV size from config, to cross-check the measurement
  - the OOM boundary

Weights are 4-bit so KV growth dominates the memory curve.

Emits one JSON line per context (flushed) so partial results survive a dropped
session, plus a final [summary] line with everything.
"""
import gc
import json
import subprocess
import sys
import time

MODEL = "Qwen/Qwen3-8B"
CONTEXTS = [4096, 8192, 16384, 32768, 65536, 131072]
DECODE_TOKENS = 32
FILLER = "The quick brown fox jumps over the lazy dog. "


def ensure(pkg, import_name=None):
    import importlib

    name = import_name or pkg
    try:
        importlib.import_module(name)
    except ImportError:
        print(f"[setup] installing {pkg}", flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])


def kv_bytes_per_token(cfg):
    layers = cfg.num_hidden_layers
    kv_heads = getattr(cfg, "num_key_value_heads", cfg.num_attention_heads)
    head_dim = getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)
    return 2 * layers * kv_heads * head_dim * 2  # K+V, fp16/bf16


def rope_for(cfg, target_ctx):
    native = getattr(cfg, "max_position_embeddings", 32768)
    if target_ctx <= native:
        return None
    return {
        "rope_type": "yarn",
        "factor": round(target_ctx / native, 4),
        "original_max_position_embeddings": native,
    }


def build_ids(tok, ctx_len):
    """Exactly ctx_len tokens, by tiling a seed sequence."""
    seed = tok(FILLER, return_tensors="pt").input_ids
    reps = ctx_len // seed.shape[1] + 1
    return seed.repeat(1, reps)[:, :ctx_len]


def measure(model, tok, ctx_len, decode_tokens):
    import torch

    torch.cuda.empty_cache()
    gc.collect()
    torch.cuda.reset_peak_memory_stats()

    ids = build_ids(tok, ctx_len).to("cuda")
    actual = ids.shape[1]
    weights_gib = torch.cuda.memory_allocated() / 2**30

    # ---------- prefill (TTFT) ----------
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        out = model(ids, use_cache=True)
    torch.cuda.synchronize()
    prefill_s = time.perf_counter() - t0

    past = out.past_key_values
    nxt = out.logits[:, -1:, :].argmax(dim=-1)
    prefill_peak = torch.cuda.max_memory_allocated() / 2**30
    del out

    # ---------- decode with real KV cache ----------
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    with torch.no_grad():
        for _ in range(decode_tokens):
            o = model(nxt, past_key_values=past, use_cache=True)
            past = o.past_key_values
            nxt = o.logits[:, -1:, :].argmax(dim=-1)
    torch.cuda.synchronize()
    decode_s = time.perf_counter() - t1
    peak = torch.cuda.max_memory_allocated() / 2**30

    del ids, past, nxt
    torch.cuda.empty_cache()
    gc.collect()

    return {
        "ctx": actual,
        "prefill_s": round(prefill_s, 3),
        "prefill_tok_per_s": round(actual / prefill_s, 1),
        "decode_s": round(decode_s, 3),
        "tpot_ms": round(decode_s / decode_tokens * 1000, 2),
        "decode_tok_per_s": round(decode_tokens / decode_s, 2),
        "weights_gib": round(weights_gib, 2),
        "peak_after_prefill_gib": round(prefill_peak, 2),
        "peak_gib": round(peak, 2),
    }


def main():
    ensure("transformers")
    ensure("accelerate")
    ensure("bitsandbytes")

    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    props = torch.cuda.get_device_properties(0)
    print(
        f"[env] gpu={torch.cuda.get_device_name(0)} vram={props.total_memory/2**30:.1f}GiB "
        f"torch={torch.__version__}",
        flush=True,
    )

    cfg = AutoConfig.from_pretrained(MODEL)
    per_tok = kv_bytes_per_token(cfg)
    native = getattr(cfg, "max_position_embeddings", None)
    print(
        f"[config] layers={cfg.num_hidden_layers} kv_heads={getattr(cfg,'num_key_value_heads',None)} "
        f"head_dim={getattr(cfg,'head_dim',None)} native_ctx={native} "
        f"kv_per_token={per_tok/1024:.1f}KiB",
        flush=True,
    )

    tok = AutoTokenizer.from_pretrained(MODEL)
    bnb = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_quant_type="nf4"
    )

    results = []

    # group contexts so the model is loaded once per distinct rope config
    groups = {}
    for target in CONTEXTS:
        key = json.dumps(rope_for(cfg, target), sort_keys=True)
        groups.setdefault(key, []).append(target)

    for key, targets in groups.items():
        rope = json.loads(key) if key != "null" else None
        print(f"[load] rope={rope} for contexts={targets}", flush=True)
        try:
            model = AutoModelForCausalLM.from_pretrained(
                MODEL,
                quantization_config=bnb,
                device_map={"": 0},
                attn_implementation="sdpa",
                **({"rope_scaling": rope} if rope else {}),
            ).eval()
        except Exception as exc:  # noqa: BLE001
            for t in targets:
                results.append({"target_ctx": t, "status": "load_failed", "error": str(exc)[:200]})
                print(f"[result] {json.dumps({'target_ctx': t, 'status': 'load_failed'})}", flush=True)
            continue

        for target in targets:
            try:
                r = measure(model, tok, target, DECODE_TOKENS)
                r["target_ctx"] = target
                r["status"] = "ok"
                r["theoretical_kv_gib"] = round(per_tok * r["ctx"] / 2**30, 2)
                results.append(r)
                print("[result] " + json.dumps(r, ensure_ascii=False), flush=True)
            except torch.cuda.OutOfMemoryError:
                results.append({"target_ctx": target, "status": "oom"})
                print(f"[result] {json.dumps({'target_ctx': target, 'status': 'oom'})}", flush=True)
            except Exception as exc:  # noqa: BLE001
                results.append({"target_ctx": target, "status": "error", "error": str(exc)[:200]})
                print(
                    f"[result] {json.dumps({'target_ctx': target, 'status': 'error', 'error': str(exc)[:160]})}",
                    flush=True,
                )
            finally:
                gc.collect()
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass
                try:
                    torch.cuda.reset_peak_memory_stats()
                except Exception:
                    pass

        del model
        gc.collect()
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass

    print("[summary] " + json.dumps(results, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
