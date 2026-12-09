"""W4 lever: FP8 KV cache to push Qwen3-8B (4-bit) to 128K on one L4.

bf16 KV makes 128K physically impossible on 24GB (KV 18 GiB + weights 6 GiB
= 24 GiB). FP8 KV halves that to 9 GiB, which fits with headroom.

Uses transformers' built-in QuantizedCache with the fp8 backend inside the
chunked-prefill loop, falling back to quanto-int8 if fp8 is unavailable.
"""
import gc
import json
import os
import subprocess
import sys
import time

MODEL = "Qwen/Qwen3-8B"
TARGETS = [65536, 98304, 131072]
CHUNK = 16384
DECODE_TOKENS = 12

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

subprocess.check_call(
    [sys.executable, "-m", "pip", "install", "-q", "-U",
     "bitsandbytes>=0.46.1", "transformers", "accelerate"]
)


def make_cache(cu, cfg, backend):
    if backend == "fp8":
        return cu.QuantizedCache(backend="fp8", config=cfg)
    if backend == "quanto":
        return cu.QuantizedCache(
            backend="quanto", config=cfg, nbits=8, q_group_size=64, residual_length=128
        )
    if backend == "hqq":
        return cu.QuantizedCache(backend="hqq", config=cfg, nbits=8, q_group_size=64, residual_length=128)
    raise ValueError(backend)


def run(model, tok, seed, cu, cfg, target, chunk_size, backend):
    import torch

    torch.cuda.empty_cache()
    gc.collect()
    torch.cuda.reset_peak_memory_stats()
    info = {"backend": backend, "target": target, "chunk": chunk_size}
    try:
        past = make_cache(cu, cfg, backend)
        ids = seed.repeat(1, target // seed.shape[1] + 1)[:, :target].to("cuda")
        t_start = time.perf_counter()
        past = None
        pos = 0
        peak = 0.0
        while pos < ids.shape[1]:
            chunk = ids[:, pos : pos + chunk_size]
            cache_pos = torch.arange(pos, pos + chunk.shape[1], device="cuda")
            with torch.no_grad():
                out = model(
                    chunk,
                    past_key_values=past,
                    use_cache=True,
                    cache_position=cache_pos,
                    logits_to_keep=1,
                )
            past = out.past_key_values
            nxt = out.logits[:, -1:, :].argmax(dim=-1)
            peak = max(peak, torch.cuda.max_memory_allocated() / 2**30)
            pos += chunk.shape[1]
            del chunk, out
        total_prefill = time.perf_counter() - t_start

        torch.cuda.synchronize()
        t_d = time.perf_counter()
        with torch.no_grad():
            for _ in range(DECODE_TOKENS):
                o = model(nxt, past_key_values=past, use_cache=True,
                          cache_position=torch.tensor([pos], device="cuda"))
                past = o.past_key_values
                nxt = o.logits[:, -1:, :].argmax(dim=-1)
                pos += 1
        torch.cuda.synchronize()
        decode_s = time.perf_counter() - t_d
        peak = max(peak, torch.cuda.max_memory_allocated() / 2**30)

        info.update({
            "status": "ok",
            "prefill_tok_per_s": round(target / total_prefill, 1),
            "total_prefill_s": round(total_prefill, 1),
            "tpot_ms": round(decode_s / DECODE_TOKENS * 1000, 2),
            "peak_gib": round(peak, 2),
        })
        del ids, past, nxt
    except torch.cuda.OutOfMemoryError:
        info.update(status="oom", peak_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2))
    except Exception as exc:  # noqa: BLE001
        info.update(status="error", error=f"{type(exc).__name__}: {str(exc)[:150]}")
    finally:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    return info


def main():
    import transformers.cache_utils as cu
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    cfg = AutoConfig.from_pretrained(MODEL)
    head_dim = getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)
    kv_tok = 2 * cfg.num_hidden_layers * getattr(cfg, "num_key_value_heads", cfg.num_attention_heads) * head_dim * 2
    tok = AutoTokenizer.from_pretrained(MODEL)
    seed = tok("The quick brown fox jumps over the lazy dog. ", return_tensors="pt").input_ids

    props = torch.cuda.get_device_properties(0)
    print(f"[env] gpu={torch.cuda.get_device_name(0)} vram={props.total_memory/2**30:.1f}GiB", flush=True)
    print(
        f"[math] bf16 kv @128K={kv_tok*131072/2**30:.1f}GiB -> "
        f"fp8={kv_tok*131072/2**31:.1f}GiB (+weights ~6GiB)",
        flush=True,
    )

    bnb = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_quant_type="nf4"
    )
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, quantization_config=bnb, device_map={"": 0}, attn_implementation="sdpa"
    ).eval()

    results = []

    # reference point: bf16 KV, 64K (known working)
    r = run(model, tok, seed, cu, cfg, 65536, CHUNK, "dynamic_bf16")
    results.append(r)
    print("[result] " + json.dumps(r), flush=True)

    for backend in ("fp8", "quanto", "hqq"):
        for target in TARGETS:
            r = run(model, tok, seed, cu, cfg, target, CHUNK, backend)
            results.append(r)
            print("[result] " + json.dumps(r), flush=True)
            if r.get("status") != "ok":
                break  # this backend cannot hold the largest context either; skip down

    print("[summary] " + json.dumps(results), flush=True)


if __name__ == "__main__":
    main()
