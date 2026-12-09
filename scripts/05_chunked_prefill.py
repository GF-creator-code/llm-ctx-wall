"""W3-3: push Qwen3-8B (4-bit) to 128K context on a single L4 via chunked prefill.

The one-shot prefill OOMs at ~40K because of full-sequence activations. Feeding
the prompt in chunks while carrying the KV cache keeps the peak bounded by
chunk_size instead of context_size.

Sweeps 64K / 96K / 128K with 16K chunks, measuring per-chunk latency, total
prefill time, peak memory, and decode TPOT.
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


def main():
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    cfg = AutoConfig.from_pretrained(MODEL)
    head_dim = getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)
    kv_tok = (
        2 * cfg.num_hidden_layers
        * getattr(cfg, "num_key_value_heads", cfg.num_attention_heads)
        * head_dim * 2
    )
    tok = AutoTokenizer.from_pretrained(MODEL)
    seed = tok("The quick brown fox jumps over the lazy dog. ", return_tensors="pt").input_ids

    props = torch.cuda.get_device_properties(0)
    print(
        f"[env] gpu={torch.cuda.get_device_name(0)} vram={props.total_memory/2**30:.1f}GiB "
        f"native_ctx={cfg.max_position_embeddings} kv_tok={kv_tok/1024:.1f}KiB chunk={CHUNK}",
        flush=True,
    )

    bnb = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_quant_type="nf4"
    )
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, quantization_config=bnb, device_map={"": 0}, attn_implementation="sdpa"
    ).eval()

    results = []
    for target in TARGETS:
        torch.cuda.empty_cache()
        gc.collect()
        torch.cuda.reset_peak_memory_stats()
        info = {"target": target, "chunk": CHUNK, "chunks": []}
        try:
            ids = seed.repeat(1, target // seed.shape[1] + 1)[:, :target].to("cuda")
            t_start = time.perf_counter()
            past = None
            pos = 0
            peak = 0.0
            while pos < ids.shape[1]:
                chunk = ids[:, pos : pos + CHUNK]
                cache_pos = torch.arange(pos, pos + chunk.shape[1], device="cuda")
                t_c = time.perf_counter()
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
                info["chunks"].append({
                    "pos": pos,
                    "len": chunk.shape[1],
                    "s": round(time.perf_counter() - t_c, 2),
                })
                pos += chunk.shape[1]
                del chunk, out
                gc.collect()
            total_prefill = time.perf_counter() - t_start

            # ---- decode with the accumulated cache ----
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
                "kv_theory_gib": round(kv_tok * target / 2**30, 2),
            })
            results.append(info)
            print("[result] " + json.dumps(info), flush=True)
            del ids, past, nxt
        except torch.cuda.OutOfMemoryError:
            info.update(status="oom", peak_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2))
            results.append(info)
            print("[result] " + json.dumps(info), flush=True)
        except Exception as exc:  # noqa: BLE001
            info.update(status="error", error=f"{type(exc).__name__}: {str(exc)[:150]}")
            results.append(info)
            print("[result] " + json.dumps(info), flush=True)
        finally:
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

    print("[summary] " + json.dumps(results), flush=True)


if __name__ == "__main__":
    main()
