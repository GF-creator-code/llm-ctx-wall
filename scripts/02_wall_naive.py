"""Find the actual memory wall for Qwen3-8B (4-bit) on a single L4.

Notes / caveats:
  * YaRN rope_scaling is unusable here: it raises TypeError on a 4-bit model in
    this transformers build, so positions beyond native_ctx (40960) extrapolate.
    That is acceptable for a *memory and latency* probe, not for quality eval.
  * flash-attn cannot be installed (no prebuilt wheel, source build fails), so
    SDPA is the only attention backend available.

Sweeps the context boundary and reports the OOM point.
"""
import gc
import json
import os
import subprocess
import sys

MODEL = "Qwen/Qwen3-8B"
CONTEXTS = [40960, 49152, 57344, 65536, 98304, 131072]
DECODE_TOKENS = 16

# reduce allocator fragmentation, which matters a lot near the OOM edge
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


def main():
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    cfg = AutoConfig.from_pretrained(MODEL)
    per_tok = (
        2
        * cfg.num_hidden_layers
        * getattr(cfg, "num_key_value_heads", cfg.num_attention_heads)
        * getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)
        * 2
    )
    tok = AutoTokenizer.from_pretrained(MODEL)
    seed = tok("The quick brown fox jumps over the lazy dog. ", return_tensors="pt").input_ids

    props = torch.cuda.get_device_properties(0)
    print(
        f"[env] gpu={torch.cuda.get_device_name(0)} vram={props.total_memory/2**30:.1f}GiB "
        f"native_ctx={cfg.max_position_embeddings} kv_per_token={per_tok/1024:.1f}KiB",
        flush=True,
    )

    bnb = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_quant_type="nf4"
    )
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, quantization_config=bnb, device_map={"": 0}, attn_implementation="sdpa"
    ).eval()

    results = []
    for ctx in CONTEXTS:
        torch.cuda.empty_cache()
        gc.collect()
        torch.cuda.reset_peak_memory_stats()
        try:
            ids = seed.repeat(1, ctx // seed.shape[1] + 1)[:, :ctx].to("cuda")
            w = torch.cuda.memory_allocated() / 2**30
            torch.cuda.synchronize()
            import time

            t0 = time.perf_counter()
            with torch.no_grad():
                out = model(ids, use_cache=True)
            torch.cuda.synchronize()
            prefill_s = time.perf_counter() - t0
            peak = torch.cuda.max_memory_allocated() / 2**30

            past = out.past_key_values
            nxt = out.logits[:, -1:, :].argmax(dim=-1)
            del out
            tpot = None
            if DECODE_TOKENS:
                torch.cuda.synchronize()
                t1 = time.perf_counter()
                with torch.no_grad():
                    for _ in range(DECODE_TOKENS):
                        o = model(nxt, past_key_values=past, use_cache=True)
                        past = o.past_key_values
                        nxt = o.logits[:, -1:, :].argmax(dim=-1)
                torch.cuda.synchronize()
                tpot = round((time.perf_counter() - t1) / DECODE_TOKENS * 1000, 2)
            r = {
                "ctx": ctx,
                "status": "ok",
                "prefill_tok_per_s": round(ctx / prefill_s, 1),
                "tpot_ms": tpot,
                "peak_gib": round(peak, 2),
                "weights_gib": round(w, 2),
                "kv_theory_gib": round(per_tok * ctx / 2**30, 2),
                "activation_gib": round(peak - w - per_tok * ctx / 2**30, 2),
            }
            results.append(r)
            print("[result] " + json.dumps(r), flush=True)
            del ids, past, nxt
        except torch.cuda.OutOfMemoryError:
            results.append({"ctx": ctx, "status": "oom"})
            print(f"[result] {json.dumps({'ctx': ctx, 'status': 'oom'})}", flush=True)
        except Exception as exc:  # noqa: BLE001
            results.append({"ctx": ctx, "status": "error", "error": str(exc)[:160]})
            print(f"[result] {json.dumps({'ctx': ctx, 'status': 'error', 'error': str(exc)[:120]})}", flush=True)
        finally:
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

    print("[summary] " + json.dumps(results), flush=True)


if __name__ == "__main__":
    main()
