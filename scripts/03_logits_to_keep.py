"""Test the hypothesis that the 32K wall is the full-sequence logits tensor.

At 32K the logits tensor is ctx * vocab * 2B = 32768 * 151936 * 2 ~= 9.95 GiB,
which matches the measured "extra" memory almost exactly.

If we only need the last position's logits (true for generation), passing
logits_to_keep=1 / num_logits_to_keep=1 should free that memory and push the
context wall much higher.

Reports both modes across increasing context lengths.
"""
import gc
import json
import os
import sys
import time

MODEL = "Qwen/Qwen3-8B"
CONTEXTS = [32768, 40960, 49152, 65536, 98304, 131072]
DECODE_TOKENS = 12
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


def call_model(model, ids, maxlogits):
    """Forward with only the last position's logits, trying both kwarg spellings."""
    if maxlogits is None:
        return model(ids, use_cache=True)
    for kw in ("logits_to_keep", "num_logits_to_keep"):
        try:
            return model(ids, use_cache=True, **{kw: 1})
        except TypeError:
            continue
    return model(ids, use_cache=True)


def main():
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    cfg = AutoConfig.from_pretrained(MODEL)
    head_dim = getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)
    per_tok = 2 * cfg.num_hidden_layers * getattr(cfg, "num_key_value_heads", cfg.num_attention_heads) * head_dim * 2
    vocab = cfg.vocab_size
    tok = AutoTokenizer.from_pretrained(MODEL)
    seed = tok("The quick brown fox jumps over the lazy dog. ", return_tensors="pt").input_ids

    props = torch.cuda.get_device_properties(0)
    print(
        f"[env] gpu={torch.cuda.get_device_name(0)} vram={props.total_memory/2**30:.1f}GiB "
        f"vocab={vocab} kv_per_token={per_tok/1024:.1f}KiB",
        flush=True,
    )

    bnb = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_quant_type="nf4"
    )
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, quantization_config=bnb, device_map={"": 0}, attn_implementation="sdpa"
    ).eval()

    results = []
    for mode, maxlogits in (("full_logits", None), ("last_logit_only", 1)):
        for ctx in CONTEXTS:
            torch.cuda.empty_cache()
            gc.collect()
            torch.cuda.reset_peak_memory_stats()
            try:
                ids = seed.repeat(1, ctx // seed.shape[1] + 1)[:, :ctx].to("cuda")
                w = torch.cuda.memory_allocated() / 2**30
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                with torch.no_grad():
                    out = call_model(model, ids, maxlogits)
                torch.cuda.synchronize()
                prefill_s = time.perf_counter() - t0
                peak = torch.cuda.max_memory_allocated() / 2**30

                past = out.past_key_values
                nxt = out.logits[:, -1:, :].argmax(dim=-1)
                del out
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
                    "mode": mode,
                    "ctx": ctx,
                    "status": "ok",
                    "prefill_tok_per_s": round(ctx / prefill_s, 1),
                    "tpot_ms": tpot,
                    "peak_gib": round(peak, 2),
                    "weights_gib": round(w, 2),
                    "kv_theory_gib": round(per_tok * ctx / 2**30, 2),
                    "logits_theory_gib": round(ctx * vocab * 2 / 2**30, 2),
                }
                results.append(r)
                print("[result] " + json.dumps(r), flush=True)
                del ids, past, nxt
            except torch.cuda.OutOfMemoryError:
                results.append({"mode": mode, "ctx": ctx, "status": "oom"})
                print(f"[result] {json.dumps({'mode': mode, 'ctx': ctx, 'status': 'oom'})}", flush=True)
            except Exception as exc:  # noqa: BLE001
                results.append({"mode": mode, "ctx": ctx, "status": "error", "error": str(exc)[:150]})
                print(
                    f"[result] {json.dumps({'mode': mode, 'ctx': ctx, 'status': 'error', 'error': str(exc)[:110]})}",
                    flush=True,
                )
            finally:
                gc.collect()
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()

    print("[summary] " + json.dumps(results), flush=True)


if __name__ == "__main__":
    main()
