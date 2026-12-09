"""W4d: RULER-style long-context accuracy evaluation (bf16 vs chunked vs FP8 KV).

Evaluates Qwen3-8B (4-bit nf4) on two RULER tasks across 4K / 16K / 32K / 64K:
1. S-NIAH (Single-Key Needle-in-a-Haystack): passkey retrieval at 10%, 50%, 90% depth.
2. VT (Variable Tracking): multi-hop variable assignment chain in filler text.

Compares:
- bf16_oneshot (<=32K)
- bf16_chunked_8k (<=64K)
- fp8_chunked_8k (<=64K)
"""

import gc
import json
import os
import random
import subprocess
import sys
import time

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

subprocess.check_call(
    [sys.executable, "-m", "pip", "install", "-q", "-U",
     "bitsandbytes>=0.46.1", "transformers", "accelerate"]
)

MODEL = "Qwen/Qwen3-8B"
FILLER_SENTENCE = (
    "The grass is green. The sky is blue. The sun is yellow. "
    "Here we go. There and back again. "
)


def build_niah_prompt(tok, target_ctx: int, depth: float, passkey: str) -> tuple[str, str]:
    needle = f"The secret passkey for vault alpha-7 is {passkey}. Remember this number."
    question = "\nQuestion: What is the secret passkey for vault alpha-7? Answer with only the digits.\nAnswer:"
    q_ids = tok.encode(question, add_special_tokens=False)
    n_ids = tok.encode(needle + " ", add_special_tokens=False)
    filler_ids = tok.encode(FILLER_SENTENCE, add_special_tokens=False)

    budget = target_ctx - len(q_ids) - len(n_ids) - 16
    reps = max(1, budget // len(filler_ids))
    hay = filler_ids * reps
    insert_at = int(len(hay) * depth)
    full_ids = hay[:insert_at] + n_ids + hay[insert_at:] + q_ids
    return tok.decode(full_ids[: target_ctx - 16]), passkey


def build_vt_prompt(tok, target_ctx: int, depth: float, val: str) -> tuple[str, str]:
    chain = (
        f"VAR A1 = {val}. "
        "VAR B2 = A1. "
        "VAR C3 = B2. "
        "VAR D4 = C3. "
    )
    question = "\nQuestion: What is the final integer value of VAR D4? Answer with only the digits.\nAnswer:"
    q_ids = tok.encode(question, add_special_tokens=False)
    c_ids = tok.encode(chain, add_special_tokens=False)
    filler_ids = tok.encode(FILLER_SENTENCE, add_special_tokens=False)

    budget = target_ctx - len(q_ids) - len(c_ids) - 16
    reps = max(1, budget // len(filler_ids))
    hay = filler_ids * reps
    insert_at = int(len(hay) * depth)
    full_ids = hay[:insert_at] + c_ids + hay[insert_at:] + q_ids
    return tok.decode(full_ids[: target_ctx - 16]), val


def eval_one(model, tok, cu, cfg, prompt: str, expected: str, mode: str, chunk_size: int = 8192) -> dict:
    import torch

    torch.cuda.empty_cache()
    gc.collect()
    ids = tok(prompt, return_tensors="pt").input_ids.to("cuda")
    seq_len = ids.shape[1]

    if mode == "fp8_chunked_8k":
        past = cu.QuantizedCache(backend="fp8", config=cfg)
    else:
        past = None

    t0 = time.perf_counter()
    pos = 0
    if mode == "bf16_oneshot":
        with torch.no_grad():
            out = model(ids, use_cache=True, logits_to_keep=1)
        past = out.past_key_values
        nxt = out.logits[:, -1:, :].argmax(dim=-1)
        pos = seq_len
        del out
    else:
        while pos < seq_len:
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
            pos += chunk.shape[1]
            del chunk, out

    gen = [nxt.item()]
    with torch.no_grad():
        for _ in range(15):
            o = model(
                nxt,
                past_key_values=past,
                use_cache=True,
                cache_position=torch.tensor([pos], device="cuda"),
            )
            past = o.past_key_values
            nxt = o.logits[:, -1:, :].argmax(dim=-1)
            tok_id = nxt.item()
            gen.append(tok_id)
            pos += 1
            if tok_id == tok.eos_token_id:
                break

    elapsed = time.perf_counter() - t0
    pred = tok.decode(gen, skip_special_tokens=True).strip()
    correct = expected in pred
    del ids, past, nxt
    gc.collect()
    torch.cuda.empty_cache()
    return {"seq_len": seq_len, "expected": expected, "pred": pred[:32], "correct": correct, "s": round(elapsed, 1)}


def main():
    import torch
    import transformers.cache_utils as cu
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    rng = random.Random(2026)
    cfg = AutoConfig.from_pretrained(MODEL)
    tok = AutoTokenizer.from_pretrained(MODEL)
    bnb = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_quant_type="nf4"
    )
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, quantization_config=bnb, device_map={"": 0}, attn_implementation="sdpa"
    ).eval()

    depths = [0.1, 0.5, 0.9]
    ctx_modes = [
        (4096, ["bf16_oneshot", "bf16_chunked_8k", "fp8_chunked_8k"]),
        (16384, ["bf16_oneshot", "bf16_chunked_8k", "fp8_chunked_8k"]),
        (32768, ["bf16_oneshot", "bf16_chunked_8k", "fp8_chunked_8k"]),
        (65536, ["bf16_chunked_8k", "fp8_chunked_8k"]),
    ]

    summary = []
    for ctx, modes in ctx_modes:
        for task_name, builder in [("niah", build_niah_prompt), ("vt", build_vt_prompt)]:
            cases = []
            for d in depths:
                code = str(rng.randint(100000, 999999))
                cases.append((d, *builder(tok, ctx, d, code)))

            for mode in modes:
                hits = 0
                details = []
                for d, prompt, expected in cases:
                    res = eval_one(model, tok, cu, cfg, prompt, expected, mode)
                    res["depth"] = d
                    hits += int(res["correct"])
                    details.append(res)
                row = {
                    "ctx": ctx,
                    "task": task_name,
                    "mode": mode,
                    "acc": round(hits / len(cases), 3),
                    "hits": hits,
                    "total": len(cases),
                    "details": details,
                }
                summary.append(row)
                print("[result] " + json.dumps({k: v for k, v in row.items() if k != "details"}), flush=True)

    print("[summary] " + json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
