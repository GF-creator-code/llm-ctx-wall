"""W5 (Week 3-4): Qwen3-8B GQA -> MLA conversion sweep + 128K systems benchmark on L4.

Measures:
1. Teacher Qwen3-8B (4-bit nf4) baseline: WikiText-2 test PPL + 32K NIAH accuracy.
2. Activation-Aware RRR GQA -> MLA sweep across:
   - Partial (1/3 = 12/36 layers) vs Full (36/36 layers)
   - kv_lora_rank in [512, 256, 192, 128]
   - Per-KV-head compact Partial-RoPE (shared_k_pe=False, rope_dim=32/16)
     vs True DeepSeek MLA (shared_k_pe=True, rope_dim=64)
3. Full 36-layer MLA systems benchmark at 64K / 96K / 128K (chunk=8192):
   - Exact KV cache GiB, Peak VRAM GiB, Prefill tok/s
   - Decode TPOT: Matrix-Absorbed Decode vs Expanded Decode on identical cache
"""

import gc
import json
import math
import os
import random
import subprocess
import sys
import time

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

subprocess.check_call(
    [sys.executable, "-m", "pip", "install", "-q", "-U",
     "bitsandbytes>=0.46.1", "transformers", "accelerate", "datasets"]
)

import zipfile

if os.path.exists("/content/mla.zip"):
    with zipfile.ZipFile("/content/mla.zip", "r") as zf:
        zf.extractall("/content")

sys.path.insert(0, "/content")
if "__file__" in globals():
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

MODEL = "Qwen/Qwen3-8B"
FILLER = (
    "The grass is green. The sky is blue. The sun is yellow. "
    "Here we go. There and back again. "
)


def load_wikitext_chunks(tok, split: str, n_chunks: int = 8, seq_len: int = 512):
    import torch
    from datasets import load_dataset

    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split)
    text = "\n\n".join(x for x in ds["text"] if len(x.strip()) > 40)
    ids = tok.encode(text, add_special_tokens=False)
    total = n_chunks * seq_len
    ids = ids[:total]
    return torch.tensor(ids, dtype=torch.long).view(n_chunks, seq_len)


def eval_ppl(model, chunks) -> float:
    import torch
    import torch.nn.functional as F

    total_nll = 0.0
    total_toks = 0
    with torch.no_grad():
        for i in range(chunks.shape[0]):
            inp = chunks[i : i + 1].to("cuda")
            out = model(inp, use_cache=False)
            logits = out.logits[:, :-1, :].float()
            targets = inp[:, 1:]
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="sum")
            total_nll += loss.item()
            total_toks += targets.numel()
            del inp, out, logits
    return round(math.exp(total_nll / total_toks), 3)


def eval_niah_32k(model, tok, depths=(0.1, 0.5, 0.9), target_ctx: int = 32768, chunk_size: int = 8192) -> dict:
    import torch
    from transformers.cache_utils import DynamicCache

    rng = random.Random(2026)
    filler_ids = tok.encode(FILLER, add_special_tokens=False)
    hits = 0
    details = []
    with torch.no_grad():
        for d in depths:
            passkey = str(rng.randint(100000, 999999))
            needle = f"The secret passkey for vault alpha-7 is {passkey}. Remember this number."
            question = "\nQuestion: What is the secret passkey for vault alpha-7? Answer with only the digits.\nAnswer:"
            q_ids = tok.encode(question, add_special_tokens=False)
            n_ids = tok.encode(needle + " ", add_special_tokens=False)
            budget = target_ctx - len(q_ids) - len(n_ids) - 16
            hay = filler_ids * max(1, budget // len(filler_ids))
            ins = int(len(hay) * d)
            prompt = tok.decode((hay[:ins] + n_ids + hay[ins:] + q_ids)[: target_ctx - 16])

            ids = tok(prompt, return_tensors="pt").input_ids.to("cuda")
            seq_len = ids.shape[1]
            cache = DynamicCache(config=model.config)
            pos = 0
            while pos < seq_len:
                ch = ids[:, pos : pos + chunk_size]
                cpos = torch.arange(pos, pos + ch.shape[1], device="cuda")
                out = model(ch, past_key_values=cache, use_cache=True, cache_position=cpos, logits_to_keep=1)
                nxt = out.logits[:, -1:, :].argmax(dim=-1)
                pos += ch.shape[1]
                del ch, out

            gen = [nxt.item()]
            for _ in range(11):
                o = model(nxt, past_key_values=cache, use_cache=True, cache_position=torch.tensor([pos], device="cuda"))
                nxt = o.logits[:, -1:, :].argmax(dim=-1)
                gen.append(nxt.item())
                pos += 1
                if gen[-1] == tok.eos_token_id:
                    break
            pred = tok.decode(gen, skip_special_tokens=True).strip()
            ok = passkey in pred
            hits += int(ok)
            details.append({"depth": d, "expected": passkey, "pred": pred[:24], "correct": ok})
            del ids, cache, nxt
            gc.collect()
            torch.cuda.empty_cache()

    return {"acc": round(hits / len(depths), 3), "hits": hits, "total": len(depths), "details": details}


def collect_calib_inputs(model, calib_chunks) -> dict:
    import torch

    n_layers = len(model.model.layers)
    layer_inputs = {i: [] for i in range(n_layers)}
    hooks = []
    for i, layer in enumerate(model.model.layers):
        def _make_hook(idx):
            def fn(_mod, args, kwargs):
                x = args[0] if args else kwargs["hidden_states"]
                layer_inputs[idx].append(x.detach().to("cpu", dtype=torch.bfloat16).reshape(-1, x.shape[-1]))
            return fn
        hooks.append(layer.self_attn.register_forward_pre_hook(_make_hook(i), with_kwargs=True))

    with torch.no_grad():
        for b in range(calib_chunks.shape[0]):
            inp = calib_chunks[b : b + 1].to("cuda")
            model(inp, use_cache=False, logits_to_keep=1)
            del inp
    for h in hooks:
        h.remove()

    return {i: torch.cat(v, dim=0) for i, v in layer_inputs.items()}


def apply_mla_config(model, orig_attns, layer_inputs, layer_indices, kv_lora_rank, qk_rope_head_dim, shared_k_pe):
    import torch
    from mla.qwen3_mla import Qwen3MLAAttention

    # Restore all layers first
    for i, orig in enumerate(orig_attns):
        model.model.layers[i].self_attn = orig
    gc.collect()
    torch.cuda.empty_cache()

    stats_list = []
    for idx in layer_indices:
        x_calib = layer_inputs[idx].to("cuda", dtype=torch.bfloat16)
        mla, st = Qwen3MLAAttention.from_qwen3_attention(
            orig_attns[idx],
            calib_x=x_calib,
            kv_lora_rank=kv_lora_rank,
            qk_rope_head_dim=qk_rope_head_dim,
            shared_k_pe=shared_k_pe,
            ridge_lambda=1e-3,
            absorbed_decode=True,
            compute_dtype=torch.bfloat16,
        )
        model.model.layers[idx].self_attn = mla
        stats_list.append(st)
        del x_calib
    gc.collect()
    torch.cuda.empty_cache()

    mean_energy = round(sum(s["svd_energy_retained"] for s in stats_list) / len(stats_list), 4)
    mean_kv_err = round(sum(s["kv_nope_v_rel_err"] for s in stats_list) / len(stats_list), 4)
    mean_pe_err = round(sum(s["k_pe_rel_err"] for s in stats_list) / len(stats_list), 4)
    return mean_energy, mean_kv_err, mean_pe_err


def cache_bytes(cache) -> int:
    total = 0
    for layer in cache.layers:
        if layer.keys is not None:
            total += layer.keys.numel() * layer.keys.element_size()
        if layer.values is not None:
            total += layer.values.numel() * layer.values.element_size()
    return total


def bench_long_ctx(model, seed, target: int, chunk_size: int = 8192, decode_steps: int = 16) -> dict:
    import torch
    from transformers.cache_utils import DynamicCache

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    info = {"target": target, "chunk": chunk_size}
    try:
        with torch.no_grad():
            ids = seed.repeat(1, target // seed.shape[1] + 1)[:, :target].to("cuda")
            cache = DynamicCache(config=model.config)
            t0 = time.perf_counter()
            pos = 0
            while pos < ids.shape[1]:
                ch = ids[:, pos : pos + chunk_size]
                cpos = torch.arange(pos, pos + ch.shape[1], device="cuda")
                out = model(ch, past_key_values=cache, use_cache=True, cache_position=cpos, logits_to_keep=1)
                nxt_init = out.logits[:, -1:, :].argmax(dim=-1)
                pos += ch.shape[1]
                del ch, out
            torch.cuda.synchronize()
            prefill_s = time.perf_counter() - t0
            prefill_peak = torch.cuda.max_memory_allocated() / 2**30
            kv_gib = cache_bytes(cache) / 2**30

            def run_decode_mode(absorbed: bool):
                for layer in model.model.layers:
                    if hasattr(layer.self_attn, "absorbed_decode"):
                        layer.self_attn.absorbed_decode = absorbed
                cur_tok = nxt_init.clone()
                cur_pos = pos
                for cl in cache.layers:
                    cl.keys = cl.keys[:, :, :target, :].contiguous()
                    cl.values = cl.values[:, :, :target, :].contiguous()
                torch.cuda.reset_peak_memory_stats()
                for _ in range(2):
                    o = model(cur_tok, past_key_values=cache, use_cache=True, cache_position=torch.tensor([cur_pos], device="cuda"))
                    cur_tok = o.logits[:, -1:, :].argmax(dim=-1)
                    cur_pos += 1
                torch.cuda.synchronize()
                td = time.perf_counter()
                for _ in range(decode_steps):
                    o = model(cur_tok, past_key_values=cache, use_cache=True, cache_position=torch.tensor([cur_pos], device="cuda"))
                    cur_tok = o.logits[:, -1:, :].argmax(dim=-1)
                    cur_pos += 1
                torch.cuda.synchronize()
                dt = time.perf_counter() - td
                dec_peak = torch.cuda.max_memory_allocated() / 2**30
                return round(dt / decode_steps * 1000, 2), round(dec_peak, 2)

            tpot_abs, peak_abs = run_decode_mode(absorbed=True)
            tpot_exp, peak_exp = run_decode_mode(absorbed=False)

        info.update(
            status="ok",
            kv_cache_gib=round(kv_gib, 3),
            prefill_tok_per_s=round(target / prefill_s, 1),
            prefill_s=round(prefill_s, 1),
            prefill_peak_gib=round(prefill_peak, 2),
            tpot_absorbed_ms=tpot_abs,
            decode_peak_absorbed_gib=peak_abs,
            tpot_expanded_ms=tpot_exp,
            decode_peak_expanded_gib=peak_exp,
            absorption_speedup=round(tpot_exp / tpot_abs, 2),
        )
        del ids, cache, nxt_init
    except torch.cuda.OutOfMemoryError:
        info.update(status="oom", peak_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2))
    except Exception as exc:
        info.update(status="error", error=f"{type(exc).__name__}: {str(exc)[:180]}")
    finally:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    return info


def main():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tok = AutoTokenizer.from_pretrained(MODEL)
    calib_chunks = load_wikitext_chunks(tok, "train", n_chunks=8, seq_len=512)
    eval_chunks = load_wikitext_chunks(tok, "test", n_chunks=8, seq_len=512)
    seed = tok("The quick brown fox jumps over the lazy dog. ", return_tensors="pt").input_ids

    bnb = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_quant_type="nf4"
    )
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, quantization_config=bnb, device_map={"": 0}, attn_implementation="sdpa"
    ).eval()

    n_layers = len(model.model.layers)
    orig_attns = [layer.self_attn for layer in model.model.layers]

    # 1. Baseline teacher
    teacher_ppl = eval_ppl(model, eval_chunks)
    teacher_niah = eval_niah_32k(model, tok)
    baseline = {"name": "teacher_gqa_bf16", "ppl": teacher_ppl, "niah_32k_acc": teacher_niah["acc"]}
    print("[baseline] " + json.dumps(baseline), flush=True)

    # 2. Collect calibration activations once
    t_c = time.perf_counter()
    layer_inputs = collect_calib_inputs(model, calib_chunks)
    print(f"[calib] collected {n_layers} layers x {calib_chunks.numel()} tokens in {time.perf_counter()-t_c:.1f}s", flush=True)

    # 3. Sweep configs (Week 3-4)
    partial_12 = list(range(0, n_layers, 3))  # 12/36 layers (1/3)
    full_36 = list(range(n_layers))

    sweep_specs = [
        # (name, layer_indices, kv_lora_rank, qk_rope_head_dim, shared_k_pe, run_niah)
        ("partial12_r512_rope32_perhead", partial_12, 512, 32, False, False),
        ("partial12_r256_rope32_perhead", partial_12, 256, 32, False, False),
        ("partial12_r128_rope32_perhead", partial_12, 128, 32, False, False),
        ("full36_r512_rope32_perhead", full_36, 512, 32, False, True),
        ("full36_r256_rope32_perhead", full_36, 256, 32, False, True),
        ("full36_r128_rope32_perhead", full_36, 128, 32, False, False),
        ("full36_r256_rope16_perhead", full_36, 256, 16, False, True),
        ("full36_r128_rope16_perhead", full_36, 128, 16, False, False),
        ("full36_r256_rope64_shared_mla", full_36, 256, 64, True, False),
        ("full36_r192_rope64_shared_mla", full_36, 192, 64, True, True),
        ("full36_r128_rope64_shared_mla", full_36, 128, 64, True, False),
    ]

    sweep_results = []
    for name, idxs, rank, rope_dim, shared, do_niah in sweep_specs:
        e_ret, kv_err, pe_err = apply_mla_config(
            model, orig_attns, layer_inputs, idxs, rank, rope_dim, shared
        )
        ppl = eval_ppl(model, eval_chunks)
        pe_cache = rope_dim if shared else 8 * rope_dim
        # Weighted average across converted vs untouched layers
        gqa_elems = 2 * 8 * 128  # 2048 per layer
        mla_elems = rank + pe_cache
        avg_elems = (len(idxs) * mla_elems + (n_layers - len(idxs)) * gqa_elems) / n_layers
        comp_ratio = round(gqa_elems / avg_elems, 2)
        kv_128k_gib = round(n_layers * avg_elems * 2 * 131072 / 2**30, 2)

        row = {
            "name": name,
            "n_converted": len(idxs),
            "kv_lora_rank": rank,
            "qk_rope_head_dim": rope_dim,
            "shared_k_pe": shared,
            "kv_compression_ratio": comp_ratio,
            "kv_128k_theory_gib": kv_128k_gib,
            "svd_energy_retained": e_ret,
            "kv_nope_v_rel_err": kv_err,
            "k_pe_rel_err": pe_err,
            "ppl": ppl,
            "ppl_delta": round(ppl - teacher_ppl, 3),
        }
        if do_niah:
            niah = eval_niah_32k(model, tok)
            row["niah_32k_acc"] = niah["acc"]
            row["niah_32k_hits"] = f"{niah['hits']}/{niah['total']}"
        sweep_results.append(row)
        print("[sweep] " + json.dumps(row), flush=True)

    # 4. Systems benchmark at 64K / 96K / 128K on Full 36-Layer MLA
    # Test two full-MLA operating points:
    # (A) r=128, rope=64, shared=True -> KV = 1.69 GiB @ 128K (meets KV <= 2 GiB target!)
    # (B) r=256, rope=16, shared=False -> KV = 3.38 GiB @ 128K (high zero-shot quality!)
    sys_results = []
    bench_configs = [
        ("mla_full36_r128_rope64_shared", 128, 64, True, [65536, 98304, 131072]),
        ("mla_full36_r256_rope16_perhead", 256, 16, False, [131072]),
    ]
    for bname, rank, rope_dim, shared, targets in bench_configs:
        apply_mla_config(model, orig_attns, layer_inputs, full_36, rank, rope_dim, shared)
        # Drop calibration tensors on last config if memory is tight, keep clean CUDA cache
        gc.collect()
        torch.cuda.empty_cache()
        for tgt in targets:
            res = bench_long_ctx(model, seed, target=tgt, chunk_size=8192, decode_steps=16)
            res["config"] = bname
            sys_results.append(res)
            print("[bench] " + json.dumps(res), flush=True)

    print("[summary] " + json.dumps({
        "baseline": baseline,
        "sweep": sweep_results,
        "systems_bench": sys_results,
    }), flush=True)


if __name__ == "__main__":
    main()
