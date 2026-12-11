"""Week 11: Second-Model Generalization Benchmark on Qwen/Qwen3-4B (single 24GB L4).

Validates that our findings and MLA conversion pipeline transfer cleanly across model scales:
- Part A: Teacher baseline (WikiText-2 PPL, MMLU-200, 32K RULER) + native GQA 64K/96K/128K systems check.
- Part B: RoPE frequency-selection ablation (`norm` vs `high_freq` vs `freq_weighted`) on Qwen3-4B.
- Part C: Zero-shot sweep (`last:24`, `last:30`, `all` x geometries) + MMLU-200 on key points.
- Part D: Full 36-layer Qwen3-4B MLA 64K/96K/128K systems benchmark (`r=128 shared=1`, `r=256 shared=1`).
"""

from __future__ import annotations

import gc
import json
import os
import subprocess
import sys
import time
import zipfile

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

if os.path.exists("/content"):
    subprocess.check_call(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            "-U",
            "bitsandbytes>=0.46.1",
            "transformers",
            "accelerate",
            "datasets",
        ]
    )
    if os.path.exists("/content/mla.zip"):
        with zipfile.ZipFile("/content/mla.zip", "r") as zf:
            zf.extractall("/content")
    sys.path.insert(0, "/content")

if "__file__" in globals():
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

MODEL = os.environ.get("MLA_MODEL", "Qwen/Qwen3-4B")
OUT_JSONL = "/content/week11_qwen3_4b_bench.jsonl" if os.path.exists("/content") else "results/week11_qwen3_4b_bench.jsonl"


def append_jsonl(path: str, row: dict) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")


def collect_calib_inputs(model, calib_chunks, device: str = "cuda") -> dict:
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
            inp = calib_chunks[b : b + 1].to(device)
            model(inp, use_cache=False, logits_to_keep=1)
            del inp
    for h in hooks:
        h.remove()
    return {i: torch.cat(v, dim=0) for i, v in layer_inputs.items()}


def restore_orig(model, orig_attns: list) -> None:
    import torch

    for i, orig in enumerate(orig_attns):
        cur = model.model.layers[i].self_attn
        if cur is not orig:
            model.model.layers[i].self_attn = orig
            del cur
    gc.collect()
    torch.cuda.empty_cache()


def apply_mla_indices(
    model,
    orig_attns: list,
    layer_inputs: dict,
    layer_indices: list[int],
    kv_lora_rank: int,
    rope_dim: int,
    shared_k_pe: bool,
    kv_heads_out: int = 32,
    rope_select: str = "freq_weighted",
) -> dict:
    import torch
    from mla.qwen3_mla import Qwen3MLAAttention

    restore_orig(model, orig_attns)
    n_layers = len(orig_attns)
    eff_heads = min(kv_heads_out, int(model.config.num_attention_heads))
    if int(model.config.num_attention_heads) % eff_heads != 0:
        eff_heads = int(model.config.num_key_value_heads)

    stats_list = []
    for idx in layer_indices:
        x_calib = layer_inputs[idx].to("cuda", dtype=torch.bfloat16)
        mla, st = Qwen3MLAAttention.from_qwen3_attention(
            orig_attns[idx],
            calib_x=x_calib,
            kv_lora_rank=kv_lora_rank,
            qk_rope_head_dim=rope_dim,
            shared_k_pe=shared_k_pe,
            ridge_lambda=1e-3,
            absorbed_decode=True,
            compute_dtype=torch.bfloat16,
            rope_select=rope_select,
            balance_kv=True,
            v_weight=1.5,
            kv_heads_out=eff_heads,
        )
        model.model.layers[idx].self_attn = mla
        stats_list.append(st)
        del x_calib
    gc.collect()
    torch.cuda.empty_cache()

    cfg = model.config
    head_dim = getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)
    gqa_elems = 2 * cfg.num_key_value_heads * head_dim
    pe_cache = rope_dim if shared_k_pe else cfg.num_key_value_heads * rope_dim
    mla_elems = kv_lora_rank + pe_cache
    n_conv = len(layer_indices)
    avg_elems = (n_conv * mla_elems + (n_layers - n_conv) * gqa_elems) / n_layers
    n_den = max(1, len(stats_list))
    return {
        "n_converted": n_conv,
        "kv_compression_ratio": round(gqa_elems / avg_elems, 2),
        "kv_128k_gib": round(n_layers * avg_elems * 2 * 131072 / 2**30, 3),
        "svd_energy": round(sum(s["svd_energy_retained"] for s in stats_list) / n_den, 4),
        "k_nope_err": round(sum(s["k_nope_rel_err"] for s in stats_list) / n_den, 4),
        "v_err": round(sum(s["v_rel_err"] for s in stats_list) / n_den, 4),
        "k_pe_err": round(sum(s["k_pe_rel_err"] for s in stats_list) / n_den, 4),
    }


def cache_bytes(cache) -> int:
    total = 0
    for layer in cache.layers:
        if layer.keys is not None:
            total += layer.keys.numel() * layer.keys.element_size()
        if layer.values is not None:
            total += layer.values.numel() * layer.values.element_size()
    return total


def bench_long_ctx(
    model,
    seed,
    target: int,
    chunk_size: int = 8192,
    decode_steps: int = 16,
    is_mla: bool = True,
) -> dict:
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
                    if cl.keys is not None:
                        cl.keys = cl.keys[:, :, :target, :].contiguous()
                    if cl.values is not None:
                        cl.values = cl.values[:, :, :target, :].contiguous()
                torch.cuda.reset_peak_memory_stats()
                for _ in range(2):
                    o = model(cur_tok, past_key_values=cache, use_cache=True, cache_position=torch.tensor([cur_pos], device="cuda"), logits_to_keep=1)
                    cur_tok = o.logits[:, -1:, :].argmax(dim=-1)
                    cur_pos += 1
                torch.cuda.synchronize()
                td = time.perf_counter()
                for _ in range(decode_steps):
                    o = model(cur_tok, past_key_values=cache, use_cache=True, cache_position=torch.tensor([cur_pos], device="cuda"), logits_to_keep=1)
                    cur_tok = o.logits[:, -1:, :].argmax(dim=-1)
                    cur_pos += 1
                torch.cuda.synchronize()
                dt = time.perf_counter() - td
                dec_peak = torch.cuda.max_memory_allocated() / 2**30
                return round(dt / decode_steps * 1000, 2), round(dec_peak, 2)

            if is_mla:
                tpot_abs, peak_abs = run_decode_mode(absorbed=True)
                tpot_exp, peak_exp = None, None
                try:
                    tpot_exp, peak_exp = run_decode_mode(absorbed=False)
                except torch.cuda.OutOfMemoryError:
                    gc.collect()
                    torch.cuda.empty_cache()
                info.update(
                    tpot_absorbed_ms=tpot_abs,
                    decode_peak_absorbed_gib=peak_abs,
                    tpot_expanded_ms=tpot_exp,
                    decode_peak_expanded_gib=peak_exp,
                    absorption_speedup=(round(tpot_exp / tpot_abs, 2) if tpot_exp is not None else None),
                )
            else:
                tpot_native, peak_native = run_decode_mode(absorbed=False)
                info.update(tpot_native_ms=tpot_native, decode_peak_native_gib=peak_native)

        info.update(
            status="ok",
            kv_cache_gib=round(kv_gib, 3),
            prefill_tok_per_s=round(target / prefill_s, 1),
            prefill_s=round(prefill_s, 1),
            prefill_peak_gib=round(prefill_peak, 2),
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
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from mla.distill import eval_mmlu_subset, eval_ruler_suite, eval_wikitext_ppl

    if os.path.exists(OUT_JSONL):
        os.remove(OUT_JSONL)

    t_start = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(MODEL)
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_quant_type="nf4")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, quantization_config=bnb, device_map={"": 0}, attn_implementation="sdpa"
    ).eval()
    weight_gib = round(torch.cuda.memory_allocated() / 2**30, 3)
    cfg = model.config
    head_dim = getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)

    ds_train = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    ds_test = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    t_ids = tok.encode("\n\n".join(x for x in ds_train["text"] if len(x.strip()) > 40), add_special_tokens=False)
    e_ids = tok.encode("\n\n".join(x for x in ds_test["text"] if len(x.strip()) > 40), add_special_tokens=False)
    calib_chunks = torch.tensor(t_ids[: 8 * 512], dtype=torch.long).view(8, 512)
    eval_chunks = torch.tensor(e_ids[: 8 * 512], dtype=torch.long).view(8, 512)
    seed = tok("The quick brown fox jumps over the lazy dog. ", return_tensors="pt").input_ids

    n_layers = len(model.model.layers)
    orig_attns = [layer.self_attn for layer in model.model.layers]

    # Part A: Teacher baseline & Native GQA systems check
    teacher_ppl = eval_wikitext_ppl(model, eval_chunks, device="cuda")
    teacher_mmlu = eval_mmlu_subset(model, tok, max_questions=200, device="cuda")
    teacher_ruler = eval_ruler_suite(model, tok, contexts=(32768,), depths=(0.1, 0.5, 0.9), tasks=("niah", "vt"), chunk_size=4096, device="cuda")
    base_row = {
        "event": "teacher_baseline",
        "model": MODEL,
        "num_hidden_layers": n_layers,
        "hidden_size": cfg.hidden_size,
        "num_attention_heads": cfg.num_attention_heads,
        "num_key_value_heads": cfg.num_key_value_heads,
        "head_dim": head_dim,
        "weight_vram_gib": weight_gib,
        "gqa_kv_128k_gib": round(n_layers * 2 * cfg.num_key_value_heads * head_dim * 2 * 131072 / 2**30, 3),
        "teacher_ppl": teacher_ppl,
        "teacher_mmlu": teacher_mmlu,
        "teacher_ruler_32k": teacher_ruler,
    }
    print("[teacher_baseline] " + json.dumps(base_row), flush=True)
    append_jsonl(OUT_JSONL, base_row)

    for tgt in (65536, 98304, 131072):
        res = bench_long_ctx(model, seed, target=tgt, chunk_size=8192, decode_steps=16, is_mla=False)
        row = {"event": "native_gqa_sys", "config": "native_gqa_bf16", **res}
        print("[native_gqa_sys] " + json.dumps(row), flush=True)
        append_jsonl(OUT_JSONL, row)

    layer_inputs = collect_calib_inputs(model, calib_chunks, device="cuda")
    full_idxs = list(range(n_layers))

    # Part B: RoPE frequency-selection ablation on Qwen3-4B
    for mode in ("norm", "high_freq", "freq_weighted"):
        st = apply_mla_indices(
            model,
            orig_attns,
            layer_inputs,
            full_idxs,
            kv_lora_rank=256,
            rope_dim=32,
            shared_k_pe=False,
            rope_select=mode,
        )
        ppl = eval_wikitext_ppl(model, eval_chunks, device="cuda")
        row = {
            "event": "rope_ablation",
            "mode": mode,
            "rank": 256,
            "rope_dim": 32,
            "shared_k_pe": False,
            "ppl": ppl,
            "ppl_delta": round(ppl - teacher_ppl, 3),
            **st,
        }
        print("[rope_ablation] " + json.dumps(row), flush=True)
        append_jsonl(OUT_JSONL, row)

    # Part C: Zero-shot sweep on Qwen3-4B
    layer_sets = {
        "last:24": list(range(max(0, n_layers - 24), n_layers)),
        "last:30": list(range(max(0, n_layers - 30), n_layers)),
        "all": full_idxs,
    }
    geometries = [
        (256, 64, False),
        (256, 64, True),
        (128, 64, True),
    ]
    mmlu_cells = {
        ("last:24", 256, True),
        ("last:30", 256, True),
        ("all", 256, False),
        ("all", 256, True),
        ("all", 128, True),
    }
    for l_name, idxs in layer_sets.items():
        for rank, rope_dim, shared in geometries:
            st = apply_mla_indices(model, orig_attns, layer_inputs, idxs, kv_lora_rank=rank, rope_dim=rope_dim, shared_k_pe=shared)
            ppl = eval_wikitext_ppl(model, eval_chunks, device="cuda")
            row = {
                "event": "zeroshot_sweep",
                "layer_set": l_name,
                "rank": rank,
                "rope_dim": rope_dim,
                "shared_k_pe": shared,
                "ppl": ppl,
                "ppl_delta": round(ppl - teacher_ppl, 3),
                **st,
            }
            if (l_name, rank, shared) in mmlu_cells:
                mmlu = eval_mmlu_subset(model, tok, max_questions=200, device="cuda")
                row["mmlu"] = mmlu
                row["mmlu_delta"] = round(mmlu["acc_pct"] - teacher_mmlu["acc_pct"], 2)
            print("[zeroshot_sweep] " + json.dumps(row), flush=True)
            append_jsonl(OUT_JSONL, row)

    # Part D: Full 36-layer Qwen3-4B MLA 128K systems benchmark
    sys_specs = [
        ("mla_4b_full36_r128_rope64_shared", 128, 64, True),
        ("mla_4b_full36_r256_rope64_shared", 256, 64, True),
    ]
    for cfg_name, rank, rope_dim, shared in sys_specs:
        st = apply_mla_indices(model, orig_attns, layer_inputs, full_idxs, kv_lora_rank=rank, rope_dim=rope_dim, shared_k_pe=shared)
        for tgt in (65536, 98304, 131072):
            res = bench_long_ctx(model, seed, target=tgt, chunk_size=8192, decode_steps=16, is_mla=True)
            row = {
                "event": "mla_4b_sys",
                "config": cfg_name,
                "kv_compression_ratio": st["kv_compression_ratio"],
                "theory_kv_128k_gib": st["kv_128k_gib"],
                **res,
            }
            print("[mla_4b_sys] " + json.dumps(row), flush=True)
            append_jsonl(OUT_JSONL, row)

    done_row = {"event": "done", "elapsed_s": round(time.perf_counter() - t_start, 1), "out_jsonl": OUT_JSONL}
    print("[done] " + json.dumps(done_row), flush=True)
    append_jsonl(OUT_JSONL, done_row)


if __name__ == "__main__":
    main()
