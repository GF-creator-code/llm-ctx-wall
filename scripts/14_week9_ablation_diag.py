"""Week 9-10: Qwen3-8B Sensitivity Profile, Zero-Shot Ablation Grid, & Hybrid 128K Systems Benchmark.

Measures on single 24GB L4:
- Part A: 6-layer block sensitivity & single-layer sensitivity (early vs middle vs late layers).
- Part B: Zero-shot grid across converted layer counts (`last:18`, `last:24`, `last:30`, `all=36`)
          x latent_dim (`128`, `256`, `512`) x `shared_k_pe` (`0` vs `1`), plus MMLU-200 on key Pareto cells.
- Part C: 64K / 96K / 128K systems benchmark (`kv_cache_gib`, `prefill_peak_gib`, `tpot_absorbed_ms`,
          `decode_peak_gib`) for `36/36 shared=1`, `30/36 shared=1`, `24/36 shared=1`, `36/36 shared=0`.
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

MODEL = os.environ.get("MLA_MODEL", "Qwen/Qwen3-8B")
OUT_JSONL = "/content/week9_ablation_diag.jsonl" if os.path.exists("/content") else "results/week9_ablation_diag.jsonl"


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

    n_layers = len(orig_attns)
    for i, orig in enumerate(orig_attns):
        cur = model.model.layers[i].self_attn
        if cur is not orig:
            model.model.layers[i].self_attn = orig
            del cur
    gc.collect()
    torch.cuda.empty_cache()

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

            tpot_abs, peak_abs = run_decode_mode(absorbed=True)
            tpot_exp, peak_exp = None, None
            try:
                tpot_exp, peak_exp = run_decode_mode(absorbed=False)
            except torch.cuda.OutOfMemoryError:
                gc.collect()
                torch.cuda.empty_cache()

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
            absorption_speedup=(round(tpot_exp / tpot_abs, 2) if tpot_exp is not None else None),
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
    from mla.distill import eval_mmlu_subset, eval_wikitext_ppl

    sys_only = [s.strip() for s in os.environ.get("MLA_SYS_ONLY", "").split(",") if s.strip()]
    out_jsonl = "/content/week9_ablation_diag_tail.jsonl" if (sys_only and os.path.exists("/content")) else OUT_JSONL
    if os.path.exists(out_jsonl):
        os.remove(out_jsonl)

    t_start = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(MODEL)
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_quant_type="nf4")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, quantization_config=bnb, device_map={"": 0}, attn_implementation="sdpa"
    ).eval()

    ds_train = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    ds_test = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    t_ids = tok.encode("\n\n".join(x for x in ds_train["text"] if len(x.strip()) > 40), add_special_tokens=False)
    e_ids = tok.encode("\n\n".join(x for x in ds_test["text"] if len(x.strip()) > 40), add_special_tokens=False)
    calib_chunks = torch.tensor(t_ids[: 8 * 512], dtype=torch.long).view(8, 512)
    eval_chunks = torch.tensor(e_ids[: 8 * 512], dtype=torch.long).view(8, 512)
    seed = tok("The quick brown fox jumps over the lazy dog. ", return_tensors="pt").input_ids

    n_layers = len(model.model.layers)
    orig_attns = [layer.self_attn for layer in model.model.layers]

    if not sys_only:
        teacher_ppl = eval_wikitext_ppl(model, eval_chunks, device="cuda")
        teacher_mmlu = eval_mmlu_subset(model, tok, max_questions=200, device="cuda")
        base_row = {"event": "baseline", "model": MODEL, "n_layers": n_layers, "teacher_ppl": teacher_ppl, "teacher_mmlu": teacher_mmlu}
        print("[baseline] " + json.dumps(base_row), flush=True)
        append_jsonl(out_jsonl, base_row)

    layer_inputs = collect_calib_inputs(model, calib_chunks, device="cuda")

    if not sys_only:
        # Part A1: 6-layer block sensitivity
        blocks = [list(range(s, min(s + 6, n_layers))) for s in range(0, n_layers, 6)]
        for shared in (False, True):
            for blk in blocks:
                st = apply_mla_indices(model, orig_attns, layer_inputs, blk, kv_lora_rank=256, rope_dim=64, shared_k_pe=shared)
                ppl = eval_wikitext_ppl(model, eval_chunks, device="cuda")
                row = {
                    "event": "block_sens",
                    "block": f"{blk[0]}-{blk[-1]}",
                    "layers": blk,
                    "rank": 256,
                    "rope_dim": 64,
                    "shared_k_pe": shared,
                    "ppl": ppl,
                    "ppl_delta": round(ppl - teacher_ppl, 3),
                    **st,
                }
                print("[block_sens] " + json.dumps(row), flush=True)
                append_jsonl(out_jsonl, row)

        # Part A2: Single-layer sensitivity (early vs middle vs late)
        for l_idx in [0, 1, 2, 3, 4, 5, 11, 17, 23, 29, 34, 35]:
            st = apply_mla_indices(model, orig_attns, layer_inputs, [l_idx], kv_lora_rank=256, rope_dim=64, shared_k_pe=True)
            ppl = eval_wikitext_ppl(model, eval_chunks, device="cuda")
            row = {
                "event": "layer_sens",
                "layer": l_idx,
                "rank": 256,
                "rope_dim": 64,
                "shared_k_pe": True,
                "ppl": ppl,
                "ppl_delta": round(ppl - teacher_ppl, 3),
                **st,
            }
            print("[layer_sens] " + json.dumps(row), flush=True)
            append_jsonl(out_jsonl, row)

    # Part B: Zero-shot conversion layer count x latent_dim x shared_k_pe grid
    layer_sets = {
        "last:18": list(range(max(0, n_layers - 18), n_layers)),
        "last:24": list(range(max(0, n_layers - 24), n_layers)),
        "last:30": list(range(max(0, n_layers - 30), n_layers)),
        "all": list(range(n_layers)),
    }
    if not sys_only:
        geometries = [
            (256, 64, False),
            (256, 64, True),
            (128, 64, True),
            (512, 64, True),
        ]
        mmlu_cells = {
            ("last:18", 256, True),
            ("last:24", 256, True),
            ("last:30", 256, True),
            ("all", 256, True),
            ("all", 128, True),
            ("all", 512, True),
        }
        for l_name, idxs in layer_sets.items():
            for rank, rope_dim, shared in geometries:
                st = apply_mla_indices(model, orig_attns, layer_inputs, idxs, kv_lora_rank=rank, rope_dim=rope_dim, shared_k_pe=shared)
                ppl = eval_wikitext_ppl(model, eval_chunks, device="cuda")
                row = {
                    "event": "grid",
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
                print("[grid] " + json.dumps(row), flush=True)
                append_jsonl(out_jsonl, row)

    # Part C: Hybrid & Full 128K Systems Benchmark
    sys_specs = [
        ("full36_r256_rope64_shared1", layer_sets["all"], 256, 64, True, (65536, 98304, 131072)),
        ("last30_r256_rope64_shared1", layer_sets["last:30"], 256, 64, True, (65536, 98304, 131072)),
        ("last24_r256_rope64_shared1", layer_sets["last:24"], 256, 64, True, (65536, 98304, 131072)),
        ("full36_r256_rope64_shared0", layer_sets["all"], 256, 64, False, (65536, 98304, 131072)),
    ]
    if sys_only == ["tail"]:
        sys_specs = [
            ("last24_r256_rope64_shared1", layer_sets["last:24"], 256, 64, True, (131072,)),
            ("full36_r256_rope64_shared0", layer_sets["all"], 256, 64, False, (65536, 98304, 131072)),
        ]
    elif sys_only == ["r512_s0"]:
        sys_specs = [
            ("full36_r512_rope64_shared0", layer_sets["all"], 512, 64, False, (65536, 98304, 131072)),
        ]
    for cfg_name, idxs, rank, rope_dim, shared, targets in sys_specs:
        st = apply_mla_indices(model, orig_attns, layer_inputs, idxs, kv_lora_rank=rank, rope_dim=rope_dim, shared_k_pe=shared)
        for tgt in targets:
            res = bench_long_ctx(model, seed, target=tgt, chunk_size=8192, decode_steps=16)
            row = {
                "event": "sys_bench",
                "config": cfg_name,
                "n_converted": st["n_converted"],
                "kv_compression_ratio": st["kv_compression_ratio"],
                "theory_kv_128k_gib": st["kv_128k_gib"],
                **res,
            }
            print("[sys_bench] " + json.dumps(row), flush=True)
            append_jsonl(out_jsonl, row)

    done_row = {"event": "done", "elapsed_s": round(time.perf_counter() - t_start, 1), "out_jsonl": out_jsonl}
    print("[done] " + json.dumps(done_row), flush=True)
    append_jsonl(out_jsonl, done_row)


if __name__ == "__main__":
    main()
