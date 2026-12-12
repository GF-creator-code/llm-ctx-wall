"""Quick L4 pre-flight for MMLU-chase: zero-shot PPL/MMLU of r=384/512 x rope=64/96 (shared=0)
plus exact training throughput (tok/s) & peak VRAM for batch_size=4 @ seq_len=1024/2048.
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
        [sys.executable, "-m", "pip", "install", "-q", "-U",
         "bitsandbytes>=0.46.1", "transformers", "accelerate", "datasets"]
    )
    if os.path.exists("/content/mla.zip"):
        with zipfile.ZipFile("/content/mla.zip", "r") as zf:
            zf.extractall("/content")
    sys.path.insert(0, "/content")

if "__file__" in globals():
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

MODEL = os.environ.get("MLA_MODEL", "Qwen/Qwen3-8B")
OUT_JSONL = "/content/mmlu_preflight.jsonl" if os.path.exists("/content") else "results/mmlu_preflight.jsonl"


def main():
    import torch
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from mla.distill import chunked_lm_head_kl_ce, eval_mmlu_subset, eval_wikitext_ppl
    from mla.qwen3_mla import LoRALinear, Qwen3MLAAttention

    if os.path.exists(OUT_JSONL):
        os.remove(OUT_JSONL)

    def log(row: dict):
        os.makedirs(os.path.dirname(OUT_JSONL) or ".", exist_ok=True)
        with open(OUT_JSONL, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        print(f"[{row['event']}] " + json.dumps(row), flush=True)

    tok = AutoTokenizer.from_pretrained(MODEL)
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_quant_type="nf4")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, quantization_config=bnb, device_map={"": 0}, attn_implementation="sdpa"
    ).eval()
    for p in model.parameters():
        p.requires_grad_(False)

    ds_train = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    ds_test = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    t_ids = tok.encode("\n\n".join(x for x in ds_train["text"] if len(x.strip()) > 40), add_special_tokens=False)
    e_ids = tok.encode("\n\n".join(x for x in ds_test["text"] if len(x.strip()) > 40), add_special_tokens=False)
    calib_chunks = torch.tensor(t_ids[: 8 * 512], dtype=torch.long).view(8, 512)
    eval_chunks = torch.tensor(e_ids[: 8 * 512], dtype=torch.long).view(8, 512)

    n_layers = len(model.model.layers)
    orig_attns = [layer.self_attn for layer in model.model.layers]

    layer_inputs = {i: [] for i in range(n_layers)}
    hooks = []
    for i, layer in enumerate(model.model.layers):
        def _mk(idx):
            def fn(_m, args, kwargs):
                x = args[0] if args else kwargs["hidden_states"]
                layer_inputs[idx].append(x.detach().to("cpu", dtype=torch.bfloat16).reshape(-1, x.shape[-1]))
            return fn
        hooks.append(layer.self_attn.register_forward_pre_hook(_mk(i), with_kwargs=True))
    with torch.no_grad():
        for b in range(calib_chunks.shape[0]):
            model(calib_chunks[b : b + 1].to("cuda"), use_cache=False, logits_to_keep=1)
    for h in hooks:
        h.remove()
    layer_inputs = {i: torch.cat(v, dim=0) for i, v in layer_inputs.items()}

    # 1. Zero-shot PPL + MMLU-200 for high-capacity shared=0 candidates
    candidates = [
        (384, 64, False),
        (512, 64, False),
        (512, 96, False),
    ]
    last_mla = None
    for rank, rope_dim, shared in candidates:
        for i, orig in enumerate(orig_attns):
            cur = model.model.layers[i].self_attn
            if cur is not orig:
                model.model.layers[i].self_attn = orig
                del cur
        gc.collect()
        torch.cuda.empty_cache()

        mla_attns = []
        stats = []
        for i, orig in enumerate(orig_attns):
            xc = layer_inputs[i].to("cuda", dtype=torch.bfloat16)
            mla, st = Qwen3MLAAttention.from_qwen3_attention(
                orig,
                calib_x=xc,
                kv_lora_rank=rank,
                qk_rope_head_dim=rope_dim,
                shared_k_pe=shared,
                ridge_lambda=1e-3,
                absorbed_decode=True,
                compute_dtype=torch.float32,
                rope_select="freq_weighted",
                balance_kv=True,
                v_weight=1.5,
                kv_heads_out=32,
                q_lora_r=64,
                o_lora_r=32,
                q_lora_alpha=32.0,
                o_lora_alpha=16.0,
            )
            model.model.layers[i].self_attn = mla
            mla_attns.append(mla)
            stats.append(st)
            del xc
        ppl = eval_wikitext_ppl(model, eval_chunks, device="cuda")
        mmlu = eval_mmlu_subset(model, tok, max_questions=200, device="cuda")
        kv_128k_gib = round(n_layers * (rank + 8 * rope_dim) * 2 * 131072 / 2**30, 3)
        log({
            "event": "zeroshot_cand",
            "rank": rank,
            "rope_dim": rope_dim,
            "shared_k_pe": shared,
            "kv_128k_gib": kv_128k_gib,
            "kv_compression_ratio": round(2048 / (rank + 8 * rope_dim), 2),
            "svd_energy": round(sum(s["svd_energy_retained"] for s in stats) / n_layers, 4),
            "k_nope_err": round(sum(s["k_nope_rel_err"] for s in stats) / n_layers, 4),
            "v_err": round(sum(s["v_rel_err"] for s in stats) / n_layers, 4),
            "ppl": ppl,
            "mmlu": mmlu,
        })
        last_mla = mla_attns

    # 2. Training throughput benchmark on last candidate (r=512, rope=96) with MLP LoRA r=32
    mlp_loras = []
    trainable = []
    for m in last_mla:
        m.kv_a_proj.weight.requires_grad_(True)
        m.kv_b_proj.weight.requires_grad_(True)
        m.q_proj.lora_a.requires_grad_(True)
        m.q_proj.lora_b.requires_grad_(True)
        m.o_proj.lora_a.requires_grad_(True)
        m.o_proj.lora_b.requires_grad_(True)
        trainable.extend([m.kv_a_proj.weight, m.kv_b_proj.weight, m.q_proj.lora_a, m.q_proj.lora_b, m.o_proj.lora_a, m.o_proj.lora_b])
    for ly in model.model.layers:
        for pn in ("gate_proj", "up_proj", "down_proj"):
            w = LoRALinear(getattr(ly.mlp, pn), rank=32, alpha=16.0, dtype=torch.float32)
            w.lora_a.requires_grad_(True)
            w.lora_b.requires_grad_(True)
            setattr(ly.mlp, pn, w)
            mlp_loras.append(w)
            trainable.extend([w.lora_a, w.lora_b])

    opt = torch.optim.AdamW(trainable, lr=3e-5)
    model.enable_input_require_grads()

    for bsz, seq_len in ((4, 1024), (8, 1024), (4, 2048)):
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            ids = torch.randint(10, 1000, (bsz, seq_len), device="cuda")
            t0 = time.perf_counter()
            for _ in range(3):
                opt.zero_grad(set_to_none=True)
                for idx, m in enumerate(orig_attns):
                    model.model.layers[idx].self_attn = m
                for ml in mlp_loras:
                    ml.enabled = False
                model.eval()
                model.gradient_checkpointing_disable()
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    th = model.model(ids, use_cache=False).last_hidden_state.detach()

                for idx, m in enumerate(last_mla):
                    model.model.layers[idx].self_attn = m
                for ml in mlp_loras:
                    ml.enabled = True
                model.train()
                model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    sh = model.model(ids, use_cache=False).last_hidden_state
                    g, _, _ = chunked_lm_head_kl_ce(model.lm_head, sh[:, :-1, :], th[:, :-1, :], ids[:, 1:], chunk_tokens=128)
                torch.autograd.backward([sh[:, :-1, :]], [g])
                opt.step()
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            log({
                "event": "throughput",
                "bsz": bsz,
                "seq_len": seq_len,
                "tok_per_s": round(3 * bsz * seq_len / dt, 1),
                "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                "status": "ok",
            })
        except torch.cuda.OutOfMemoryError:
            log({"event": "throughput", "bsz": bsz, "seq_len": seq_len, "status": "oom"})


if __name__ == "__main__":
    main()
