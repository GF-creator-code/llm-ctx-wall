"""W5b: Partial-RoPE frequency-selection ablation (norm vs high_freq vs freq_weighted)
+ targeted FP32-master KL + Layerwise-NMSE distillation on Qwen3-8B (full 36 layers).

Tests the key hypothesis for high-base RoPE models (Qwen3 rope_theta=1e6):
- Ranking RoPE pairs by raw |q|*|k| norm picks near-static low-frequency outliers
  (where cos(pos*theta) ~= 1) and strips RoPE from high-frequency local-order pairs.
- Keeping high-frequency pairs (high_freq / freq_weighted) preserves local positional
  attention zero-shot and makes subsequent KL distillation dramatically cleaner.
"""

import gc
import json
import math
import os
import random
import subprocess
import sys
import time
import zipfile

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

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

MODEL = "Qwen/Qwen3-8B"
FILLER = (
    "The grass is green. The sky is blue. The sun is yellow. "
    "Here we go. There and back again. "
)


def make_wikitext_stream(tok, split: str, seq_len: int, max_chunks: int):
    import torch
    from datasets import load_dataset

    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split)
    text = "\n\n".join(x for x in ds["text"] if len(x.strip()) > 40)
    ids = tok.encode(text, add_special_tokens=False)
    n = min(max_chunks, len(ids) // seq_len)
    return torch.tensor(ids[: n * seq_len], dtype=torch.long).view(n, seq_len)


def eval_ppl(model, chunks) -> float:
    import torch
    import torch.nn.functional as F

    total_nll, total_toks = 0.0, 0
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for i in range(chunks.shape[0]):
            inp = chunks[i : i + 1].to("cuda")
            logits = model(inp, use_cache=False).logits[:, :-1, :].float()
            targets = inp[:, 1:]
            total_nll += F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="sum"
            ).item()
            total_toks += targets.numel()
            del inp, logits
    return round(math.exp(total_nll / total_toks), 3)


def eval_niah(model, tok, target_ctx: int = 32768, depths=(0.1, 0.5, 0.9), chunk_size: int = 8192) -> dict:
    import torch
    from transformers.cache_utils import DynamicCache

    rng = random.Random(2026)
    filler_ids = tok.encode(FILLER, add_special_tokens=False)
    hits = 0
    details = []
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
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

    return {"ctx": target_ctx, "acc": round(hits / len(depths), 3), "hits": hits, "total": len(depths), "details": details}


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
            model(calib_chunks[b : b + 1].to("cuda"), use_cache=False, logits_to_keep=1)
    for h in hooks:
        h.remove()
    return {i: torch.cat(v, dim=0) for i, v in layer_inputs.items()}


def main():
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from mla.qwen3_mla import Qwen3MLAAttention

    tok = AutoTokenizer.from_pretrained(MODEL)
    calib_chunks = make_wikitext_stream(tok, "train", seq_len=512, max_chunks=8)
    train_chunks = make_wikitext_stream(tok, "train", seq_len=512, max_chunks=512)
    eval_chunks = make_wikitext_stream(tok, "test", seq_len=512, max_chunks=8)

    bnb = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_quant_type="nf4"
    )
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, quantization_config=bnb, device_map={"": 0}, attn_implementation="sdpa"
    ).eval()
    for p in model.parameters():
        p.requires_grad_(False)

    n_layers = len(model.model.layers)
    orig_attns = [layer.self_attn for layer in model.model.layers]
    teacher_ppl = eval_ppl(model, eval_chunks)
    print(f"[teacher] ppl={teacher_ppl}", flush=True)

    layer_inputs = collect_calib_inputs(model, calib_chunks)

    def build_full(rank, rope_dim, shared, rope_select, dtype=torch.bfloat16):
        for i, orig in enumerate(orig_attns):
            model.model.layers[i].self_attn = orig
        gc.collect()
        torch.cuda.empty_cache()
        mlas, stats = [], []
        for i, orig in enumerate(orig_attns):
            x_c = layer_inputs[i].to("cuda", dtype=torch.bfloat16)
            m, st = Qwen3MLAAttention.from_qwen3_attention(
                orig, calib_x=x_c, kv_lora_rank=rank, qk_rope_head_dim=rope_dim,
                shared_k_pe=shared, ridge_lambda=1e-3, absorbed_decode=True,
                compute_dtype=dtype, rope_select=rope_select,
            )
            model.model.layers[i].self_attn = m
            mlas.append(m)
            stats.append(st)
            del x_c
        gc.collect()
        torch.cuda.empty_cache()
        return mlas, stats

    # Part 1: Controlled RoPE pair-selection ablation (full 36 layers, zero-shot)
    ablation_specs = [
        ("r512_rope32_norm", 512, 32, False, "norm"),
        ("r512_rope32_high_freq", 512, 32, False, "high_freq"),
        ("r512_rope32_freq_weighted", 512, 32, False, "freq_weighted"),
        ("r256_rope32_high_freq", 256, 32, False, "high_freq"),
        ("r256_rope64_high_freq", 256, 64, False, "high_freq"),
        ("r256_rope16_high_freq", 256, 16, False, "high_freq"),
        ("r128_rope32_high_freq", 128, 32, False, "high_freq"),
    ]
    ablation_rows = []
    for name, rank, rdim, shared, rsel in ablation_specs:
        _, stats = build_full(rank, rdim, shared, rsel, dtype=torch.bfloat16)
        ppl = eval_ppl(model, eval_chunks)
        comp = round(2048 / (rank + (rdim if shared else 8 * rdim)), 2)
        kv_128k = round(18.0 / comp, 2)
        row = {
            "name": name,
            "kv_lora_rank": rank,
            "rope_dim": rdim,
            "rope_select": rsel,
            "kv_compression_ratio": comp,
            "kv_128k_gib": kv_128k,
            "svd_energy": round(sum(s["svd_energy_retained"] for s in stats) / n_layers, 4),
            "ppl": ppl,
            "ppl_delta": round(ppl - teacher_ppl, 3),
        }
        if name in ("r256_rope32_high_freq", "r256_rope64_high_freq"):
            row["niah_32k_zeroshot"] = eval_niah(model, tok, target_ctx=32768)
        ablation_rows.append(row)
        print("[ablation] " + json.dumps(row), flush=True)

    # Part 2: Gentle FP32-master KL + Layerwise-NMSE distillation on full36 r=256 rope=32 high_freq (4.0x compression, 4.5 GiB @ 128K)
    rank, rdim, rsel = 256, 32, "high_freq"
    mla_attns, _ = build_full(rank, rdim, False, rsel, dtype=torch.float32)
    del layer_inputs
    gc.collect()
    torch.cuda.empty_cache()

    trainable = []
    for m in mla_attns:
        m.kv_a_proj.weight.requires_grad_(True)
        m.kv_b_proj.weight.requires_grad_(True)
        trainable.extend([m.kv_a_proj.weight, m.kv_b_proj.weight])

    def set_mode(use_mla: bool):
        src = mla_attns if use_mla else orig_attns
        for i, m in enumerate(src):
            model.model.layers[i].self_attn = m

    set_mode(True)
    ppl_before = eval_ppl(model, eval_chunks)
    print(f"[distill_start] full36_r{rank}_rope{rdim}_{rsel} ppl_before={ppl_before}", flush=True)

    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    steps = 100
    grad_accum = 4
    lr = 8e-5  # gentle LR to preserve RRR initialization without initial spike
    temp = 2.0
    mse_weight = 2.0
    ce_weight = 0.1
    warmup_steps = 10

    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01)

    def lr_lambda(s):
        if s < warmup_steps:
            return float(s + 1) / float(warmup_steps)
        prog = float(s - warmup_steps) / float(max(1, steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    teacher_outs = [None] * n_layers
    student_outs = [None] * n_layers
    cap = {"mode": None}
    hs = []
    for i in range(n_layers):
        def _th(idx):
            def fn(_m, _in, out):
                if cap["mode"] == "teacher":
                    teacher_outs[idx] = out[0].detach()
            return fn
        def _sh(idx):
            def fn(_m, _in, out):
                if cap["mode"] == "student":
                    student_outs[idx] = out[0]
            return fn
        hs.append(orig_attns[i].register_forward_hook(_th(i)))
        hs.append(mla_attns[i].register_forward_hook(_sh(i)))

    t0 = time.perf_counter()
    n_train = train_chunks.shape[0]
    history = []
    for step in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        acc_kl, acc_mse, acc_ce = 0.0, 0.0, 0.0
        for micro in range(grad_accum):
            idx = ((step - 1) * grad_accum + micro) % n_train
            inp = train_chunks[idx : idx + 1].to("cuda")

            set_mode(False)
            model.eval()
            cap["mode"] = "teacher"
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                t_logits = model(inp, use_cache=False).logits[:, :-1, :]

            set_mode(True)
            model.train()
            cap["mode"] = "student"
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                s_logits = model(inp, use_cache=False).logits[:, :-1, :]
            cap["mode"] = None
            targets = inp[:, 1:]

            mse_loss = 0.0
            for l_idx in range(n_layers):
                sh = student_outs[l_idx].float()
                th = teacher_outs[l_idx].float()
                mse_loss = mse_loss + (sh - th).pow(2).mean() / th.pow(2).mean().clamp(min=1e-4)
                student_outs[l_idx] = None
                teacher_outs[l_idx] = None
            mse_loss = mse_loss / n_layers

            n_pos = s_logits.shape[1]
            kl_ce_loss, kl_sum, ce_sum = 0.0, 0.0, 0.0
            for st in range(0, n_pos, 128):
                ed = min(st + 128, n_pos)
                sf = s_logits[0, st:ed, :].float()
                tf = t_logits[0, st:ed, :].float()
                tg = targets[0, st:ed]
                w = (ed - st) / n_pos
                kls = F.kl_div(F.log_softmax(sf / temp, dim=-1), F.softmax(tf / temp, dim=-1), reduction="batchmean") * (temp * temp)
                ces = F.cross_entropy(sf, tg)
                kl_ce_loss = kl_ce_loss + w * (kls + ce_weight * ces)
                kl_sum += w * kls.item()
                ce_sum += w * ces.item()

            ((kl_ce_loss + mse_weight * mse_loss) / grad_accum).backward()
            acc_kl += kl_sum / grad_accum
            acc_mse += mse_loss.item() / grad_accum
            acc_ce += ce_sum / grad_accum
            del inp, t_logits, s_logits, targets, kl_ce_loss, mse_loss

        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        sched.step()

        if step % 20 == 0 or step == steps:
            cap["mode"] = None
            model.eval()
            model.gradient_checkpointing_disable()
            set_mode(True)
            ppl_now = eval_ppl(model, eval_chunks)
            row = {
                "step": step,
                "tokens_seen": step * grad_accum * 512,
                "kl": round(acc_kl, 4),
                "attn_nmse": round(acc_mse, 4),
                "ce": round(acc_ce, 4),
                "ppl": ppl_now,
                "ppl_delta": round(ppl_now - teacher_ppl, 3),
                "lr": round(sched.get_last_lr()[0], 6),
                "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                "elapsed_s": round(time.perf_counter() - t0, 1),
            }
            history.append(row)
            print("[step] " + json.dumps(row), flush=True)
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    for h in hs:
        h.remove()

    model.eval()
    model.gradient_checkpointing_disable()
    set_mode(True)
    for m in mla_attns:
        m.kv_a_proj.to(torch.bfloat16)
        m.kv_b_proj.to(torch.bfloat16)
    gc.collect()
    torch.cuda.empty_cache()

    niah_32k = eval_niah(model, tok, target_ctx=32768)
    niah_64k = eval_niah(model, tok, target_ctx=65536)
    print("[summary] " + json.dumps({
        "teacher_ppl": teacher_ppl,
        "ablation": ablation_rows,
        "distill": {
            "config": f"full36_r{rank}_rope{rdim}_{rsel}",
            "kv_compression_ratio": 4.0,
            "kv_128k_gib": 4.5,
            "ppl_before": ppl_before,
            "ppl_after": history[-1]["ppl"],
            "ppl_delta_after": history[-1]["ppl_delta"],
            "niah_32k_after": niah_32k,
            "niah_64k_after": niah_64k,
            "history": history,
        },
    }), flush=True)


if __name__ == "__main__":
    main()
