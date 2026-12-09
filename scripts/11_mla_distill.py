"""W5+ (Week 5-8): Single-backbone weight-shared KL + Layerwise-MSE distillation for Qwen3-8B GQA -> MLA.

Because Qwen3MLAAttention freezes and shares 100% of the 4-bit backbone (embeddings,
MLPs, LayerNorms, q_proj, q_norm, o_proj, lm_head), we compute exact online teacher
logits AND per-layer attention outputs by toggling `self_attn` between `orig_attns`
(no_grad) and `mla_attns` (grad) on ONE 6 GiB model (~9 GiB peak VRAM on L4).

Key engineering choices:
- FP32 master weights for trainable MLA projections + q_lora under bf16 autocast
  (prevents bf16 AdamW step underflow/instability).
- Joint loss: per-layer Attention-Output MSE (direct local gradient for all 36 layers)
  + chunked Global Logit KL divergence (T=2.0) + small CE stabilizer (0.1).
- Linear warmup (10% steps) + cosine LR decay.
- Compact checkpoint save/resume + before/after WikiText-2 PPL & 32K RULER NIAH eval.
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


def eval_niah_32k(model, tok, depths=(0.1, 0.5, 0.9), target_ctx: int = 32768, chunk_size: int = 8192) -> dict:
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
            model(calib_chunks[b : b + 1].to("cuda"), use_cache=False, logits_to_keep=1)
    for h in hooks:
        h.remove()
    return {i: torch.cat(v, dim=0) for i, v in layer_inputs.items()}


def make_q_lora(base_linear, r: int, alpha: float = 32.0):
    import torch
    import torch.nn as nn

    class LoRAWrapper(nn.Module):
        def __init__(self, base, rank, scale):
            super().__init__()
            self.base = base
            in_f = base.in_features
            out_f = base.out_features
            # FP32 master weights for stable AdamW updates
            self.lora_a = nn.Parameter(torch.empty(rank, in_f, device="cuda", dtype=torch.float32))
            self.lora_b = nn.Parameter(torch.zeros(out_f, rank, device="cuda", dtype=torch.float32))
            nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
            self.scale = scale

        def forward(self, x):
            base_out = self.base(x)
            lora_out = (x @ self.lora_a.to(x.dtype).T @ self.lora_b.to(x.dtype).T) * self.scale
            return base_out + lora_out

    return LoRAWrapper(base_linear, r, alpha / r)


def save_mla_checkpoint(path: str, mla_attns: list, meta: dict):
    import torch

    state = {}
    for i, m in enumerate(mla_attns):
        entry = {
            "kv_a_proj": m.kv_a_proj.weight.detach().to("cpu", dtype=torch.bfloat16),
            "kv_b_proj": m.kv_b_proj.weight.detach().to("cpu", dtype=torch.bfloat16),
            "rope_idx": m.rope_idx.detach().cpu(),
            "nope_idx": m.nope_idx.detach().cpu(),
        }
        if hasattr(m.q_proj, "lora_a"):
            entry["q_lora_a"] = m.q_proj.lora_a.detach().to("cpu", dtype=torch.bfloat16)
            entry["q_lora_b"] = m.q_proj.lora_b.detach().to("cpu", dtype=torch.bfloat16)
        state[f"layer_{i}"] = entry
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save({"meta": meta, "layers": state}, path)


def main():
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from mla.qwen3_mla import Qwen3MLAAttention

    kv_lora_rank = int(os.environ.get("MLA_RANK", "256"))
    rope_dim = int(os.environ.get("MLA_ROPE", "16"))
    shared_k_pe = os.environ.get("MLA_SHARED", "0") == "1"
    q_lora_r = int(os.environ.get("MLA_QLORA_R", "16"))
    steps = int(os.environ.get("MLA_STEPS", "120"))
    seq_len = int(os.environ.get("MLA_SEQ_LEN", "512"))
    grad_accum = int(os.environ.get("MLA_GRAD_ACCUM", "4"))
    rope_select = os.environ.get("MLA_ROPE_SELECT", "freq_weighted")
    lr = float(os.environ.get("MLA_LR", "8e-5"))
    temp = float(os.environ.get("MLA_TEMP", "2.0"))
    mse_weight = float(os.environ.get("MLA_MSE_WEIGHT", "2.0"))
    ce_weight = float(os.environ.get("MLA_CE_WEIGHT", "0.1"))
    ckpt_path = os.environ.get("MLA_CKPT", "/content/mla_distill_ckpt.pt")

    cfg_tag = f"r{kv_lora_rank}_rope{rope_dim}_{'shared' if shared_k_pe else 'perhead'}_qlora{q_lora_r}"
    print(f"[config] {cfg_tag} steps={steps} seq_len={seq_len} grad_accum={grad_accum} lr={lr} mse_w={mse_weight}", flush=True)

    tok = AutoTokenizer.from_pretrained(MODEL)
    calib_chunks = make_wikitext_stream(tok, "train", seq_len=512, max_chunks=8)
    train_chunks = make_wikitext_stream(tok, "train", seq_len=seq_len, max_chunks=512)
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
    print(f"[teacher] wikitext2_test_ppl={teacher_ppl}", flush=True)

    layer_inputs = collect_calib_inputs(model, calib_chunks)
    mla_attns = []
    trainable = []
    for i, orig in enumerate(orig_attns):
        x_c = layer_inputs[i].to("cuda", dtype=torch.bfloat16)
        mla, _ = Qwen3MLAAttention.from_qwen3_attention(
            orig,
            calib_x=x_c,
            kv_lora_rank=kv_lora_rank,
            qk_rope_head_dim=rope_dim,
            shared_k_pe=shared_k_pe,
            ridge_lambda=1e-3,
            absorbed_decode=True,
            compute_dtype=torch.float32,  # FP32 master weights!
            rope_select=rope_select,
        )
        mla.kv_a_proj.weight.requires_grad_(True)
        mla.kv_b_proj.weight.requires_grad_(True)
        trainable.extend([mla.kv_a_proj.weight, mla.kv_b_proj.weight])
        if q_lora_r > 0:
            mla.q_proj = make_q_lora(orig.q_proj, r=q_lora_r)
            trainable.extend([mla.q_proj.lora_a, mla.q_proj.lora_b])
        mla_attns.append(mla)
        del x_c
    del layer_inputs
    gc.collect()
    torch.cuda.empty_cache()

    def set_mode(use_mla: bool):
        src = mla_attns if use_mla else orig_attns
        for i, m in enumerate(src):
            model.model.layers[i].self_attn = m

    set_mode(True)
    ppl_before = eval_ppl(model, eval_chunks)
    print(f"[before_distill] ppl={ppl_before} (delta=+{ppl_before - teacher_ppl:.3f})", flush=True)

    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    n_trainable = sum(p.numel() for p in trainable)
    print(f"[train] trainable_params={n_trainable/1e6:.2f}M (fp32 master) total_tokens={steps * grad_accum * seq_len}", flush=True)

    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01)
    warmup_steps = max(5, steps // 10)

    def lr_lambda(cur_step):
        if cur_step < warmup_steps:
            return float(cur_step + 1) / float(warmup_steps)
        prog = float(cur_step - warmup_steps) / float(max(1, steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    t0 = time.perf_counter()
    n_train = train_chunks.shape[0]
    history = []

    # Attach lightweight output-capture hooks for per-layer attention MSE
    teacher_outs = [None] * n_layers
    student_outs = [None] * n_layers
    capture_state = {"mode": None}

    def attach_hooks():
        hs = []
        for i in range(n_layers):
            def _t_hook(idx):
                def fn(_m, _inp, out):
                    if capture_state["mode"] == "teacher":
                        teacher_outs[idx] = out[0].detach()
                return fn
            def _s_hook(idx):
                def fn(_m, _inp, out):
                    if capture_state["mode"] == "student":
                        student_outs[idx] = out[0]
                return fn
            hs.append(orig_attns[i].register_forward_hook(_t_hook(i)))
            hs.append(mla_attns[i].register_forward_hook(_s_hook(i)))
        return hs

    hook_handles = attach_hooks()

    for step in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        acc_kl, acc_mse, acc_ce = 0.0, 0.0, 0.0
        for micro in range(grad_accum):
            idx = ((step - 1) * grad_accum + micro) % n_train
            inp = train_chunks[idx : idx + 1].to("cuda")

            # 1. Exact teacher logits + per-layer attn outputs (no grad)
            set_mode(False)
            model.eval()
            capture_state["mode"] = "teacher"
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                t_logits = model(inp, use_cache=False).logits[:, :-1, :]

            # 2. Student forward with autocast + grad checkpointing
            set_mode(True)
            model.train()
            capture_state["mode"] = "student"
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                s_logits = model(inp, use_cache=False).logits[:, :-1, :]
            capture_state["mode"] = None
            targets = inp[:, 1:]

            # Per-layer normalized attention-output MSE loss (direct supervision on all 36 layers)
            mse_loss = 0.0
            for l_idx in range(n_layers):
                s_h = student_outs[l_idx].float()
                t_h = teacher_outs[l_idx].float()
                denom = t_h.pow(2).mean().clamp(min=1e-4)
                mse_loss = mse_loss + (s_h - t_h).pow(2).mean() / denom
                student_outs[l_idx] = None
                teacher_outs[l_idx] = None
            mse_loss = mse_loss / n_layers

            # Chunked KL + CE over sequence length (128 tokens per slice)
            n_pos = s_logits.shape[1]
            slice_sz = 128
            kl_ce_loss = 0.0
            kl_sum, ce_sum = 0.0, 0.0
            for st in range(0, n_pos, slice_sz):
                ed = min(st + slice_sz, n_pos)
                sf = s_logits[0, st:ed, :].float()
                tf = t_logits[0, st:ed, :].float()
                tg = targets[0, st:ed]
                w = (ed - st) / n_pos
                kl_s = F.kl_div(
                    F.log_softmax(sf / temp, dim=-1),
                    F.softmax(tf / temp, dim=-1),
                    reduction="batchmean",
                ) * (temp * temp)
                ce_s = F.cross_entropy(sf, tg)
                kl_ce_loss = kl_ce_loss + w * (kl_s + ce_weight * ce_s)
                kl_sum += w * kl_s.item()
                ce_sum += w * ce_s.item()

            total_loss = (kl_ce_loss + mse_weight * mse_loss) / grad_accum
            total_loss.backward()
            acc_kl += kl_sum / grad_accum
            acc_mse += mse_loss.item() / grad_accum
            acc_ce += ce_sum / grad_accum
            del inp, t_logits, s_logits, targets, kl_ce_loss, mse_loss, total_loss

        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        sched.step()

        if step % 20 == 0 or step == steps:
            capture_state["mode"] = None
            model.eval()
            model.gradient_checkpointing_disable()
            set_mode(True)
            ppl_now = eval_ppl(model, eval_chunks)
            peak_gib = round(torch.cuda.max_memory_allocated() / 2**30, 2)
            row = {
                "step": step,
                "tokens_seen": step * grad_accum * seq_len,
                "kl": round(acc_kl, 4),
                "attn_nmse": round(acc_mse, 4),
                "ce": round(acc_ce, 4),
                "ppl": ppl_now,
                "ppl_delta": round(ppl_now - teacher_ppl, 3),
                "lr": round(sched.get_last_lr()[0], 6),
                "peak_gib": peak_gib,
                "elapsed_s": round(time.perf_counter() - t0, 1),
            }
            history.append(row)
            print("[step] " + json.dumps(row), flush=True)
            save_mla_checkpoint(ckpt_path, mla_attns, row)
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    for h in hook_handles:
        h.remove()

    # Final evaluation on WikiText-2 PPL + 32K RULER NIAH (cast MLA weights to bf16 for fast inference)
    model.eval()
    model.gradient_checkpointing_disable()
    set_mode(True)
    for m in mla_attns:
        m.kv_a_proj.to(torch.bfloat16)
        m.kv_b_proj.to(torch.bfloat16)
        if hasattr(m.q_proj, "lora_a"):
            m.q_proj.lora_a.data = m.q_proj.lora_a.data.to(torch.bfloat16)
            m.q_proj.lora_b.data = m.q_proj.lora_b.data.to(torch.bfloat16)
    gc.collect()
    torch.cuda.empty_cache()

    niah_after = eval_niah_32k(model, tok)
    summary = {
        "config": cfg_tag,
        "kv_lora_rank": kv_lora_rank,
        "rope_dim": rope_dim,
        "shared_k_pe": shared_k_pe,
        "q_lora_r": q_lora_r,
        "trainable_params_m": round(n_trainable / 1e6, 2),
        "teacher_ppl": teacher_ppl,
        "ppl_before": ppl_before,
        "ppl_after": history[-1]["ppl"],
        "ppl_delta_after": history[-1]["ppl_delta"],
        "niah_32k_after": niah_after,
        "peak_train_gib": max(r["peak_gib"] for r in history),
        "elapsed_s": history[-1]["elapsed_s"],
        "history": history,
    }
    print("[summary] " + json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
