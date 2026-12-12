"""Reusable core utilities for scaled progressive-context GQA -> MLA distillation.

Components:
1. `chunked_lm_head_kl_ce`: Computes exact KL + CE gradients w.r.t. final hidden states
   in small token chunks (default 128), eliminating the full-sequence logits OOM wall
   during 4K-128K training while staying numerically identical to full-sequence loss.
2. `StreamingTokenPacker`: Zero-disk streaming corpus packer (FineWeb-Edu / WikiText-2 /
   local jsonl) with deterministic cursor tracking for checkpoint resume + optional
   synthetic long-context NIAH/VT retrieval mixing.
3. `save_checkpoint` / `load_checkpoint`: Atomic checkpoint/resume of MLA weights,
   LoRA adapters, optimizer, scheduler, stage progress, and corpus cursor.
4. `eval_wikitext_ppl`, `eval_ruler_suite`, `eval_mmlu_subset`: Unified gating metrics.
"""

from __future__ import annotations

import gc
import json
import math
import os
import random
from dataclasses import asdict, dataclass
from typing import Iterator, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

FILLER_SENTENCE = (
    "The grass is green. The sky is blue. The sun is yellow. "
    "Here we go. There and back again. "
)


class ReadOnlyPrefixCache:
    """Immutable view over a prefilled `DynamicCache` safe for gradient checkpointing.

    During `gradient_checkpointing` backward recomputation, `Qwen3MLAAttention.forward`
    calls `cache.update(new_k, new_v, layer_idx)` a second time. A mutable `DynamicCache`
    would append `new_k/new_v` twice and break causal mask shapes. This wrapper never
    mutates the cached prefix and always returns `cat([prefix, new], dim=2)`.
    """

    def __init__(self, base_cache) -> None:
        self._base = base_cache
        self._prefix_k = [layer.keys.detach() for layer in base_cache.layers]
        self._prefix_v = [layer.values.detach() for layer in base_cache.layers]
        self._prefix_len = int(self._prefix_k[0].shape[-2]) if self._prefix_k else 0
        self.layers = base_cache.layers

    def get_seq_length(self, layer_idx: int = 0) -> int:
        return self._prefix_len

    def get_query_offset(self, layer_idx: int = 0) -> int:
        return self._prefix_len

    def get_max_cache_shape(self, layer_idx: int = 0) -> Optional[int]:
        return None

    def get_mask_sizes(self, cache_position, layer_idx: int = 0) -> tuple[int, int]:
        q_len = int(cache_position) if isinstance(cache_position, int) else int(cache_position.shape[0])
        kv_length = self._prefix_len + q_len
        return kv_length, 0

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: Optional[dict] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        pk = self._prefix_k[layer_idx].to(device=key_states.device, dtype=key_states.dtype)
        pv = self._prefix_v[layer_idx].to(device=value_states.device, dtype=value_states.dtype)
        return torch.cat([pk, key_states], dim=2), torch.cat([pv, value_states], dim=2)

    def __getattr__(self, name: str):
        return getattr(self._base, name)

    def __len__(self) -> int:
        return len(self._prefix_k)


@dataclass
class StageConfig:
    """Configuration for one stage of progressive-context MLA distillation."""

    name: str
    seq_len: int
    steps: int
    grad_accum: int
    lr: float
    kl_weight: float = 1.0
    mse_weight: float = 1.0
    ce_weight: float = 0.1
    temp: float = 2.0
    # When prefix_len > 0, prefills [0:prefix_len] under no_grad into DynamicCache and
    # backprops only on the trailing window [prefix_len:seq_len] attending over the full cache.
    grad_window: int = 0  # 0 means full-sequence backprop over all seq_len tokens
    use_teacher_kl: bool = True
    niah_mix_prob: float = 0.0
    eval_every: int = 50
    save_every: int = 50

    @property
    def tokens_per_step(self) -> int:
        return self.seq_len * self.grad_accum

    @property
    def total_tokens(self) -> int:
        return self.tokens_per_step * self.steps


def chunked_lm_head_kl_ce(
    lm_head: nn.Module,
    student_hidden: torch.Tensor,
    teacher_hidden: Optional[torch.Tensor],
    targets: torch.Tensor,
    *,
    temp: float = 2.0,
    kl_weight: float = 1.0,
    ce_weight: float = 0.1,
    chunk_tokens: int = 128,
    loss_scale: float = 1.0,
) -> tuple[torch.Tensor, float, float]:
    """Compute exact dL/d(student_hidden) for shifted KL + CE without materializing full logits.

    Args:
        lm_head: Frozen output projection (`[hidden_size -> vocab_size]`).
        student_hidden: `[B, T, H]` hidden states BEFORE lm_head (positions 0..T-1 predicting targets).
        teacher_hidden: Optional `[B, T, H]` detached teacher hidden states aligned with `student_hidden`.
        targets: `[B, T]` target token IDs (`-100` ignored).
        loss_scale: Typically `1.0 / grad_accum`.
    Returns:
        (grad_student_hidden, mean_kl_float, mean_ce_float)
    """
    bsz, seq_len, _ = student_hidden.shape
    valid_total = int((targets != -100).sum().item())
    grad_hidden = torch.zeros_like(student_hidden)
    if valid_total == 0:
        return grad_hidden, 0.0, 0.0

    kl_acc = 0.0
    ce_acc = 0.0
    for st in range(0, seq_len, chunk_tokens):
        ed = min(st + chunk_tokens, seq_len)
        tgt_slice = targets[:, st:ed]
        valid = tgt_slice != -100
        n_valid = int(valid.sum().item())
        if n_valid == 0:
            continue

        weight = n_valid / valid_total
        s_slice = student_hidden[:, st:ed, :].detach().requires_grad_(True)
        s_logits = lm_head(s_slice).float()
        s_flat = s_logits[valid]
        tgt_flat = tgt_slice[valid]

        chunk_loss = torch.zeros((), device=student_hidden.device, dtype=torch.float32)
        if teacher_hidden is not None and kl_weight > 0.0:
            with torch.no_grad():
                t_logits = lm_head(teacher_hidden[:, st:ed, :]).float()
                t_probs = F.softmax(t_logits[valid] / temp, dim=-1)
            kl_c = F.kl_div(
                F.log_softmax(s_flat / temp, dim=-1),
                t_probs,
                reduction="batchmean",
            ) * (temp * temp)
            chunk_loss = chunk_loss + (kl_weight * weight) * kl_c
            kl_acc += weight * kl_c.item()
            del t_logits, t_probs

        if ce_weight > 0.0:
            ce_c = F.cross_entropy(s_flat, tgt_flat, reduction="mean")
            chunk_loss = chunk_loss + (ce_weight * weight) * ce_c
            ce_acc += weight * ce_c.item()

        (chunk_loss * loss_scale).backward()
        grad_hidden[:, st:ed, :] = s_slice.grad
        del s_slice, s_logits, s_flat, chunk_loss

    return grad_hidden, kl_acc, ce_acc


def build_synthetic_retrieval_sample(
    tok,
    seq_len: int,
    rng: random.Random,
    task: str = "auto",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate a synthetic long-context NIAH or 4-hop VT training sequence.

    Returns (input_ids [1, seq_len], labels [1, seq_len]) where only the question +
    answer span (plus a small trailing context) carries non--100 labels, directly
    supervising long-range retrieval through the compressed MLA latent cache.
    """
    if task == "auto":
        task = rng.choice(["niah", "vt"])
    code = str(rng.randint(100000, 999999))
    depth = rng.uniform(0.05, 0.85)
    if task == "niah":
        vault = rng.choice(["alpha-7", "beta-4", "gamma-9", "delta-2", "omega-5"])
        needle = f"The secret passkey for vault {vault} is {code}. Remember this number. "
        qa = f"\nQuestion: What is the secret passkey for vault {vault}? Answer with only the digits.\nAnswer: {code}"
    else:
        needle = f"VAR A1 = {code}. VAR B2 = A1. VAR C3 = B2. VAR D4 = C3. "
        qa = f"\nQuestion: What is the final integer value of VAR D4? Answer with only the digits.\nAnswer: {code}"

    n_ids = tok.encode(needle, add_special_tokens=False)
    qa_ids = tok.encode(qa, add_special_tokens=False)
    filler_ids = tok.encode(FILLER_SENTENCE, add_special_tokens=False)

    budget = max(16, seq_len - len(n_ids) - len(qa_ids))
    reps = budget // len(filler_ids) + 1
    hay = (filler_ids * reps)[:budget]
    ins = int(len(hay) * depth)
    full = (hay[:ins] + n_ids + hay[ins:] + qa_ids)[:seq_len]
    if len(full) < seq_len:
        eos = tok.eos_token_id if tok.eos_token_id is not None else 0
        full = full + [eos] * (seq_len - len(full))

    ids = torch.tensor(full, dtype=torch.long).unsqueeze(0)
    labels = ids.clone()
    # Focus supervision on the last 128 tokens (question + answer) + 10% prefix continuation
    qa_start = max(0, len(full) - len(qa_ids) - 16)
    labels[:, :qa_start] = -100
    return ids, labels


class StreamingTokenPacker:
    """Packs streaming documents into fixed `seq_len` tensors with resumable cursor."""

    def __init__(
        self,
        tok,
        source: str = "fineweb_edu",
        local_jsonl: Optional[str] = None,
        seed: int = 2026,
        skip_docs: int = 0,
        mmlu_mix_prob: float = 0.0,
    ) -> None:
        self.tok = tok
        self.source = source
        self.local_jsonl = local_jsonl
        self.seed = seed
        self.mmlu_mix_prob = float(mmlu_mix_prob)
        self._mix_rng = random.Random(seed + 997)
        self._mmlu_iter: Optional[Iterator[str]] = None
        self.docs_consumed = 0
        self.eos_id = tok.eos_token_id if tok.eos_token_id is not None else 0
        self._buf: list[int] = []
        self._iter: Optional[Iterator[str]] = None
        self._reset_iter(skip_docs=skip_docs)

    def _raw_text_iter(self) -> Iterator[str]:
        if self.source == "local_jsonl" and self.local_jsonl:
            while True:
                with open(self.local_jsonl, "r", encoding="utf-8") as f:
                    for line in f:
                        row = json.loads(line)
                        txt = row.get("text", "")
                        if len(txt.strip()) > 40:
                            yield txt
        elif self.source == "fineweb_edu":
            from datasets import load_dataset

            while True:
                ds = load_dataset(
                    "HuggingFaceFW/fineweb-edu",
                    name="sample-10BT",
                    split="train",
                    streaming=True,
                )
                for row in ds:
                    txt = row.get("text", "")
                    if len(txt.strip()) > 80:
                        yield txt
        elif self.source == "wikitext":
            from datasets import load_dataset

            ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
            texts = [x for x in ds["text"] if len(x.strip()) > 40]
            while True:
                for txt in texts:
                    yield txt
        elif self.source == "synthetic":
            rng = random.Random(self.seed)
            vocab_hi = max(64, getattr(self.tok, "vocab_size", 512) - 1)
            while True:
                # Deterministic pseudo-text for zero-network CPU smoke tests
                yield " ".join(f"tok{rng.randint(0, vocab_hi)}" for _ in range(128))
        else:
            raise ValueError(f"Unknown dataset source: {self.source}")

    def _raw_mmlu_aux_iter(self) -> Iterator[str]:
        from datasets import load_dataset

        letters = ["A", "B", "C", "D"]
        ds = load_dataset("cais/mmlu", "all", split="auxiliary_train")
        idxs = list(range(len(ds)))
        rng = random.Random(self.seed + 131)
        while True:
            rng.shuffle(idxs)
            for idx in idxs:
                row = ds[idx]
                ch = row["choices"]
                ans = letters[int(row["answer"])]
                yield (
                    f"Question: {row['question']}\n"
                    f"A. {ch[0]}\nB. {ch[1]}\nC. {ch[2]}\nD. {ch[3]}\n"
                    f"Answer: {ans}"
                )

    def _reset_iter(self, skip_docs: int = 0) -> None:
        self._iter = self._raw_text_iter()
        self.docs_consumed = 0
        for _ in range(skip_docs):
            next(self._iter)
            self.docs_consumed += 1

    def next_sequence(self, seq_len: int) -> torch.Tensor:
        while len(self._buf) < seq_len:
            if self.mmlu_mix_prob > 0.0 and self.source != "synthetic" and self._mix_rng.random() < self.mmlu_mix_prob:
                if self._mmlu_iter is None:
                    self._mmlu_iter = self._raw_mmlu_aux_iter()
                txt = next(self._mmlu_iter)
            else:
                txt = next(self._iter)
                self.docs_consumed += 1
            ids = self.tok.encode(txt, add_special_tokens=False)
            if ids:
                self._buf.extend(ids)
                self._buf.append(self.eos_id)
        seq = self._buf[:seq_len]
        del self._buf[:seq_len]
        return torch.tensor(seq, dtype=torch.long).unsqueeze(0)

    def next_batch(self, batch_size: int, seq_len: int) -> torch.Tensor:
        if batch_size <= 1:
            return self.next_sequence(seq_len)
        return torch.cat([self.next_sequence(seq_len) for _ in range(batch_size)], dim=0)


def extract_mla_state(mla_attns: list, mlp_modules: Optional[list] = None) -> dict:
    """Serialize compact MLA weights + optional Attention/MLP LoRA adapters (supports partial-layer hybrid)."""
    layers = {}
    for i, m in enumerate(mla_attns):
        entry = {}
        if m is not None and hasattr(m, "kv_a_proj"):
            entry.update({
                "kv_a_proj": m.kv_a_proj.weight.detach().cpu(),
                "kv_b_proj": m.kv_b_proj.weight.detach().cpu(),
                "rope_idx": m.rope_idx.detach().cpu(),
                "nope_idx": m.nope_idx.detach().cpu(),
                "v_out_scale": m.v_out_scale.detach().cpu(),
            })
            if hasattr(m.q_proj, "lora_a"):
                entry["q_lora_a"] = m.q_proj.lora_a.detach().cpu()
                entry["q_lora_b"] = m.q_proj.lora_b.detach().cpu()
            if hasattr(m.o_proj, "lora_a"):
                entry["o_lora_a"] = m.o_proj.lora_a.detach().cpu()
                entry["o_lora_b"] = m.o_proj.lora_b.detach().cpu()
        if mlp_modules is not None:
            mlp = mlp_modules[i]
            for proj_name in ("gate_proj", "up_proj", "down_proj"):
                proj = getattr(mlp, proj_name, None)
                if hasattr(proj, "lora_a"):
                    entry[f"mlp_{proj_name}_lora_a"] = proj.lora_a.detach().cpu()
                    entry[f"mlp_{proj_name}_lora_b"] = proj.lora_b.detach().cpu()
        if entry:
            layers[f"layer_{i}"] = entry
    return layers


def load_mla_state(mla_attns: list, layers: dict, mlp_modules: Optional[list] = None) -> None:
    """Restore MLA weights + optional Attention/MLP LoRA adapters in place (supports partial-layer hybrid)."""
    with torch.no_grad():
        for i, m in enumerate(mla_attns):
            sd = layers.get(f"layer_{i}")
            if sd is None:
                continue
            if m is not None and "kv_a_proj" in sd:
                m.kv_a_proj.weight.copy_(sd["kv_a_proj"].to(m.kv_a_proj.weight.device, m.kv_a_proj.weight.dtype))
                m.kv_b_proj.weight.copy_(sd["kv_b_proj"].to(m.kv_b_proj.weight.device, m.kv_b_proj.weight.dtype))
                m.rope_idx.copy_(sd["rope_idx"].to(m.rope_idx.device))
                m.nope_idx.copy_(sd["nope_idx"].to(m.nope_idx.device))
                if "v_out_scale" in sd:
                    m.v_out_scale.copy_(sd["v_out_scale"].to(m.v_out_scale.device, m.v_out_scale.dtype))
                else:
                    m.v_out_scale.fill_(1.0)
                if "q_lora_a" in sd and hasattr(m.q_proj, "lora_a"):
                    m.q_proj.lora_a.copy_(sd["q_lora_a"].to(m.q_proj.lora_a.device, m.q_proj.lora_a.dtype))
                    m.q_proj.lora_b.copy_(sd["q_lora_b"].to(m.q_proj.lora_b.device, m.q_proj.lora_b.dtype))
                if "o_lora_a" in sd and hasattr(m.o_proj, "lora_a"):
                    m.o_proj.lora_a.copy_(sd["o_lora_a"].to(m.o_proj.lora_a.device, m.o_proj.lora_a.dtype))
                    m.o_proj.lora_b.copy_(sd["o_lora_b"].to(m.o_proj.lora_b.device, m.o_proj.lora_b.dtype))
            if mlp_modules is not None:
                mlp = mlp_modules[i]
                for proj_name in ("gate_proj", "up_proj", "down_proj"):
                    ak = f"mlp_{proj_name}_lora_a"
                    bk = f"mlp_{proj_name}_lora_b"
                    proj = getattr(mlp, proj_name, None)
                    if ak in sd and hasattr(proj, "lora_a"):
                        proj.lora_a.copy_(sd[ak].to(proj.lora_a.device, proj.lora_a.dtype))
                        proj.lora_b.copy_(sd[bk].to(proj.lora_b.device, proj.lora_b.dtype))


def save_checkpoint(
    path: str,
    mla_attns: list,
    meta: dict,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler=None,
    weights_only_path: Optional[str] = None,
    mlp_modules: Optional[list] = None,
) -> None:
    """Atomic save of full resumable checkpoint (and optional compact inference weights)."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    layers = extract_mla_state(mla_attns, mlp_modules=mlp_modules)
    payload = {"meta": meta, "layers": layers}
    if optimizer is not None:
        payload["optimizer"] = optimizer.state_dict()
    if scheduler is not None:
        payload["scheduler"] = scheduler.state_dict()

    tmp = path + ".tmp"
    torch.save(payload, tmp)
    os.replace(tmp, path)

    if weights_only_path is not None:
        os.makedirs(os.path.dirname(weights_only_path) or ".", exist_ok=True)
        bf16_layers = {
            k: {
                wk: (wv.to(torch.bfloat16) if (wv.is_floating_point() and wk != "v_out_scale") else wv)
                for wk, wv in v.items()
            }
            for k, v in layers.items()
        }
        tmp_w = weights_only_path + ".tmp"
        torch.save({"meta": meta, "layers": bf16_layers}, tmp_w)
        os.replace(tmp_w, weights_only_path)


def load_checkpoint(
    path: str,
    mla_attns: list,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler=None,
    mlp_modules: Optional[list] = None,
) -> dict:
    """Load resumable checkpoint; returns saved `meta` dict."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    load_mla_state(mla_attns, ckpt["layers"], mlp_modules=mlp_modules)
    if optimizer is not None and "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])
    if scheduler is not None and "scheduler" in ckpt:
        scheduler.load_state_dict(ckpt["scheduler"])
    return ckpt.get("meta", {})


def eval_wikitext_ppl(model, eval_chunks: torch.Tensor, device: str = "cuda") -> float:
    """Compute held-out perplexity under bf16 autocast (when on CUDA)."""
    total_nll, total_toks = 0.0, 0
    ctx_mgr = torch.amp.autocast("cuda", dtype=torch.bfloat16) if device == "cuda" else torch.no_grad()
    with torch.no_grad(), ctx_mgr:
        for i in range(eval_chunks.shape[0]):
            inp = eval_chunks[i : i + 1].to(device)
            logits = model(inp, use_cache=False).logits[:, :-1, :].float()
            targets = inp[:, 1:]
            total_nll += F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="sum"
            ).item()
            total_toks += targets.numel()
            del inp, logits
    return round(math.exp(total_nll / max(1, total_toks)), 3)


def eval_ruler_suite(
    model,
    tok,
    contexts: tuple[int, ...] = (32768,),
    depths: tuple[float, ...] = (0.1, 0.5, 0.9),
    tasks: tuple[str, ...] = ("niah", "vt"),
    chunk_size: int = 8192,
    device: str = "cuda",
) -> list[dict]:
    """Evaluate S-NIAH and 4-hop VT with chunked prefill + absorbed MLA decode."""
    from transformers.cache_utils import DynamicCache

    rng = random.Random(2026)
    filler_ids = tok.encode(FILLER_SENTENCE, add_special_tokens=False)
    rows = []
    ctx_mgr = torch.amp.autocast("cuda", dtype=torch.bfloat16) if device == "cuda" else torch.no_grad()
    with torch.no_grad(), ctx_mgr:
        for target_ctx in contexts:
            for task in tasks:
                hits = 0
                details = []
                for d in depths:
                    code = str(rng.randint(100000, 999999))
                    if task == "niah":
                        needle = f"The secret passkey for vault alpha-7 is {code}. Remember this number. "
                        question = "\nQuestion: What is the secret passkey for vault alpha-7? Answer with only the digits.\nAnswer:"
                    else:
                        needle = f"VAR A1 = {code}. VAR B2 = A1. VAR C3 = B2. VAR D4 = C3. "
                        question = "\nQuestion: What is the final integer value of VAR D4? Answer with only the digits.\nAnswer:"

                    q_ids = tok.encode(question, add_special_tokens=False)
                    n_ids = tok.encode(needle, add_special_tokens=False)
                    budget = max(16, target_ctx - len(q_ids) - len(n_ids) - 16)
                    hay = filler_ids * max(1, budget // len(filler_ids))
                    ins = int(len(hay) * d)
                    prompt = tok.decode((hay[:ins] + n_ids + hay[ins:] + q_ids)[: target_ctx - 16])

                    ids = tok(prompt, return_tensors="pt").input_ids.to(device)
                    seq_len = ids.shape[1]
                    cache = DynamicCache(config=model.config)
                    pos = 0
                    while pos < seq_len:
                        ch = ids[:, pos : pos + chunk_size]
                        cpos = torch.arange(pos, pos + ch.shape[1], device=device)
                        out = model(ch, past_key_values=cache, use_cache=True, cache_position=cpos, logits_to_keep=1)
                        nxt = out.logits[:, -1:, :].argmax(dim=-1)
                        pos += ch.shape[1]
                        del ch, out

                    gen = [nxt.item()]
                    for _ in range(11):
                        o = model(
                            nxt,
                            past_key_values=cache,
                            use_cache=True,
                            cache_position=torch.tensor([pos], device=device),
                            logits_to_keep=1,
                        )
                        nxt = o.logits[:, -1:, :].argmax(dim=-1)
                        gen.append(nxt.item())
                        pos += 1
                        if gen[-1] == tok.eos_token_id:
                            break
                    pred = tok.decode(gen, skip_special_tokens=True).strip()
                    ok = code in pred
                    hits += int(ok)
                    details.append({"depth": d, "expected": code, "pred": pred[:24], "correct": ok})
                    del ids, cache, nxt
                    if device == "cuda":
                        gc.collect()
                        torch.cuda.empty_cache()

                rows.append({
                    "ctx": target_ctx,
                    "task": task,
                    "acc": round(hits / len(depths), 3),
                    "hits": hits,
                    "total": len(depths),
                    "details": details,
                })
    return rows


def eval_mmlu_subset(
    model,
    tok,
    max_questions: int = 200,
    device: str = "cuda",
) -> dict:
    """Fast 0-shot MMLU accuracy via single-forward A/B/C/D logit scoring (`cais/mmlu`)."""
    from datasets import load_dataset

    ds = load_dataset("cais/mmlu", "all", split="test")
    total_n = len(ds)
    stride = max(1, total_n // max_questions)
    indices = list(range(0, total_n, stride))[:max_questions]

    choice_letters = ["A", "B", "C", "D"]
    choice_ids = [tok.encode(" " + c, add_special_tokens=False)[-1] for c in choice_letters]

    correct = 0
    ctx_mgr = torch.amp.autocast("cuda", dtype=torch.bfloat16) if device == "cuda" else torch.no_grad()
    with torch.no_grad(), ctx_mgr:
        for idx in indices:
            row = ds[idx]
            choices = row["choices"]
            prompt = (
                f"Question: {row['question']}\n"
                f"A. {choices[0]}\n"
                f"B. {choices[1]}\n"
                f"C. {choices[2]}\n"
                f"D. {choices[3]}\n"
                "Answer:"
            )
            ids = tok(prompt, return_tensors="pt").input_ids.to(device)
            logits = model(ids, use_cache=False, logits_to_keep=1).logits[0, -1, :]
            scores = [logits[cid].item() for cid in choice_ids]
            pred = int(max(range(4), key=lambda k: scores[k]))
            correct += int(pred == int(row["answer"]))
            del ids, logits

    return {
        "n_questions": len(indices),
        "acc_pct": round(100.0 * correct / max(1, len(indices)), 2),
        "correct": correct,
    }


def stage_configs_to_dicts(stages: list[StageConfig]) -> list[dict]:
    return [asdict(s) for s in stages]
