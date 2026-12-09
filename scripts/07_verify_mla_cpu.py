"""W4+ Week 1-2: CPU numerical parity & integration verification for MLA.

Tests:
1. MLAAttention vs DeepseekV2Attention (q_lora_rank=None and 64):
   - Prefill parity (< 1e-4)
   - Incremental decode parity with expanded KV (< 1e-4)
   - Incremental decode parity with exact matrix-absorbed decode (< 1e-4)
2. Qwen3MLAAttention drop-in inside Qwen3ForCausalLM:
   - Activation-Aware RRR conversion from Qwen3Attention (both shared_k_pe=True and False)
   - Chunked prefill + DynamicCache + logits_to_keep=1 end-to-end
   - Absorbed decode vs expanded decode exact numerical parity (< 1e-4)
"""

import json
import sys
from pathlib import Path

import torch
from transformers.cache_utils import DynamicCache
from transformers.models.deepseek_v2.configuration_deepseek_v2 import DeepseekV2Config
from transformers.models.deepseek_v2.modeling_deepseek_v2 import (
    DeepseekV2Attention,
    DeepseekV2RotaryEmbedding,
)
from transformers.models.qwen3.configuration_qwen3 import Qwen3Config
from transformers.models.qwen3.modeling_qwen3 import Qwen3ForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mla import MLAAttention, Qwen3MLAAttention


def make_causal_mask(seq_len: int, past_len: int = 0, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    total_len = past_len + seq_len
    mask = torch.full((seq_len, total_len), torch.finfo(dtype).min, dtype=dtype)
    cond = torch.arange(total_len)[None, :] <= (past_len + torch.arange(seq_len)[:, None])
    mask.masked_fill_(cond, 0.0)
    return mask.unsqueeze(0).unsqueeze(0)


def verify_deepseek_parity(q_lora_rank: int | None) -> dict:
    torch.manual_seed(42)
    cfg = DeepseekV2Config(
        hidden_size=256,
        num_attention_heads=8,
        num_key_value_heads=8,
        kv_lora_rank=64,
        q_lora_rank=q_lora_rank,
        qk_nope_head_dim=32,
        qk_rope_head_dim=16,
        v_head_dim=32,
        max_position_embeddings=512,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
        attention_bias=False,
        attention_dropout=0.0,
    )
    cfg._attn_implementation = "eager"

    ref = DeepseekV2Attention(cfg, layer_idx=0).eval()
    rotary = DeepseekV2RotaryEmbedding(cfg)

    mla = MLAAttention(
        hidden_size=cfg.hidden_size,
        num_heads=cfg.num_attention_heads,
        kv_lora_rank=cfg.kv_lora_rank,
        qk_nope_head_dim=cfg.qk_nope_head_dim,
        qk_rope_head_dim=cfg.qk_rope_head_dim,
        v_head_dim=cfg.v_head_dim,
        q_lora_rank=cfg.q_lora_rank,
        attention_bias=cfg.attention_bias,
        attention_dropout=cfg.attention_dropout,
        layer_idx=0,
        scaling=ref.scaling,
    ).eval()
    mla.load_state_dict(ref.state_dict(), strict=True)

    batch, seq_len = 2, 16
    x = torch.randn(batch, seq_len, cfg.hidden_size)
    pos_ids = torch.arange(seq_len).unsqueeze(0).expand(batch, -1)
    freqs_cis = rotary(x, pos_ids)
    mask = make_causal_mask(seq_len)

    with torch.no_grad():
        ref_out, _ = ref(x, attention_mask=mask, position_embeddings=freqs_cis)
        mla_out, _ = mla(x, attention_mask=mask, position_embeddings=freqs_cis, absorbed_decode=False)

    prefill_diff = (ref_out - mla_out).abs().max().item()
    assert prefill_diff < 1e-4, f"Prefill diff too large: {prefill_diff}"

    # Incremental decode: compare reference vs expanded MLA vs absorbed MLA
    ref_cache = DynamicCache(config=cfg)
    exp_cache = DynamicCache(config=cfg)
    abs_cache = DynamicCache(config=cfg)
    with torch.no_grad():
        ref(x, attention_mask=mask, past_key_values=ref_cache, position_embeddings=freqs_cis)
        mla(x, attention_mask=mask, past_key_values=exp_cache, position_embeddings=freqs_cis, absorbed_decode=False)
        mla(x, attention_mask=mask, past_key_values=abs_cache, position_embeddings=freqs_cis, absorbed_decode=True)

        exp_diffs, abs_diffs = [], []
        for step in range(4):
            nxt = torch.randn(batch, 1, cfg.hidden_size)
            nxt_pos = torch.full((batch, 1), seq_len + step)
            nxt_freqs = rotary(nxt, nxt_pos)
            nxt_mask = make_causal_mask(1, past_len=seq_len + step)
            r_step, _ = ref(nxt, attention_mask=nxt_mask, past_key_values=ref_cache, position_embeddings=nxt_freqs)
            e_step, _ = mla(nxt, attention_mask=nxt_mask, past_key_values=exp_cache, position_embeddings=nxt_freqs, absorbed_decode=False)
            a_step, _ = mla(nxt, attention_mask=nxt_mask, past_key_values=abs_cache, position_embeddings=nxt_freqs, absorbed_decode=True)
            exp_diffs.append((r_step - e_step).abs().max().item())
            abs_diffs.append((r_step - a_step).abs().max().item())

    max_exp = max(exp_diffs)
    max_abs = max(abs_diffs)
    assert max_exp < 1e-4, f"Expanded decode diff too large: {max_exp}"
    assert max_abs < 1e-4, f"Absorbed decode diff too large: {max_abs}"

    cached_k_nope, cached_k_pe = abs_cache.layers[0].keys, abs_cache.layers[0].values
    assert cached_k_nope.shape == (batch, 1, seq_len + 4, cfg.kv_lora_rank)
    assert cached_k_pe.shape == (batch, 1, seq_len + 4, cfg.qk_rope_head_dim)

    return {
        "test": "deepseek_v2_parity",
        "q_lora_rank": q_lora_rank,
        "prefill_max_abs_diff": prefill_diff,
        "expanded_decode_max_abs_diff": max_exp,
        "absorbed_decode_max_abs_diff": max_abs,
        "cached_latent_shapes": [list(cached_k_nope.shape), list(cached_k_pe.shape)],
        "passed": True,
    }


def verify_qwen3_mla_dropin(shared_k_pe: bool) -> dict:
    torch.manual_seed(7)
    cfg = Qwen3Config(
        vocab_size=512,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=2,
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=64,
        max_position_embeddings=512,
    )
    cfg._attn_implementation = "sdpa"
    model = Qwen3ForCausalLM(cfg).eval()

    # Collect per-layer calibration inputs on random tokens
    calib_ids = torch.randint(0, cfg.vocab_size, (4, 64))
    layer_inputs = {i: [] for i in range(cfg.num_hidden_layers)}
    hooks = []
    for i, layer in enumerate(model.model.layers):
        def _hook(idx):
            def fn(_mod, args, kwargs):
                x = args[0] if args else kwargs["hidden_states"]
                layer_inputs[idx].append(x.detach().reshape(-1, cfg.hidden_size))
            return fn
        hooks.append(layer.self_attn.register_forward_pre_hook(_hook(i), with_kwargs=True))

    with torch.no_grad():
        model(calib_ids, use_cache=False, logits_to_keep=1)
    for h in hooks:
        h.remove()

    # Convert all layers to Qwen3MLAAttention via Activation-Aware RRR
    conv_stats = []
    for i, layer in enumerate(model.model.layers):
        x_calib = torch.cat(layer_inputs[i], dim=0)
        mla, stats = Qwen3MLAAttention.from_qwen3_attention(
            layer.self_attn,
            calib_x=x_calib,
            kv_lora_rank=64,
            qk_rope_head_dim=16,
            shared_k_pe=shared_k_pe,
        )
        layer.self_attn = mla
        conv_stats.append(stats)

    # Compare chunked prefill + absorbed decode vs chunked prefill + expanded decode
    test_ids = torch.randint(0, cfg.vocab_size, (1, 24))

    def run_chunked_and_decode(absorbed: bool):
        for layer in model.model.layers:
            layer.self_attn.absorbed_decode = absorbed
        cache = DynamicCache(config=cfg)
        with torch.no_grad():
            for pos in range(0, 20, 10):
                chunk = test_ids[:, pos : pos + 10]
                cpos = torch.arange(pos, pos + 10)
                out = model(chunk, past_key_values=cache, use_cache=True, cache_position=cpos, logits_to_keep=1)
            logits_list = [out.logits.clone()]
            for step in range(4):
                pos = 20 + step
                tok = test_ids[:, pos : pos + 1]
                out = model(tok, past_key_values=cache, use_cache=True, cache_position=torch.tensor([pos]), logits_to_keep=1)
                logits_list.append(out.logits.clone())
        return torch.cat(logits_list, dim=1), cache

    logits_exp, _ = run_chunked_and_decode(absorbed=False)
    logits_abs, abs_cache = run_chunked_and_decode(absorbed=True)
    diff = (logits_exp - logits_abs).abs().max().item()
    assert diff < 1e-4, f"Qwen3MLA absorbed vs expanded diff too large: {diff}"

    k_shape = list(abs_cache.layers[0].keys.shape)
    v_shape = list(abs_cache.layers[0].values.shape)
    gqa_kv = 2 * cfg.num_key_value_heads * cfg.head_dim
    mla_kv = k_shape[-1] + v_shape[-1]

    return {
        "test": "qwen3_mla_dropin",
        "shared_k_pe": shared_k_pe,
        "absorbed_vs_expanded_max_abs_diff": diff,
        "cached_shapes": [k_shape, v_shape],
        "kv_compression_ratio": round(gqa_kv / mla_kv, 2),
        "conv_stats": conv_stats,
        "passed": True,
    }


def verify_chunked_kl_gradient_parity() -> dict:
    import torch.nn.functional as F
    from mla.distill import chunked_lm_head_kl_ce

    torch.manual_seed(123)
    bsz, seq_len, hidden, vocab = 2, 37, 64, 257
    lm_head = torch.nn.Linear(hidden, vocab, bias=False)
    for p in lm_head.parameters():
        p.requires_grad_(False)

    s_base = torch.randn(bsz, seq_len, hidden)
    t_h = torch.randn(bsz, seq_len, hidden)
    targets = torch.randint(0, vocab, (bsz, seq_len))
    targets[:, :5] = -100  # test ignore_index masking

    # Reference full-sequence backward
    s_ref = s_base.clone().requires_grad_(True)
    s_logits = lm_head(s_ref).float()
    t_logits = lm_head(t_h).float()
    valid = targets != -100
    kl_ref = F.kl_div(
        F.log_softmax(s_logits[valid] / 2.0, dim=-1),
        F.softmax(t_logits[valid] / 2.0, dim=-1),
        reduction="batchmean",
    ) * 4.0
    ce_ref = F.cross_entropy(s_logits[valid], targets[valid], reduction="mean")
    ((kl_ref + 0.1 * ce_ref) * 0.25).backward()

    # Chunked LM-Head backward (chunk_tokens=7 -> tests uneven tail chunk)
    s_chk = s_base.clone().requires_grad_(True)
    grad_chk, kl_val, ce_val = chunked_lm_head_kl_ce(
        lm_head, s_chk, t_h, targets, temp=2.0, kl_weight=1.0, ce_weight=0.1, chunk_tokens=7, loss_scale=0.25
    )

    grad_diff = (s_ref.grad - grad_chk).abs().max().item()
    kl_diff = abs(kl_ref.item() - kl_val)
    ce_diff = abs(ce_ref.item() - ce_val)
    assert grad_diff < 1e-5, f"Chunked KL grad diff too large: {grad_diff}"
    assert kl_diff < 1e-5 and ce_diff < 1e-5

    return {
        "test": "chunked_lm_head_kl_ce_grad_parity",
        "grad_max_abs_diff": grad_diff,
        "kl_abs_diff": kl_diff,
        "ce_abs_diff": ce_diff,
        "passed": True,
    }


def main():
    results = [
        verify_deepseek_parity(q_lora_rank=None),
        verify_deepseek_parity(q_lora_rank=64),
        verify_qwen3_mla_dropin(shared_k_pe=True),
        verify_qwen3_mla_dropin(shared_k_pe=False),
        verify_chunked_kl_gradient_parity(),
    ]
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
