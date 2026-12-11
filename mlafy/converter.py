"""High-level GQA -> MLA conversion, checkpointing, and KV footprint estimation API."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Optional

import torch
import torch.nn as nn

from mla.distill import extract_mla_state, load_mla_state
from mla.qwen3_mla import LoRALinear, Qwen3MLAAttention


@dataclass
class MLAConfig:
    """Configuration for converting a Qwen3 GQA model to MLA."""

    kv_lora_rank: int = 256
    rope_dim: int = 64
    shared_k_pe: bool = False
    kv_heads_out: int = 32
    convert_layers: str = "all"
    rope_select: str = "freq_weighted"
    balance_kv: bool = True
    v_weight: float = 1.5
    ridge_lambda: float = 1e-3
    absorbed_decode: bool = True
    q_lora_r: int = 0
    q_lora_alpha: float = 4.0
    o_lora_r: int = 0
    o_lora_alpha: float = 4.0
    mlp_lora_r: int = 0
    mlp_lora_alpha: float = 4.0


def parse_layer_spec(spec: str, n_layers: int) -> list[int]:
    """Parse layer selection spec (`all`, `last:K`, `first:K`, `skip:K`, `odd`, `even`, or CSV)."""
    s = spec.strip().lower()
    if s in ("", "all"):
        return list(range(n_layers))
    if s.startswith("last:"):
        k = int(s.split(":", 1)[1])
        return list(range(max(0, n_layers - k), n_layers))
    if s.startswith("first:"):
        k = int(s.split(":", 1)[1])
        return list(range(min(n_layers, k)))
    if s.startswith("skip:"):
        k = int(s.split(":", 1)[1])
        return list(range(min(n_layers, k), n_layers))
    if s == "odd":
        return [i for i in range(n_layers) if i % 2 == 1]
    if s == "even":
        return [i for i in range(n_layers) if i % 2 == 0]
    idxs = sorted({int(x.strip()) for x in s.split(",") if x.strip()})
    valid = [i for i in idxs if 0 <= i < n_layers]
    if not valid:
        raise ValueError(f"No valid layer indices parsed from {spec!r} (n_layers={n_layers})")
    return valid


def estimate_kv_footprint(
    *,
    num_layers: int,
    num_kv_heads: int,
    head_dim: int,
    kv_lora_rank: int,
    rope_dim: int,
    shared_k_pe: bool,
    n_converted: Optional[int] = None,
    seq_len: int = 131072,
    dtype_bytes: int = 2,
) -> dict:
    """Compute exact GQA vs MLA KV cache footprint (GiB) and compression ratio."""
    n_conv = num_layers if n_converted is None else n_converted
    gqa_elems = 2 * num_kv_heads * head_dim
    pe_elems = rope_dim if shared_k_pe else num_kv_heads * rope_dim
    mla_elems = kv_lora_rank + pe_elems
    avg_elems = (n_conv * mla_elems + (num_layers - n_conv) * gqa_elems) / max(1, num_layers)
    gqa_gib = num_layers * gqa_elems * dtype_bytes * seq_len / 2**30
    mla_gib = num_layers * avg_elems * dtype_bytes * seq_len / 2**30
    return {
        "seq_len": seq_len,
        "num_layers": num_layers,
        "n_converted": n_conv,
        "gqa_kv_gib": round(gqa_gib, 3),
        "mla_kv_gib": round(mla_gib, 3),
        "kv_compression_ratio": round(gqa_elems / avg_elems, 2),
    }


@torch.no_grad()
def collect_attention_inputs(
    model: nn.Module, calib_chunks: torch.Tensor, device: str = "cpu"
) -> dict[int, torch.Tensor]:
    """Collect post-layernorm hidden states entering `self_attn` across calibration batches."""
    n_layers = len(model.model.layers)
    layer_inputs: dict[int, list[torch.Tensor]] = {i: [] for i in range(n_layers)}
    hooks = []
    store_dtype = torch.bfloat16 if device == "cuda" else torch.float32
    for i, layer in enumerate(model.model.layers):
        def _make_hook(idx: int):
            def fn(_mod, args, kwargs):
                x = args[0] if args else kwargs["hidden_states"]
                layer_inputs[idx].append(x.detach().to("cpu", dtype=store_dtype).reshape(-1, x.shape[-1]))
            return fn
        hooks.append(layer.self_attn.register_forward_pre_hook(_make_hook(i), with_kwargs=True))

    try:
        for b in range(calib_chunks.shape[0]):
            model(calib_chunks[b : b + 1].to(device), use_cache=False, logits_to_keep=1)
    finally:
        for h in hooks:
            h.remove()
    return {i: torch.cat(v, dim=0) for i, v in layer_inputs.items()}


def convert_qwen3_to_mla(
    model: nn.Module,
    calib_chunks: torch.Tensor,
    cfg: MLAConfig,
    *,
    device: str = "cpu",
    compute_dtype: torch.dtype = torch.float32,
    inplace: bool = True,
) -> dict:
    """Convert selected Qwen3 attention layers to MLA via Variance-Balanced RRR."""
    n_layers = len(model.model.layers)
    converted_indices = parse_layer_spec(cfg.convert_layers, n_layers)
    converted_set = set(converted_indices)

    num_attn_heads = int(model.config.num_attention_heads)
    num_kv_heads = int(model.config.num_key_value_heads)
    head_dim = int(getattr(model.config, "head_dim", model.config.hidden_size // num_attn_heads))
    eff_kv_heads = min(cfg.kv_heads_out, num_attn_heads)
    if num_attn_heads % eff_kv_heads != 0:
        eff_kv_heads = num_kv_heads

    layer_inputs = collect_attention_inputs(model, calib_chunks, device=device)
    orig_attns = [layer.self_attn for layer in model.model.layers]
    mla_attns: list[Optional[Qwen3MLAAttention]] = []
    stats = []
    x_dtype = torch.bfloat16 if device == "cuda" else torch.float32

    for i, orig in enumerate(orig_attns):
        if i not in converted_set:
            mla_attns.append(None)
            continue
        x_c = layer_inputs[i].to(device, dtype=x_dtype)
        mla, st = Qwen3MLAAttention.from_qwen3_attention(
            orig,
            calib_x=x_c,
            kv_lora_rank=cfg.kv_lora_rank,
            qk_rope_head_dim=cfg.rope_dim,
            shared_k_pe=cfg.shared_k_pe,
            ridge_lambda=cfg.ridge_lambda,
            absorbed_decode=cfg.absorbed_decode,
            compute_dtype=compute_dtype,
            rope_select=cfg.rope_select,
            balance_kv=cfg.balance_kv,
            v_weight=cfg.v_weight,
            kv_heads_out=eff_kv_heads,
            q_lora_r=cfg.q_lora_r,
            o_lora_r=cfg.o_lora_r,
            q_lora_alpha=cfg.q_lora_alpha,
            o_lora_alpha=cfg.o_lora_alpha,
        )
        mla_attns.append(mla)
        stats.append(st)
        if inplace:
            model.model.layers[i].self_attn = mla

    mlp_modules = [layer.mlp for layer in model.model.layers]
    mlp_loras = []
    if cfg.mlp_lora_r > 0:
        for mlp in mlp_modules:
            for proj_name in ("gate_proj", "up_proj", "down_proj"):
                base_proj = getattr(mlp, proj_name)
                if not isinstance(base_proj, LoRALinear):
                    wrapped = LoRALinear(base_proj, rank=cfg.mlp_lora_r, alpha=cfg.mlp_lora_alpha, dtype=compute_dtype)
                    setattr(mlp, proj_name, wrapped)
                    mlp_loras.append(wrapped)

    footprint = estimate_kv_footprint(
        num_layers=n_layers,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        kv_lora_rank=cfg.kv_lora_rank,
        rope_dim=cfg.rope_dim,
        shared_k_pe=cfg.shared_k_pe,
        n_converted=len(converted_indices),
    )
    return {
        "config": asdict(cfg),
        "converted_indices": converted_indices,
        "orig_attns": orig_attns,
        "mla_attns": mla_attns,
        "mlp_modules": mlp_modules,
        "mlp_loras": mlp_loras,
        "stats": stats,
        "footprint": footprint,
    }


def set_mla_mode(model: nn.Module, handle: dict, use_mla: bool) -> None:
    """Toggle between MLA student and frozen GQA teacher on a single shared backbone."""
    for idx in handle["converted_indices"]:
        model.model.layers[idx].self_attn = (
            handle["mla_attns"][idx] if use_mla else handle["orig_attns"][idx]
        )
    for ml in handle["mlp_loras"]:
        ml.enabled = use_mla


def save_mlafy_checkpoint(path: str, handle: dict, *, meta: Optional[dict] = None) -> None:
    """Save compact MLA + LoRA state dict with conversion metadata."""
    layers = extract_mla_state(handle["mla_attns"], mlp_modules=handle["mlp_modules"])
    payload = {
        "meta": meta or {},
        "mla_config": handle["config"],
        "converted_indices": handle["converted_indices"],
        "footprint": handle["footprint"],
        "layers": layers,
    }
    torch.save(payload, path)


def load_mlafy_checkpoint(path: str, handle: dict) -> dict:
    """Load saved MLA + LoRA weights into an existing conversion handle."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    load_mla_state(handle["mla_attns"], ckpt["layers"], mlp_modules=handle["mlp_modules"])
    return ckpt.get("meta", {})
