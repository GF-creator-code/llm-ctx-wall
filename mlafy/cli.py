"""Command-line interface for mlafy (GQA -> MLA conversion, estimation, and verification)."""

from __future__ import annotations

import argparse
import json
import sys

import torch

from mlafy.converter import (
    MLAConfig,
    convert_qwen3_to_mla,
    estimate_kv_footprint,
    load_mlafy_checkpoint,
    parse_layer_spec,
    save_mlafy_checkpoint,
)


def _build_synthetic_qwen3(device: str = "cpu"):
    from transformers.models.qwen3.configuration_qwen3 import Qwen3Config
    from transformers.models.qwen3.modeling_qwen3 import Qwen3ForCausalLM

    torch.manual_seed(2026)
    cfg = Qwen3Config(
        vocab_size=512,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=4,
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=32,
        max_position_embeddings=512,
    )
    cfg._attn_implementation = "sdpa"
    model = Qwen3ForCausalLM(cfg).to(device).eval()
    calib = torch.randint(1, cfg.vocab_size, (4, 64))
    return model, calib


def cmd_info(args: argparse.Namespace) -> int:
    n_conv = len(parse_layer_spec(args.convert_layers, args.num_layers))
    res = estimate_kv_footprint(
        num_layers=args.num_layers,
        num_kv_heads=args.num_kv_heads,
        head_dim=args.head_dim,
        kv_lora_rank=args.rank,
        rope_dim=args.rope_dim,
        shared_k_pe=args.shared_k_pe,
        n_converted=n_conv,
        seq_len=args.seq_len,
    )
    res["convert_layers"] = args.convert_layers
    res["rank"] = args.rank
    res["rope_dim"] = args.rope_dim
    res["shared_k_pe"] = args.shared_k_pe
    print(json.dumps(res, indent=2))
    return 0


def cmd_convert(args: argparse.Namespace) -> int:
    device = "cuda" if (torch.cuda.is_available() and not args.synthetic and not args.cpu) else "cpu"
    if args.synthetic:
        model, calib = _build_synthetic_qwen3(device=device)
        rank = min(args.rank, 32)
        rope_dim = min(args.rope_dim, 8)
        kv_heads_out = min(args.kv_heads_out, 8)
    else:
        from datasets import load_dataset
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        tok = AutoTokenizer.from_pretrained(args.model)
        if device == "cuda" and args.load_in_4bit:
            bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_quant_type="nf4")
            model = AutoModelForCausalLM.from_pretrained(
                args.model, quantization_config=bnb, device_map={"": 0}, attn_implementation="sdpa"
            ).eval()
        else:
            model = AutoModelForCausalLM.from_pretrained(args.model, attn_implementation="sdpa").to(device).eval()
        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
        ids = tok.encode("\n\n".join(x for x in ds["text"] if len(x.strip()) > 40), add_special_tokens=False)
        calib = torch.tensor(ids[: 8 * 512], dtype=torch.long).view(8, 512)
        rank, rope_dim, kv_heads_out = args.rank, args.rope_dim, args.kv_heads_out

    cfg = MLAConfig(
        kv_lora_rank=rank,
        rope_dim=rope_dim,
        shared_k_pe=args.shared_k_pe,
        kv_heads_out=kv_heads_out,
        convert_layers=args.convert_layers,
        rope_select=args.rope_select,
        q_lora_r=args.q_lora_r,
        q_lora_alpha=args.q_lora_alpha,
        o_lora_r=args.o_lora_r,
        o_lora_alpha=args.o_lora_alpha,
        mlp_lora_r=args.mlp_lora_r,
        mlp_lora_alpha=args.mlp_lora_alpha,
    )
    handle = convert_qwen3_to_mla(model, calib, cfg, device=device)
    save_mlafy_checkpoint(args.output, handle, meta={"model": "synthetic" if args.synthetic else args.model})
    out = {
        "status": "ok",
        "output": args.output,
        "footprint": handle["footprint"],
        "mean_svd_energy": round(sum(s["svd_energy_retained"] for s in handle["stats"]) / len(handle["stats"]), 4),
    }
    print(json.dumps(out, indent=2))
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    from transformers.cache_utils import DynamicCache

    device = "cuda" if (torch.cuda.is_available() and not args.synthetic and not args.cpu) else "cpu"
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    mc = ckpt["mla_config"]
    if args.synthetic:
        model, calib = _build_synthetic_qwen3(device=device)
    else:
        raise SystemExit("Non-synthetic verify requires loading the base model; pass --synthetic for self-check.")

    cfg = MLAConfig(**mc)
    handle = convert_qwen3_to_mla(model, calib[:1], cfg, device=device)
    load_mlafy_checkpoint(args.ckpt, handle)

    inp = torch.randint(1, model.config.vocab_size, (1, 16), device=device)
    nxt = torch.randint(1, model.config.vocab_size, (1, 1), device=device)
    with torch.no_grad():
        c_abs = DynamicCache(config=model.config)
        model(inp, past_key_values=c_abs, use_cache=True)
        for m in handle["mla_attns"]:
            if m is not None:
                m.absorbed_decode = True
        out_abs = model(nxt, past_key_values=c_abs, use_cache=True).logits

        c_exp = DynamicCache(config=model.config)
        model(inp, past_key_values=c_exp, use_cache=True)
        for m in handle["mla_attns"]:
            if m is not None:
                m.absorbed_decode = False
        out_exp = model(nxt, past_key_values=c_exp, use_cache=True).logits

    diff = float((out_abs - out_exp).abs().max().item())
    print(json.dumps({"status": "ok", "absorbed_vs_expanded_max_abs_diff": diff, "footprint": ckpt["footprint"]}, indent=2))
    return 0 if diff < 1e-4 else 1


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="mlafy", description="GQA -> MLA conversion & verification CLI")
    sub = p.add_subparsers(dest="command", required=True)

    pi = sub.add_parser("info", help="Estimate KV cache footprint & compression ratio")
    pi.add_argument("--num-layers", type=int, default=36)
    pi.add_argument("--num-kv-heads", type=int, default=8)
    pi.add_argument("--head-dim", type=int, default=128)
    pi.add_argument("--rank", type=int, default=256)
    pi.add_argument("--rope-dim", type=int, default=64)
    pi.add_argument("--shared-k-pe", action="store_true")
    pi.add_argument("--convert-layers", default="all")
    pi.add_argument("--seq-len", type=int, default=131072)
    pi.set_defaults(func=cmd_info)

    pc = sub.add_parser("convert", help="Convert Qwen3 GQA layers to MLA via Variance-Balanced RRR")
    pc.add_argument("--model", default="Qwen/Qwen3-8B")
    pc.add_argument("--output", required=True)
    pc.add_argument("--synthetic", action="store_true", help="Use synthetic tiny Qwen3 model (zero-download CPU check)")
    pc.add_argument("--cpu", action="store_true")
    pc.add_argument("--load-in-4bit", action="store_true")
    pc.add_argument("--convert-layers", default="all")
    pc.add_argument("--rank", type=int, default=256)
    pc.add_argument("--rope-dim", type=int, default=64)
    pc.add_argument("--shared-k-pe", action="store_true")
    pc.add_argument("--kv-heads-out", type=int, default=32)
    pc.add_argument("--rope-select", choices=["freq_weighted", "high_freq", "norm"], default="freq_weighted")
    pc.add_argument("--q-lora-r", type=int, default=0)
    pc.add_argument("--q-lora-alpha", type=float, default=4.0)
    pc.add_argument("--o-lora-r", type=int, default=0)
    pc.add_argument("--o-lora-alpha", type=float, default=4.0)
    pc.add_argument("--mlp-lora-r", type=int, default=0)
    pc.add_argument("--mlp-lora-alpha", type=float, default=4.0)
    pc.set_defaults(func=cmd_convert)

    pv = sub.add_parser("verify", help="Verify absorbed vs expanded decode parity on a converted checkpoint")
    pv.add_argument("--ckpt", required=True)
    pv.add_argument("--synthetic", action="store_true")
    pv.add_argument("--cpu", action="store_true")
    pv.set_defaults(func=cmd_verify)

    args = p.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
