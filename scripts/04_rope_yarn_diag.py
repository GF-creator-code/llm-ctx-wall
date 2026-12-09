"""W2 step 1: why does 40K OOM even with logits_to_keep=1?

Decisive check: print out.logits.shape.
  (1, 1, vocab)   -> the kwarg took effect, so the OOM has another cause
  (1, ctx, vocab) -> the kwarg was ignored and the logits tensor itself
                     explains the OOM (ctx * vocab * 2B)

Also reports allocated vs reserved memory, and which attention backend
transformers actually selected.
"""
import gc
import json
import os
import subprocess
import sys
import time

MODEL = "Qwen/Qwen3-8B"
CONTEXTS = [32768, 35840, 40960, 45056]


def ensure(pkg, import_name=None):
    """Colab VMs are fresh per session, so bootstrap dependencies in-script."""
    import importlib

    name = import_name or pkg
    try:
        importlib.import_module(name)
    except ImportError:
        print(f"[setup] installing {pkg}", flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-U", pkg])


def probe(model, seed, ctx, kwarg):
    """One prefill attempt at a given context with an optional logits kwarg."""
    import torch

    torch.cuda.empty_cache()
    gc.collect()
    torch.cuda.reset_peak_memory_stats()

    info = {"ctx": ctx, "kwarg": kwarg}
    try:
        ids = seed.repeat(1, ctx // seed.shape[1] + 1)[:, :ctx].to("cuda")
    except torch.cuda.OutOfMemoryError:
        return {**info, "status": "oom_on_input"}

    info["weights_gib"] = round(torch.cuda.memory_allocated() / 2**30, 2)
    kwargs = {} if kwarg is None else {kwarg: 1}
    try:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            out = model(ids, use_cache=True, **kwargs)
        torch.cuda.synchronize()
        info.update(
            status="ok",
            prefill_s=round(time.perf_counter() - t0, 2),
            logits_shape=list(out.logits.shape),
            peak_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2),
            reserved_gib=round(torch.cuda.memory_reserved() / 2**30, 2),
        )
        del out
    except TypeError as exc:
        info.update(status="kwarg_unsupported", error=str(exc)[:120])
    except torch.cuda.OutOfMemoryError:
        info.update(status="oom", peak_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2))
    except Exception as exc:  # noqa: BLE001
        info.update(status="error", error=f"{type(exc).__name__}: {str(exc)[:120]}")
    finally:
        try:
            del ids
        except Exception:
            pass
        gc.collect()
        torch.cuda.empty_cache()

    return info


def main():
    # Install BEFORE importing transformers: it caches is_bitsandbytes_available()
    # at import time, and Colab's preinstalled bitsandbytes is too old for 4-bit.
    print("[setup] installing deps", flush=True)
    subprocess.check_call(
        [
            sys.executable, "-m", "pip", "install", "-q", "-U",
            "bitsandbytes>=0.46.1", "transformers", "accelerate",
        ]
    )

    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    cfg = AutoConfig.from_pretrained(MODEL)
    vocab = cfg.vocab_size
    head_dim = getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)
    kv_tok = (
        2
        * cfg.num_hidden_layers
        * getattr(cfg, "num_key_value_heads", cfg.num_attention_heads)
        * head_dim
        * 2
    )
    tok = AutoTokenizer.from_pretrained(MODEL)
    seed = tok("The quick brown fox jumps over the lazy dog. ", return_tensors="pt").input_ids

    props = torch.cuda.get_device_properties(0)
    print(
        f"[env] vram={props.total_memory/2**30:.1f}GiB vocab={vocab} "
        f"kv_tok={kv_tok/1024:.1f}KiB alloc_conf={os.environ.get('PYTORCH_CUDA_ALLOC_CONF')}",
        flush=True,
    )

    bnb = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_quant_type="nf4"
    )
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, quantization_config=bnb, device_map={"": 0}, attn_implementation="sdpa"
    ).eval()

    try:
        impl = model.config._attn_implementation
    except Exception:  # noqa: BLE001
        impl = "unknown"
    print(f"[attn] _attn_implementation={impl}", flush=True)

    for kwarg in ("logits_to_keep", "num_logits_to_keep", None):
        broke = False
        for ctx in CONTEXTS:
            info = probe(model, seed, ctx, kwarg)
            print("[probe] " + json.dumps(info), flush=True)
            if info.get("status") == "kwarg_unsupported":
                broke = True
                break
        if broke:
            continue

    print("[done]", flush=True)


if __name__ == "__main__":
    main()
