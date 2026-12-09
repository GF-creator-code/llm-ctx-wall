"""W4c: Isolated-process 96K / 128K verification with FP8 KV + 8K (and 4K) chunks.

Each (target, chunk_size) runs in a dedicated child Python process so CUDA
context, allocator segments, and model state start 100% clean.
"""

import json
import os
import subprocess
import sys

TARGETS = [98304, 131072]
CHUNKS = [8192, 4096]

WORKER_CODE = r'''
import gc, json, os, sys, time
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import transformers.cache_utils as cu
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

MODEL = "Qwen/Qwen3-8B"
target = int(sys.argv[1])
chunk_size = int(sys.argv[2])

cfg = AutoConfig.from_pretrained(MODEL)
tok = AutoTokenizer.from_pretrained(MODEL)
seed = tok("The quick brown fox jumps over the lazy dog. ", return_tensors="pt").input_ids

bnb = BitsAndBytesConfig(
    load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_quant_type="nf4"
)
model = AutoModelForCausalLM.from_pretrained(
    MODEL, quantization_config=bnb, device_map={"": 0}, attn_implementation="sdpa"
).eval()

torch.cuda.reset_peak_memory_stats()
info = {"backend": "fp8", "target": target, "chunk": chunk_size}
try:
    past = cu.QuantizedCache(backend="fp8", config=cfg)
    ids = seed.repeat(1, target // seed.shape[1] + 1)[:, :target].to("cuda")
    t0 = time.perf_counter()
    pos = 0
    peak = 0.0
    last_ok_pos = 0
    while pos < ids.shape[1]:
        chunk = ids[:, pos : pos + chunk_size]
        cache_pos = torch.arange(pos, pos + chunk.shape[1], device="cuda")
        with torch.no_grad():
            out = model(
                chunk,
                past_key_values=past,
                use_cache=True,
                cache_position=cache_pos,
                logits_to_keep=1,
            )
        past = out.past_key_values
        nxt = out.logits[:, -1:, :].argmax(dim=-1)
        peak = max(peak, torch.cuda.max_memory_allocated() / 2**30)
        pos += chunk.shape[1]
        last_ok_pos = pos
        del chunk, out
    prefill_s = time.perf_counter() - t0

    torch.cuda.synchronize()
    td = time.perf_counter()
    with torch.no_grad():
        for _ in range(12):
            o = model(nxt, past_key_values=past, use_cache=True,
                      cache_position=torch.tensor([pos], device="cuda"))
            past = o.past_key_values
            nxt = o.logits[:, -1:, :].argmax(dim=-1)
            pos += 1
    torch.cuda.synchronize()
    decode_s = time.perf_counter() - td
    peak = max(peak, torch.cuda.max_memory_allocated() / 2**30)
    info.update(
        status="ok",
        prefill_tok_per_s=round(target / prefill_s, 1),
        total_prefill_s=round(prefill_s, 1),
        tpot_ms=round(decode_s / 12 * 1000, 2),
        peak_gib=round(peak, 2),
    )
except torch.cuda.OutOfMemoryError:
    info.update(
        status="oom",
        oom_at_pos=last_ok_pos if "last_ok_pos" in locals() else 0,
        peak_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2),
    )
except Exception as exc:
    info.update(status="error", error=f"{type(exc).__name__}: {str(exc)[:150]}")

print("RESULT_JSON:" + json.dumps(info), flush=True)
'''


def main():
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "-q", "-U",
         "bitsandbytes>=0.46.1", "transformers", "accelerate"]
    )
    results = []
    for chunk in CHUNKS:
        for target in TARGETS:
            print(f"[run] isolated target={target} chunk={chunk}", flush=True)
            proc = subprocess.run(
                [sys.executable, "-c", WORKER_CODE, str(target), str(chunk)],
                capture_output=True,
                text=True,
            )
            parsed = None
            for line in proc.stdout.splitlines():
                if line.startswith("RESULT_JSON:"):
                    parsed = json.loads(line[len("RESULT_JSON:"):])
            if parsed is None:
                parsed = {
                    "target": target,
                    "chunk": chunk,
                    "status": "crash",
                    "returncode": proc.returncode,
                    "stderr_tail": proc.stderr[-300:],
                }
            results.append(parsed)
            print("[result] " + json.dumps(parsed), flush=True)
            if parsed.get("status") == "oom" and target == 98304:
                # 128K will also OOM at the same position under identical chunk size
                break
    print("[summary] " + json.dumps(results), flush=True)


if __name__ == "__main__":
    main()
