"""Local Windows launcher for running progressive MLA distillation on Colab L4.

Handles:
1. Packaging `mla/*.py` into a fresh `mla.zip` and uploading to `/content/mla.zip`.
2. Routing `websocket-client` through `socks5h://` when `HTTPS_PROXY=socks5://...` is set
   (works around upstream `websocket-client` stripping the `socks5://` scheme).
3. Creating or reusing a named Colab L4 session and launching `scripts/13_distill_progressive.py`
   with full env-var forwarding and optional Google Drive checkpoint persistence.

Example:
  python scripts/colab_launch_distill.py --session mla-distill --preset fast_poc ^
      --rank 160 --rope-dim 64 --shared 1 --kv-heads-out 32 --q-lora-r 32 --resume
"""

from __future__ import annotations

import argparse
import hashlib
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile

COLAB_VENV_PY = pathlib.Path(
    os.environ.get(
        "COLAB_CLI_PYTHON",
        r"C:\Users\25345\AppData\Roaming\uv\tools\google-colab-cli\Scripts\python.exe",
    )
)
REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent

SOCKS_WRAPPER = r"""
import os, sys
from urllib.parse import urlparse
import websocket._http as wh, websocket._core as wc
_orig = wh.connect
def _connect(url, options, proxy, socket):
    if not proxy.proxy_host and not socket:
        v = os.environ.get("https_proxy") or os.environ.get("HTTPS_PROXY") or ""
        p = urlparse(v.strip())
        if p.scheme in ("socks4", "socks4a", "socks5", "socks5h") and p.hostname and p.port:
            proxy.proxy_host = p.hostname
            proxy.proxy_port = p.port
            proxy.proxy_protocol = "socks5h" if p.scheme == "socks5" else p.scheme
    return _orig(url, options, proxy, socket)
wh.connect = wc.connect = _connect
from colab_cli.cli import app
sys.argv = ["colab"] + sys.argv[1:]
app()
"""


def run_colab(args_list: list[str], check: bool = True, retries: int = 3) -> int:
    py = str(COLAB_VENV_PY) if COLAB_VENV_PY.exists() else sys.executable
    cmd = [py, "-c", SOCKS_WRAPPER, *args_list]
    rc = 1
    for attempt in range(1, retries + 1):
        proc = subprocess.run(cmd)
        rc = proc.returncode
        if rc == 0:
            return 0
        if attempt < retries:
            print(f"[launch] command {args_list[0]} failed (rc={rc}), retrying ({attempt}/{retries - 1})...", flush=True)
            time.sleep(5)
    if check and rc != 0:
        raise SystemExit(rc)
    return rc


def bundle_mla_zip() -> pathlib.Path:
    out = pathlib.Path(tempfile.gettempdir()) / "llm_ctx_wall_mla.zip"
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for pyfile in sorted((REPO_ROOT / "mla").glob("*.py")):
            zf.write(pyfile, pyfile.relative_to(REPO_ROOT).as_posix())
    return out


def upload_file_chunked(
    session: str,
    local_path: pathlib.Path,
    remote_path: str,
    chunk_mb: int = 20,
) -> None:
    """Upload arbitrary-sized files safely over SOCKS5 proxy via chunked transfer + SHA256 reassembly."""
    rel_remote = remote_path.lstrip("/")
    abs_remote = "/" + rel_remote
    chunk_bytes = chunk_mb * 1024 * 1024
    size = local_path.stat().st_size
    if size <= chunk_bytes:
        print(f"[launch] uploading {local_path} -> {rel_remote}", flush=True)
        run_colab(["upload", "-s", session, str(local_path), rel_remote])
        return

    data = local_path.read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    n_parts = (len(data) + chunk_bytes - 1) // chunk_bytes
    tmpdir = pathlib.Path(tempfile.mkdtemp(prefix="colab_chunks_"))
    tag = hashlib.md5(rel_remote.encode("utf-8")).hexdigest()[:8]
    try:
        print(
            f"[launch] chunk-uploading {local_path} ({size} bytes, {n_parts} parts) -> {abs_remote}",
            flush=True,
        )
        for i in range(n_parts):
            part = tmpdir / f"{tag}.part{i:03d}"
            part.write_bytes(data[i * chunk_bytes : (i + 1) * chunk_bytes])
            run_colab(["upload", "-s", session, str(part), f"content/{part.name}"])

        script_path = tmpdir / f"assemble_{tag}.py"
        script_path.write_text(
            (
                "import hashlib, pathlib\n"
                f"out = pathlib.Path({abs_remote!r})\n"
                "out.parent.mkdir(parents=True, exist_ok=True)\n"
                "buf = bytearray()\n"
                f"for i in range({n_parts}):\n"
                f"    p = pathlib.Path(f'/content/{tag}.part{{i:03d}}')\n"
                "    buf.extend(p.read_bytes())\n"
                "    p.unlink()\n"
                "out.write_bytes(buf)\n"
                "got = hashlib.sha256(bytes(buf)).hexdigest()\n"
                f"assert got == {sha!r}, f'sha mismatch {{got}} != {sha}'\n"
                "print('ASSEMBLED OK:', out, len(buf), got, flush=True)\n"
            ),
            encoding="utf-8",
        )
        run_colab(["exec", "-s", session, "-f", str(script_path)])
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def main():
    p = argparse.ArgumentParser(description="Launch progressive MLA distillation on Colab L4")
    p.add_argument("--session", default="mla-distill")
    p.add_argument("--gpu", default="L4")
    p.add_argument("--new-session", action="store_true", help="Create a fresh Colab session first")
    p.add_argument("--restart-kernel", action="store_true", help="Restart remote kernel before exec")
    p.add_argument("--mount-drive", action="store_true", help="Mount Google Drive at /content/drive before exec")
    p.add_argument("--script", default=str(REPO_ROOT / "scripts" / "13_distill_progressive.py"), help="Remote script path to execute")
    p.add_argument("--preset", choices=["fast_poc", "scaled_32k", "scaled_128k", "full_128k", "mmlu_chase", "mmlu_polish", "mmlu_final", "ruler_polish_32k"], default="fast_poc")
    p.add_argument("--model", default="Qwen/Qwen3-8B")
    p.add_argument("--convert-layers", default="all", help="Layers to convert: all | last:K | first:K | skip:K | odd | even | comma list")
    p.add_argument("--rank", type=int, default=256)
    p.add_argument("--rope-dim", type=int, default=32)
    p.add_argument("--shared", type=int, choices=[0, 1], default=0, help="1=True MLA shared k_pe, 0=per-KV-head")
    p.add_argument("--kv-heads-out", type=int, default=32)
    p.add_argument("--q-lora-r", type=int, default=32)
    p.add_argument("--o-lora-r", type=int, default=16)
    p.add_argument("--q-lora-alpha", type=float, default=4.0)
    p.add_argument("--o-lora-alpha", type=float, default=4.0)
    p.add_argument("--mlp-lora-r", type=int, default=0)
    p.add_argument("--mlp-lora-alpha", type=float, default=4.0)
    p.add_argument("--lora-lr-mult", type=float, default=2.0)
    p.add_argument("--lr", type=float, default=1.5e-5, help="Override base peak LR (0 = preset default)")
    p.add_argument("--prefill-chunk", type=int, default=4096)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--logit-chunk", type=int, default=128)
    p.add_argument("--no-4bit", action="store_true", help="Load base model in pure bf16 (recommended on A100-40GB for 5x throughput)")
    p.add_argument("--dataset", default="fineweb_edu")
    p.add_argument("--ckpt-dir", default="/content/mla_progressive_ckpts")
    p.add_argument("--init-from", default="", help="Remote checkpoint .pt path to warm-start weights from")
    p.add_argument("--skip-docs", type=int, default=0, help="Streaming docs to skip before packing training sequences")
    p.add_argument("--upload-init-from", default="", help="Local .pt file to upload to /content/init_mla_weights.pt")
    p.add_argument("--upload-ckpt", default="", help="Local latest.pt file to upload into <ckpt-dir>/latest.pt for cross-session resume")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--max-steps-override", type=int, default=0)
    p.add_argument("--only-stage", type=int, default=-1)
    p.add_argument("--mmlu-every", type=int, default=0)
    p.add_argument("--mmlu-mix-prob", type=float, default=0.0)
    p.add_argument("--timeout", type=int, default=3600)
    p.add_argument("--stop-after", action="store_true", help="Stop Colab session automatically on completion")
    args = p.parse_args()

    if args.new_session:
        run_colab(["new", "-s", args.session, "--gpu", args.gpu])

    zip_path = bundle_mla_zip()
    print(f"[launch] uploading {zip_path} -> content/mla.zip", flush=True)
    run_colab(["upload", "-s", args.session, str(zip_path), "content/mla.zip"])

    init_from_remote = args.init_from
    if args.upload_init_from:
        local_init = pathlib.Path(args.upload_init_from)
        if not local_init.exists():
            raise SystemExit(f"Missing --upload-init-from file: {local_init}")
        upload_file_chunked(args.session, local_init, "/content/init_mla_weights.pt")
        init_from_remote = "/content/init_mla_weights.pt"

    if args.upload_ckpt:
        local_ckpt = pathlib.Path(args.upload_ckpt)
        if not local_ckpt.exists():
            raise SystemExit(f"Missing --upload-ckpt file: {local_ckpt}")
        remote_dir = args.ckpt_dir.lstrip("/")
        upload_file_chunked(args.session, local_ckpt, f"/{remote_dir}/latest.pt")

    if args.mount_drive:
        run_colab(["drivemount", "-s", args.session, "/content/drive"])

    if args.restart_kernel:
        run_colab(["restart-kernel", "-s", args.session])
        time.sleep(4)

    env_pairs = [
        f"DISTILL_PRESET={args.preset}",
        f"MLA_MODEL={args.model}",
        f"MLA_CONVERT_LAYERS={args.convert_layers}",
        f"MLA_RANK={args.rank}",
        f"MLA_ROPE={args.rope_dim}",
        f"MLA_SHARED={args.shared}",
        f"MLA_KV_HEADS_OUT={args.kv_heads_out}",
        f"MLA_QLORA_R={args.q_lora_r}",
        f"MLA_OLORA_R={args.o_lora_r}",
        f"MLA_QLORA_ALPHA={args.q_lora_alpha}",
        f"MLA_OLORA_ALPHA={args.o_lora_alpha}",
        f"MLA_MLPLORA_R={args.mlp_lora_r}",
        f"MLA_MLPLORA_ALPHA={args.mlp_lora_alpha}",
        f"MLA_LORA_LR_MULT={args.lora_lr_mult}",
        f"MLA_LR={args.lr}",
        f"MLA_PREFILL_CHUNK={args.prefill_chunk}",
        f"MLA_BATCH_SIZE={args.batch_size}",
        f"MLA_LOGIT_CHUNK={args.logit_chunk}",
        f"MLA_DATASET={args.dataset}",
        f"MLA_CKPT_DIR={args.ckpt_dir}",
        f"MLA_SKIP_DOCS={args.skip_docs}",
        f"MLA_RESUME={'1' if args.resume else '0'}",
        f"MLA_MAX_STEPS={args.max_steps_override}",
        f"MLA_ONLY_STAGE={args.only_stage}",
        f"MLA_MMLU_EVERY={args.mmlu_every}",
        f"MLA_MMLU_MIX_PROB={args.mmlu_mix_prob}",
        f"MLA_NO_4BIT={'1' if args.no_4bit else '0'}",
    ]
    if init_from_remote:
        env_pairs.append(f"MLA_INIT_FROM={init_from_remote}")
    script_path = pathlib.Path(args.script)
    if not script_path.is_absolute():
        script_path = REPO_ROOT / script_path
    exec_args = ["exec", "-s", args.session, "-f", str(script_path)]
    for kv in env_pairs:
        exec_args.extend(["--env", kv])
    exec_args.extend(["--timeout", str(args.timeout)])

    try:
        run_colab(exec_args)
    finally:
        if args.stop_after:
            print(f"[launch] stopping session {args.session}", flush=True)
            run_colab(["stop", "-s", args.session], check=False)


if __name__ == "__main__":
    main()
