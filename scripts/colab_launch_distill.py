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
import os
import pathlib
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


def main():
    p = argparse.ArgumentParser(description="Launch progressive MLA distillation on Colab L4")
    p.add_argument("--session", default="mla-distill")
    p.add_argument("--gpu", default="L4")
    p.add_argument("--new-session", action="store_true", help="Create a fresh Colab session first")
    p.add_argument("--restart-kernel", action="store_true", help="Restart remote kernel before exec")
    p.add_argument("--mount-drive", action="store_true", help="Mount Google Drive at /content/drive before exec")
    p.add_argument("--preset", choices=["fast_poc", "full_128k"], default="fast_poc")
    p.add_argument("--model", default="Qwen/Qwen3-8B")
    p.add_argument("--rank", type=int, default=160)
    p.add_argument("--rope-dim", type=int, default=64)
    p.add_argument("--shared", type=int, choices=[0, 1], default=1, help="1=True MLA shared k_pe, 0=per-KV-head")
    p.add_argument("--kv-heads-out", type=int, default=32)
    p.add_argument("--q-lora-r", type=int, default=32)
    p.add_argument("--o-lora-r", type=int, default=16)
    p.add_argument("--lr", type=float, default=0.0, help="Override base peak LR (0 = preset default)")
    p.add_argument("--dataset", default="fineweb_edu")
    p.add_argument("--ckpt-dir", default="/content/mla_progressive_ckpts")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--timeout", type=int, default=3600)
    p.add_argument("--stop-after", action="store_true", help="Stop Colab session automatically on completion")
    args = p.parse_args()

    if args.new_session:
        run_colab(["new", "-s", args.session, "--gpu", args.gpu])

    zip_path = bundle_mla_zip()
    print(f"[launch] uploading {zip_path} -> content/mla.zip", flush=True)
    run_colab(["upload", "-s", args.session, str(zip_path), "content/mla.zip"])

    if args.mount_drive:
        run_colab(["drivemount", "-s", args.session, "/content/drive"])

    if args.restart_kernel:
        run_colab(["restart-kernel", "-s", args.session])
        time.sleep(4)

    env_pairs = [
        f"DISTILL_PRESET={args.preset}",
        f"MLA_MODEL={args.model}",
        f"MLA_RANK={args.rank}",
        f"MLA_ROPE={args.rope_dim}",
        f"MLA_SHARED={args.shared}",
        f"MLA_KV_HEADS_OUT={args.kv_heads_out}",
        f"MLA_QLORA_R={args.q_lora_r}",
        f"MLA_OLORA_R={args.o_lora_r}",
        f"MLA_LR={args.lr}",
        f"MLA_DATASET={args.dataset}",
        f"MLA_CKPT_DIR={args.ckpt_dir}",
        f"MLA_RESUME={'1' if args.resume else '0'}",
    ]
    exec_args = ["exec", "-s", args.session, "-f", str(REPO_ROOT / "scripts" / "13_distill_progressive.py")]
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
