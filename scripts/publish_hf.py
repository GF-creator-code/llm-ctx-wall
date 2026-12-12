"""Publish a local mlafy checkpoint + Model Card to Hugging Face Hub."""

from __future__ import annotations

import argparse
import os
import pathlib


def main() -> int:
    p = argparse.ArgumentParser(description="Upload mlafy checkpoint & Model Card to Hugging Face Hub")
    p.add_argument("--repo-id", required=True, help="Target HF repo, e.g. GF-creator-code/qwen3-8b-mla-r512")
    p.add_argument("--ckpt", required=True, help="Path to local best_mla_weights.pt checkpoint")
    p.add_argument("--card", default=str(pathlib.Path(__file__).resolve().parent.parent / "docs" / "HF_MODEL_CARD.md"))
    p.add_argument("--private", action="store_true")
    args = p.parse_args()

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise SystemExit("Missing HF_TOKEN environment variable. Set HF_TOKEN before running publish_hf.py.")

    from huggingface_hub import HfApi

    api = HfApi(token=token)
    api.create_repo(repo_id=args.repo_id, repo_type="model", private=args.private, exist_ok=True)
    api.upload_file(
        path_or_fileobj=args.ckpt,
        path_in_repo="mla_adapter_weights.pt",
        repo_id=args.repo_id,
        repo_type="model",
    )
    api.upload_file(
        path_or_fileobj=args.card,
        path_in_repo="README.md",
        repo_id=args.repo_id,
        repo_type="model",
    )
    print(f"Published cleanly to https://huggingface.co/{args.repo_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
