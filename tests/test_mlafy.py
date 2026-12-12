"""Unit and CLI parity tests for mlafy and mla."""

from __future__ import annotations

import json
import subprocess
import sys

import torch
import torch.nn.functional as F
from transformers.cache_utils import DynamicCache
from transformers.models.deepseek_v2.configuration_deepseek_v2 import DeepseekV2Config
from transformers.models.deepseek_v2.modeling_deepseek_v2 import DeepseekV2Attention, DeepseekV2RotaryEmbedding
from transformers.models.qwen3.configuration_qwen3 import Qwen3Config
from transformers.models.qwen3.modeling_qwen3 import Qwen3ForCausalLM

from mla.attention import MLAAttention
from mla.distill import chunked_lm_head_kl_ce
from mlafy import (
    MLAConfig,
    convert_qwen3_to_mla,
    estimate_kv_footprint,
    load_mlafy_checkpoint,
    parse_layer_spec,
    save_mlafy_checkpoint,
    set_mla_mode,
)
from mlafy.cli import main as mlafy_cli_main


def _tiny_qwen3(n_layers: int = 4) -> tuple[Qwen3ForCausalLM, torch.Tensor]:
    torch.manual_seed(2026)
    cfg = Qwen3Config(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=n_layers,
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=32,
        max_position_embeddings=256,
    )
    cfg._attn_implementation = "sdpa"
    model = Qwen3ForCausalLM(cfg).eval()
    calib = torch.randint(1, cfg.vocab_size, (4, 32))
    return model, calib


def test_deepseek_v2_absorbed_parity():
    import importlib.util
    import pathlib

    spec = importlib.util.spec_from_file_location(
        "verify_mla_cpu", pathlib.Path(__file__).resolve().parent.parent / "scripts" / "07_verify_mla_cpu.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.verify_deepseek_parity(None)["passed"] is True
    assert mod.verify_deepseek_parity(64)["passed"] is True


def test_chunked_lm_head_kl_ce_parity():
    torch.manual_seed(7)
    lm_head = torch.nn.Linear(64, 256, bias=False)
    s_base = torch.randn(2, 15, 64, requires_grad=True)
    t_hidden = torch.randn(2, 15, 64)
    targets = torch.randint(0, 256, (2, 15))
    targets[:, :3] = -100

    s_ref = s_base.detach().clone().requires_grad_(True)
    s_logits = lm_head(s_ref).float()
    t_logits = lm_head(t_hidden).float().detach()
    valid = targets != -100
    kl_ref = F.kl_div(F.log_softmax(s_logits[valid] / 2.0, dim=-1), F.softmax(t_logits[valid] / 2.0, dim=-1), reduction="batchmean") * 4.0
    ce_ref = F.cross_entropy(s_logits[valid], targets[valid], reduction="mean")
    (kl_ref + 0.1 * ce_ref).backward()

    grad_c, kl_c, ce_c = chunked_lm_head_kl_ce(lm_head, s_base, t_hidden, targets, temp=2.0, kl_weight=1.0, ce_weight=0.1, chunk_tokens=4)
    assert (grad_c - s_ref.grad).abs().max().item() < 1e-6
    assert abs(kl_c - kl_ref.item()) < 1e-5
    assert abs(ce_c - ce_ref.item()) < 1e-5


def test_parse_layer_spec_and_footprint():
    assert parse_layer_spec("all", 36) == list(range(36))
    assert parse_layer_spec("last:6", 36) == list(range(30, 36))
    assert parse_layer_spec("0,5,35", 36) == [0, 5, 35]
    fp = estimate_kv_footprint(
        num_layers=36,
        num_kv_heads=8,
        head_dim=128,
        kv_lora_rank=128,
        rope_dim=64,
        shared_k_pe=True,
    )
    assert fp["gqa_kv_gib"] == 18.0
    assert fp["mla_kv_gib"] == 1.688
    assert fp["kv_compression_ratio"] == 10.67


def test_mlafy_hybrid_convert_save_load_and_toggle(tmp_path):
    model, calib = _tiny_qwen3(n_layers=4)
    cfg = MLAConfig(
        kv_lora_rank=16,
        rope_dim=8,
        shared_k_pe=True,
        kv_heads_out=4,
        convert_layers="last:2",
        q_lora_r=4,
        o_lora_r=4,
        mlp_lora_r=4,
    )
    handle = convert_qwen3_to_mla(model, calib, cfg, device="cpu")
    assert handle["converted_indices"] == [2, 3]
    assert handle["mla_attns"][0] is None
    assert handle["mla_attns"][2] is not None

    x = torch.randint(1, 256, (1, 8))
    with torch.no_grad():
        set_mla_mode(model, handle, False)
        out_teacher_1 = model(x, use_cache=False).logits
        set_mla_mode(model, handle, True)
        out_student = model(x, use_cache=False).logits
        set_mla_mode(model, handle, False)
        out_teacher_2 = model(x, use_cache=False).logits
    assert (out_teacher_1 - out_teacher_2).abs().max().item() == 0.0
    assert (out_student - out_teacher_1).abs().max().item() > 0.0

    ckpt_path = tmp_path / "hybrid.pt"
    save_mlafy_checkpoint(str(ckpt_path), handle, meta={"step": 10})
    meta = load_mlafy_checkpoint(str(ckpt_path), handle)
    assert meta["step"] == 10


def test_mlafy_cli_info_convert_verify(tmp_path, capsys):
    assert mlafy_cli_main(["info", "--rank", "512", "--rope-dim", "64"]) == 0
    info_out = json.loads(capsys.readouterr().out)
    assert info_out["mla_kv_gib"] == 9.0
    assert info_out["kv_compression_ratio"] == 2.0

    ckpt = tmp_path / "cli_test.pt"
    assert mlafy_cli_main(["convert", "--synthetic", "--convert-layers", "last:2", "--shared-k-pe", "--output", str(ckpt)]) == 0
    capsys.readouterr()
    assert mlafy_cli_main(["verify", "--synthetic", "--ckpt", str(ckpt)]) == 0
    ver_out = json.loads(capsys.readouterr().out)
    assert ver_out["absorbed_vs_expanded_max_abs_diff"] < 1e-4
