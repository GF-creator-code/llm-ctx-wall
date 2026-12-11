"""mlafy: Drop-in GQA -> MLA conversion with Variance-Balanced RRR & Matrix-Absorbed Decode."""

from mla.attention import MLAAttention, RMSNorm
from mla.qwen3_mla import LoRALinear, Qwen3MLAAttention
from mlafy.converter import (
    MLAConfig,
    collect_attention_inputs,
    convert_qwen3_to_mla,
    estimate_kv_footprint,
    load_mlafy_checkpoint,
    parse_layer_spec,
    save_mlafy_checkpoint,
    set_mla_mode,
)

__version__ = "0.1.0"

__all__ = [
    "LoRALinear",
    "MLAAttention",
    "MLAConfig",
    "Qwen3MLAAttention",
    "RMSNorm",
    "__version__",
    "collect_attention_inputs",
    "convert_qwen3_to_mla",
    "estimate_kv_footprint",
    "load_mlafy_checkpoint",
    "parse_layer_spec",
    "save_mlafy_checkpoint",
    "set_mla_mode",
]
