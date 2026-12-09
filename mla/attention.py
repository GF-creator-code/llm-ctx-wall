"""Multi-Head Latent Attention (MLA) with decoupled RoPE.

Designed for:
1. Exact numerical verification against `DeepseekV2Attention` (CPU parity < 1e-4).
2. Drop-in GQA -> MLA layer replacement in Qwen3-8B / Qwen3-4B with SVD init.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    """RMSNorm matching DeepseekV2RMSNorm (fp32 variance, cast back to input dtype)."""

    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_complex(
    xq: torch.Tensor,
    xk: torch.Tensor,
    freqs_cis: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """DeepSeek-V2 style complex-valued interleaved RoPE."""
    xq_ = torch.view_as_complex(xq.float().reshape(*xq.shape[:-1], -1, 2))
    xk_ = torch.view_as_complex(xk.float().reshape(*xk.shape[:-1], -1, 2))
    freqs_cis = freqs_cis.unsqueeze(1).to(xq_.device)
    xq_out = torch.view_as_real(xq_ * freqs_cis).flatten(3).type_as(xq)
    xk_out = torch.view_as_real(xk_ * freqs_cis).flatten(3).type_as(xk)
    return xq_out, xk_out


def apply_rotary_cos_sin(
    xq: torch.Tensor,
    xk: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Qwen3 / Llama style half-split RoPE."""
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    xq_out = (xq * cos) + (_rotate_half(xq) * sin)
    xk_out = (xk * cos) + (_rotate_half(xk) * sin)
    return xq_out, xk_out


class MLAAttention(nn.Module):
    """Multi-Head Latent Attention with decoupled RoPE and latent KV caching."""

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        kv_lora_rank: int,
        qk_nope_head_dim: int,
        qk_rope_head_dim: int,
        v_head_dim: int,
        q_lora_rank: Optional[int] = None,
        attention_bias: bool = False,
        attention_dropout: float = 0.0,
        rms_norm_eps: float = 1e-6,
        layer_idx: int = 0,
        scaling: Optional[float] = None,
        use_kv_layernorm: bool = True,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.q_lora_rank = q_lora_rank
        self.kv_lora_rank = kv_lora_rank
        self.qk_nope_head_dim = qk_nope_head_dim
        self.qk_rope_head_dim = qk_rope_head_dim
        self.qk_head_dim = qk_nope_head_dim + qk_rope_head_dim
        self.v_head_dim = v_head_dim
        self.attention_dropout = attention_dropout
        self.layer_idx = layer_idx
        self.is_causal = True
        self.scaling = scaling if scaling is not None else self.qk_head_dim ** (-0.5)
        self.use_kv_layernorm = use_kv_layernorm

        if self.q_lora_rank is None:
            self.q_proj = nn.Linear(hidden_size, num_heads * self.qk_head_dim, bias=False)
            self.q_a_proj = None
            self.q_a_layernorm = None
            self.q_b_proj = None
        else:
            self.q_proj = None
            self.q_a_proj = nn.Linear(hidden_size, q_lora_rank, bias=attention_bias)
            self.q_a_layernorm = RMSNorm(q_lora_rank, eps=rms_norm_eps)
            self.q_b_proj = nn.Linear(q_lora_rank, num_heads * self.qk_head_dim, bias=False)

        self.kv_a_proj_with_mqa = nn.Linear(
            hidden_size, kv_lora_rank + qk_rope_head_dim, bias=attention_bias
        )
        self.kv_a_layernorm = (
            RMSNorm(kv_lora_rank, eps=rms_norm_eps) if use_kv_layernorm else nn.Identity()
        )
        self.kv_b_proj = nn.Linear(
            kv_lora_rank, num_heads * (qk_nope_head_dim + v_head_dim), bias=False
        )
        self.o_proj = nn.Linear(num_heads * v_head_dim, hidden_size, bias=attention_bias)

    def _split_kv_b_weights(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (W_UK, W_UV) views from kv_b_proj.weight without copying.
        - W_UK: [num_heads, qk_nope_head_dim, kv_lora_rank]
        - W_UV: [num_heads, v_head_dim, kv_lora_rank]
        """
        w = self.kv_b_proj.weight.view(
            self.num_heads, self.qk_nope_head_dim + self.v_head_dim, self.kv_lora_rank
        )
        return w[:, : self.qk_nope_head_dim, :], w[:, self.qk_nope_head_dim :, :]

    def _absorbed_decode(
        self,
        q_nope: torch.Tensor,
        q_pe: torch.Tensor,
        k_nope_latent: torch.Tensor,
        k_pe: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact matrix-absorbed MLA attention for single-token (or short-query) decode.

        Never materializes expanded [B, H, S, d_nope + d_v] KV tensors:
          score = (q_nope @ W_UK) @ c_kv^T + q_pe @ k_pe^T
          out   = (softmax(score) @ c_kv) @ W_UV^T
        All heads share a single bmm against c_kv [B, S, d_c] and k_pe [B, S, d_rope].
        """
        batch_size, num_heads, q_len, _ = q_nope.shape
        w_uk, w_uv = self._split_kv_b_weights()

        # Absorb W_UK into q_nope: [B, H, Q, d_nope] x [H, d_nope, d_c] -> [B, H*Q, d_c]
        q_abs = torch.einsum("bhqd,hdr->bhqr", q_nope, w_uk).reshape(
            batch_size, num_heads * q_len, self.kv_lora_rank
        )
        q_pe_flat = q_pe.reshape(batch_size, num_heads * q_len, self.qk_rope_head_dim)

        c_kv = k_nope_latent.squeeze(1)  # [B, S, d_c]
        k_rot = k_pe.squeeze(1)          # [B, S, d_rope]

        scores = (
            torch.bmm(q_abs, c_kv.transpose(1, 2))
            + torch.bmm(q_pe_flat, k_rot.transpose(1, 2))
        ) * self.scaling
        scores = scores.view(batch_size, num_heads, q_len, c_kv.shape[1])

        if attention_mask is not None:
            scores = scores + attention_mask

        attn_weights = F.softmax(scores, dim=-1, dtype=torch.float32).to(q_nope.dtype)
        attn_weights = F.dropout(attn_weights, p=self.attention_dropout, training=self.training)

        # Aggregate in latent space: [B, H*Q, S] x [B, S, d_c] -> [B, H, Q, d_c]
        latent_out = torch.bmm(
            attn_weights.reshape(batch_size, num_heads * q_len, c_kv.shape[1]), c_kv
        ).view(batch_size, num_heads, q_len, self.kv_lora_rank)

        # Project latent output back via W_UV: [B, H, Q, d_c] x [H, d_v, d_c] -> [B, Q, H, d_v]
        attn_output = torch.einsum("bhqr,hvr->bqhv", latent_out, w_uv).contiguous()
        return attn_output, attn_weights

    def expand_kv(
        self, k_nope_latent: torch.Tensor, k_rot: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Expand compressed latent [B, 1, S, kv_lora_rank] + shared k_rot [B, 1, S, rope_dim]
        into per-head key_states [B, H, S, qk_head_dim] and value_states [B, H, S, v_head_dim].
        """
        batch_size, _, seq_length, _ = k_nope_latent.shape
        kv_expanded = self.kv_b_proj(k_nope_latent).view(
            batch_size, seq_length, self.num_heads, self.qk_nope_head_dim + self.v_head_dim
        ).transpose(1, 2)
        k_nope, value_states = torch.split(
            kv_expanded, [self.qk_nope_head_dim, self.v_head_dim], dim=-1
        )
        k_rot_expanded = k_rot.expand(-1, self.num_heads, -1, -1)
        key_states = torch.cat((k_nope, k_rot_expanded), dim=-1)
        return key_states, value_states

    def _apply_rope(
        self,
        q_pe: torch.Tensor,
        k_pe: torch.Tensor,
        position_embeddings: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if isinstance(position_embeddings, tuple):
            cos, sin = position_embeddings
            return apply_rotary_cos_sin(q_pe, k_pe, cos.to(q_pe.device), sin.to(q_pe.device))
        return apply_rotary_complex(q_pe, k_pe, position_embeddings.to(q_pe.device))

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_values=None,
        position_embeddings: Optional[torch.Tensor | tuple[torch.Tensor, torch.Tensor]] = None,
        use_sdpa: bool = False,
        absorbed_decode: bool = True,
        force_absorbed: bool = False,
        **kwargs,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        batch_size, seq_length = hidden_states.shape[:-1]

        if self.q_lora_rank is None:
            q = self.q_proj(hidden_states)
        else:
            q = self.q_b_proj(self.q_a_layernorm(self.q_a_proj(hidden_states)))
        q = q.view(batch_size, seq_length, self.num_heads, self.qk_head_dim).transpose(1, 2)
        q_nope, q_pe = torch.split(q, [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)

        compressed_kv = self.kv_a_proj_with_mqa(hidden_states)
        kv_nope, k_pe = torch.split(
            compressed_kv, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1
        )
        k_nope = self.kv_a_layernorm(kv_nope).view(batch_size, 1, seq_length, self.kv_lora_rank)
        k_pe = k_pe.view(batch_size, 1, seq_length, self.qk_rope_head_dim)

        if position_embeddings is not None:
            q_pe, k_pe = self._apply_rope(q_pe, k_pe, position_embeddings)

        if past_key_values is not None:
            k_nope, k_pe = past_key_values.update(k_nope, k_pe, self.layer_idx)

        if force_absorbed or (absorbed_decode and seq_length == 1 and past_key_values is not None):
            attn_output, attn_weights = self._absorbed_decode(
                q_nope, q_pe, k_nope, k_pe, attention_mask=attention_mask
            )
        else:
            query_states = torch.cat((q_nope, q_pe), dim=-1)
            key_states, value_states = self.expand_kv(k_nope, k_pe)

            if use_sdpa:
                is_causal = attention_mask is None and seq_length > 1
                attn_output = F.scaled_dot_product_attention(
                    query_states,
                    key_states,
                    value_states,
                    attn_mask=attention_mask,
                    dropout_p=self.attention_dropout if self.training else 0.0,
                    is_causal=is_causal,
                    scale=self.scaling,
                )
                attn_output = attn_output.transpose(1, 2).contiguous()
                attn_weights = None
            else:
                attn_weights = torch.matmul(query_states, key_states.transpose(2, 3)) * self.scaling
                if attention_mask is not None:
                    attn_weights = attn_weights + attention_mask
                attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
                attn_weights = F.dropout(
                    attn_weights, p=self.attention_dropout, training=self.training
                )
                attn_output = torch.matmul(attn_weights, value_states).transpose(1, 2).contiguous()

        attn_output = attn_output.reshape(batch_size, seq_length, -1).contiguous()
        attn_output = self.o_proj(attn_output)
        return attn_output, attn_weights

    @classmethod
    def from_gqa(
        cls,
        gqa_attn: nn.Module,
        kv_lora_rank: int,
        qk_rope_head_dim: int,
        layer_idx: int = 0,
    ) -> "MLAAttention":
        """Initialize an MLA layer from an existing GQA attention module via SVD.

        Expands GQA K/V projections across all query heads, decomposes the joint
        (K_nope, V) projection matrix via truncated SVD into `kv_a_proj_with_mqa`
        and `kv_b_proj`, and splits `q_proj` into `qk_nope_head_dim` + `qk_rope_head_dim`.
        """
        q_out, hidden_size = gqa_attn.q_proj.weight.shape
        num_heads = gqa_attn.num_heads if hasattr(gqa_attn, "num_heads") else gqa_attn.config.num_attention_heads
        head_dim = q_out // num_heads
        num_kv_heads = (
            gqa_attn.num_key_value_heads
            if hasattr(gqa_attn, "num_key_value_heads")
            else gqa_attn.config.num_key_value_heads
        )
        n_rep = num_heads // num_kv_heads
        qk_nope_head_dim = head_dim - qk_rope_head_dim
        if qk_nope_head_dim <= 0:
            raise ValueError(f"qk_rope_head_dim ({qk_rope_head_dim}) must be < head_dim ({head_dim})")

        mla = cls(
            hidden_size=hidden_size,
            num_heads=num_heads,
            kv_lora_rank=kv_lora_rank,
            qk_nope_head_dim=qk_nope_head_dim,
            qk_rope_head_dim=qk_rope_head_dim,
            v_head_dim=head_dim,
            q_lora_rank=None,
            attention_bias=False,
            layer_idx=layer_idx,
            scaling=getattr(gqa_attn, "scaling", head_dim ** (-0.5)),
        )

        with torch.no_grad():
            # Copy Q and O projections directly (Q already has [qk_nope, qk_rope] per head)
            mla.q_proj.weight.copy_(gqa_attn.q_proj.weight)
            mla.o_proj.weight.copy_(gqa_attn.o_proj.weight)

            # Expand GQA K and V weights to num_heads
            w_k = gqa_attn.k_proj.weight.view(num_kv_heads, head_dim, hidden_size)
            w_v = gqa_attn.v_proj.weight.view(num_kv_heads, head_dim, hidden_size)
            w_k = w_k.unsqueeze(1).expand(-1, n_rep, -1, -1).reshape(num_heads, head_dim, hidden_size)
            w_v = w_v.unsqueeze(1).expand(-1, n_rep, -1, -1).reshape(num_heads, head_dim, hidden_size)

            # K_rope: average across KV heads to initialize shared k_pe projection
            w_k_rope = w_k[:, qk_nope_head_dim:, :].mean(dim=0)  # [qk_rope_head_dim, hidden_size]

            # Joint [K_nope, V] matrix: [num_heads * (qk_nope_head_dim + v_head_dim), hidden_size]
            w_k_nope = w_k[:, :qk_nope_head_dim, :]
            w_kv_joint = torch.cat((w_k_nope, w_v), dim=1).reshape(-1, hidden_size).float()

            u, s, vh = torch.linalg.svd(w_kv_joint, full_matrices=False)
            r = min(kv_lora_rank, s.shape[0])
            sqrt_s = torch.sqrt(s[:r])
            w_b = u[:, :r] * sqrt_s.unsqueeze(0)  # [out_dim, r]
            w_a = sqrt_s.unsqueeze(1) * vh[:r, :]  # [r, hidden_size]

            mla.kv_a_proj_with_mqa.weight[:r].copy_(w_a.to(mla.kv_a_proj_with_mqa.weight.dtype))
            mla.kv_a_proj_with_mqa.weight[kv_lora_rank:].copy_(
                w_k_rope.to(mla.kv_a_proj_with_mqa.weight.dtype)
            )
            mla.kv_b_proj.weight[:, :r].copy_(w_b.to(mla.kv_b_proj.weight.dtype))
            mla.kv_a_layernorm.weight.fill_(1.0)

        return mla
