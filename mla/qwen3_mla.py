"""Drop-in Qwen3 GQA -> MLA conversion with Variance-Balanced RRR, LoRA, & Absorbed Decode.

Supports:
- Qwen3-specific per-head `q_norm` preserved intact (compatible with 4-bit bnb `q_proj`/`o_proj`).
- Partial-RoPE frequency pair selection (`freq_weighted`, `high_freq`, `norm`).
- Variance-Balanced Activation-Aware Reduced-Rank Regression (Cholesky + SVD on post-k_norm
  [K_nope, V] so high-norm low-frequency K_nope outliers never starve V in low-rank SVD).
- Optional `kv_heads_out=num_heads` (32 independent MLA heads initialized from 8 GQA heads)
  for 4x extra distillation expressivity at ZERO extra KV cache size.
- Optional LoRA adapters on frozen 4-bit `q_proj` and `o_proj` (FP32 master weights).
- Two RoPE cache layouts:
    * `shared_k_pe=True`  : True DeepSeek MLA (1 shared MQA RoPE head, PCA-aligned init).
    * `shared_k_pe=False` : Per-KV-head compact Partial-RoPE MLA.
- Exact Matrix-Absorbed Latent Decode (`seq_len == 1`) using batched `torch.bmm`.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from mla.attention import apply_rotary_cos_sin


class LoRALinear(nn.Module):
    """Lightweight LoRA adapter wrapping a frozen (e.g. 4-bit bnb) linear layer."""

    def __init__(
        self,
        base: nn.Module,
        rank: int,
        alpha: float = 4.0,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.base = base
        self.rank = rank
        self.alpha = alpha
        self.scale = alpha / rank
        in_features = base.in_features
        out_features = base.out_features
        device = next(base.parameters()).device
        self.lora_a = nn.Parameter(torch.empty(rank, in_features, device=device, dtype=dtype))
        self.lora_b = nn.Parameter(torch.zeros(out_features, rank, device=device, dtype=dtype))
        self.enabled: bool = True
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        if not self.enabled:
            return base_out
        lora_out = (x @ self.lora_a.to(x.dtype).T @ self.lora_b.to(x.dtype).T) * self.scale
        return base_out + lora_out


class Qwen3MLAAttention(nn.Module):
    """Drop-in replacement for `Qwen3Attention` using Multi-Head Latent Attention."""

    def __init__(
        self,
        config,
        layer_idx: int,
        kv_lora_rank: int,
        qk_rope_head_dim: int,
        shared_k_pe: bool = True,
        kv_heads_out: Optional[int] = None,
        rope_pair_indices: Optional[torch.Tensor] = None,
        absorbed_decode: bool = True,
    ) -> None:
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        self.kv_heads_out = kv_heads_out if kv_heads_out is not None else self.num_key_value_heads
        if self.num_heads % self.kv_heads_out != 0:
            raise ValueError(
                f"num_heads ({self.num_heads}) must be divisible by kv_heads_out ({self.kv_heads_out})"
            )
        self.num_key_value_groups = self.num_heads // self.kv_heads_out

        self.kv_lora_rank = kv_lora_rank
        self.qk_rope_head_dim = qk_rope_head_dim
        self.qk_nope_head_dim = self.head_dim - qk_rope_head_dim
        if self.qk_nope_head_dim <= 0 or qk_rope_head_dim % 2 != 0:
            raise ValueError(
                f"qk_rope_head_dim ({qk_rope_head_dim}) must be even and < head_dim ({self.head_dim})"
            )

        self.shared_k_pe = shared_k_pe
        # When shared_k_pe=False, k_pe is stored per original GQA KV head (always compact)
        self.k_pe_heads = 1 if shared_k_pe else self.num_key_value_heads
        self.k_pe_groups = self.num_heads // self.k_pe_heads
        self.k_pe_cache_dim = self.k_pe_heads * self.qk_rope_head_dim
        self.scaling = self.head_dim ** (-0.5)
        self.attention_dropout = getattr(config, "attention_dropout", 0.0)
        self.is_causal = True
        self.absorbed_decode = absorbed_decode
        self.sliding_window = None
        self._prefix_cache_override = None

        half = self.head_dim // 2
        n_pairs = qk_rope_head_dim // 2
        if rope_pair_indices is None:
            rope_pair_indices = torch.arange(n_pairs, dtype=torch.long)
        else:
            rope_pair_indices = rope_pair_indices.to(dtype=torch.long)
        rope_idx = torch.cat([rope_pair_indices, rope_pair_indices + half], dim=0)
        mask = torch.ones(self.head_dim, dtype=torch.bool)
        mask[rope_idx] = False
        nope_idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)

        self.register_buffer("rope_idx", rope_idx, persistent=True)
        self.register_buffer("nope_idx", nope_idx, persistent=True)
        self.register_buffer("v_out_scale", torch.tensor(1.0, dtype=torch.float32), persistent=True)

        self.q_proj: nn.Module = nn.Linear(
            self.hidden_size, self.num_heads * self.head_dim, bias=getattr(config, "attention_bias", False)
        )
        self.q_norm: nn.Module = nn.Identity()
        self.o_proj: nn.Module = nn.Linear(
            self.num_heads * self.head_dim, self.hidden_size, bias=getattr(config, "attention_bias", False)
        )

        self.kv_a_proj = nn.Linear(
            self.hidden_size, self.kv_lora_rank + self.k_pe_cache_dim, bias=False
        )
        self.kv_b_proj = nn.Linear(
            self.kv_lora_rank,
            self.kv_heads_out * (self.qk_nope_head_dim + self.head_dim),
            bias=False,
        )

    def _split_kv_b_weights(self, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        w = self.kv_b_proj.weight.to(dtype).view(
            self.kv_heads_out, self.qk_nope_head_dim + self.head_dim, self.kv_lora_rank
        )
        w_uk = w[:, : self.qk_nope_head_dim, :]
        w_uv = w[:, self.qk_nope_head_dim :, :] * self.v_out_scale.to(dtype)
        return w_uk, w_uv

    def _expand_kv(
        self, c_kv: torch.Tensor, k_pe_cached: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Expand compressed cache to [B, kv_heads_out, S, head_dim] for prefill SDPA."""
        batch_size, _, total_len, _ = c_kv.shape
        kv_exp = self.kv_b_proj(c_kv.squeeze(1)).view(
            batch_size, total_len, self.kv_heads_out, self.qk_nope_head_dim + self.head_dim
        ).transpose(1, 2)
        k_nope, value_states = torch.split(kv_exp, [self.qk_nope_head_dim, self.head_dim], dim=-1)
        value_states = value_states * self.v_out_scale.to(value_states.dtype)

        if self.shared_k_pe:
            k_pe = k_pe_cached.expand(-1, self.kv_heads_out, -1, -1)
        else:
            k_pe_base = k_pe_cached.squeeze(1).view(
                batch_size, total_len, self.k_pe_heads, self.qk_rope_head_dim
            ).transpose(1, 2)
            if self.kv_heads_out != self.k_pe_heads:
                rep = self.kv_heads_out // self.k_pe_heads
                k_pe = k_pe_base.repeat_interleave(rep, dim=1)
            else:
                k_pe = k_pe_base

        key_states = torch.cat((k_nope, k_pe), dim=-1)
        return key_states, value_states

    def _absorbed_decode_forward(
        self,
        q_nope: torch.Tensor,
        q_pe: torch.Tensor,
        c_kv: torch.Tensor,
        k_pe_cached: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Exact matrix-absorbed decode (zero K/V expansion across sequence length)."""
        batch_size, _, q_len, _ = q_nope.shape
        total_len = c_kv.shape[2]
        g = self.num_key_value_groups
        h_kv = self.kv_heads_out
        w_uk, w_uv = self._split_kv_b_weights(q_nope.dtype)

        q_nope_g = q_nope.view(batch_size, h_kv, g, q_len, self.qk_nope_head_dim)
        q_abs = torch.einsum("bhgqd,hdr->bhgqr", q_nope_g, w_uk).reshape(
            batch_size, self.num_heads * q_len, self.kv_lora_rank
        )
        c_kv_2d = c_kv.squeeze(1).to(q_nope.dtype)  # [B, S, d_c]
        scores_nope = torch.bmm(q_abs, c_kv_2d.transpose(1, 2)).view(
            batch_size, self.num_heads, q_len, total_len
        )

        if self.shared_k_pe:
            q_pe_flat = q_pe.reshape(batch_size, self.num_heads * q_len, self.qk_rope_head_dim)
            k_pe_2d = k_pe_cached.squeeze(1).to(q_pe.dtype)
            scores_pe = torch.bmm(q_pe_flat, k_pe_2d.transpose(1, 2)).view(
                batch_size, self.num_heads, q_len, total_len
            )
        else:
            q_pe_g = q_pe.view(batch_size, self.k_pe_heads, self.k_pe_groups * q_len, self.qk_rope_head_dim)
            k_pe_g = k_pe_cached.squeeze(1).to(q_pe.dtype).view(
                batch_size, total_len, self.k_pe_heads, self.qk_rope_head_dim
            ).permute(0, 2, 3, 1)
            scores_pe = torch.matmul(q_pe_g, k_pe_g).view(
                batch_size, self.num_heads, q_len, total_len
            )

        scores = (scores_nope + scores_pe) * self.scaling
        if attention_mask is not None:
            if attention_mask.dtype == torch.bool:
                scores = scores.masked_fill(~attention_mask, torch.finfo(scores.dtype).min)
            else:
                scores = scores + attention_mask

        attn_weights = F.softmax(scores, dim=-1, dtype=torch.float32).to(q_nope.dtype)
        latent_out = torch.bmm(
            attn_weights.reshape(batch_size, self.num_heads * q_len, total_len), c_kv_2d
        ).view(batch_size, h_kv, g, q_len, self.kv_lora_rank)

        attn_output = torch.einsum("bhgqr,hvr->bqhgv", latent_out, w_uv).reshape(
            batch_size, q_len, self.num_heads, self.head_dim
        ).contiguous()
        return attn_output

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor] = None,
        past_key_values=None,
        **kwargs,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        cache = past_key_values if past_key_values is not None else kwargs.get("cache")
        if cache is None and self._prefix_cache_override is not None:
            cache = self._prefix_cache_override
        batch_size, seq_length = hidden_states.shape[:-1]

        q_full = self.q_norm(
            self.q_proj(hidden_states).view(batch_size, seq_length, self.num_heads, self.head_dim)
        ).transpose(1, 2)
        q_nope = q_full.index_select(-1, self.nope_idx)
        q_pe = q_full.index_select(-1, self.rope_idx)

        compressed = self.kv_a_proj(hidden_states)
        c_kv, k_pe_raw = torch.split(compressed, [self.kv_lora_rank, self.k_pe_cache_dim], dim=-1)
        c_kv = c_kv.view(batch_size, 1, seq_length, self.kv_lora_rank)

        cos_full, sin_full = position_embeddings
        cos = cos_full.index_select(-1, self.rope_idx)
        sin = sin_full.index_select(-1, self.rope_idx)

        if self.shared_k_pe:
            k_pe = k_pe_raw.view(batch_size, 1, seq_length, self.qk_rope_head_dim)
            q_pe, k_pe = apply_rotary_cos_sin(q_pe, k_pe, cos, sin)
            k_pe_to_cache = k_pe
        else:
            k_pe = k_pe_raw.view(batch_size, seq_length, self.k_pe_heads, self.qk_rope_head_dim).transpose(1, 2)
            q_pe, k_pe = apply_rotary_cos_sin(q_pe, k_pe, cos, sin)
            k_pe_to_cache = k_pe.transpose(1, 2).reshape(batch_size, 1, seq_length, self.k_pe_cache_dim)

        if cache is not None:
            c_kv, k_pe_to_cache = cache.update(c_kv, k_pe_to_cache, self.layer_idx)

        if self.absorbed_decode and seq_length == 1 and cache is not None:
            attn_output = self._absorbed_decode_forward(
                q_nope, q_pe, c_kv, k_pe_to_cache, attention_mask=attention_mask
            )
        else:
            query_states = torch.cat((q_nope, q_pe), dim=-1)
            key_states, value_states = self._expand_kv(c_kv, k_pe_to_cache)
            from transformers.integrations.sdpa_attention import sdpa_attention_forward

            attn_output, _ = sdpa_attention_forward(
                self,
                query_states,
                key_states,
                value_states,
                attention_mask,
                dropout=self.attention_dropout if self.training else 0.0,
                scaling=self.scaling,
            )

        attn_output = attn_output.reshape(batch_size, seq_length, -1).contiguous()
        attn_output = self.o_proj(attn_output)
        return attn_output, None

    @staticmethod
    @torch.no_grad()
    def select_rope_pairs(
        q_calib: torch.Tensor,
        k_calib: torch.Tensor,
        n_pairs: int,
        num_key_value_groups: int,
        mode: str = "freq_weighted",
        rope_theta: float = 1_000_000.0,
    ) -> torch.Tensor:
        """Select n_pairs RoPE frequency pairs out of head_dim // 2.

        Modes:
        - 'freq_weighted': rank by |q_pair|*|k_pair| * theta_j (best zero-shot PPL on Qwen3).
        - 'high_freq': keep pairs [0 .. n_pairs-1] (highest angular frequencies theta_j).
        - 'norm': rank by |q_pair|*|k_pair| only (ablation baseline).
        """
        half = q_calib.shape[-1] // 2
        if mode == "high_freq":
            return torch.arange(n_pairs, dtype=torch.long, device=q_calib.device)

        k_rep = k_calib.repeat_interleave(num_key_value_groups, dim=1)
        q_mag = torch.sqrt(q_calib[..., :half].float().pow(2) + q_calib[..., half:].float().pow(2))
        k_mag = torch.sqrt(k_rep[..., :half].float().pow(2) + k_rep[..., half:].float().pow(2))
        score = (q_mag * k_mag).mean(dim=(0, 1))
        if mode == "freq_weighted":
            dim = half * 2
            inv_freq = 1.0 / (
                rope_theta ** (torch.arange(0, dim, 2, device=q_calib.device, dtype=torch.float32) / dim)
            )
            score = score * inv_freq
        elif mode != "norm":
            raise ValueError(f"Unknown rope_select mode: {mode}")
        top_idx = torch.topk(score, k=n_pairs, largest=True).indices
        return torch.sort(top_idx).values

    @classmethod
    @torch.no_grad()
    def from_qwen3_attention(
        cls,
        orig_attn: nn.Module,
        calib_x: torch.Tensor,
        kv_lora_rank: int,
        qk_rope_head_dim: int,
        shared_k_pe: bool = True,
        ridge_lambda: float = 1e-3,
        absorbed_decode: bool = True,
        compute_dtype: Optional[torch.dtype] = None,
        rope_select: str = "freq_weighted",
        balance_kv: bool = True,
        v_weight: float = 1.5,
        kv_heads_out: Optional[int] = None,
        q_lora_r: int = 0,
        o_lora_r: int = 0,
        q_lora_alpha: float = 4.0,
        o_lora_alpha: float = 4.0,
    ) -> tuple["Qwen3MLAAttention", dict]:
        """Convert a `Qwen3Attention` module to `Qwen3MLAAttention` via Variance-Balanced RRR.

        Args:
            balance_kv: Normalize K_nope and V Frobenius energies (weighted by sqrt(v_weight))
                before truncated SVD and unscale W_b back, preventing low-frequency K_nope
                outliers from starving V in tight latent ranks (e.g. r=128..256).
            kv_heads_out: Output heads of kv_b_proj (defaults to num_key_value_heads=8; set to
                num_attention_heads=32 for full DeepSeek-style per-head W_UK/W_UV capacity).
            q_lora_r / o_lora_r: Optional LoRA rank attached to frozen q_proj / o_proj.
        """
        device = calib_x.device
        dtype = compute_dtype if compute_dtype is not None else calib_x.dtype
        cfg = orig_attn.config
        h_q = cfg.num_attention_heads
        h_kv = cfg.num_key_value_heads
        head_dim = orig_attn.head_dim
        n_tok = calib_x.shape[0]
        target_kv_heads = kv_heads_out if kv_heads_out is not None else h_kv

        q_list, k_list, v_list = [], [], []
        bs = 1024
        for start in range(0, n_tok, bs):
            xb = calib_x[start : start + bs]
            q_list.append(orig_attn.q_norm(orig_attn.q_proj(xb).view(-1, h_q, head_dim)).float())
            k_list.append(orig_attn.k_norm(orig_attn.k_proj(xb).view(-1, h_kv, head_dim)).float())
            v_list.append(orig_attn.v_proj(xb).view(-1, h_kv, head_dim).float())
        q_all = torch.cat(q_list, dim=0)
        k_all = torch.cat(k_list, dim=0)
        v_all = torch.cat(v_list, dim=0)

        rope_theta = float(getattr(cfg, "rope_theta", 1_000_000.0))
        rope_pairs = cls.select_rope_pairs(
            q_all,
            k_all,
            n_pairs=qk_rope_head_dim // 2,
            num_key_value_groups=h_q // h_kv,
            mode=rope_select,
            rope_theta=rope_theta,
        )
        mla = cls(
            config=cfg,
            layer_idx=orig_attn.layer_idx,
            kv_lora_rank=kv_lora_rank,
            qk_rope_head_dim=qk_rope_head_dim,
            shared_k_pe=shared_k_pe,
            kv_heads_out=target_kv_heads,
            rope_pair_indices=rope_pairs.cpu(),
            absorbed_decode=absorbed_decode,
        ).to(device=device, dtype=dtype)

        # Reuse frozen base q_proj, q_norm, o_proj (optionally wrap with LoRA)
        mla.q_norm = orig_attn.q_norm
        mla.q_proj = (
            LoRALinear(orig_attn.q_proj, rank=q_lora_r, alpha=q_lora_alpha, dtype=dtype)
            if q_lora_r > 0
            else orig_attn.q_proj
        )
        mla.o_proj = (
            LoRALinear(orig_attn.o_proj, rank=o_lora_r, alpha=o_lora_alpha, dtype=dtype)
            if o_lora_r > 0
            else orig_attn.o_proj
        )

        rope_idx = mla.rope_idx
        nope_idx = mla.nope_idx
        k_nope = k_all.index_select(-1, nope_idx)  # [N, h_kv, nope_dim]
        k_pe = k_all.index_select(-1, rope_idx)    # [N, h_kv, rope_dim]

        # Variance-balanced target scaling so K_nope outliers do not starve V
        if balance_kv:
            k_norm_val = k_nope.norm().clamp(min=1e-6)
            v_norm_val = v_all.norm().clamp(min=1e-6)
            scale_k = 1.0
            scale_v = float((k_norm_val / v_norm_val).item() * math.sqrt(v_weight))
        else:
            scale_k, scale_v = 1.0, 1.0

        y_kv_bal = torch.cat((k_nope * scale_k, v_all * scale_v), dim=-1).reshape(n_tok, -1)
        if shared_k_pe:
            # Align head signs toward dominant head direction before averaging to avoid cancellation
            ref_head = k_pe[:, 0:1, :]
            dots = (k_pe * ref_head).sum(dim=(0, 2), keepdim=True)
            signs = torch.where(dots >= 0, 1.0, -1.0)
            y_pe = (k_pe * signs).mean(dim=1)  # [N, rope_dim]
        else:
            y_pe = k_pe.reshape(n_tok, -1)

        x_f = calib_x.float()
        xtx = x_f.T @ x_f
        reg = ridge_lambda * xtx.diagonal().mean().clamp(min=1e-6)
        xtx_reg = xtx + reg * torch.eye(x_f.shape[1], device=device, dtype=torch.float32)

        l_chol = torch.linalg.cholesky(xtx_reg)
        w_kv_ols = torch.cholesky_solve(x_f.T @ y_kv_bal, l_chol)  # [D, h_kv*(nope+head_dim)]
        w_pe_ols = torch.cholesky_solve(x_f.T @ y_pe, l_chol)      # [D, M_pe]

        s_mat = l_chol.T @ w_kv_ols
        _, sv, vh = torch.linalg.svd(s_mat, full_matrices=False)
        r = min(kv_lora_rank, vh.shape[0])
        v_r = vh[:r, :]  # [r, M_kv]

        w_a_kv_raw = (w_kv_ols @ v_r.T).T  # [r, D]
        w_b_bal = v_r.T.view(h_kv, mla.qk_nope_head_dim + head_dim, r)  # [h_kv, nope+head_dim, r]

        # Unscaled weights in original K_nope/V coordinates for reconstruction diagnostics
        w_b_unscaled = w_b_bal.clone()
        w_b_unscaled[:, : mla.qk_nope_head_dim, :] /= scale_k
        w_b_unscaled[:, mla.qk_nope_head_dim :, :] /= scale_v

        # Factor 1/scale_v out into non-trainable v_out_scale + per-column RMS balancing
        mla.v_out_scale.fill_(1.0 / scale_v)
        w_b_store = w_b_bal.clone()
        w_b_store[:, : mla.qk_nope_head_dim, :] /= scale_k

        if target_kv_heads != h_kv:
            rep = target_kv_heads // h_kv
            w_b_full = w_b_store.repeat_interleave(rep, dim=0).reshape(-1, r)
        else:
            w_b_full = w_b_store.reshape(-1, r)

        a_rms = w_a_kv_raw.pow(2).mean(dim=1).sqrt().clamp(min=1e-6)
        b_rms = w_b_full.pow(2).mean(dim=0).sqrt().clamp(min=1e-6)
        col_scale = torch.sqrt(a_rms / b_rms).clamp(min=1e-4, max=1e4)
        w_a_kv = w_a_kv_raw / col_scale.unsqueeze(1)
        w_b_full = w_b_full * col_scale.unsqueeze(0)

        w_a_pe = w_pe_ols.T  # [M_pe, D]

        mla.kv_a_proj.weight.zero_()
        mla.kv_b_proj.weight.zero_()
        mla.kv_a_proj.weight[:r].copy_(w_a_kv.to(dtype))
        mla.kv_a_proj.weight[kv_lora_rank:].copy_(w_a_pe.to(dtype))
        mla.kv_b_proj.weight[:, :r].copy_(w_b_full.to(dtype))

        # Reconstruction diagnostics in original unscaled coordinates
        y_kv_orig = torch.cat((k_nope, v_all), dim=-1).reshape(n_tok, -1)
        y_kv_hat = (x_f @ w_a_kv_raw.T) @ w_b_unscaled.reshape(-1, r).T
        y_kv_hat_3d = y_kv_hat.view(n_tok, h_kv, mla.qk_nope_head_dim + head_dim)
        rel_err_k = (y_kv_hat_3d[:, :, : mla.qk_nope_head_dim] - k_nope).norm() / k_nope.norm().clamp(min=1e-8)
        rel_err_v = (y_kv_hat_3d[:, :, mla.qk_nope_head_dim :] - v_all).norm() / v_all.norm().clamp(min=1e-8)
        rel_err_kv = (y_kv_hat - y_kv_orig).norm() / y_kv_orig.norm().clamp(min=1e-8)
        energy_retained = (sv[:r].pow(2).sum() / sv.pow(2).sum().clamp(min=1e-8)).item()

        y_pe_hat = x_f @ w_a_pe.T
        if shared_k_pe:
            rel_err_pe = (y_pe_hat.unsqueeze(1) - k_pe).norm() / k_pe.norm().clamp(min=1e-8)
        else:
            rel_err_pe = (y_pe_hat - y_pe).norm() / y_pe.norm().clamp(min=1e-8)

        stats = {
            "layer_idx": orig_attn.layer_idx,
            "kv_lora_rank": kv_lora_rank,
            "qk_rope_head_dim": qk_rope_head_dim,
            "shared_k_pe": shared_k_pe,
            "kv_heads_out": target_kv_heads,
            "balance_kv": balance_kv,
            "svd_energy_retained": round(energy_retained, 4),
            "kv_nope_v_rel_err": round(rel_err_kv.item(), 4),
            "k_nope_rel_err": round(rel_err_k.item(), 4),
            "v_rel_err": round(rel_err_v.item(), 4),
            "k_pe_rel_err": round(rel_err_pe.item(), 4),
            "q_lora_r": q_lora_r,
            "q_lora_scale": round(q_lora_alpha / q_lora_r, 4) if q_lora_r > 0 else 0.0,
            "o_lora_r": o_lora_r,
            "o_lora_scale": round(o_lora_alpha / o_lora_r, 4) if o_lora_r > 0 else 0.0,
            "v_out_scale": round(1.0 / scale_v, 6),
            "kv_a_rms": round(w_a_kv.pow(2).mean().sqrt().item(), 5),
            "kv_b_rms": round(w_b_full.pow(2).mean().sqrt().item(), 5),
        }
        return mla, stats
