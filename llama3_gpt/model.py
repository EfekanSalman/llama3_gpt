"""
model.py
--------
Llama-3-style causal language model built with PyTorch.

Key architectural upgrades over a vanilla GPT:

1.  RMSNorm  (Root Mean Square Normalisation)
    ─────────────────────────────────────────
    Classic LayerNorm re-centres AND re-scales activations:
        y = γ · (x − μ) / √(σ² + ε) + β

    RMSNorm drops the mean-centring step entirely:
        y = γ · x / RMS(x),   RMS(x) = √(mean(x²) + ε)

    Why?  The mean-shift in LayerNorm is empirically unnecessary for
    Transformers (Zhang & Sennrich, 2019).  Removing it saves ~40 % of
    the normalisation compute and removes the β bias parameter.
    Llama, Mistral, Gemma all use RMSNorm.

2.  RoPE  (Rotary Position Embeddings)
    ────────────────────────────────────
    Absolute positional embeddings (sinusoidal or learned) are added to
    token embeddings once and then degrade as depth grows.

    RoPE instead *rotates* Q and K vectors in complex space by an angle
    proportional to their absolute position before the dot-product.
    This means:
        <Q_m, K_n>  naturally encodes relative position (m − n).
    Benefits:
    •  Relative distances are explicit in attention scores.
    •  Context-length extrapolation is possible (especially with a high
       rope_theta, e.g. 500 000 as used by Llama-3).
    •  No extra embedding parameters.

3.  SwiGLU  (Swish-Gated Linear Unit)
    ────────────────────────────────────
    Classic FFN:   FFN(x) = ReLU(xW₁ + b₁)W₂ + b₂

    SwiGLU splits the hidden layer into two parallel projections and
    uses one as a *gate*:
        SwiGLU(x) = (x·W₁) ⊙ SiLU(x·W_gate)

    Why SiLU (σ(x)·x) as the gate?  It is smooth, non-monotonic, and
    empirically outperforms GeLU in large-scale settings (Noam, 2020).
    SwiGLU is used by Llama, PaLM, and Gemini.
    To keep total FLOPs ≈ classic 4× FFN, we set hidden = 8/3 · d_model.

4.  Grouped-Query Attention (GQA)  — optional future extension.
    Current implementation uses standard MHA for clarity but is
    structured to make the GQA swap trivial.
"""

from __future__ import annotations

import logging
import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from llama3_gpt.config import ModelConfig

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Normalisation
# ─────────────────────────────────────────────────────────────────────────────


class RMSNorm(nn.Module):
    """
    Root Mean Square Layer Normalisation.

    Args:
        dim:     Feature dimension to normalise over.
        eps:     Small constant for numerical stability.
    """

    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))  # Learnable scale γ

    def _norm(self, x: torch.Tensor) -> torch.Tensor:
        # x: (..., dim)  →  normalised to unit RMS
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Cast to float32 for numerical precision, then cast back
        normed = self._norm(x.float()).to(x.dtype)
        return normed * self.weight


# ─────────────────────────────────────────────────────────────────────────────
# Rotary Position Embeddings
# ─────────────────────────────────────────────────────────────────────────────


def build_rope_cache(
    seq_len: int,
    head_dim: int,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
    theta: float = 500_000.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Pre-compute cosine / sine rotation matrices for RoPE.

    The rotation frequency for dimension pair (2i, 2i+1) is:
        θᵢ = base^(−2i / head_dim)

    Returns:
        cos, sin — shape (seq_len, head_dim // 2)
    """
    # Frequency bands: (head_dim / 2,)
    inv_freq = 1.0 / (
        theta ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim)
    )
    # Outer product: positions × frequencies  →  (seq_len, head_dim / 2)
    positions = torch.arange(seq_len, device=device, dtype=dtype)
    freqs = torch.outer(positions, inv_freq)  # (T, D/2)

    # Duplicate so cos/sin cover all head_dim channels
    cos = torch.cos(freqs)  # (T, D/2)
    sin = torch.sin(freqs)  # (T, D/2)
    return cos, sin


def apply_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """
    Apply rotary embeddings to a query or key tensor.

    Rotation in 2-D complex plane (each pair of dims):
        [x1, x2] → [x1·cos − x2·sin,  x1·sin + x2·cos]

    Args:
        x:   (B, n_heads, T, head_dim)
        cos: (T, head_dim // 2)  — broadcast over B, n_heads
        sin: (T, head_dim // 2)

    Returns:
        Rotated tensor with same shape as x.
    """
    # Split into even/odd interleaved pairs
    x1 = x[..., ::2]   # (B, H, T, D/2)  — even dims
    x2 = x[..., 1::2]  # (B, H, T, D/2)  — odd dims

    # cos/sin: (T, D/2) → (1, 1, T, D/2) for broadcasting
    cos = cos.unsqueeze(0).unsqueeze(0)
    sin = sin.unsqueeze(0).unsqueeze(0)

    # Rotate
    rotated_x1 = x1 * cos - x2 * sin
    rotated_x2 = x1 * sin + x2 * cos

    # Interleave back into (..., head_dim)
    rotated = torch.stack([rotated_x1, rotated_x2], dim=-1)
    return rotated.flatten(start_dim=-2)


# ─────────────────────────────────────────────────────────────────────────────
# Feed-Forward Network (SwiGLU)
# ─────────────────────────────────────────────────────────────────────────────


class SwiGLUFFN(nn.Module):
    """
    Feed-Forward block with SwiGLU activation.

    Architecture:
        gate_proj  → W_gate ∈ ℝ^(d_model × hidden)
        up_proj    → W_up   ∈ ℝ^(d_model × hidden)
        down_proj  → W_down ∈ ℝ^(hidden × d_model)

        out = down_proj( SiLU(gate_proj(x)) ⊙ up_proj(x) )

    No bias terms (Llama convention — reduces parameters and often
    performs equally well or better on large-scale training).
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        hidden = config.ffn_hidden_dim
        self.gate_proj = nn.Linear(config.d_model, hidden, bias=False)
        self.up_proj   = nn.Linear(config.d_model, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, config.d_model, bias=False)
        self.dropout   = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # SwiGLU: element-wise gate applied before down-projection
        return self.dropout(
            self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))
        )


# ─────────────────────────────────────────────────────────────────────────────
# Multi-Head Causal Self-Attention with RoPE
# ─────────────────────────────────────────────────────────────────────────────


class CausalSelfAttention(nn.Module):
    """
    Multi-head causal self-attention with Rotary Position Embeddings.

    Memory optimisation — Flash Attention:
    ───────────────────────────────────────
    The classic attention implementation materialises the full (T, T)
    attention weight matrix in GPU SRAM:
        memory ∝ B × H × T²   →  grows *quadratically* with sequence length

    For T=512, B=32, H=8 in bfloat16 this is already ~1 GB for attention
    weights alone, plus another ~1 GB for gradients.

    ``F.scaled_dot_product_attention`` (PyTorch ≥ 2.0) dispatches to the
    Flash Attention kernel when possible.  Flash Attention uses a tiled,
    online softmax algorithm that:
        •  Never materialises the full T×T matrix — O(T) memory instead of O(T²).
        •  Is 2–4× faster than naive attention due to fewer HBM reads/writes.
        •  Handles the causal mask for free via the ``is_causal=True`` flag,
           removing the need for the large causal_mask buffer.

    The fallback (no Flash Attention) still works correctly but uses more memory.

    Args:
        config: ModelConfig instance.
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        assert config.d_model % config.n_heads == 0

        self.n_heads    = config.n_heads
        self.head_dim   = config.head_dim
        self.d_model    = config.d_model
        self.dropout_p  = config.dropout

        # Fused QKV projection — one matmul instead of three (cache-friendly)
        self.qkv_proj   = nn.Linear(config.d_model, 3 * config.d_model, bias=False)
        self.out_proj    = nn.Linear(config.d_model, config.d_model, bias=False)
        self.resid_drop  = nn.Dropout(config.dropout)

        # Detect Flash Attention support once at construction time
        # F.scaled_dot_product_attention uses FlashAttention when:
        #   1. Running on CUDA
        #   2. dtype is float16 or bfloat16
        #   3. No custom attention mask is passed (is_causal=True handles it)
        self._use_flash = hasattr(F, "scaled_dot_product_attention")

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            x:   (B, T, d_model)
            cos: (T, head_dim // 2)
            sin: (T, head_dim // 2)

        Returns:
            Output tensor of shape (B, T, d_model).
        """
        B, T, C = x.shape

        # ── QKV projection ──────────────────────────────────────────────────
        qkv = self.qkv_proj(x)                       # (B, T, 3·C)
        q, k, v = qkv.split(self.d_model, dim=-1)    # each (B, T, C)

        # Reshape to (B, n_heads, T, head_dim)
        def split_heads(t: torch.Tensor) -> torch.Tensor:
            return t.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        q, k, v = split_heads(q), split_heads(k), split_heads(v)

        # ── Apply RoPE to Q and K only ──────────────────────────────────────
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        # ── Attention ───────────────────────────────────────────────────────
        if self._use_flash:
            # Flash Attention path — O(T) memory, no explicit T×T matrix
            # dropout_p=0 during eval (model.eval() sets self.training=False)
            dropout_p = self.dropout_p if self.training else 0.0
            out = F.scaled_dot_product_attention(
                q, k, v,
                attn_mask=None,   # is_causal=True handles the causal mask
                dropout_p=dropout_p,
                is_causal=True,
            )
        else:
            # Fallback: standard O(T²) attention — still correct, uses more VRAM
            scale        = math.sqrt(self.head_dim)
            attn_weights = (q @ k.transpose(-2, -1)) / scale      # (B, H, T, T)
            causal_mask  = torch.ones(T, T, device=x.device, dtype=torch.bool).triu(1)
            attn_weights = attn_weights.masked_fill(causal_mask, float("-inf"))
            attn_weights = F.softmax(attn_weights, dim=-1)
            if self.training and self.dropout_p > 0:
                attn_weights = F.dropout(attn_weights, p=self.dropout_p)
            out = attn_weights @ v                                  # (B, H, T, head_dim)

        # ── Merge heads and project ──────────────────────────────────────────
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_drop(self.out_proj(out))


# ─────────────────────────────────────────────────────────────────────────────
# Transformer Block
# ─────────────────────────────────────────────────────────────────────────────


class TransformerBlock(nn.Module):
    """
    Single Llama-3-style transformer block.

    Supports gradient checkpointing via the ``gradient_checkpointing``
    instance flag, set by ``Llama3GPT.enable_gradient_checkpointing()``.
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.norm1 = RMSNorm(config.d_model, config.norm_eps)
        self.attn  = CausalSelfAttention(config)
        self.norm2 = RMSNorm(config.d_model, config.norm_eps)
        self.ffn   = SwiGLUFFN(config)
        self.gradient_checkpointing = False  # toggled by model method

    def _forward_impl(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), cos, sin)
        x = x + self.ffn(self.norm2(x))
        return x

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        if self.gradient_checkpointing and self.training:
            # use_reentrant=False is the modern API — avoids autograd issues
            # with non-tensor inputs (cos, sin) by passing them as args.
            return checkpoint(
                self._forward_impl, x, cos, sin, use_reentrant=False
            )
        return self._forward_impl(x, cos, sin)


# ─────────────────────────────────────────────────────────────────────────────
# Full Language Model
# ─────────────────────────────────────────────────────────────────────────────


class Llama3GPT(nn.Module):
    """
    Llama-3-style causal language model.

    Architecture overview:
        Token embedding → N × TransformerBlock → RMSNorm → LM head (tied weights)

    Weight tying (embedding ↔ LM head) halves the vocabulary parameter count
    and is standard in GPT / Llama models.

    Args:
        config: ModelConfig instance.
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config

        self.tok_emb = nn.Embedding(config.vocab_size, config.d_model)
        self.blocks  = nn.ModuleList(
            [TransformerBlock(config) for _ in range(config.n_layers)]
        )
        self.norm_out = RMSNorm(config.d_model, config.norm_eps)
        self.lm_head  = nn.Linear(config.d_model, config.vocab_size, bias=False)

        # Weight tying: share parameters between embedding and LM head
        self.lm_head.weight = self.tok_emb.weight

        # Pre-compute RoPE cache for the maximum context length
        cos, sin = build_rope_cache(
            seq_len=config.context_length,
            head_dim=config.head_dim,
            device=torch.device("cpu"),
            theta=config.rope_theta,
        )
        self.register_buffer("rope_cos", cos)  # (T_max, D/2)
        self.register_buffer("rope_sin", sin)

        # Initialise weights (GPT-2 style)
        self.apply(self._init_weights)

    # ── Weight initialisation ────────────────────────────────────────────────

    def _init_weights(self, module: nn.Module) -> None:
        """
        Standard GPT-2 initialisation:
        •  Normal(0, 0.02) for linear and embedding weights.
        •  Zero bias where present.
        •  Scale residual projections by 1/√(2 · n_layers) so that the
           signal variance stays bounded as depth increases.
        """
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

        # Scale output projections of each sub-layer
        for name, param in module.named_parameters():
            if name in ("out_proj.weight", "down_proj.weight"):
                nn.init.normal_(
                    param,
                    mean=0.0,
                    std=0.02 / math.sqrt(2 * self.config.n_layers),
                )

    def enable_gradient_checkpointing(self) -> None:
        """
        Enable gradient checkpointing on all TransformerBlocks.

        How it works:
            During the forward pass, activations (the tensors saved for
            backprop) are NOT stored.  Instead, during the backward pass,
            each block's forward is re-run from its INPUT to recompute the
            activations needed for the gradient calculation.

        Cost/benefit:
            •  ~30 % more FLOPs  (each block's forward runs twice).
            •  ~60 % less activation memory  (only inputs are kept, not
               intermediate tensors like Q, K, V, attention weights, FFN
               hidden states).

        This is the single most effective lever for fitting larger models
        or batch sizes on memory-constrained GPUs.
        """
        for block in self.blocks:
            block.gradient_checkpointing = True
        logger.info("Gradient checkpointing enabled on %d blocks.", len(self.blocks))

    # ── Forward pass ─────────────────────────────────────────────────────────

    def forward(
        self,
        idx: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Args:
            idx:     Token indices, shape (B, T).
            targets: Target indices for loss computation, shape (B, T).
                     Pass None during inference.

        Returns:
            logits: (B, T, vocab_size)
            loss:   Scalar cross-entropy loss, or None if targets is None.
        """
        B, T = idx.shape
        assert T <= self.config.context_length, (
            f"Sequence length {T} exceeds context_length {self.config.context_length}"
        )

        # Token embeddings — no positional embedding added here (RoPE handles it)
        x = self.tok_emb(idx)  # (B, T, d_model)

        # Fetch the pre-computed RoPE frequencies for current length
        cos = self.rope_cos[:T]  # (T, D/2)
        sin = self.rope_sin[:T]

        # Transformer blocks
        for block in self.blocks:
            x = block(x, cos, sin)

        x = self.norm_out(x)
        logits = self.lm_head(x)  # (B, T, vocab_size)

        loss: Optional[torch.Tensor] = None
        if targets is not None:
            # Flatten (B, T) → (B·T,) for cross-entropy
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=-1,
            )
        return logits, loss

    # ── Generation ───────────────────────────────────────────────────────────

    @torch.inference_mode()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
    ) -> torch.Tensor:
        """
        Auto-regressive token generation.

        Args:
            idx:            Prompt token tensor, shape (B, T).
            max_new_tokens: Number of tokens to generate.
            temperature:    Softmax temperature (lower = more deterministic).
            top_k:          If set, restrict sampling to top-k logits.

        Returns:
            Extended token tensor, shape (B, T + max_new_tokens).
        """
        for _ in range(max_new_tokens):
            # Crop context to maximum window
            idx_cond = idx[:, -self.config.context_length:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature  # (B, vocab_size)

            if top_k is not None:
                # Zero out logits below the k-th largest value
                top_values, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < top_values[:, [-1]]] = float("-inf")

            probs = F.softmax(logits, dim=-1)
            next_tok = torch.multinomial(probs, num_samples=1)  # (B, 1)
            idx = torch.cat([idx, next_tok], dim=1)

        return idx

    # ── Utility ──────────────────────────────────────────────────────────────

    def num_parameters(self, exclude_embeddings: bool = True) -> int:
        """Return total trainable parameter count."""
        total = sum(p.numel() for p in self.parameters() if p.requires_grad)
        if exclude_embeddings:
            emb = self.tok_emb.weight.numel()
            total -= emb
        return total