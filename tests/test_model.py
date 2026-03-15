"""
tests/test_model.py
-------------------
Unit tests for the Llama3GPT model and its sub-components.

Strategy:
    •  Each component is tested in isolation (unit tests).
    •  Tests use tiny configs to keep runtime under 1 second on CPU.
    •  Shape assertions are primary — they catch most implementation bugs
       before expensive training runs.
    •  Numerical assertions (loss is finite, gradients flow) catch NaN /
       infinity pathologies that shape checks miss.
"""

from __future__ import annotations

import math
import unittest

import torch

from llama3_gpt.config import ModelConfig
from llama3_gpt.model import (
    Llama3GPT,
    RMSNorm,
    SwiGLUFFN,
    CausalSelfAttention,
    TransformerBlock,
    apply_rope,
    build_rope_cache,
)


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────


def tiny_config() -> ModelConfig:
    """Minimal config for fast CPU tests."""
    return ModelConfig(
        vocab_size=256,
        context_length=32,
        d_model=64,
        n_heads=4,
        n_layers=2,
        ffn_multiple_of=16,
        dropout=0.0,
    )


# ─────────────────────────────────────────────────────────────────────────────
# RMSNorm
# ─────────────────────────────────────────────────────────────────────────────


class TestRMSNorm(unittest.TestCase):

    def setUp(self):
        self.dim  = 64
        self.norm = RMSNorm(self.dim, eps=1e-5)
        self.x    = torch.randn(2, 16, self.dim)

    def test_output_shape(self):
        """RMSNorm must not change the tensor shape."""
        out = self.norm(self.x)
        self.assertEqual(out.shape, self.x.shape)

    def test_learnable_scale(self):
        """RMSNorm must have exactly one trainable parameter (γ)."""
        params = list(self.norm.parameters())
        self.assertEqual(len(params), 1)
        self.assertEqual(params[0].shape, torch.Size([self.dim]))

    def test_no_bias(self):
        """RMSNorm must NOT have a bias parameter."""
        for name, _ in self.norm.named_parameters():
            self.assertNotEqual(name, "bias")

    def test_unit_rms_after_norm(self):
        """
        After normalisation the RMS of each vector should be ≈ 1
        (when the learnable scale γ is initialised to ones).
        """
        with torch.no_grad():
            out  = self.norm(self.x)
            rms  = out.pow(2).mean(dim=-1).sqrt()
            # Should be ≈ 1.0 since γ is init'd to ones
            self.assertTrue(torch.allclose(rms, torch.ones_like(rms), atol=1e-4))

    def test_output_is_finite(self):
        out = self.norm(self.x)
        self.assertTrue(torch.isfinite(out).all())


# ─────────────────────────────────────────────────────────────────────────────
# RoPE
# ─────────────────────────────────────────────────────────────────────────────


class TestRoPE(unittest.TestCase):

    def setUp(self):
        self.seq_len  = 32
        self.head_dim = 16
        self.n_heads  = 4
        self.B        = 2
        self.cos, self.sin = build_rope_cache(
            self.seq_len, self.head_dim, device=torch.device("cpu")
        )

    def test_cache_shape(self):
        """RoPE cache should be (seq_len, head_dim // 2)."""
        self.assertEqual(self.cos.shape, (self.seq_len, self.head_dim // 2))
        self.assertEqual(self.sin.shape, (self.seq_len, self.head_dim // 2))

    def test_apply_rope_shape(self):
        """apply_rope must return the same shape as the input Q/K tensor."""
        q = torch.randn(self.B, self.n_heads, self.seq_len, self.head_dim)
        out = apply_rope(q, self.cos, self.sin)
        self.assertEqual(out.shape, q.shape)

    def test_apply_rope_preserves_norm(self):
        """
        Rotation is an isometry — it must preserve the ℓ₂ norm of each vector.
        """
        q   = torch.randn(self.B, self.n_heads, self.seq_len, self.head_dim)
        out = apply_rope(q, self.cos, self.sin)
        norms_in  = q.norm(dim=-1)
        norms_out = out.norm(dim=-1)
        self.assertTrue(torch.allclose(norms_in, norms_out, atol=1e-5))

    def test_apply_rope_is_finite(self):
        q   = torch.randn(self.B, self.n_heads, self.seq_len, self.head_dim)
        out = apply_rope(q, self.cos, self.sin)
        self.assertTrue(torch.isfinite(out).all())


# ─────────────────────────────────────────────────────────────────────────────
# SwiGLU FFN
# ─────────────────────────────────────────────────────────────────────────────


class TestSwiGLUFFN(unittest.TestCase):

    def setUp(self):
        self.cfg = tiny_config()
        self.ffn = SwiGLUFFN(self.cfg)
        self.x   = torch.randn(2, 16, self.cfg.d_model)

    def test_output_shape(self):
        out = self.ffn(self.x)
        self.assertEqual(out.shape, self.x.shape)

    def test_three_linear_layers(self):
        """SwiGLU FFN must have exactly gate_proj, up_proj, down_proj."""
        names = {name for name, _ in self.ffn.named_modules() if "proj" in name}
        self.assertSetEqual(names, {"gate_proj", "up_proj", "down_proj"})

    def test_no_bias(self):
        for name, param in self.ffn.named_parameters():
            self.assertFalse(name.endswith("bias"), f"Unexpected bias: {name}")

    def test_output_is_finite(self):
        out = self.ffn(self.x)
        self.assertTrue(torch.isfinite(out).all())


# ─────────────────────────────────────────────────────────────────────────────
# CausalSelfAttention
# ─────────────────────────────────────────────────────────────────────────────


class TestCausalSelfAttention(unittest.TestCase):

    def setUp(self):
        self.cfg   = tiny_config()
        self.attn  = CausalSelfAttention(self.cfg)
        T          = self.cfg.context_length
        head_dim   = self.cfg.head_dim
        self.cos, self.sin = build_rope_cache(T, head_dim, torch.device("cpu"))
        self.x     = torch.randn(2, T, self.cfg.d_model)

    def test_output_shape(self):
        out = self.attn(self.x, self.cos, self.sin)
        self.assertEqual(out.shape, self.x.shape)

    def test_causal_mask_is_buffer(self):
        """Causal mask must be registered as a non-parameter buffer."""
        buffers = dict(self.attn.named_buffers())
        self.assertIn("causal_mask", buffers)

    def test_causal_mask_upper_triangular(self):
        mask = self.attn.causal_mask
        T    = self.cfg.context_length
        # Upper triangle (excluding diagonal) should be True (masked)
        for i in range(T):
            for j in range(T):
                if j > i:
                    self.assertTrue(mask[i, j].item())
                else:
                    self.assertFalse(mask[i, j].item())

    def test_output_is_finite(self):
        out = self.attn(self.x, self.cos, self.sin)
        self.assertTrue(torch.isfinite(out).all())


# ─────────────────────────────────────────────────────────────────────────────
# Full model
# ─────────────────────────────────────────────────────────────────────────────


class TestLlama3GPT(unittest.TestCase):

    def setUp(self):
        self.cfg   = tiny_config()
        self.model = Llama3GPT(self.cfg)
        self.B, self.T = 2, 16
        self.idx   = torch.randint(0, self.cfg.vocab_size, (self.B, self.T))

    def test_logits_shape(self):
        logits, loss = self.model(self.idx)
        self.assertEqual(logits.shape, (self.B, self.T, self.cfg.vocab_size))
        self.assertIsNone(loss)

    def test_loss_is_scalar(self):
        targets      = torch.randint(0, self.cfg.vocab_size, (self.B, self.T))
        _, loss      = self.model(self.idx, targets=targets)
        self.assertEqual(loss.shape, torch.Size([]))

    def test_loss_is_finite(self):
        targets = torch.randint(0, self.cfg.vocab_size, (self.B, self.T))
        _, loss = self.model(self.idx, targets=targets)
        self.assertTrue(loss.isfinite())

    def test_loss_is_positive(self):
        targets = torch.randint(0, self.cfg.vocab_size, (self.B, self.T))
        _, loss = self.model(self.idx, targets=targets)
        self.assertGreater(loss.item(), 0.0)

    def test_initial_loss_near_log_vocab(self):
        """
        At random initialisation, cross-entropy ≈ log(vocab_size).
        Significant deviation indicates broken weight initialisation.
        """
        targets  = torch.randint(0, self.cfg.vocab_size, (self.B, self.T))
        _, loss  = self.model(self.idx, targets=targets)
        expected = math.log(self.cfg.vocab_size)
        self.assertAlmostEqual(loss.item(), expected, delta=1.0)

    def test_weight_tying(self):
        """Embedding weights and LM-head weights must share the same storage."""
        self.assertIs(self.model.tok_emb.weight, self.model.lm_head.weight)

    def test_gradients_flow(self):
        """Backprop must produce non-zero, finite gradients on every parameter."""
        targets = torch.randint(0, self.cfg.vocab_size, (self.B, self.T))
        _, loss = self.model(self.idx, targets=targets)
        loss.backward()
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.assertIsNotNone(param.grad, f"No grad for {name}")
                self.assertTrue(
                    param.grad.isfinite().all(), f"Non-finite grad in {name}"
                )

    def test_generation_shape(self):
        """generate() must extend the sequence by max_new_tokens."""
        prompt    = torch.randint(0, self.cfg.vocab_size, (1, 4))
        generated = self.model.generate(prompt, max_new_tokens=8, temperature=1.0)
        self.assertEqual(generated.shape, (1, 12))

    def test_context_length_exceeded_raises(self):
        """Feeding a sequence longer than context_length must raise AssertionError."""
        too_long = torch.randint(
            0, self.cfg.vocab_size, (1, self.cfg.context_length + 1)
        )
        with self.assertRaises(AssertionError):
            self.model(too_long)

    def test_num_parameters_positive(self):
        self.assertGreater(self.model.num_parameters(), 0)


# ─────────────────────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────────────────────


class TestModelConfig(unittest.TestCase):

    def test_head_dim_correct(self):
        cfg = ModelConfig(d_model=512, n_heads=8)
        self.assertEqual(cfg.head_dim, 64)

    def test_indivisible_heads_raises(self):
        cfg = ModelConfig(d_model=65, n_heads=8)
        with self.assertRaises(AssertionError):
            _ = cfg.head_dim

    def test_ffn_hidden_dim_aligned(self):
        cfg = ModelConfig(d_model=512, ffn_multiple_of=256)
        self.assertEqual(cfg.ffn_hidden_dim % 256, 0)

    def test_ffn_hidden_dim_positive(self):
        cfg = ModelConfig(d_model=64, ffn_multiple_of=16)
        self.assertGreater(cfg.ffn_hidden_dim, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)