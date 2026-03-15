"""
tokenizer.py
------------
Unified sub-word tokenizer abstraction over tiktoken and HuggingFace tokenizers.

Why move from character-level to BPE?
──────────────────────────────────────
Character-level models must:
    •  Compress the full meaning of a word across many token steps.
    •  Learn from thousands of characters of context just to handle morphology.

BPE (Byte Pair Encoding) merges the most frequent character pairs iteratively,
producing sub-word units that:
    •  Naturally represent morphemes ("un", "happy", "ness").
    •  Reduce sequence length by ~4× on English text, allowing the fixed
       context window to cover more semantic content.
    •  Handle unknown words gracefully via byte-level fallback (GPT-2 / tiktoken).

This module provides a thin, uniform interface so the rest of the codebase is
agnostic to the underlying tokenizer implementation (Liskov Substitution
Principle).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List, Optional

import torch


# ─────────────────────────────────────────────────────────────────────────────
# Abstract base — enforces a stable interface (ISP / LSP)
# ─────────────────────────────────────────────────────────────────────────────


class BaseTokenizer(ABC):
    """Abstract interface that every concrete tokenizer must satisfy."""

    @property
    @abstractmethod
    def vocab_size(self) -> int:
        """Number of tokens in the vocabulary."""

    @property
    @abstractmethod
    def pad_id(self) -> int:
        """Padding token id (used to fill incomplete batches)."""

    @property
    @abstractmethod
    def eos_id(self) -> int:
        """End-of-sequence token id."""

    @property
    @abstractmethod
    def bos_id(self) -> Optional[int]:
        """Beginning-of-sequence token id (None if not supported)."""

    @abstractmethod
    def encode(self, text: str, add_special_tokens: bool = True) -> List[int]:
        """Convert a string to a list of integer token ids."""

    @abstractmethod
    def decode(self, ids: List[int]) -> str:
        """Convert a list of integer token ids back to a string."""

    # ── Convenience methods ──────────────────────────────────────────────────

    def encode_batch(
        self,
        texts: List[str],
        add_special_tokens: bool = True,
    ) -> List[List[int]]:
        """Encode a list of strings."""
        return [self.encode(t, add_special_tokens) for t in texts]

    def encode_to_tensor(
        self,
        text: str,
        max_length: Optional[int] = None,
    ) -> torch.Tensor:
        """
        Encode text and return a 1-D LongTensor.

        Args:
            text:       Input string.
            max_length: If provided, truncate to this many tokens.
        """
        ids = self.encode(text)
        if max_length is not None:
            ids = ids[:max_length]
        return torch.tensor(ids, dtype=torch.long)


# ─────────────────────────────────────────────────────────────────────────────
# Tiktoken backend (fast, Rust-based — used by OpenAI / GPT-2 / GPT-4)
# ─────────────────────────────────────────────────────────────────────────────


class TiktokenTokenizer(BaseTokenizer):
    """
    Wraps a tiktoken encoding (e.g. 'gpt2', 'cl100k_base', 'o200k_base').

    tiktoken is a Rust-backed BPE tokenizer with excellent throughput.
    GPT-2 encoding: 50 257 tokens, byte-level BPE.
    cl100k_base (GPT-4): 100 277 tokens — better multilingual coverage.

    Args:
        encoding_name: tiktoken encoding name (see tiktoken.list_encoding_names()).
    """

    def __init__(self, encoding_name: str = "gpt2") -> None:
        try:
            import tiktoken  # noqa: PLC0415
        except ImportError as exc:
            raise ImportError(
                "tiktoken is required. Install it with: pip install tiktoken"
            ) from exc

        self._enc = tiktoken.get_encoding(encoding_name)
        # tiktoken does not have a dedicated pad token; use 0 as a sentinel
        self._pad_id  = 0
        self._eos_id  = self._enc.eot_token        # e.g. 50256 for gpt2
        self._bos_id: Optional[int] = None          # gpt2 has no BOS

    # ── BaseTokenizer interface ──────────────────────────────────────────────

    @property
    def vocab_size(self) -> int:
        return self._enc.n_vocab

    @property
    def pad_id(self) -> int:
        return self._pad_id

    @property
    def eos_id(self) -> int:
        return self._eos_id

    @property
    def bos_id(self) -> Optional[int]:
        return self._bos_id

    def encode(self, text: str, add_special_tokens: bool = True) -> List[int]:
        """
        Encode text.  tiktoken's allowed_special controls whether special
        tokens like <|endoftext|> are recognised in the input string.
        """
        allowed = "all" if add_special_tokens else set()
        ids = self._enc.encode(text, allowed_special=allowed)
        if add_special_tokens:
            ids = ids + [self._eos_id]
        return ids

    def decode(self, ids: List[int]) -> str:
        # errors='replace' prevents crash on partial UTF-8 sequences
        return self._enc.decode(ids)


# ─────────────────────────────────────────────────────────────────────────────
# HuggingFace backend (flexible, Python-based — wide model ecosystem)
# ─────────────────────────────────────────────────────────────────────────────


class HuggingFaceTokenizer(BaseTokenizer):
    """
    Wraps a HuggingFace PreTrainedTokenizerFast.

    Supports any tokenizer from the HuggingFace Hub (e.g. 'gpt2',
    'meta-llama/Meta-Llama-3-8B', 'mistralai/Mistral-7B-v0.1').

    Args:
        model_name_or_path: HuggingFace model id or local path.
        use_fast:           Use the Rust-backed fast tokenizer (recommended).
    """

    def __init__(
        self,
        model_name_or_path: str = "gpt2",
        use_fast: bool = True,
    ) -> None:
        try:
            from transformers import AutoTokenizer  # noqa: PLC0415
        except ImportError as exc:
            raise ImportError(
                "transformers is required. Install it with: pip install transformers"
            ) from exc

        self._tok = AutoTokenizer.from_pretrained(
            model_name_or_path, use_fast=use_fast
        )

        # Ensure a pad token exists
        if self._tok.pad_token is None:
            self._tok.pad_token = self._tok.eos_token

    # ── BaseTokenizer interface ──────────────────────────────────────────────

    @property
    def vocab_size(self) -> int:
        return len(self._tok)

    @property
    def pad_id(self) -> int:
        return self._tok.pad_token_id

    @property
    def eos_id(self) -> int:
        return self._tok.eos_token_id

    @property
    def bos_id(self) -> Optional[int]:
        return self._tok.bos_token_id  # May be None for GPT-2

    def encode(self, text: str, add_special_tokens: bool = True) -> List[int]:
        return self._tok.encode(text, add_special_tokens=add_special_tokens)

    def decode(self, ids: List[int]) -> str:
        return self._tok.decode(ids, skip_special_tokens=True)


# ─────────────────────────────────────────────────────────────────────────────
# Factory function — the single public entry point (Open/Closed Principle)
# ─────────────────────────────────────────────────────────────────────────────


def build_tokenizer(name: str) -> BaseTokenizer:
    """
    Instantiate a tokenizer by name.

    Strategy:
        1.  If 'name' matches a known tiktoken encoding, use TiktokenTokenizer.
        2.  Otherwise, assume it is a HuggingFace model id / path.

    Args:
        name: Tiktoken encoding name (e.g. 'gpt2', 'cl100k_base') or
              a HuggingFace model id (e.g. 'meta-llama/Meta-Llama-3-8B').

    Returns:
        A concrete BaseTokenizer implementation.

    Raises:
        ValueError: If the name cannot be resolved to any known tokenizer.
    """
    _TIKTOKEN_NAMES = {
        "gpt2", "r50k_base", "p50k_base", "p50k_edit",
        "cl100k_base", "o200k_base",
    }

    if name in _TIKTOKEN_NAMES:
        return TiktokenTokenizer(encoding_name=name)

    # Fall back to HuggingFace — may trigger a model download
    return HuggingFaceTokenizer(model_name_or_path=name)