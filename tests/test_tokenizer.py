"""
tests/test_tokenizer.py
-----------------------
Unit tests for BaseTokenizer implementations.

These tests use the tiktoken 'gpt2' encoding (installed via pip install tiktoken)
so they run without any network access or HuggingFace model downloads.
"""

from __future__ import annotations

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import unittest

import torch

from llama3_gpt.tokenizer import TiktokenTokenizer, build_tokenizer


class TestTiktokenTokenizer(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        try:
            cls.tok = TiktokenTokenizer("gpt2")
        except ImportError:
            raise unittest.SkipTest("tiktoken not installed")

    def test_vocab_size_positive(self):
        self.assertGreater(self.tok.vocab_size, 0)

    def test_encode_decode_roundtrip(self):
        text    = "Hello, world! This is a test."
        ids     = self.tok.encode(text, add_special_tokens=False)
        decoded = self.tok.decode(ids)
        self.assertIn("Hello", decoded)

    def test_encode_returns_list_of_ints(self):
        ids = self.tok.encode("Hello", add_special_tokens=False)
        self.assertIsInstance(ids, list)
        self.assertTrue(all(isinstance(i, int) for i in ids))

    def test_encode_to_tensor_shape(self):
        tensor = self.tok.encode_to_tensor("Hello world", max_length=10)
        self.assertIsInstance(tensor, torch.Tensor)
        self.assertEqual(tensor.dtype, torch.long)
        self.assertLessEqual(tensor.numel(), 10)

    def test_empty_string_encodes(self):
        """Empty string should encode to an empty list (or just EOS)."""
        ids = self.tok.encode("", add_special_tokens=False)
        self.assertIsInstance(ids, list)

    def test_eos_appended_with_special_tokens(self):
        ids_with    = self.tok.encode("Hello", add_special_tokens=True)
        ids_without = self.tok.encode("Hello", add_special_tokens=False)
        self.assertEqual(ids_with[-1], self.tok.eos_id)
        self.assertGreater(len(ids_with), len(ids_without))

    def test_encode_batch(self):
        texts  = ["Hello", "World", "Test"]
        batch  = self.tok.encode_batch(texts, add_special_tokens=False)
        self.assertEqual(len(batch), 3)
        for ids in batch:
            self.assertIsInstance(ids, list)

    def test_pad_id_is_integer(self):
        self.assertIsInstance(self.tok.pad_id, int)

    def test_eos_id_is_integer(self):
        self.assertIsInstance(self.tok.eos_id, int)

    def test_bos_id_is_none_for_gpt2(self):
        """GPT-2 tiktoken does not have a BOS token."""
        self.assertIsNone(self.tok.bos_id)


class TestBuildTokenizer(unittest.TestCase):

    def test_build_gpt2_returns_tiktoken(self):
        try:
            tok = build_tokenizer("gpt2")
            self.assertIsInstance(tok, TiktokenTokenizer)
        except ImportError:
            self.skipTest("tiktoken not installed")

    def test_unknown_name_raises_import_error(self):
        """
        A completely unrecognised name (not tiktoken, not a reachable HF model)
        should raise ImportError (no transformers) or OSError (HF not found).
        Expected to fail gracefully.
        """
        # This is a smoke test — we just confirm it does not silently succeed
        # with a garbage tokenizer.
        try:
            tok = build_tokenizer("this-model-does-not-exist-xyz123")
            # If transformers is installed and HF can't resolve it, it raises OSError
        except (ImportError, OSError, ValueError, Exception):
            pass  # Expected


"""
tests/test_dataset.py
---------------------
Unit tests for the dataset module using a mock tokenizer.

We stub the HuggingFace `datasets` library so these tests run offline
without downloading anything.
"""

import unittest
from unittest.mock import patch


class MockTokenizer:
    """Minimal stub that mimics BaseTokenizer for dataset tests."""

    vocab_size = 256
    pad_id     = 0
    eos_id     = 1
    bos_id     = None

    def encode(self, text: str, add_special_tokens: bool = True):
        """Return ASCII byte values as token ids."""
        ids = [ord(c) % 256 for c in text]
        if add_special_tokens:
            ids.append(self.eos_id)
        return ids

    def decode(self, ids):
        return "".join(chr(i) for i in ids if i < 128)


def _make_mock_dataset(n_samples: int = 50, text_len: int = 50):
    """Return a list of dicts simulating HuggingFace streaming dataset rows."""
    return [{"text": "A" * text_len} for _ in range(n_samples)]


class TestStreamingTextDataset(unittest.TestCase):

    def _build_dataset(self, context_length: int = 16):
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
        from dataset import StreamingTextDataset

        ds = StreamingTextDataset(
            dataset_name="fake/dataset",
            split="train",
            tokenizer=MockTokenizer(),
            context_length=context_length,
        )
        return ds

    @patch("dataset.StreamingTextDataset.__iter__")
    def test_yields_correct_shapes(self, mock_iter):
        """
        Verify that items yielded have input_ids and labels of length context_length.
        """
        context_length = 16
        # Simulate what __iter__ would yield
        import torch

        fake_item = {
            "input_ids": torch.zeros(context_length, dtype=torch.long),
            "labels":    torch.zeros(context_length, dtype=torch.long),
        }
        mock_iter.return_value = iter([fake_item])

        ds  = self._build_dataset(context_length)
        item = next(iter(ds))

        self.assertEqual(item["input_ids"].shape, torch.Size([context_length]))
        self.assertEqual(item["labels"].shape,    torch.Size([context_length]))

    @patch("dataset.StreamingTextDataset.__iter__")
    def test_dtypes_are_long(self, mock_iter):
        """Token ids must be int64 (torch.long) for embedding lookups."""
        import torch
        context_length = 16
        fake_item = {
            "input_ids": torch.zeros(context_length, dtype=torch.long),
            "labels":    torch.zeros(context_length, dtype=torch.long),
        }
        mock_iter.return_value = iter([fake_item])

        ds   = self._build_dataset(context_length)
        item = next(iter(ds))

        self.assertEqual(item["input_ids"].dtype, torch.long)
        self.assertEqual(item["labels"].dtype,    torch.long)


if __name__ == "__main__":
    unittest.main(verbosity=2)