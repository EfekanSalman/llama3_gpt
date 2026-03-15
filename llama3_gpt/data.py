"""
llama3_gpt/data.py
------------------
Memory-efficient data pipeline for large text corpora using HuggingFace
``datasets`` in streaming mode.

Renamed from ``dataset.py`` → ``data.py`` to avoid a name collision with
the ``dataset`` namespace that some environments (torch internals, the
``datasets`` package itself) inject into ``sys.modules``, which would cause::

    ImportError: cannot import name 'StreamingTextDataset' from 'dataset'

The rule of thumb: never name a module the same as a top-level PyPI package
(``dataset``, ``tokenizer``, ``model``, ``trainer`` are all risky).
The package-level ``__init__.py`` re-exports everything so call sites never
need to know the internal module name.

Why streaming instead of loading everything into RAM?
──────────────────────────────────────────────────────
TinyStories is ~2 GB; real corpora (The Pile, FineWeb) run into terabytes.
Loading them entirely causes OOM and long startup delays.  HuggingFace
streaming mode downloads and tokenises on-the-fly in background workers,
letting training start within seconds.

Token packing strategy
──────────────────────
Instead of padding short sequences (wasting compute on ``<pad>`` tokens),
we concatenate documents with an EOS separator and split into fixed-length
chunks.  Every context window is 100 % real tokens — the same technique
used in Llama pre-training.
"""

from __future__ import annotations

import logging
from typing import Dict, Iterator, Optional

import torch
from torch.utils.data import DataLoader, IterableDataset

from llama3_gpt.tokenizer import BaseTokenizer

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Streaming dataset
# ─────────────────────────────────────────────────────────────────────────────


class StreamingTextDataset(IterableDataset):
    """
    Tokenise and pack a HuggingFace streaming dataset into fixed-length chunks.

    Each item returned is a dict::

        {
            "input_ids": LongTensor of shape (context_length,),
            "labels":    LongTensor of shape (context_length,),   # shifted +1
        }

    Args:
        dataset_name:   HuggingFace dataset repo id
                        (e.g. ``"roneneldan/TinyStories"``).
        split:          Dataset split (``"train"``, ``"validation"``).
        tokenizer:      A :class:`~llama3_gpt.tokenizer.BaseTokenizer` instance.
        context_length: Number of tokens per training chunk.
        text_field:     Name of the text column in the dataset.
        buffer_size:    Token buffer size before yielding chunks.
    """

    def __init__(
        self,
        dataset_name: str,
        split: str,
        tokenizer: BaseTokenizer,
        context_length: int,
        text_field: str = "text",
        buffer_size: int = 100_000,
    ) -> None:
        super().__init__()
        self.dataset_name   = dataset_name
        self.split          = split
        self.tokenizer      = tokenizer
        self.context_length = context_length
        self.text_field     = text_field
        self.buffer_size    = buffer_size

    def __iter__(self) -> Iterator[Dict[str, torch.Tensor]]:
        """Stream, tokenise, pack, and yield fixed-length training windows."""
        try:
            from datasets import load_dataset  # noqa: PLC0415
        except ImportError as exc:
            raise ImportError(
                "The 'datasets' package is required.\n"
                "Install it with:  pip install datasets"
            ) from exc

        ds = load_dataset(
            self.dataset_name,
            split=self.split,
            streaming=True,
            trust_remote_code=False,
        )

        token_buffer: list[int] = []

        for sample in ds:
            text = sample.get(self.text_field, "")
            if not isinstance(text, str) or not text.strip():
                continue

            ids = self.tokenizer.encode(text, add_special_tokens=True)
            token_buffer.extend(ids)

            while len(token_buffer) >= self.context_length + 1:
                chunk        = token_buffer[: self.context_length + 1]
                token_buffer = token_buffer[self.context_length:]

                yield {
                    "input_ids": torch.tensor(chunk[:-1], dtype=torch.long),
                    "labels":    torch.tensor(chunk[1:],  dtype=torch.long),
                }


# ─────────────────────────────────────────────────────────────────────────────
# DataLoader factory
# ─────────────────────────────────────────────────────────────────────────────


def build_dataloader(
    dataset: IterableDataset,
    batch_size: int,
    num_workers: int = 4,
    pin_memory: bool = True,
    prefetch_factor: Optional[int] = 2,
) -> DataLoader:
    """
    Build an optimised :class:`~torch.utils.data.DataLoader`.

    Key performance flags:

    * ``pin_memory=True`` — locks host RAM pages so DMA transfers to GPU
      are ~10–20 % faster on NVIDIA hardware.
    * ``prefetch_factor`` — each worker pre-fetches this many batches,
      masking GPU↔CPU transfer latency.
    * ``persistent_workers=True`` — keeps worker processes alive between
      iterations so process-spawn overhead is paid only once.

    Args:
        dataset:         An :class:`~torch.utils.data.IterableDataset`.
        batch_size:      Sequences per batch.
        num_workers:     Parallel data-loading subprocesses.
        pin_memory:      Page-lock host memory for faster GPU transfers.
        prefetch_factor: Batches pre-fetched per worker.
    """
    if num_workers == 0:
        prefetch_factor = None  # Required by PyTorch when no workers

    return DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
        prefetch_factor=prefetch_factor,
        persistent_workers=(num_workers > 0),
    )


# ─────────────────────────────────────────────────────────────────────────────
# Device transfer helper
# ─────────────────────────────────────────────────────────────────────────────


def batch_to_device(
    batch: Dict[str, torch.Tensor],
    device: torch.device,
    non_blocking: bool = True,
) -> Dict[str, torch.Tensor]:
    """
    Move a batch dict to *device* asynchronously.

    ``non_blocking=True`` lets the CPU start preparing the next batch while
    the current one is transferred — requires ``pin_memory=True`` on the
    DataLoader to take effect.

    Args:
        batch:        Dict of tensors from the DataLoader.
        device:       Target device.
        non_blocking: Use asynchronous host→device transfer.
    """
    return {
        k: v.to(device, non_blocking=non_blocking)
        for k, v in batch.items()
    }