"""
train.py
--------
Project root entry point.  Run from the directory that *contains* the
``llama3_gpt/`` package folder::

    # correct working directory
    ~/PycharmProjects/LLM/
    ├── train.py          ← you are here
    ├── llama3_gpt/
    │   ├── __init__.py
    │   ├── config.py
    │   ├── model.py
    │   ├── tokenizer.py
    │   ├── data.py
    │   ├── trainer.py
    │   └── tests/

Usage::

    python train.py                            # default config
    python train.py --dtype float32            # override dtype
    python train.py --max_steps 5000 --d_model 256

Why the ImportError occurred before
────────────────────────────────────
The previous code had a flat layout (all ``.py`` files in the same
directory as ``train.py``) and used bare ``import dataset``.

Python's import machinery resolves bare names against:
    1.  The current ``sys.modules`` cache.
    2.  Built-in modules.
    3.  ``sys.path`` entries — starting with ``''`` (the CWD).

When ``datasets`` (HuggingFace) or ``torch`` is imported, it can register a
``dataset`` entry in ``sys.modules`` as a namespace / sub-module, which then
shadows the local ``dataset.py``.

The fix is two-fold:
    1.  Rename ``dataset.py`` → ``data.py`` (avoid the collision entirely).
    2.  Organise code as a proper package (``llama3_gpt/``) and use
        fully-qualified imports (``from llama3_gpt.data import …``).
        Fully-qualified imports are unambiguous — they can never be
        shadowed by a top-level module of the same short name.
"""

from __future__ import annotations

import argparse
import logging
import random

import numpy as np
import torch

from llama3_gpt.config import Config, ModelConfig, TrainingConfig
from llama3_gpt.data import StreamingTextDataset, build_dataloader
from llama3_gpt.model import Llama3GPT
from llama3_gpt.tokenizer import build_tokenizer
from llama3_gpt.trainer import Trainer

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train Llama3GPT")

    # Training overrides
    p.add_argument("--run_name",       type=str,   default=None)
    p.add_argument("--max_steps",      type=int,   default=None)
    p.add_argument("--batch_size",     type=int,   default=None)
    p.add_argument("--learning_rate",  type=float, default=None)
    p.add_argument("--dtype",          type=str,   default=None,
                   choices=["float32", "bfloat16"])
    p.add_argument("--grad_accum",     type=int,   default=None,
                   dest="grad_accum_steps",
                   help="Gradient accumulation steps")

    # Model overrides
    p.add_argument("--d_model",        type=int,   default=None)
    p.add_argument("--n_layers",       type=int,   default=None)
    p.add_argument("--n_heads",        type=int,   default=None)
    p.add_argument("--context_length", type=int,   default=None)

    # Checkpoint resume
    p.add_argument("--resume",         type=str,   default=None,
                   help="Path to a checkpoint .pt file to resume from.")

    return p.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# Reproducibility
# ─────────────────────────────────────────────────────────────────────────────


def set_seed(seed: int) -> None:
    """Pin all random sources for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark     = False


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────


def main() -> None:
    args   = parse_args()
    config = Config(model=ModelConfig(), training=TrainingConfig())
    tc, mc = config.training, config.model

    # Apply CLI overrides
    overrides = {
        "run_name":        (tc, args.run_name),
        "max_steps":       (tc, args.max_steps),
        "batch_size":      (tc, args.batch_size),
        "learning_rate":   (tc, args.learning_rate),
        "dtype":           (tc, args.dtype),
        "grad_accum_steps":(tc, args.grad_accum_steps),
        "d_model":         (mc, args.d_model),
        "n_layers":        (mc, args.n_layers),
        "n_heads":         (mc, args.n_heads),
        "context_length":  (mc, args.context_length),
    }
    for attr, (obj, val) in overrides.items():
        if val is not None:
            setattr(obj, attr, val)

    set_seed(tc.seed)

    # ── Hardware ──────────────────────────────────────────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        logger.info(
            "GPU: %s | VRAM: %.1f GB",
            torch.cuda.get_device_name(0),
            torch.cuda.get_device_properties(0).total_memory / 1e9,
        )
        torch.backends.cuda.matmul.allow_tf32 = True  # Free ~10 % on Ampere+
        torch.backends.cudnn.allow_tf32        = True
    else:
        logger.warning("CUDA not available — training on CPU (slow).")

    # ── Tokenizer ─────────────────────────────────────────────────────────────
    logger.info("Loading tokenizer: %s", tc.tokenizer_name)
    tokenizer     = build_tokenizer(tc.tokenizer_name)
    mc.vocab_size = tokenizer.vocab_size
    logger.info("Vocabulary size: %d", mc.vocab_size)

    # ── Datasets ──────────────────────────────────────────────────────────────
    logger.info("Streaming dataset: %s [%s]", tc.dataset_name, tc.dataset_split)
    train_ds = StreamingTextDataset(
        dataset_name=tc.dataset_name,
        split=tc.dataset_split,
        tokenizer=tokenizer,
        context_length=mc.context_length,
    )
    val_ds = StreamingTextDataset(
        dataset_name=tc.dataset_name,
        split="validation",
        tokenizer=tokenizer,
        context_length=mc.context_length,
    )

    # Use 0 workers on CPU (avoids multiprocessing overhead), 4 on GPU
    num_workers  = 4 if device.type == "cuda" else 0
    train_loader = build_dataloader(train_ds, tc.batch_size, num_workers=num_workers)
    val_loader   = build_dataloader(val_ds,   tc.batch_size, num_workers=num_workers)

    # ── Model ─────────────────────────────────────────────────────────────────
    logger.info("Building model …")
    model = Llama3GPT(config=mc)
    logger.info(
        "Parameters: %s (excl. embeddings)",
        f"{model.num_parameters():,}",
    )

    # ── Trainer ───────────────────────────────────────────────────────────────
    trainer = Trainer(
        config=config,
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
    )

    if args.resume:
        trainer.load_checkpoint(args.resume)

    config.save(f"{tc.output_dir}/config.json")

    # ── Launch ────────────────────────────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("  Run:            %s", tc.run_name)
    logger.info("  Steps:          %d", tc.max_steps)
    logger.info("  Effective batch:%d  (%d × %d accum)",
                tc.batch_size * tc.grad_accum_steps,
                tc.batch_size, tc.grad_accum_steps)
    logger.info("  dtype:          %s", tc.dtype)
    logger.info("  Device:         %s", device)
    logger.info("=" * 60)

    trainer.train()
    logger.info("Training complete.")


if __name__ == "__main__":
    main()