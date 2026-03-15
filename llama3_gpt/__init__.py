"""
llama3_gpt
----------
Llama-3-style causal language model package.

Public API — everything a downstream script needs is importable directly
from the package root, so callers never need to know which sub-module a
symbol lives in (information hiding / encapsulation).

Example
-------
    from llama3_gpt import Config, Llama3GPT, build_tokenizer
    from llama3_gpt import StreamingTextDataset, build_dataloader
    from llama3_gpt import Trainer
"""

from llama3_gpt.config import Config, ModelConfig, TrainingConfig
from llama3_gpt.model import Llama3GPT
from llama3_gpt.tokenizer import BaseTokenizer, build_tokenizer
from llama3_gpt.data import StreamingTextDataset, build_dataloader, batch_to_device
from llama3_gpt.trainer import Trainer

__all__ = [
    # Config
    "Config",
    "ModelConfig",
    "TrainingConfig",
    # Model
    "Llama3GPT",
    # Tokenizer
    "BaseTokenizer",
    "build_tokenizer",
    # Data
    "StreamingTextDataset",
    "build_dataloader",
    "batch_to_device",
    # Trainer
    "Trainer",
]