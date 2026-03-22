"""
config.py
---------
Central configuration for the Llama-3-style GPT model.

Design rationale:
    Using Python dataclasses instead of plain dicts or argparse gives us:
    - Type safety and IDE auto-completion.
    - Easy serialization to/from JSON for MLflow artifact logging.
    - A single source of truth that is importable across every module,
      eliminating "magic numbers" scattered through the codebase (OCP / DRY).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal, Optional


@dataclass
class ModelConfig:
    """
    Hyperparameters that define the model architecture.

    Attributes:
        vocab_size:     Size of the token vocabulary (set after tokenizer is built).
        context_length: Maximum sequence length (context window).
        d_model:        Embedding / hidden dimension.
        n_heads:        Number of attention heads.
        n_layers:       Number of transformer blocks.
        ffn_multiplier: SwiGLU hidden dim = int(ffn_multiplier * d_model * 2/3),
                        rounded to the nearest multiple of `ffn_multiple_of`.
        ffn_multiple_of:Ensures FFN hidden dim is memory-aligned (hardware efficiency).
        norm_eps:       Epsilon for RMSNorm numerical stability.
        rope_theta:     Base frequency for RoPE (Llama-3 uses 500_000.0).
        dropout:        Dropout probability (0.0 recommended for large datasets).
    """

    vocab_size: int = 32_000          # Updated at runtime from tokenizer
    context_length: int = 256         # ← was 512; halves activation memory
    d_model: int = 384                # ← was 512; ~56 % fewer params
    n_heads: int = 6                  # keeps head_dim = 64
    n_layers: int = 6
    ffn_multiplier: float = 8 / 3    # Keeps param count ≈ classic 4x FFN
    ffn_multiple_of: int = 128        # ← was 256; finer alignment, smaller hidden
    norm_eps: float = 1e-5
    rope_theta: float = 500_000.0    # Llama-3 extended RoPE base
    dropout: float = 0.0

    @property
    def head_dim(self) -> int:
        """Dimension per attention head."""
        assert self.d_model % self.n_heads == 0, (
            f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})"
        )
        return self.d_model // self.n_heads

    @property
    def ffn_hidden_dim(self) -> int:
        """
        Compute SwiGLU hidden dimension.

        Formula follows Llama-3:
            hidden = int(ffn_multiplier * d_model)
            hidden = multiple_of * ceil(hidden / multiple_of)
        This keeps the dimension memory-aligned on modern GPUs.
        """
        hidden = int(self.ffn_multiplier * self.d_model)
        hidden = self.ffn_multiple_of * (
            (hidden + self.ffn_multiple_of - 1) // self.ffn_multiple_of
        )
        return hidden


@dataclass
class TrainingConfig:
    """
    Hyperparameters and settings for the training loop.

    Attributes:
        run_name:           Human-readable MLflow run identifier.
        dataset_name:       HuggingFace dataset repo id for streaming.
        dataset_split:      Dataset split to use (e.g. 'train').
        tokenizer_name:     HuggingFace tokenizer or tiktoken encoding name.
        output_dir:         Directory to save checkpoints.
        max_steps:          Total gradient update steps.
        eval_interval:      Steps between evaluations.
        save_interval:      Steps between checkpoint saves.
        batch_size:         Sequences per gradient step (per device).
        grad_accum_steps:   Gradient accumulation before optimizer step.
        learning_rate:      Peak learning rate for AdamW.
        weight_decay:       L2 regularisation for AdamW.
        grad_clip:          Max gradient norm (prevents exploding gradients).
        warmup_steps:       Steps over which LR linearly increases to peak.
        dtype:              Floating-point precision ('float32', 'bfloat16').
        seed:               Random seed for reproducibility.
        mlflow_tracking_uri:URI for MLflow tracking server (or 'mlruns' local).
        mlflow_experiment:  MLflow experiment name.
    """

    run_name: str = "llama3-gpt-v1"
    dataset_name: str = "roneneldan/TinyStories"
    dataset_split: str = "train"
    tokenizer_name: str = "gpt2"          # tiktoken encoding or HF tokenizer
    output_dir: str = "checkpoints"
    max_steps: int = 10_000
    eval_interval: int = 500
    save_interval: int = 1_000
    batch_size: int = 8                    # ← was 32; primary OOM lever
    grad_accum_steps: int = 16             # ← was 4; keeps effective batch = 128
    learning_rate: float = 3e-4
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    warmup_steps: int = 500
    dtype: Literal["float32", "bfloat16"] = "bfloat16"
    seed: int = 42
    mlflow_tracking_uri: str = "mlruns"
    mlflow_experiment: str = "llama3-gpt"
    use_flash_attention: bool = True       # Flash Attention 2 if available
    compile_model: bool = False            # torch.compile — disable on <8 GB to save VRAM
    use_gradient_checkpointing: bool = True  # Recompute activations to save ~60 % VRAM
    log_interval: int = 10                # Steps between console + MLflow metric logs
    early_stopping_patience: int = 5      # Eval intervals without improvement before stop


@dataclass
class Config:
    """
    Top-level config aggregating model and training sub-configs.
    Provides serialization helpers for MLflow artifact logging.
    """

    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)

    # ------------------------------------------------------------------ #
    #  Serialization                                                       #
    # ------------------------------------------------------------------ #

    def to_dict(self) -> dict:
        """Flatten to a single-level dict (suitable for MLflow.log_params)."""
        flat: dict = {}
        for prefix, sub in [("model", self.model), ("train", self.training)]:
            for k, v in asdict(sub).items():
                flat[f"{prefix}.{k}"] = v
        return flat

    def save(self, path: str | Path) -> None:
        """Persist config as JSON for reproducibility."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: str | Path) -> "Config":
        """Reconstruct a Config from a previously saved JSON file."""
        with open(path, "r", encoding="utf-8") as f:
            flat = json.load(f)

        model_kwargs = {
            k.removeprefix("model."): v
            for k, v in flat.items()
            if k.startswith("model.")
        }
        train_kwargs = {
            k.removeprefix("train."): v
            for k, v in flat.items()
            if k.startswith("train.")
        }
        return cls(
            model=ModelConfig(**model_kwargs),
            training=TrainingConfig(**train_kwargs),
        )