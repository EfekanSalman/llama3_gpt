"""
trainer.py
----------
Training engine for the Llama3GPT model.

Memory budget on a 8 GB GPU (bfloat16, d_model=384, T=256, B=8):
    ┌────────────────────────────────────────┬──────────┐
    │ Component                              │  VRAM    │
    ├────────────────────────────────────────┼──────────┤
    │ Model weights (bfloat16)               │  ~0.3 GB │
    │ Activations (Flash Attention, B=8)     │  ~0.8 GB │
    │ Gradients (same size as weights)       │  ~0.3 GB │
    │ AdamW state (2× fp32 copies)           │  ~0.6 GB │
    │ CUDA kernels + fragmentation headroom  │  ~0.5 GB │
    ├────────────────────────────────────────┼──────────┤
    │ Total                                  │  ~2.5 GB │
    └────────────────────────────────────────┴──────────┘

Memory levers (ordered by impact):
    1.  batch_size          — linear in activation memory
    2.  Flash Attention     — O(T) instead of O(T²) attention memory
    3.  Gradient checkpoint — trades recompute for activation memory
    4.  torch.compile       — reduces kernel launch overhead but adds ~300 MB
                              during compilation; disable on <8 GB
    5.  expandable_segments — reduces allocator fragmentation (env var)
"""

from __future__ import annotations

import logging
import math
import os
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader
from torch.utils.checkpoint import checkpoint_sequential

from llama3_gpt.config import Config
from llama3_gpt.data import batch_to_device
from llama3_gpt.model import Llama3GPT

logger = logging.getLogger(__name__)

# ── Instruct PyTorch's caching allocator to use expandable memory segments.
# This reduces fragmentation when tensors of varying sizes are allocated and
# freed — a common pattern during the forward/backward pass.
# Must be set before any CUDA allocation occurs (i.e. before model.to(device)).
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


# ─────────────────────────────────────────────────────────────────────────────
# Learning-rate schedule
# ─────────────────────────────────────────────────────────────────────────────


def build_cosine_schedule(
    optimizer: AdamW,
    warmup_steps: int,
    max_steps: int,
    min_lr_ratio: float = 0.1,
) -> LambdaLR:
    """
    Linear warm-up followed by cosine annealing.

    LR(t) =
        •  t / warmup_steps × peak_lr           if t < warmup_steps
        •  min_lr + 0.5(1 + cos(π·progress))   otherwise

    where progress = (t − warmup) / (max_steps − warmup).

    The multiplicative factor returned by the lambda is applied on top of
    the optimizer's base learning_rate.

    Args:
        optimizer:     AdamW optimiser whose LR will be scheduled.
        warmup_steps:  Number of linear warm-up steps.
        max_steps:     Total training steps.
        min_lr_ratio:  Floor = min_lr_ratio × peak_lr (default 10 %).

    Returns:
        LambdaLR scheduler.
    """

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, max_steps - warmup_steps)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return LambdaLR(optimizer, lr_lambda)


# ─────────────────────────────────────────────────────────────────────────────
# Trainer
# ─────────────────────────────────────────────────────────────────────────────


class Trainer:
    """
    Encapsulates the full training lifecycle.

    Args:
        config:       Global Config object (model + training sub-configs).
        model:        Initialised Llama3GPT model.
        train_loader: DataLoader for training data.
        val_loader:   DataLoader for validation data (optional).
        device:       Target device (auto-detected if None).
    """

    def __init__(
        self,
        config: Config,
        model: Llama3GPT,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        device: Optional[torch.device] = None,
    ) -> None:
        self.config       = config
        self.train_loader = train_loader
        self.val_loader   = val_loader
        tc                = config.training

        # ── Device setup ─────────────────────────────────────────────────────
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device = device
        logger.info("Training on device: %s", self.device)

        # ── Model ─────────────────────────────────────────────────────────────
        self.model = model.to(self.device)

        # Gradient checkpointing — trades 30-40 % extra compute for
        # ~60 % less activation memory.  Activations are NOT stored during
        # the forward pass; instead they are recomputed on demand during
        # backprop.  Essential on ≤8 GB GPUs with deep models.
        if tc.use_gradient_checkpointing:
            self.model.enable_gradient_checkpointing()
            logger.info("Gradient checkpointing enabled (less VRAM, ~30 %% slower).")

        # torch.compile — great for throughput but adds ~300 MB peak VRAM
        # during the initial kernel compilation.  Disable on tight budgets.
        if tc.compile_model and hasattr(torch, "compile") and self.device.type == "cuda":
            logger.info("Compiling model with torch.compile …")
            self.model = torch.compile(self.model)  # type: ignore[assignment]
        elif tc.compile_model:
            logger.warning("torch.compile requested but CUDA not available — skipping.")

        # ── AMP (Automatic Mixed Precision) ──────────────────────────────────
        # bfloat16 does NOT need a GradScaler (same exponent range as fp32).
        # float16 would need one, but we prefer bfloat16 for stability.
        self.use_amp   = (tc.dtype == "bfloat16") and (self.device.type == "cuda")
        self.amp_dtype = torch.bfloat16 if self.use_amp else torch.float32

        # ── Optimiser ────────────────────────────────────────────────────────
        decay_params, no_decay_params = self._partition_params()
        self.optimizer = AdamW(
            [
                {"params": decay_params,    "weight_decay": tc.weight_decay},
                {"params": no_decay_params, "weight_decay": 0.0},
            ],
            lr=tc.learning_rate,
            betas=(0.9, 0.95),
            fused=(self.device.type == "cuda"),  # CUDA-fused kernel — faster
        )

        # ── LR scheduler ─────────────────────────────────────────────────────
        self.scheduler = build_cosine_schedule(
            self.optimizer,
            warmup_steps=tc.warmup_steps,
            max_steps=tc.max_steps,
        )

        # ── State ─────────────────────────────────────────────────────────────
        self.global_step = 0
        self.output_dir  = Path(tc.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self._log_memory_stats("After Trainer init")

    # ── Memory diagnostics ───────────────────────────────────────────────────

    def _log_memory_stats(self, label: str = "") -> None:
        """Log GPU memory usage — useful for diagnosing OOM before it crashes."""
        if self.device.type != "cuda":
            return
        allocated = torch.cuda.memory_allocated(self.device) / 1024 ** 3
        reserved  = torch.cuda.memory_reserved(self.device)  / 1024 ** 3
        logger.info(
            "VRAM [%s] — allocated: %.2f GB | reserved: %.2f GB",
            label, allocated, reserved,
        )

    # ── Parameter partitioning ───────────────────────────────────────────────

    def _partition_params(self):
        """
        Split parameters into two groups for AdamW:
            •  Matrices (2-D+): apply weight_decay for regularisation.
            •  Vectors / scalars (1-D): no weight_decay
                (RMSNorm scale, bias if any — decaying them is harmful).

        This mirrors the approach in GPT-2 / Llama training recipes.
        """
        decay, no_decay = [], []
        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            if param.ndim >= 2:
                decay.append(param)
            else:
                no_decay.append(param)

        n_decay = sum(p.numel() for p in decay)
        n_no_decay = sum(p.numel() for p in no_decay)
        logger.info(
            "Params — decayed: %s | non-decayed: %s",
            f"{n_decay:,}", f"{n_no_decay:,}"
        )
        return decay, no_decay

    # ── Core training loop ───────────────────────────────────────────────────

    def train(self) -> None:
        """
        Full training loop.

        Gradient accumulation pattern:
            for micro_step in range(grad_accum_steps):
                loss = forward(batch) / grad_accum_steps
                loss.backward()
            optimizer.step(); optimizer.zero_grad()

        Dividing the loss by grad_accum_steps ensures gradients are
        averaged (not summed) across accumulation steps, keeping the
        effective gradient magnitude identical to a single large batch.
        """
        try:
            import mlflow  # noqa: PLC0415
            mlflow_available = True
        except ImportError:
            logger.warning("mlflow not installed — skipping experiment tracking.")
            mlflow_available = False

        tc = self.config.training

        # ── MLflow setup ─────────────────────────────────────────────────────
        if mlflow_available:
            mlflow.set_tracking_uri(tc.mlflow_tracking_uri)
            mlflow.set_experiment(tc.mlflow_experiment)
            mlflow.start_run(run_name=tc.run_name)
            mlflow.log_params(self.config.to_dict())
            # Log model size as a run-level tag
            n_params = self.model.num_parameters()
            mlflow.set_tag("model_params", f"{n_params:,}")
            logger.info("MLflow run started: %s", tc.run_name)

        self.model.train()
        train_iter  = iter(self.train_loader)
        running_loss = 0.0

        try:
            while self.global_step < tc.max_steps:
                self.optimizer.zero_grad(set_to_none=True)
                accum_loss = 0.0

                # ── Gradient accumulation inner loop ─────────────────────────
                for micro_step in range(tc.grad_accum_steps):
                    batch = self._next_batch(train_iter)
                    input_ids = batch["input_ids"].to(self.device, non_blocking=True)
                    labels    = batch["labels"].to(self.device,    non_blocking=True)

                    with torch.autocast(
                        device_type=self.device.type,
                        dtype=self.amp_dtype,
                        enabled=self.use_amp,
                    ):
                        _, loss = self.model(input_ids, targets=labels)
                        # Scale loss so gradients are averaged across micro-steps
                        loss = loss / tc.grad_accum_steps

                    loss.backward()
                    accum_loss += loss.item()

                # ── Gradient clipping ─────────────────────────────────────────
                nn.utils.clip_grad_norm_(
                    self.model.parameters(), max_norm=tc.grad_clip
                )

                # ── Optimiser + scheduler step ────────────────────────────────
                self.optimizer.step()
                self.scheduler.step()
                self.global_step += 1
                running_loss += accum_loss

                # ── Logging ───────────────────────────────────────────────────
                if self.global_step % 10 == 0:
                    avg_loss = running_loss / 10
                    current_lr = self.scheduler.get_last_lr()[0]
                    logger.info(
                        "step %6d | loss %.4f | lr %.2e",
                        self.global_step, avg_loss, current_lr,
                    )
                    if mlflow_available:
                        mlflow.log_metrics(
                            {
                                "train/loss": avg_loss,
                                "train/perplexity": math.exp(min(avg_loss, 20)),
                                "train/lr": current_lr,
                            },
                            step=self.global_step,
                        )
                    running_loss = 0.0

                # ── Evaluation ────────────────────────────────────────────────
                if (
                    self.global_step % tc.eval_interval == 0
                    and self.val_loader is not None
                ):
                    # Free activation memory before eval to give more headroom
                    torch.cuda.empty_cache()
                    val_loss = self.evaluate()
                    logger.info(
                        "step %6d | val_loss %.4f | val_ppl %.2f",
                        self.global_step,
                        val_loss,
                        math.exp(min(val_loss, 20)),
                    )
                    if mlflow_available:
                        mlflow.log_metrics(
                            {
                                "val/loss": val_loss,
                                "val/perplexity": math.exp(min(val_loss, 20)),
                            },
                            step=self.global_step,
                        )
                    # Return allocator cache to OS after eval — avoids
                    # fragmentation-induced OOM on the next training step
                    torch.cuda.empty_cache()
                    self.model.train()

                # ── Checkpoint ────────────────────────────────────────────────
                if self.global_step % tc.save_interval == 0:
                    self.save_checkpoint()

        finally:
            # Always finalise the MLflow run, even on crash
            if mlflow_available:
                mlflow.end_run()
                logger.info("MLflow run ended.")

        # Save final checkpoint
        self.save_checkpoint(tag="final")

    # ── Evaluation ───────────────────────────────────────────────────────────

    @torch.inference_mode()
    def evaluate(self, max_batches: int = 50) -> float:
        """
        Compute average validation loss over up to max_batches batches.

        @torch.inference_mode() is used instead of @torch.no_grad() because
        it also disables autograd view tracking, which is slightly faster.

        Args:
            max_batches: Cap on number of validation batches evaluated.

        Returns:
            Mean cross-entropy loss (float).
        """
        assert self.val_loader is not None, "No validation DataLoader provided."
        self.model.eval()

        total_loss   = 0.0
        total_batches = 0

        for i, batch in enumerate(self.val_loader):
            if i >= max_batches:
                break
            input_ids = batch["input_ids"].to(self.device, non_blocking=True)
            labels    = batch["labels"].to(self.device,    non_blocking=True)

            with torch.autocast(
                device_type=self.device.type,
                dtype=self.amp_dtype,
                enabled=self.use_amp,
            ):
                _, loss = self.model(input_ids, targets=labels)

            total_loss    += loss.item()
            total_batches += 1

        return total_loss / max(1, total_batches)

    # ── Checkpointing ────────────────────────────────────────────────────────

    def save_checkpoint(self, tag: Optional[str] = None) -> None:
        """
        Persist model weights, optimiser state, and training metadata.

        Saving optimiser state allows training to resume without the LR
        or momentum buffers being reset, which would effectively restart
        the warm-up phase.

        Args:
            tag: Optional label appended to the filename (e.g. 'final').
        """
        label = tag or f"step_{self.global_step:06d}"
        path  = self.output_dir / f"checkpoint_{label}.pt"

        checkpoint = {
            "step":            self.global_step,
            "model_state":     self.model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "scheduler_state": self.scheduler.state_dict(),
            "config":          self.config.to_dict(),
        }

        torch.save(checkpoint, path)
        logger.info("Checkpoint saved → %s", path)

    def load_checkpoint(self, path: str | Path) -> None:
        """
        Restore model, optimiser, and scheduler state from a checkpoint.

        Args:
            path: Path to a .pt checkpoint file.
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {path}")

        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state"])
        self.scheduler.load_state_dict(checkpoint["scheduler_state"])
        self.global_step = checkpoint["step"]
        logger.info("Resumed from checkpoint %s at step %d", path, self.global_step)

    # ── Private helpers ──────────────────────────────────────────────────────

    def _next_batch(self, iterator):
        """Safely advance the data iterator, restarting if exhausted."""
        try:
            return next(iterator)
        except StopIteration:
            # For IterableDatasets this should not normally happen mid-epoch,
            # but handle gracefully for robustness
            logger.warning("Data iterator exhausted — restarting from beginning.")
            iterator = iter(self.train_loader)
            return next(iterator)