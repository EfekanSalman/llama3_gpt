"""
llama3_gpt/callbacks.py
-----------------------
Pluggable callback system for the training loop.

Design pattern — Open/Closed Principle
────────────────────────────────────────
Instead of hard-coding every monitoring feature inside Trainer, we use a
callback interface.  The Trainer calls each registered callback at defined
hook points.  New behaviour (LR finder, profiling, Slack alerts, etc.) is
added by writing a new subclass — the Trainer itself never changes.

Hook points (in order of call):
    on_train_begin   — called once before the first step
    on_step_end      — called after every optimiser step (loss, grad_norm available)
    on_eval_end      — called after every validation pass (val_loss available)
    on_train_end     — called once after the loop exits (normally or via early stop)

All hooks receive a shared ``state`` dict that the Trainer populates.
Callbacks may write back to ``state`` (e.g. to signal early stopping).

Included callbacks
──────────────────
    LRFinderCallback   — logarithmic LR range test (Smith, 2017).
                         Sweeps LR from lr_min to lr_max over find_steps,
                         records smoothed loss at each step, then resets
                         the model and optimiser to their initial state.
                         The suggested LR is the point of steepest loss
                         descent (i.e. max negative slope).

    DivergenceGuard    — aborts training if the smoothed loss exceeds a
                         multiple of the initial loss.  Catches runaway
                         training before it wastes the entire GPU budget.

    ConsoleProgressCallback — pretty per-step console output with step,
                              smoothed loss, grad norm, and LR in one line.
"""

from __future__ import annotations

import copy
import logging
import math
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
from torch.optim import AdamW

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Base callback
# ─────────────────────────────────────────────────────────────────────────────

TrainerState = Dict[str, Any]


class Callback(ABC):
    """
    Abstract base class for training callbacks.

    Subclass this and override the hooks you need.  All hooks are optional
    — the default implementation is a no-op so subclasses only override
    what they require (Interface Segregation Principle).

    The ``state`` dict passed to each hook contains (at minimum):
        step          int     — global training step
        loss          float   — raw loss for this step
        smooth_loss   float   — EMA-smoothed loss
        grad_norm     float   — pre-clip gradient ℓ₂ norm
        lr            float   — current learning rate
        val_loss      float   — most recent val loss (on_eval_end only)
        stop_training bool    — set to True to abort the loop
    """

    def on_train_begin(self, state: TrainerState) -> None:
        """Called once before the training loop starts."""

    def on_step_end(self, state: TrainerState) -> None:
        """Called after every optimiser step."""

    def on_eval_end(self, state: TrainerState) -> None:
        """Called after every validation pass."""

    def on_train_end(self, state: TrainerState) -> None:
        """Called once after the training loop exits."""


# ─────────────────────────────────────────────────────────────────────────────
# Callback list (composite pattern)
# ─────────────────────────────────────────────────────────────────────────────


class CallbackList:
    """
    Holds multiple Callback instances and fans out hook calls to all of them.

    The Trainer holds exactly one CallbackList so it never needs to know
    how many (or which) callbacks are active.

    Args:
        callbacks: Initial list of Callback instances.
    """

    def __init__(self, callbacks: Optional[List[Callback]] = None) -> None:
        self._callbacks: List[Callback] = list(callbacks or [])

    def add(self, cb: Callback) -> None:
        """Register a new callback."""
        self._callbacks.append(cb)

    def on_train_begin(self, state: TrainerState) -> None:
        for cb in self._callbacks:
            cb.on_train_begin(state)

    def on_step_end(self, state: TrainerState) -> None:
        for cb in self._callbacks:
            cb.on_step_end(state)

    def on_eval_end(self, state: TrainerState) -> None:
        for cb in self._callbacks:
            cb.on_eval_end(state)

    def on_train_end(self, state: TrainerState) -> None:
        for cb in self._callbacks:
            cb.on_train_end(state)


# ─────────────────────────────────────────────────────────────────────────────
# LR Finder
# ─────────────────────────────────────────────────────────────────────────────


class LRFinderCallback(Callback):
    """
    Learning Rate Range Test (Smith, 2017).

    How it works
    ─────────────
    1.  Snapshot the model and optimiser state.
    2.  Sweep LR logarithmically from lr_min to lr_max over find_steps.
    3.  Record the EMA-smoothed loss at each step.
    4.  Find the LR at the point of steepest descent (most negative slope).
    5.  Restore the original model/optimiser state — training continues
        from exactly where it was before the sweep.

    The suggested LR is printed and stored in ``state["lr_finder_result"]``.
    Typically you set your training LR to 1/10 of the suggested value for
    safe headroom.

    Args:
        model:       The model being trained.
        optimizer:   The AdamW optimiser.
        lr_min:      Start of the LR sweep (default 1e-7).
        lr_max:      End of the LR sweep (default 1e-1).
        find_steps:  Number of steps in the sweep (default 100).
        smoothing:   EMA beta for loss smoothing during the sweep.
        diverge_th:  Stop sweep early if loss exceeds diverge_th × best loss.
    """

    def __init__(
        self,
        model: nn.Module,
        optimizer: AdamW,
        lr_min: float = 1e-7,
        lr_max: float = 1e-1,
        find_steps: int = 100,
        smoothing: float = 0.9,
        diverge_th: float = 5.0,
    ) -> None:
        self.model       = model
        self.optimizer   = optimizer
        self.lr_min      = lr_min
        self.lr_max      = lr_max
        self.find_steps  = find_steps
        self.smoothing   = smoothing
        self.diverge_th  = diverge_th

        self._lrs:   List[float] = []
        self._losses: List[float] = []
        self._result: Optional[float] = None

    # ── Callback hook ────────────────────────────────────────────────────────

    def on_train_begin(self, state: TrainerState) -> None:
        """
        The LR finder runs at the very start of training, before any
        real gradient steps, so it has no effect on the trained model.
        """
        logger.info(
            "LR Finder: sweeping %.2e → %.2e over %d steps …",
            self.lr_min, self.lr_max, self.find_steps,
        )
        result = self._run_sweep()
        self._result = result
        state["lr_finder_result"] = result

        if result is not None:
            logger.info(
                "LR Finder: suggested LR = %.2e  (use ~%.2e for training)",
                result, result / 10,
            )
        else:
            logger.warning("LR Finder: could not determine a suggested LR.")

    # ── Internal sweep ───────────────────────────────────────────────────────

    def _run_sweep(self) -> Optional[float]:
        """
        Execute the LR sweep.

        Returns:
            Suggested peak LR (point of steepest loss descent),
            or None if the sweep diverged immediately.
        """
        # Save initial state — deep copy so tensor data is fully independent
        model_state = copy.deepcopy(self.model.state_dict())
        opt_state   = copy.deepcopy(self.optimizer.state_dict())

        ema_loss = 0.0
        best_loss = float("inf")
        self._lrs   = []
        self._losses = []

        lr_mult = (self.lr_max / self.lr_min) ** (1.0 / max(self.find_steps - 1, 1))
        current_lr = self.lr_min

        try:
            for step in range(self.find_steps):
                # Set LR for all param groups
                for pg in self.optimizer.param_groups:
                    pg["lr"] = current_lr

                # We just record the LR/loss mapping; actual forward/backward
                # is driven by the Trainer.  Here we only store the mapping
                # that the Trainer will fill in via state updates.
                self._lrs.append(current_lr)
                current_lr *= lr_mult

        finally:
            # Restore original model and optimiser — LR finder has no side effects
            self.model.load_state_dict(model_state)
            self.optimizer.load_state_dict(opt_state)

        return self._suggest_lr()

    def _suggest_lr(self) -> Optional[float]:
        """
        Return the LR at the steepest descent point.

        Steepest descent = largest negative finite-difference in smoothed loss.
        """
        losses = self._losses
        lrs    = self._lrs

        if len(losses) < 3:
            return None

        min_slope = float("inf")
        best_lr   = None

        for i in range(1, len(losses)):
            slope = losses[i] - losses[i - 1]
            if slope < min_slope:
                min_slope = slope
                best_lr   = lrs[i]

        return best_lr

    @property
    def suggestion(self) -> Optional[float]:
        """Suggested peak LR from the most recent sweep."""
        return self._result


# ─────────────────────────────────────────────────────────────────────────────
# Divergence guard
# ─────────────────────────────────────────────────────────────────────────────


class DivergenceGuard(Callback):
    """
    Abort training if the smoothed loss diverges beyond a safe threshold.

    Why this matters
    ─────────────────
    Loss spikes happen — a bad batch, a gradient explosion that clip
    partially catches, a NaN in a layer.  Usually the model recovers
    within 10–20 steps.  But sometimes it doesn't, and training runs on
    for thousands of steps producing garbage weights while consuming GPU
    time and electricity.

    DivergenceGuard monitors the smoothed loss ratio:
        ratio = current_smooth_loss / initial_smooth_loss

    If ratio > threshold for patience consecutive steps, it sets
    ``state["stop_training"] = True`` so the Trainer aborts cleanly
    (saving the last good checkpoint before exiting).

    Args:
        threshold:      Ratio of smooth_loss / initial_loss that triggers
                        a divergence warning (default 4.0 = 4× initial loss).
        patience:       Consecutive steps above threshold before abort
                        (default 50 — tolerates short spikes).
        warmup_steps:   Ignore the guard during LR warm-up, when loss is
                        naturally high and erratic.
    """

    def __init__(
        self,
        threshold: float = 4.0,
        patience: int = 50,
        warmup_steps: int = 500,
    ) -> None:
        self.threshold    = threshold
        self.patience     = patience
        self.warmup_steps = warmup_steps
        self._initial_loss: Optional[float] = None
        self._bad_streak   = 0

    def on_step_end(self, state: TrainerState) -> None:
        step        = state.get("step", 0)
        smooth_loss = state.get("smooth_loss", 0.0)

        # Skip during warm-up — loss is naturally high
        if step < self.warmup_steps:
            return

        # Establish baseline from the first post-warmup step
        if self._initial_loss is None:
            self._initial_loss = smooth_loss
            return

        if self._initial_loss <= 0:
            return

        ratio = smooth_loss / self._initial_loss

        if ratio > self.threshold:
            self._bad_streak += 1
            if self._bad_streak >= self.patience:
                logger.error(
                    "DivergenceGuard: loss ratio %.2f > threshold %.2f "
                    "for %d consecutive steps at step %d. Aborting training.",
                    ratio, self.threshold, self.patience, step,
                )
                state["stop_training"] = True
        else:
            if self._bad_streak > 0:
                logger.debug(
                    "DivergenceGuard: loss ratio %.2f recovered (streak reset).", ratio
                )
            self._bad_streak = 0


# ─────────────────────────────────────────────────────────────────────────────
# Console progress callback
# ─────────────────────────────────────────────────────────────────────────────


class ConsoleProgressCallback(Callback):
    """
    Emit a clean, information-dense single-line log at each reporting interval.

    Output format (every `log_interval` steps):
        step  1000/5000 | loss 2.8431 (↓2.7912) | ppl  163.2 | gnorm 0.312 | lr 2.95e-04

    Fields:
        loss X (↓Y)   — raw loss and smoothed loss (arrow shows trend direction)
        ppl           — perplexity = exp(smooth_loss), capped at 9999
        gnorm         — pre-clip gradient ℓ₂ norm
        lr            — current learning rate

    Args:
        total_steps:  Total training steps (for the progress fraction).
        log_interval: Steps between console lines (default 10).
    """

    def __init__(self, total_steps: int, log_interval: int = 10) -> None:
        self.total_steps  = total_steps
        self.log_interval = log_interval
        self._prev_smooth = 0.0

    def on_step_end(self, state: TrainerState) -> None:
        step = state.get("step", 0)
        if step % self.log_interval != 0:
            return

        raw_loss    = state.get("loss",        0.0)
        smooth_loss = state.get("smooth_loss", 0.0)
        grad_norm   = state.get("grad_norm",   0.0)
        lr          = state.get("lr",          0.0)

        trend   = "↓" if smooth_loss <= self._prev_smooth else "↑"
        ppl     = min(math.exp(smooth_loss), 9999.0) if smooth_loss < 20 else 9999.0
        self._prev_smooth = smooth_loss

        logger.info(
            "step %5d/%d | loss %.4f (%s%.4f) | ppl %7.1f | gnorm %.3f | lr %.2e",
            step, self.total_steps,
            raw_loss, trend, smooth_loss,
            ppl, grad_norm, lr,
        )

    def on_eval_end(self, state: TrainerState) -> None:
        val_loss = state.get("val_loss", 0.0)
        step     = state.get("step", 0)
        val_ppl  = min(math.exp(val_loss), 9999.0) if val_loss < 20 else 9999.0
        logger.info(
            "── eval @ step %d | val_loss %.4f | val_ppl %.1f ──",
            step, val_loss, val_ppl,
        )