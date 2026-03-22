"""
llama3_gpt/monitor.py
---------------------
Training health monitoring: gradient norm tracking, loss smoothing,
and perplexity-based early stopping.

Why each component exists
──────────────────────────

GradientMonitor
    Gradient norms are the earliest signal of training instability.
    A healthy transformer shows:
        •  Norms rising during warm-up (gradients are large when the model
           is far from a good solution).
        •  Norms stabilising in the 0.1–2.0 range once training is underway.
        •  Occasional spikes (normal) that self-correct within a few steps.
    Warning signs:
        •  Norm > clip_threshold every step  → LR too high, or data issue.
        •  Norm suddenly jumps 10× and stays → loss spike / divergence.
        •  Norm collapses to ~0              → vanishing gradients / dead model.
    Tracking per-layer norms reveals *which* module is misbehaving,
    which a scalar global norm cannot show.

LossSmoother
    Raw step-level loss is extremely noisy due to batch variance.
    Exponential Moving Average (EMA) suppresses the noise while
    preserving the trend, making it easier to see:
        •  Whether the model is still improving.
        •  The true convergence plateau.
    EMA formula:  s_t = α · x_t  +  (1 − α) · s_{t-1}
    α = 1 − smoothing  (lower α = smoother, more lag).
    We apply bias correction for the first few steps (same as Adam):
        corrected = s_t / (1 − (1-α)^t)

EarlyStopping
    Stops training when val loss has not improved by more than
    `min_delta` for `patience` consecutive evaluation intervals.
    Saves the best checkpoint automatically.
    Prevents wasting GPU hours on a diverged or plateaued run.
"""

from __future__ import annotations

import logging
import math
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Gradient monitor
# ─────────────────────────────────────────────────────────────────────────────


@dataclass
class GradientStats:
    """
    Snapshot of gradient norms at a single training step.

    Attributes:
        step:           Global training step.
        global_norm:    ℓ₂ norm across all parameters (pre-clip).
        was_clipped:    True if global_norm exceeded the clip threshold.
        layer_norms:    Per-named-module norm dict (populated if track_layers=True).
        max_layer:      Name of the layer with the highest gradient norm.
        min_layer:      Name of the layer with the lowest gradient norm.
    """

    step: int
    global_norm: float
    was_clipped: bool
    layer_norms: Dict[str, float] = field(default_factory=dict)
    max_layer: str = ""
    min_layer: str = ""


class GradientMonitor:
    """
    Tracks gradient norms before the optimiser step.

    Call :meth:`record` immediately after ``loss.backward()`` and before
    ``optimizer.step()``.  The raw (pre-clip) norms reflect the true
    gradient magnitude; post-clip norms are always bounded and hide
    instability.

    Args:
        model:          The model being trained.
        clip_threshold: The norm value used for gradient clipping.
                        Used to flag whether a step was clipped.
        history_len:    Number of recent steps to keep in memory.
        track_layers:   If True, also compute per-module norms.
                        Adds ~5 % overhead — disable for large models.
        spike_factor:   Warn when norm exceeds spike_factor × recent mean.
    """

    def __init__(
        self,
        model: nn.Module,
        clip_threshold: float = 1.0,
        history_len: int = 200,
        track_layers: bool = False,
        spike_factor: float = 5.0,
    ) -> None:
        self.model           = model
        self.clip_threshold  = clip_threshold
        self.track_layers    = track_layers
        self.spike_factor    = spike_factor
        self._history: deque[GradientStats] = deque(maxlen=history_len)

    # ── Public API ───────────────────────────────────────────────────────────

    def record(self, step: int) -> GradientStats:
        """
        Compute and store gradient norms for the current step.

        Must be called AFTER ``loss.backward()`` and BEFORE
        ``clip_grad_norm_`` / ``optimizer.step()``.

        Args:
            step: Current global training step.

        Returns:
            GradientStats snapshot for this step.
        """
        global_norm = self._compute_global_norm()
        was_clipped = global_norm > self.clip_threshold

        layer_norms: Dict[str, float] = {}
        max_layer = min_layer = ""

        if self.track_layers:
            layer_norms = self._compute_layer_norms()
            if layer_norms:
                max_layer = max(layer_norms, key=layer_norms.__getitem__)
                min_layer = min(layer_norms, key=layer_norms.__getitem__)

        stats = GradientStats(
            step=step,
            global_norm=global_norm,
            was_clipped=was_clipped,
            layer_norms=layer_norms,
            max_layer=max_layer,
            min_layer=min_layer,
        )
        self._history.append(stats)
        self._check_spike(stats)
        return stats

    def recent_mean_norm(self, window: int = 50) -> float:
        """Return the mean global norm over the last `window` steps."""
        recent = list(self._history)[-window:]
        if not recent:
            return 0.0
        return sum(s.global_norm for s in recent) / len(recent)

    def clip_rate(self, window: int = 100) -> float:
        """
        Fraction of recent steps where the gradient was clipped.

        A healthy model clips <20 % of steps at steady state.
        Consistently >50 % suggests the LR is too high.
        """
        recent = list(self._history)[-window:]
        if not recent:
            return 0.0
        return sum(1 for s in recent if s.was_clipped) / len(recent)

    def to_log_dict(self, stats: GradientStats) -> Dict[str, float]:
        """
        Return a flat dict suitable for ``mlflow.log_metrics``.

        Args:
            stats: The GradientStats snapshot to serialise.
        """
        d: Dict[str, float] = {
            "grad/global_norm":  round(stats.global_norm, 4),
            "grad/clipped":      float(stats.was_clipped),
            "grad/clip_rate":    round(self.clip_rate(), 3),
            "grad/mean_norm_50": round(self.recent_mean_norm(50), 4),
        }
        if stats.layer_norms:
            d["grad/max_layer_norm"] = round(stats.layer_norms.get(stats.max_layer, 0), 4)
            d["grad/min_layer_norm"] = round(stats.layer_norms.get(stats.min_layer, 0), 4)
        return d

    # ── Private helpers ──────────────────────────────────────────────────────

    def _compute_global_norm(self) -> float:
        """ℓ₂ norm across all parameters that have a gradient."""
        total_sq = 0.0
        for p in self.model.parameters():
            if p.grad is not None:
                total_sq += p.grad.detach().float().norm(2).item() ** 2
        return math.sqrt(total_sq)

    def _compute_layer_norms(self) -> Dict[str, float]:
        """Per-named-module gradient norm (leaf Linear/Embedding layers only)."""
        norms: Dict[str, float] = {}
        for name, module in self.model.named_modules():
            if not isinstance(module, (nn.Linear, nn.Embedding)):
                continue
            sq = 0.0
            for p in module.parameters(recurse=False):
                if p.grad is not None:
                    sq += p.grad.detach().float().norm(2).item() ** 2
            if sq > 0:
                norms[name] = math.sqrt(sq)
        return norms

    def _check_spike(self, stats: GradientStats) -> None:
        """Warn if the norm is an unusually large multiple of the recent mean."""
        if len(self._history) < 10:
            return
        mean = self.recent_mean_norm(window=50)
        if mean > 0 and stats.global_norm > self.spike_factor * mean:
            logger.warning(
                "Gradient spike at step %d: norm=%.3f (%.1f× mean=%.3f). "
                "Consider reducing LR or checking the data.",
                stats.step, stats.global_norm,
                stats.global_norm / mean, mean,
            )


# ─────────────────────────────────────────────────────────────────────────────
# Loss smoother
# ─────────────────────────────────────────────────────────────────────────────


class LossSmoother:
    """
    Exponential Moving Average (EMA) smoother for noisy training loss.

    Why EMA over a simple rolling average?
        •  EMA weights recent values more heavily — it reacts faster to
           genuine trend changes (e.g. sudden divergence).
        •  It requires O(1) memory regardless of history length.
        •  Bias correction ensures the estimate is accurate from step 1,
           not only after the window has filled.

    Args:
        smoothing: EMA decay factor β (closer to 1 = smoother, more lag).
                   Typical values: 0.9 (responsive) to 0.99 (very smooth).
    """

    def __init__(self, smoothing: float = 0.95) -> None:
        if not 0.0 < smoothing < 1.0:
            raise ValueError(f"smoothing must be in (0, 1), got {smoothing}")
        self.beta   = 1.0 - smoothing   # α in the formula
        self._ema   = 0.0
        self._steps = 0

    def update(self, value: float) -> float:
        """
        Feed a new raw loss value and return the bias-corrected EMA.

        Args:
            value: Raw loss for the current step.

        Returns:
            Smoothed (bias-corrected) loss estimate.
        """
        self._steps += 1
        self._ema    = self.beta * value + (1.0 - self.beta) * self._ema
        # Bias correction: the EMA is initialised at 0 and under-estimates
        # early values until the window fills.
        corrected = self._ema / (1.0 - (1.0 - self.beta) ** self._steps)
        return corrected

    @property
    def value(self) -> float:
        """Current bias-corrected smoothed loss."""
        if self._steps == 0:
            return 0.0
        return self._ema / (1.0 - (1.0 - self.beta) ** self._steps)

    def reset(self) -> None:
        """Reset state (e.g. when switching from train to val phase)."""
        self._ema   = 0.0
        self._steps = 0


# ─────────────────────────────────────────────────────────────────────────────
# Early stopping
# ─────────────────────────────────────────────────────────────────────────────


class EarlyStopping:
    """
    Halt training when validation loss stops improving.

    The patience counter increments each time :meth:`step` is called
    without a new best val_loss.  Training should stop when
    :attr:`should_stop` is True.

    Args:
        patience:   Number of evaluation intervals without improvement
                    before stopping.  e.g. patience=5 with eval_interval=500
                    means the model gets 2500 steps to improve.
        min_delta:  Minimum improvement in val_loss to count as progress.
                    Prevents stopping due to tiny floating-point oscillations.
        mode:       'min' (lower is better, default) or 'max'.
    """

    def __init__(
        self,
        patience: int = 5,
        min_delta: float = 1e-4,
        mode: str = "min",
    ) -> None:
        if mode not in ("min", "max"):
            raise ValueError(f"mode must be 'min' or 'max', got {mode}")
        self.patience    = patience
        self.min_delta   = min_delta
        self.mode        = mode
        self._counter    = 0
        self._best: Optional[float] = None
        self.should_stop = False
        self.best_step   = 0

    def step(self, val_loss: float, current_step: int) -> bool:
        """
        Report a new validation loss and update the stopping state.

        Args:
            val_loss:     Current validation loss (or metric).
            current_step: Global training step (for logging).

        Returns:
            True if training should stop, False otherwise.
        """
        improved = self._is_improvement(val_loss)

        if improved:
            self._best    = val_loss
            self._counter = 0
            self.best_step = current_step
            logger.info(
                "EarlyStopping: new best val_loss=%.5f at step %d.",
                val_loss, current_step,
            )
        else:
            self._counter += 1
            logger.info(
                "EarlyStopping: no improvement (%.5f vs best %.5f). "
                "Patience %d/%d.",
                val_loss, self._best or float("inf"),
                self._counter, self.patience,
            )
            if self._counter >= self.patience:
                logger.warning(
                    "EarlyStopping triggered at step %d. "
                    "Best val_loss=%.5f at step %d.",
                    current_step, self._best or float("inf"), self.best_step,
                )
                self.should_stop = True

        return self.should_stop

    @property
    def best_loss(self) -> Optional[float]:
        """Best validation loss seen so far."""
        return self._best

    @property
    def counter(self) -> int:
        """Current patience counter."""
        return self._counter

    def state_dict(self) -> dict:
        """Serialise for checkpoint saving."""
        return {
            "counter":     self._counter,
            "best":        self._best,
            "should_stop": self.should_stop,
            "best_step":   self.best_step,
        }

    def load_state_dict(self, state: dict) -> None:
        """Restore from a checkpoint."""
        self._counter    = state["counter"]
        self._best       = state["best"]
        self.should_stop = state["should_stop"]
        self.best_step   = state.get("best_step", 0)

    def _is_improvement(self, val_loss: float) -> bool:
        if self._best is None:
            return True
        if self.mode == "min":
            return val_loss < self._best - self.min_delta
        return val_loss > self._best + self.min_delta