"""
tests/test_monitor.py
---------------------
Unit tests for GradientMonitor, LossSmoother, EarlyStopping,
and the callback system.
"""

from __future__ import annotations

import math
import unittest
from unittest.mock import MagicMock, patch

import torch
import torch.nn as nn

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))

from llama3_gpt.monitor import EarlyStopping, GradientMonitor, LossSmoother
from llama3_gpt.callbacks import (
    Callback,
    CallbackList,
    ConsoleProgressCallback,
    DivergenceGuard,
)


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────


def _tiny_model() -> nn.Module:
    """Two-layer linear model with known parameter structure."""
    return nn.Sequential(nn.Linear(8, 4), nn.ReLU(), nn.Linear(4, 2))


def _put_grads(model: nn.Module, value: float = 1.0) -> None:
    """Fill every parameter gradient with a constant tensor."""
    for p in model.parameters():
        p.grad = torch.full_like(p, value)


# ─────────────────────────────────────────────────────────────────────────────
# GradientMonitor
# ─────────────────────────────────────────────────────────────────────────────


class TestGradientMonitor(unittest.TestCase):

    def setUp(self):
        self.model   = _tiny_model()
        self.monitor = GradientMonitor(self.model, clip_threshold=1.0)

    def test_global_norm_positive(self):
        """Global norm must be positive when gradients exist."""
        _put_grads(self.model, 1.0)
        stats = self.monitor.record(step=1)
        self.assertGreater(stats.global_norm, 0.0)

    def test_global_norm_finite(self):
        _put_grads(self.model, 0.5)
        stats = self.monitor.record(step=1)
        self.assertTrue(math.isfinite(stats.global_norm))

    def test_clipped_flag_set_when_norm_exceeds_threshold(self):
        """was_clipped must be True when global norm > clip_threshold."""
        # Fill grads with large values so norm >> 1.0
        _put_grads(self.model, 100.0)
        stats = self.monitor.record(step=1)
        self.assertTrue(stats.was_clipped)

    def test_not_clipped_when_norm_small(self):
        _put_grads(self.model, 0.001)
        stats = self.monitor.record(step=1)
        self.assertFalse(stats.was_clipped)

    def test_recent_mean_norm_empty(self):
        """recent_mean_norm returns 0 when no history exists."""
        self.assertEqual(self.monitor.recent_mean_norm(), 0.0)

    def test_recent_mean_norm_after_records(self):
        for i in range(5):
            _put_grads(self.model, 1.0)
            self.monitor.record(step=i)
        mean = self.monitor.recent_mean_norm(window=5)
        self.assertGreater(mean, 0.0)

    def test_clip_rate_zero_initially(self):
        self.assertEqual(self.monitor.clip_rate(), 0.0)

    def test_clip_rate_one_when_always_clipped(self):
        for i in range(10):
            _put_grads(self.model, 1000.0)
            self.monitor.record(step=i)
        self.assertAlmostEqual(self.monitor.clip_rate(window=10), 1.0)

    def test_to_log_dict_keys(self):
        _put_grads(self.model, 1.0)
        stats = self.monitor.record(step=1)
        d = self.monitor.to_log_dict(stats)
        for key in ("grad/global_norm", "grad/clipped", "grad/clip_rate"):
            self.assertIn(key, d)

    def test_zero_grad_gives_zero_norm(self):
        """With no gradients, global norm should be 0."""
        for p in self.model.parameters():
            p.grad = None
        stats = self.monitor.record(step=1)
        self.assertEqual(stats.global_norm, 0.0)

    def test_layer_norms_populated_when_tracking(self):
        monitor = GradientMonitor(self.model, track_layers=True)
        _put_grads(self.model, 1.0)
        stats = monitor.record(step=1)
        self.assertGreater(len(stats.layer_norms), 0)

    def test_layer_norms_empty_when_not_tracking(self):
        _put_grads(self.model, 1.0)
        stats = self.monitor.record(step=1)
        self.assertEqual(len(stats.layer_norms), 0)

    def test_step_stored_in_stats(self):
        _put_grads(self.model, 1.0)
        stats = self.monitor.record(step=42)
        self.assertEqual(stats.step, 42)


# ─────────────────────────────────────────────────────────────────────────────
# LossSmoother
# ─────────────────────────────────────────────────────────────────────────────


class TestLossSmoother(unittest.TestCase):

    def test_single_update_equals_input(self):
        """
        After one update the bias-corrected EMA equals the input exactly.
        (1 - β)^1 → correction factor = 1 when β=0 effectively)
        """
        smoother = LossSmoother(smoothing=0.5)
        result   = smoother.update(3.0)
        self.assertAlmostEqual(result, 3.0, places=5)

    def test_smoothed_value_less_noisy(self):
        """
        Smoothed loss should NOT jump as much as raw loss when noise is added.
        """
        smoother = LossSmoother(smoothing=0.95)
        for _ in range(20):
            smoother.update(2.0)
        # Inject a spike
        after_spike = smoother.update(10.0)
        self.assertLess(after_spike, 10.0)

    def test_converges_to_constant_input(self):
        """
        When fed a constant, the EMA must converge to that constant.
        """
        smoother = LossSmoother(smoothing=0.95)
        val = 2.5
        for _ in range(500):
            result = smoother.update(val)
        self.assertAlmostEqual(result, val, places=2)

    def test_value_property_zero_before_updates(self):
        smoother = LossSmoother()
        self.assertEqual(smoother.value, 0.0)

    def test_reset_clears_state(self):
        smoother = LossSmoother()
        smoother.update(5.0)
        smoother.reset()
        self.assertEqual(smoother.value, 0.0)

    def test_invalid_smoothing_raises(self):
        with self.assertRaises(ValueError):
            LossSmoother(smoothing=0.0)
        with self.assertRaises(ValueError):
            LossSmoother(smoothing=1.0)

    def test_monotonically_tracks_trend(self):
        """Smoothed loss should trend downward when raw loss decreases."""
        smoother = LossSmoother(smoothing=0.9)
        prev = smoother.update(10.0)
        for loss in [8.0, 6.0, 4.0, 2.0]:
            current = smoother.update(loss)
            self.assertLess(current, prev)
            prev = current


# ─────────────────────────────────────────────────────────────────────────────
# EarlyStopping
# ─────────────────────────────────────────────────────────────────────────────


class TestEarlyStopping(unittest.TestCase):

    def test_does_not_stop_on_improvement(self):
        es = EarlyStopping(patience=3, min_delta=1e-4)
        for loss in [3.0, 2.5, 2.0, 1.5]:
            should_stop = es.step(loss, current_step=1)
        self.assertFalse(should_stop)
        self.assertFalse(es.should_stop)

    def test_stops_after_patience_exceeded(self):
        es = EarlyStopping(patience=3, min_delta=1e-4)
        es.step(2.0, current_step=1)        # establishes best
        for i in range(3):
            es.step(2.5, current_step=i+2)  # no improvement
        self.assertTrue(es.should_stop)

    def test_counter_resets_on_improvement(self):
        es = EarlyStopping(patience=5, min_delta=1e-4)
        es.step(2.0, current_step=1)
        es.step(2.5, current_step=2)        # bad
        es.step(2.5, current_step=3)        # bad → counter = 2
        es.step(1.5, current_step=4)        # improvement → counter resets
        self.assertEqual(es.counter, 0)

    def test_best_loss_updated(self):
        es = EarlyStopping(patience=3)
        es.step(3.0, current_step=1)
        es.step(2.0, current_step=2)
        self.assertAlmostEqual(es.best_loss, 2.0)

    def test_first_step_always_accepted(self):
        """The very first val_loss should always be accepted as the best."""
        es = EarlyStopping(patience=3)
        es.step(999.0, current_step=1)
        self.assertEqual(es.best_loss, 999.0)
        self.assertEqual(es.counter, 0)

    def test_max_mode(self):
        """In 'max' mode, higher is better."""
        es = EarlyStopping(patience=2, mode="max", min_delta=1e-4)
        es.step(0.5, current_step=1)
        es.step(0.8, current_step=2)   # improvement
        self.assertEqual(es.counter, 0)

    def test_state_dict_roundtrip(self):
        """Save and restore state — counter and best must be preserved."""
        es = EarlyStopping(patience=5)
        es.step(2.0, current_step=10)
        es.step(2.5, current_step=20)   # counter = 1
        state = es.state_dict()

        es2 = EarlyStopping(patience=5)
        es2.load_state_dict(state)
        self.assertEqual(es2.counter, es.counter)
        self.assertEqual(es2.best_loss, es.best_loss)

    def test_invalid_mode_raises(self):
        with self.assertRaises(ValueError):
            EarlyStopping(mode="banana")


# ─────────────────────────────────────────────────────────────────────────────
# Callbacks
# ─────────────────────────────────────────────────────────────────────────────


class TestCallbackList(unittest.TestCase):

    def test_all_hooks_called(self):
        """Every registered callback must receive each hook call."""
        called = {"begin": 0, "step": 0, "eval": 0, "end": 0}

        class Tracker(Callback):
            def on_train_begin(self, state):  called["begin"] += 1
            def on_step_end(self, state):     called["step"]  += 1
            def on_eval_end(self, state):     called["eval"]  += 1
            def on_train_end(self, state):    called["end"]   += 1

        cb_list = CallbackList([Tracker(), Tracker()])
        state   = {}
        cb_list.on_train_begin(state)
        cb_list.on_step_end(state)
        cb_list.on_eval_end(state)
        cb_list.on_train_end(state)

        self.assertEqual(called["begin"], 2)
        self.assertEqual(called["step"],  2)
        self.assertEqual(called["eval"],  2)
        self.assertEqual(called["end"],   2)

    def test_add_callback(self):
        cb_list = CallbackList()
        cb_list.add(ConsoleProgressCallback(total_steps=100))
        self.assertEqual(len(cb_list._callbacks), 1)


class TestDivergenceGuard(unittest.TestCase):

    def test_does_not_stop_in_warmup(self):
        guard = DivergenceGuard(threshold=2.0, patience=1, warmup_steps=100)
        state = {"step": 50, "smooth_loss": 999.0, "stop_training": False}
        guard.on_step_end(state)
        self.assertFalse(state["stop_training"])

    def test_stops_on_sustained_divergence(self):
        guard = DivergenceGuard(threshold=2.0, patience=3, warmup_steps=0)
        state = {"step": 1, "smooth_loss": 1.0, "stop_training": False}
        guard.on_step_end(state)  # sets baseline = 1.0

        # Simulate sustained high loss
        for i in range(3):
            state["step"]        = i + 2
            state["smooth_loss"] = 5.0  # ratio = 5.0 > threshold 2.0
            guard.on_step_end(state)

        self.assertTrue(state["stop_training"])

    def test_does_not_stop_on_normal_loss(self):
        guard = DivergenceGuard(threshold=4.0, patience=10, warmup_steps=0)
        state = {"step": 1, "smooth_loss": 2.0, "stop_training": False}
        guard.on_step_end(state)
        state["step"]        = 2
        state["smooth_loss"] = 2.1   # ratio ≈ 1.05, well below threshold
        guard.on_step_end(state)
        self.assertFalse(state["stop_training"])

    def test_streak_resets_after_recovery(self):
        guard = DivergenceGuard(threshold=2.0, patience=5, warmup_steps=0)
        state = {"step": 1, "smooth_loss": 1.0, "stop_training": False}
        guard.on_step_end(state)

        state["step"] = 2; state["smooth_loss"] = 3.0  # bad
        guard.on_step_end(state)
        self.assertEqual(guard._bad_streak, 1)

        state["step"] = 3; state["smooth_loss"] = 1.1  # recovered
        guard.on_step_end(state)
        self.assertEqual(guard._bad_streak, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)