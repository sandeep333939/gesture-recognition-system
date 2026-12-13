"""Unit tests for OneEuroFilter and GestureControlEngine."""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.contracts import ActionEvent, FeatureBundle, GesturePrediction
from src.control_engine import GestureControlEngine, OneEuroFilter

DEFAULT_CONTROL_CFG = {
    "min_confidence": 0.72,
    "window_size": 8,
    "enter_consensus": 6,
    "exit_consensus": 4,
    "cooldown_sec": 1.2,
    "pinch_min_ratio": 0.20,
    "pinch_max_ratio": 1.25,
    "one_euro_min_cutoff": 1.0,
    "one_euro_beta": 0.007,
    "volume_deadband_pct": 1.5,
}

DEFAULT_ACTIONS_CFG = {
    "open_palm": {
        "mode": "discrete",
        "action_type": "media_play_pause",
        "repeatable": False,
    },
    "thumbs_up": {
        "mode": "discrete",
        "action_type": "volume_step_up",
        "delta": 5.0,
        "repeatable": True,
    },
    "thumbs_down": {
        "mode": "discrete",
        "action_type": "volume_step_down",
        "delta": -5.0,
        "repeatable": True,
    },
    "fist": {
        "mode": "discrete",
        "action_type": "volume_mute_toggle",
        "repeatable": False,
    },
    "peace_sign": {
        "mode": "discrete",
        "action_type": "media_next",
        "repeatable": False,
    },
    "pinch_volume": {
        "mode": "continuous",
        "action_type": "set_volume_percent",
    },
}


def _make_engine() -> GestureControlEngine:
    return GestureControlEngine(DEFAULT_CONTROL_CFG, DEFAULT_ACTIONS_CFG)


def _make_pred(
    label: str, confidence: float = 0.95, is_confident: bool = True
) -> GesturePrediction:
    return GesturePrediction(
        label=label, confidence=confidence, is_confident=is_confident
    )


def _make_bundle(pinch_ratio: float) -> FeatureBundle:
    return FeatureBundle(
        vector=np.zeros(67, dtype=np.float32),
        pinch_ratio=pinch_ratio,
        hand_scale=0.25,
    )


def test_single_frame_noise_spikes_do_not_fire_actions() -> None:
    engine = _make_engine()
    t = 0.0
    dt = 1.0 / 30.0

    # Feed neutral baseline interspersed with isolated single-frame spikes
    stream = [
        _make_pred("neutral"),
        _make_pred("open_palm"),  # spike 1
        _make_pred("neutral"),
        _make_pred("fist"),  # spike 2
        _make_pred("neutral"),
        _make_pred("peace_sign"),  # spike 3
        None,  # dropped hand frame
        _make_pred("open_palm", confidence=0.40, is_confident=False),  # low-conf spike
    ]

    events: list[ActionEvent] = []
    for pred in stream:
        t += dt
        state, event = engine.update(pred, None, t)
        if event is not None:
            events.append(event)

    assert events == []
    assert state.stable_label == "none"


def test_hysteresis_prevents_flicker_at_boundary() -> None:
    engine = _make_engine()
    t = 0.0
    dt = 1.0 / 30.0

    # 1. Five frames of open_palm (< enter_consensus=6) -> still "none"
    for _ in range(5):
        t += dt
        state, event = engine.update(_make_pred("open_palm"), None, t)
        assert state.stable_label == "none"
        assert event is None

    # 2. Sixth frame crosses enter_consensus=6 -> enters "open_palm" and fires once
    t += dt
    state, event = engine.update(_make_pred("open_palm"), None, t)
    assert state.stable_label == "open_palm"
    assert event is not None
    assert event.action_type == "media_play_pause"

    # 3. Pad to full window of 8 open_palm frames -> held, no duplicate fire
    for _ in range(2):
        t += dt
        state, event = engine.update(_make_pred("open_palm"), None, t)
        assert state.stable_label == "open_palm"
        assert event is None

    # 4. Inject 4 noisy "none" frames -> window still has 4 open_palm (>= exit_consensus=4)
    #    Hysteresis must hold "open_palm" without dropping or re-firing.
    for _ in range(4):
        t += dt
        state, event = engine.update(_make_pred("none", 0.2, False), None, t)
        assert state.stable_label == "open_palm"
        assert event is None

    # 5. Fifth "none" frame drops open_palm count to 3 (< exit_consensus=4) -> exits to "none"
    t += dt
    state, event = engine.update(_make_pred("none", 0.2, False), None, t)
    assert state.stable_label == "none"
    assert event is None

    # 6. Immediate single "open_palm" frame brings count back to 4, NOT 6 -> must NOT flicker back on
    t += dt
    state, event = engine.update(_make_pred("open_palm"), None, t)
    assert state.stable_label == "none"
    assert event is None


def test_discrete_repeatable_cooldown_and_neutral_unlock() -> None:
    engine = _make_engine()
    t = 0.0

    # Enter repeatable thumbs_up at t=0.6s
    fired: list[ActionEvent] = []
    for _ in range(6):
        t += 0.1
        _, event = engine.update(_make_pred("thumbs_up"), None, t)
        if event is not None:
            fired.append(event)

    assert len(fired) == 1
    assert fired[0].action_type == "volume_step_up"
    assert fired[0].value == pytest.approx(5.0)

    # Holding before cooldown (1.2s) elapses must not re-fire
    t += 0.8
    _, event = engine.update(_make_pred("thumbs_up"), None, t)
    assert event is None

    # Once cooldown >= 1.2s elapses, repeatable gesture fires again
    t += 0.5
    _, event = engine.update(_make_pred("thumbs_up"), None, t)
    assert event is not None
    assert event.action_type == "volume_step_up"

    # Non-repeatable open_palm fires once, stays locked while held, unlocks after neutral
    t += 0.1
    for _ in range(6):
        t += 0.05
        _, _ = engine.update(_make_pred("neutral"), None, t)

    open_events: list[ActionEvent] = []
    for _ in range(10):
        t += 0.5
        _, event = engine.update(_make_pred("open_palm"), None, t)
        if event is not None:
            open_events.append(event)
    assert len(open_events) == 1

    # Return to neutral to unlock, then enter open_palm again
    for _ in range(6):
        t += 0.05
        engine.update(_make_pred("neutral"), None, t)

    retrigger_events: list[ActionEvent] = []
    for _ in range(6):
        t += 0.05
        _, event = engine.update(_make_pred("open_palm"), None, t)
        if event is not None:
            retrigger_events.append(event)
    assert len(retrigger_events) == 1


def test_one_euro_filter_reduces_jitter_and_handles_edge_cases() -> None:
    oef = OneEuroFilter(min_cutoff=1.0, beta=0.007, d_cutoff=1.0)
    dt = 1.0 / 30.0
    raw_samples = [0.70 + (0.04 if i % 2 == 0 else -0.04) for i in range(60)]
    filtered_samples = [oef.filter(val, i * dt) for i, val in enumerate(raw_samples)]

    # Measure standard deviation over steady-state tail
    raw_std = float(np.std(raw_samples[10:]))
    filtered_std = float(np.std(filtered_samples[10:]))
    assert filtered_std < raw_std * 0.5

    # Duplicate or backward timestamp returns previous filtered value safely
    last_val = filtered_samples[-1]
    assert oef.filter(1.5, 59 * dt) == pytest.approx(last_val)
    assert oef.filter(1.5, 58 * dt) == pytest.approx(last_val)

    # Reset clears history so next value initializes immediately without lag
    oef.reset()
    assert oef.filter(0.25, 10.0) == pytest.approx(0.25)


def test_continuous_pinch_smoothing_deadband_and_filter_reset() -> None:
    engine = _make_engine()
    t = 0.0
    dt = 1.0 / 30.0

    # Enter continuous pinch_volume mode (6 frames at ratio=0.725 -> exactly 50%)
    emitted: list[ActionEvent] = []
    for _ in range(6):
        t += dt
        state, event = engine.update(
            _make_pred("pinch_volume"), _make_bundle(0.725), t
        )
        if event is not None:
            emitted.append(event)

    assert state.continuous_mode is True
    assert state.continuous_value == pytest.approx(50.0, abs=1e-6)
    assert len(emitted) == 1
    assert emitted[0].action_type == "set_volume_percent"
    assert emitted[0].value == pytest.approx(50.0, abs=1e-6)

    # Tiny jitter around 0.725 (+/-0.005 ratio -> +/-0.48% raw, even smaller after One Euro)
    # Must be suppressed by volume_deadband_pct=1.5
    micro_events: list[ActionEvent] = []
    for i in range(15):
        t += dt
        jittered_ratio = 0.725 + (0.005 if i % 2 == 0 else -0.005)
        state, event = engine.update(
            _make_pred("pinch_volume"), _make_bundle(jittered_ratio), t
        )
        if event is not None:
            micro_events.append(event)
    assert micro_events == []

    # Large deliberate pinch opening toward 1.15 -> crosses deadband and emits upward updates
    large_events: list[ActionEvent] = []
    for _ in range(10):
        t += dt
        state, event = engine.update(
            _make_pred("pinch_volume"), _make_bundle(1.15), t
        )
        if event is not None:
            large_events.append(event)

    assert len(large_events) >= 1
    assert large_events[-1].value is not None
    assert large_events[-1].value > 70.0
    # Verify consecutive emitted values respect deadband
    prev_val = emitted[0].value
    assert prev_val is not None
    for ev in large_events:
        assert ev.value is not None
        assert abs(ev.value - prev_val) >= DEFAULT_CONTROL_CFG["volume_deadband_pct"] - 1e-9
        prev_val = ev.value

    # Exit continuous mode (5 frames of neutral drops pinch_volume below exit_consensus=4)
    for _ in range(5):
        t += dt
        state, event = engine.update(_make_pred("neutral"), _make_bundle(1.15), t)
    assert state.continuous_mode is False
    assert state.continuous_value is None

    # Re-enter pinch_volume immediately at ratio=0.20 (0%) -> filter was reset,
    # so the very first emitted value is 0.0% without stale lag from 1.15.
    reenter_events: list[ActionEvent] = []
    for _ in range(6):
        t += dt
        state, event = engine.update(
            _make_pred("pinch_volume"), _make_bundle(0.20), t
        )
        if event is not None:
            reenter_events.append(event)
    assert len(reenter_events) == 1
    assert reenter_events[0].value == pytest.approx(0.0, abs=1e-6)


def test_paused_mode_suppresses_all_actions_but_updates_hud_state() -> None:
    engine = _make_engine()
    engine.set_paused(True)
    assert engine.paused is True

    t = 0.0
    dt = 1.0 / 30.0

    # Discrete gesture while paused: state updates, zero events emitted
    for _ in range(8):
        t += dt
        state, event = engine.update(_make_pred("open_palm"), None, t)
        assert state.paused is True
        assert event is None
    assert state.stable_label == "open_palm"

    # Continuous gesture while paused: HUD continuous_value updates, zero events emitted
    for _ in range(8):
        t += dt
        state, event = engine.update(
            _make_pred("pinch_volume"), _make_bundle(0.725), t
        )
        assert state.paused is True
        assert event is None
    assert state.stable_label == "pinch_volume"
    assert state.continuous_mode is True
    assert state.continuous_value == pytest.approx(50.0, abs=1e-6)

    # Unpausing restores action emission
    engine.set_paused(False)
    t += dt
    state, event = engine.update(
        _make_pred("pinch_volume"), _make_bundle(0.725), t
    )
    assert state.paused is False
    assert event is not None
    assert event.action_type == "set_volume_percent"
    assert math.isclose(event.value or 0.0, 50.0, abs_tol=1e-6)