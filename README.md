# Hand Gesture Control

A local, zero-cost Windows computer vision application that recognizes static hand gestures and continuous pinch motion from a standard webcam to control system audio volume, mute state, and media playback.

Built with a **contract-first, modular pipeline** (`src/contracts.py`) so perception backends, classifiers, control filters, and OS drivers can be swapped or tested independently without rewriting downstream code.

---

## Features

* **100% Local & Zero API Cost:** Runs on CPU via MediaPipe Tasks (`HandLandmarker`) and `scikit-learn` (`MLPClassifier`), leaving GPU VRAM completely free for optional PyTorch extensions.
* **Scale- & Translation-Invariant Features (`v1_2d_geom`):** Anchors 21 hand landmarks to the wrist (`0`), normalizes by palm length (`0 -> 9`), and engineers a 67-dimensional geometric vector plus a distance-invariant `pinch_ratio`.
* **Dual-Mode Temporal Control:**
  * **Discrete Actions:** Sliding-window consensus with asymmetric enter/exit hysteresis and repeat cooldowns to eliminate single-frame flicker.
  * **Continuous Pinch Volume:** Speed-adaptive **One Euro Filter** (Casiez et al., CHI 2012) with a `1.5%` deadband for smooth, low-lag 0–100% volume control.
* **Leak-Free Training Workflow:** Records clips tagged by `session_id` and evaluates with `GroupShuffleSplit` and `GroupKFold` so adjacent frames never leak between train and test splits.
* **Built-In Safety Controls:** Includes a non-destructive `--dry-run` driver, a live `[P]` pause toggle with a HUD badge, and automatic Windows Core Audio COM endpoint recovery.

---

## Default Gesture-to-Action Mapping

Configured in `config/actions.yaml`:

| Gesture | Mode | Action | Behavior |
| :--- | :--- | :--- | :--- |
| `open_palm` | Discrete | `media_play_pause` | Fires once on entry; unlocks after `neutral` / `none` |
| `thumbs_up` | Discrete | `volume_step_up` (`+5%`) | Repeats every `cooldown_sec` while held |
| `thumbs_down` | Discrete | `volume_step_down` (`-5%`) | Repeats every `cooldown_sec` while held |
| `fist` | Discrete | `volume_mute_toggle` | Toggles speaker mute once on entry |
| `peace_sign` | Discrete | `media_next` | Skips to next media track once on entry |
| `pinch_volume` | Continuous | `set_volume_percent` | Maps filtered thumb–index pinch ratio to `0–100%` |
| `neutral` | — | None | Safe resting pose; resets discrete action locks |

---

## System Architecture

All modules communicate exclusively through frozen dataclasses and `Protocol` interfaces in `src/contracts.py`. `main.py` acts as the single composition root.

```text
Webcam (OpenCV) -> MediaPipe HandLandmarker (VIDEO) -> Feature Engine (67-dim + pinch_ratio)
     -> MLP Classifier (Confidence Gate) -> Control Engine (Hysteresis FSM + One Euro Filter)
     -> OS Action Driver (pycaw / pynput / DryRun) + Stateless HUD Renderer
```

### Project Structure

```text
hand-gesture-control/
├── pyproject.toml              # uv environment, dependencies, and pytest configuration
├── main.py                     # CLI entrypoint (--config, --dry-run) & composition root
├── config/
│   └── actions.yaml            # Camera, model paths, thresholds, and gesture mappings
├── models/
│   ├── hand_landmarker.task    # Official MediaPipe FP16 landmark bundle (downloaded)
│   └── gesture_mlp.joblib      # Trained versioned scikit-learn pipeline (generated)
├── data/
│   └── gesture_dataset.csv     # Session-grouped training dataset (generated)
├── src/
│   ├── contracts.py            # Frozen dataclasses & Protocol interfaces
│   ├── capture.py              # WebcamCapture (DirectShow, mirroring, RGB, monotonic ms, FPS)
│   ├── perception.py           # MediaPipeHandDetector (HandLandmarker in VIDEO mode)
│   ├── features.py             # Wrist-anchored 67-dim feature vector & pinch_ratio
│   ├── classifier.py           # SklearnGestureClassifier with feature_version check
│   ├── control_engine.py       # Hysteresis FSM & OneEuroFilter (zero OpenCV/OS deps)
│   ├── actions.py              # DryRunActionDriver & WindowsActionDriver (pycaw, pynput)
│   ├── hud.py                  # Stateless HudRenderer (skeleton, volume bar, status bar)
│   └── app.py                  # GestureActionApp main loop & guarded teardown
├── scripts/
│   ├── record_data.py          # Interactive webcam clip recorder (keys 1-7, s, q)
│   └── train_model.py          # GroupShuffleSplit / GroupKFold trainer & confusion matrix
└── tests/
    ├── test_features.py        # Translation, scale, angle, and degenerate input tests
    └── test_control_engine.py  # Noise rejection, hysteresis, One Euro, and pause tests
```

---

## Prerequisites

* **OS:** Windows 10/11 (required for `WindowsActionDriver` via `pycaw`; `--dry-run` works cross-platform)
* **Python:** 3.11+
* **Package Manager:** [`uv`](https://docs.astral.sh/uv/)
* **Hardware:** Standard USB or built-in webcam (no dedicated GPU required for the baseline pipeline)

---

## Installation & Setup (Windows PowerShell)

1. **Sync dependencies with `uv`:**
   ```powershell
   uv sync
   ```

2. **Download the official MediaPipe `HandLandmarker` FP16 task bundle (~7.8 MB):**
   ```powershell
   New-Item -ItemType Directory -Force -Path models, data | Out-Null

   Invoke-WebRequest `
     -Uri "[https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task](https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task)" `
     -OutFile "models/hand_landmarker.task"
   ```

3. **Run the unit test suite to verify feature math and control logic:**
   ```powershell
   uv run pytest -v
   ```

---

## Quickstart Workflow

### 1. Prepare Training Data
You can either record your own clips (~5 minutes) or import public 21-point MediaPipe landmarks (such as **HaGRIDv2** annotations mapped to the 7 labels using `user_id` as `session_id`).

To record custom clips from your webcam:
```powershell
uv run python scripts/record_data.py
```
* Press **`1`–`7`** to toggle recording a new `session_id` clip for each gesture (`1: open_palm`, `2: fist`, `3: thumbs_up`, `4: thumbs_down`, `5: peace_sign`, `6: pinch_volume`, `7: neutral`).
* Record **4–6 short clips (3–5 seconds each)** per gesture across varying distances, tilts, and lighting.
* Press **`s`** to append buffered samples to `data/gesture_dataset.csv`, then **`q`** to quit.

### 2. Train & Evaluate the Classifier
```powershell
uv run python scripts/train_model.py
```
This runs `GroupKFold` cross-validation (macro F1), evaluates held-out sessions via `GroupShuffleSplit` (printing a per-class classification report and confusion matrix), and writes `models/gesture_mlp.joblib`.

### 3. Run in Dry-Run Mode (Recommended First)
Verify live gesture recognition and action triggers safely without altering system audio:
```powershell
uv run python main.py --dry-run
```

### 4. Run in Live Mode (Windows OS Control)
```powershell
uv run python main.py
```
You can also specify a custom configuration file:
```powershell
uv run python main.py --config config/actions.yaml
```

### Runtime Keyboard Controls
* **`P`** — Toggle **PAUSED** mode (keeps webcam and HUD active while suppressing all OS actions)
* **`Q`** — Quit cleanly and release webcam, MediaPipe, and Windows COM resources

---

## Module-Level Smoke Tests

Every pipeline stage can be verified independently before running the full app:

```powershell
uv run python -m src.capture             # Test webcam DirectShow capture, mirroring, and FPS
uv run python -m src.perception          # Test MediaPipe HandLandmarker wrist coordinates
uv run python -m src.classifier          # Verify trained model bundle and feature_version
uv run python -m src.actions --dry-run   # Test action formatting without OS side effects
uv run python -m src.actions --live      # Reversible live check (+2%, -2%, mute, unmute)
uv run python -m src.hud --show          # Preview synthetic HUD, gauge, and PAUSED badge
```

---

## Configuration Tuning (`config/actions.yaml`)

| Parameter | Default | Purpose |
| :--- | :---: | :--- |
| `control.min_confidence` | `0.72` | Rejects uncertain classifier outputs as `"none"` |
| `control.window_size` | `8` | Rolling frame buffer length for temporal consensus |
| `control.enter_consensus` | `6` | Matching frames required to enter a gesture state |
| `control.exit_consensus` | `4` | Matching frames required to stay in an active gesture |
| `control.cooldown_sec` | `1.2` | Repeat delay for held step gestures (`thumbs_up` / `thumbs_down`) |
| `control.pinch_min_ratio` / `max` | `0.20` / `1.25` | Normalized thumb-to-index distance mapped to `0%` / `100%` |
| `control.one_euro_min_cutoff` | `1.0` | Lower values reduce stationary pinch jitter |
| `control.one_euro_beta` | `0.007` | Higher values reduce lag during fast pinch movement |
| `control.volume_deadband_pct` | `1.5` | Minimum percent change required to emit a volume update |

---

## Troubleshooting

* **`FileNotFoundError: MediaPipe HandLandmarker model not found`:** Run the `Invoke-WebRequest` command in Installation Step 2 to download `models/hand_landmarker.task`.
* **`Model feature_version mismatch`:** Re-record or convert your dataset and run `uv run python scripts/train_model.py` so `models/gesture_mlp.joblib` matches `FEATURE_VERSION` in `src/features.py`.
* **`Audio: Disconnected` on HUD:** If you unplug headphones or switch Windows output devices mid-session, `WindowsActionDriver` automatically retries `AudioUtilities.GetSpeakers()` on the next action. Ensure an active Windows playback device is selected.
* **Camera fails to open:** Close other apps using the webcam or change `camera.index` in `config/actions.yaml`.

---

## References

* Google AI Edge — [MediaPipe Hand Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker)
* Casiez, G., Roussel, N., & Vogel, D. (2012) — *1€ Filter: A Simple Speed-based Low-pass Filter for Noisy Input in Interactive Systems*, ACM CHI 2012
* `pycaw` — [Python Core Audio Windows Library](https://github.com/AndreMiras/pycaw)
* `pynput` — [Control and Monitor Input Devices](https://pynput.readthedocs.io/en/latest/keyboard.html)
* HaGRIDv2 — [HAnd Gesture Recognition Image Dataset v2](https://github.com/hukenovs/hagrid)
