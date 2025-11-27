
Air Solar System

Owner / Creator: @tubakhxn 

Overview
This repository is a real-time, webcam-driven 2D solar-system sandbox. Use hand gestures to interact with planets: grab (pinch), scale orbits (open palm), spin (wrist rotate), zoom (two-hand), tap to select, and spawn comets with a double-pinch. The app renders a stylized star, orbit paths, textured planets, fingertip neon markers, and a webcam inset labeled "TUBA KHAN".

Repository contents
- `main.py` — App entry: webcam loop, gesture detection, simulation update, rendering, keyboard shortcuts.
- `hand/` — MediaPipe wrapper and gesture detectors (`hand_tracker.py`, `gestures.py`).
- `sim/` — Simulation engine and objects (`planet.py`, `solar_system.py`, `physics.py`).
- `ui/` — Rendering and overlay code (`canvas.py`, `overlay.py`).
- `utils/` — Math and smoothing helpers.
- `assets/` — Placeholder and optional planet/star textures.
- `scripts/` — Utilities (e.g., `record_demo.sh` for ffmpeg screen recording).
- `tests/` — Unit tests for gesture detection logic and a quick test runner.
- `config.yaml` — Tunable thresholds, camera/canvas sizes, and initial planet definitions.
- `LICENSE` — MIT license (this project is MIT-licensed).

Requirements
- Python 3.10+
- Install dependencies with `pip install -r requirements.txt`.

Quick start (Windows PowerShell)
1. Create & activate a venv:
	```powershell
	python -m venv .venv
	.\\.venv\\Scripts\\Activate.ps1
	```
2. Install dependencies:
	```powershell
	pip install -r requirements.txt
	```
3. Run the app:
	```powershell
	python main.py
	```
4. Demo mode:
	```powershell
	python main.py --demo-mode
	```

Keyboard shortcuts
- `q` : quit
- `s` : save snapshot to `output/snapshot_{timestamp}.png`
- `r` : reset system
- `d` : toggle demo mode

Notes
- Ensure good front lighting and keep hands clearly visible for reliable gesture detection.
- Tune `config.yaml` (`process_width`, `ema_alpha`, and thresholds) if gestures are noisy or laggy.

License
This project is released under the MIT License. See `LICENSE` for full text.

Repository maintained by @tubakhxn

