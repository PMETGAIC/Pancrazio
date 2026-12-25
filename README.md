# Pancrazio

> **Advanced Robotics Project — UniCT ARSLab** | [🇮🇹 Italiano](README_IT.md)

Real-time RGB pose acquisition, monocular 3D Human Pose Estimation (HPE) with digital low-pass filtering, dual-arm OpenArmX MuJoCo IK teleoperation, synchronized CSV/MP4 recording, and offline tuning tools.

## Features

- **RGB Acquisition (`acquisition/cam.py`)**: OpenCV MJPG capture, rolling 30-frame FPS overlay, keypoint packing.
- **HPE, 3D Lifting & Filtering (`models/pose_estimator.py`)**: `rtmlib` (`Wholebody`, `Body`, `PoseTracker`) on `onnxruntime` (CPU/CUDA), torso-relative monocular Z estimation, primed per-keypoint digital filters (`cheb1`, `cheb2`, `butter` via `arslabrobotics`), hand pose extraction, and optional 3D Rerun (`rerun-sdk`) streaming.
- **MuJoCo Teleoperation & IK (`models/pose_mujoco.py`)**: Dual-arm 7-DOF `OpenArmSim` with camera-to-robot frame remapping, EMA smoothing, workspace clamping, and damped least-squares (DLS) Jacobian IK with posture and joint-limit regularization.
- **Session Recording (`acquisition/recorder.py`)**: Auto-incremented `run_XXXX` sessions supporting `csv`, `video`, and `both` modes with JSON metadata, buffered CSV writes, and lazy MP4 encoding.
- **Offline Tuning (`optimization/`)**: Interactive filter comparison & FFT inspection (`filters.py`), plus IK evaluation, grid search, and MuJoCo replay (`ik_tuner.py`).

## Project Structure

```text
Pancrazio/
├── recording/                       # Output directory for recorded sessions (run_XXXX/)
├── src/
│   ├── main.py                      # CLI parser and real-time orchestrator loop
│   ├── acquisition/
│   │   ├── cam.py                   # RGB camera setup, FPS overlay, HPE packing, step()
│   │   └── recorder.py              # Buffered CSV/MP4 Recorder with JSON metadata
│   ├── models/
│   │   ├── pose_estimator.py        # HPE_model: rtmlib, 3D Z estimation, filters, Rerun
│   │   └── pose_mujoco.py           # OpenArmSim: MuJoCo scene loader, remap, DLS IK
│   ├── optimization/
│   │   ├── filters.py               # Interactive low-pass filter & FFT analyzer
│   │   └── ik_tuner.py              # Offline IK evaluation, parameter sweep & replay
│   ├── tests/                       # Unit tests (cam, main, model, mujoco)
│   └── external/                    # Git submodules (arslabrobotics, openarm, openarmx_*)
├── pyproject.toml
├── requirements.txt
└── requirements_dev.txt
```

## Setup

**Prerequisites:** Python 3.10+, Git, RGB webcam (device `0`), optional CUDA GPU (`onnxruntime-gpu`).

```bash
git clone --recurse-submodules <repository-url>
cd Pancrazio
# If already cloned without submodules:
# git submodule update --init --recursive

python -m venv .venv
# Windows (PowerShell): .\.venv\Scripts\Activate.ps1
# Linux / macOS:        source .venv/bin/activate

pip install -r requirements.txt
pip install -e ./src/external/arslabrobotics
pip install -e .
# Optional dev tools (pytest, ruff, black, uv):
pip install -r requirements_dev.txt
```

## Usage

Run from the repository root (`q` in the OpenCV window or closing the MuJoCo viewer exits cleanly):

```bash
# Default: RGB camera + whole_light (CUDA) + cheb2 filter + MuJoCo OpenArmSim
python src/main.py

# CPU-only HPE without simulation, Butterworth filter
python src/main.py --device cpu --HPE_mode body_bal --filter_type butter --System none

# Record video + CSV keypoints
python src/main.py --rec --rec_mode both --rec_fps 30 --rec_ch kp_x kp_y score
```

### Offline Tools

```bash
# Inspect raw signal and interactively tune butter/cheb1/cheb2 filters
# Keys: Left/Right (±0.25 Hz), Shift+Left/Right (±1 Hz), Up/Down (order ±1)
python src/optimization/filters.py recording/run_0001 0

# Evaluate IK, run grid search (--sweep), or replay in MuJoCo (--replay)
python src/optimization/ik_tuner.py recording/run_0001 --eval
python src/optimization/ik_tuner.py recording/run_0001 --sweep
python src/optimization/ik_tuner.py recording/run_0001 --replay --w_rot 1.5 --alpha 0.25
```

## CLI Reference (`src/main.py`)

| Group | Argument | Default | Description |
| :--- | :--- | :--- | :--- |
| **Camera** | `--RGB` / `--depth` | `True` / `False` | Mutually exclusive camera flags (equal values fall back to RGB). |
| | `--cam_h`, `--cam_w` | `640`, `480` | Requested frame height and width (px). |
| | `--max_fps`, `--show_fps` | `30`, `False` | Target camera FPS and FPS flag. |
| **HPE & Filter** | `--HPE_mode` | `whole_light` | `whole_light`, `whole_bal`, `whole_perf`, `whole_track`, `body_bal`. |
| | `--device` | `cuda` | Inference device (`cuda`, `cpu`). |
| | `--show_skel` | `True` | Draw 2D skeleton overlay on the preview frame. |
| | `--filter_type` | `cheb2` | Keypoint filter: `cheb1`, `cheb2`, `butter` (default 2nd-order, 6 Hz @ 15 Hz). |
| | `--filter_enabled` | `True` | Enable keypoint filtering (and HPE step execution). |
| | `--skeleton_plot` | `False` | Stream 3D skeleton points and bones to Rerun. |
| **Recorder** | `--rec` | `False` | Enable session recording. |
| | `--f_path` | `./recording` | Output path arg *(currently saved to `<repo_root>/recording/`)*. |
| | `--rec_mode` | `csv` | `csv`, `video`, or `both`. |
| | `--rec_fps`, `--rec_codec` | `15.0`, `mp4v` | Output video FPS and FourCC codec. |
| | `--rec_buf`, `--rec_ch` | `150`, `["x", "y"]` | CSV flush buffer size and channel column names. |
| **Target** | `--System` | `mujoco` | Target backend: `mujoco`, `ros2`, `none`. |
| | `--target_type` | `ee` | Control target type: `ee` or `pose`. |

## Recording Format

Each `--rec` session creates `recording/run_XXXX/` containing:
- `run_XXXX.meta.json` — run ID, ISO-8601 timestamp, CLI arguments.
- `run_XXXX.csv` — columns: `t_s, [frame_idx,] [<channels...>,] tag` (depending on `csv` / `video` / `both`).
- `run_XXXX.mp4` — raw video (`video` or `both` mode).

## Testing & Quality

```bash
# Run all unit tests
PYTHONPATH=src python -m unittest discover -s src/tests -p "*_test.py" -v

# Lint & format
ruff check src/
black --check src/
```
