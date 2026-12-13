# Pancrazio

> **Advanced Robotics Project — UniCT ARSLab**
>
> [🇮🇹 Leggi la documentazione in Italiano](README_IT.md)

**Pancrazio** is a Python application for real-time RGB camera acquisition, Human Pose Estimation (HPE) with digital low-pass keypoint filtering, live skeleton visualization, and synchronized CSV/video session recording.

---

## Key Features

- **Real-time RGB Camera Acquisition**: OpenCV-based capture with configurable resolution, MJPG codec, target FPS, and a live rolling FPS/resolution overlay.
- **Human Pose Estimation (`rtmlib`)**: Supports multiple `Wholebody`, `Body`, and `PoseTracker` configurations running via `onnxruntime` (CPU or CUDA).
- **Digital Keypoint Filtering (`arslabrobotics`)**: Real-time per-keypoint `(x, y)` smoothing using Chebyshev Type I (`cheb1`), Chebyshev Type II (`cheb2`), or Butterworth (`butter`) filters.
- **Synchronized Session Recording**: Built-in `Recorder` supporting `csv`, `video`, or `both` modes with auto-incremented run directories, JSON metadata snapshots, buffered CSV logging, and lazy MP4 video encoding.

---

## Project Structure

```text
Pancrazio/
├── external/
│   ├── arslabrobotics/          # Submodule: digital filters (UniCT-ARSLab)
│   └── openarm/                 # Submodule: OpenArm robotics stack
├── recording/                   # Default output directory for recorded runs
├── src/
│   ├── main.py                  # CLI argument parser and main orchestrator loop
│   ├── acquisition/
│   │   ├── cam.py               # RGB camera setup, FPS overlay, HPE packing, frame step
│   │   └── recorder.py          # Buffered CSV/MP4 session recorder with metadata
│   ├── models/
│   │   └── pose_estimator.py    # HPE_model wrapper around rtmlib and signal filters
│   └── tests/
│       ├── cam_test.py          # Unit tests for cam.py and recorder.py
│       ├── main_test.py         # Unit tests for main.py
│       └── model_test.py        # Placeholder for pose_estimator.py unit tests
├── pyproject.toml               # Package metadata (requires Python >= 3.10)
├── requirements.txt             # Runtime dependencies
├── requirements_dev.txt         # Development & testing dependencies
├── README.md                    # English documentation
└── README_IT.md                 # Italian documentation
```

---

## Installation

### Prerequisites

- **Python 3.10+**
- Git (with submodule support)
- A connected RGB webcam (device index `0`)
- *(Optional)* CUDA-capable GPU with `onnxruntime-gpu` for `--device cuda`

### Setup

1. **Clone the repository with submodules:**
   ```bash
   git clone --recurse-submodules <repository-url>
   cd Pancrazio
   ```
   If you already cloned the repository without submodules:
   ```bash
   git submodule update --init --recursive
   ```

2. **Create and activate a virtual environment:**
   ```bash
   python -m venv .venv
   # Windows (PowerShell)
   .\.venv\Scripts\Activate.ps1
   # Linux / macOS
   source .venv/bin/activate
   ```

3. **Install dependencies and local packages:**
   ```bash
   pip install -r requirements.txt
   pip install -e ./external/arslabrobotics
   pip install -e .
   ```
   For development tools (`pytest`, `ruff`, `black`, `uv`):
   ```bash
   pip install -r requirements_dev.txt
   ```

---

## Usage

Run the orchestrator from the project root:

```bash
python src/main.py [OPTIONS]
```

Press **`q`** in the OpenCV preview window to stop acquisition and exit cleanly.

### Quick Examples

- **Default run (RGB camera, `whole_light` on CUDA, skeleton overlay, no recording):**
  ```bash
  python src/main.py
  ```

- **Run on CPU with `body_bal` model and Butterworth filter:**
  ```bash
  python src/main.py --device cpu --HPE_mode body_bal --filter_type butter
  ```

- **Record both raw video and CSV keypoints:**
  ```bash
  python src/main.py --rec --rec_mode both --rec_fps 30 --rec_ch kp_x kp_y score
  ```

---

## CLI Arguments Reference

### Camera Parameters

| Argument | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `--RGB` | `bool` | `True` | Enable RGB camera acquisition. |
| `--depth` | `bool` | `False` | Enable depth camera *(mutually exclusive with `--RGB`; if both are equal, falls back to RGB)*. |
| `--cam_h` | `int` | `640` | Requested camera frame height (pixels). |
| `--cam_w` | `int` | `480` | Requested camera frame width (pixels). |
| `--max_fps` | `int` | `30` | Target maximum camera frame rate. |
| `--show_fps` | `flag` | `False` | Enable FPS flag passed to camera initialization. |

### Pose Estimation & Filtering Parameters

| Argument | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `--HPE_mode` | `str` | `whole_light` | Pose model preset: `whole_light`, `whole_bal`, `whole_perf`, `whole_track`, `body_bal`. |
| `--device` | `str` | `cuda` | Inference device passed to `rtmlib` (e.g., `cuda`, `cpu`). |
| `--show_skel` | `bool` | `True` | Draw the detected skeleton overlay on the live frame. |
| `--filter_type` | `str` | `cheb1` | Digital keypoint filter type: `cheb1`, `cheb2`, or `butter`. |
| `--filter_on` | `bool` | `True` | Enable real-time keypoint filtering. |

### Recorder Parameters

| Argument | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `--rec` | `flag` | `False` | Enable session recording. |
| `--f_path` | `str` | `./recording` | Output directory argument *(note: `main.py` currently writes to `<repo_root>/recording/`)*. |
| `--rec_mode` | `str` | `csv` | Recording mode: `csv`, `video`, or `both`. |
| `--rec_fps` | `float` | `15.0` | Output video frame rate (FPS). |
| `--rec_codec` | `str` | `mp4v` | FourCC video codec (e.g., `mp4v`). |
| `--rec_buf` | `int` | `150` | Number of CSV rows buffered in memory before flushing to disk. |
| `--rec_ch` | `list[str]` | `["x", "y"]` | Space-separated CSV channel column names. |

---

## Architecture & Modules

### `src/main.py`
Entry point and orchestrator:
- `parse_arguments()` parses CLI arguments and enforces mutual exclusion between `--RGB` and `--depth`.
- `main(args)` opens the RGB camera, instantiates `HPE_model` (`backend="onnxruntime"`) and `Recorder`, starts recording, loops over `step(cap, hpe, rec)` until `q` is pressed, and releases resources.

### `src/acquisition/cam.py`
Camera capture and per-frame processing:
- `open_RGB_camera(cam_h, cam_w, show_fps=False, max_fps=30)` opens `cv2.VideoCapture(0)`, sets `MJPG` fourcc, width, height, and FPS, and prints the actual negotiated camera parameters.
- `draw_meta(frame, text)` renders a semi-transparent dark bar with resolution and FPS text in the bottom-left corner.
- `_pack_hpe(keypoints, scores, n_cols)` flattens keypoints and confidence scores into a 1D list for CSV export (or fills `n_cols` `NaN` values if no pose is detected).
- `step(cap, hpe, rec, tag="")` reads a frame, copies the raw frame if video recording is enabled, computes rolling FPS over the last 30 timestamps, invokes `hpe.predict(frame)` when `hpe.filter_enabled` is enabled, draws metadata, records the frame/values via `rec.record(...)`, and displays the `"RGB Camera"` window.

### `src/models/pose_estimator.py`
Human Pose Estimation and signal filtering:
- **`REGISTRY`** maps mode names to `rtmlib` models:
  - `whole_light`: `Wholebody(mode="lightweight")`
  - `whole_bal`: `Wholebody(mode="balanced")`
  - `whole_perf`: `Wholebody(mode="performance")`
  - `whole_track`: `PoseTracker(Wholebody, det_frequency=10, mode="lightweight")`
  - `body_bal`: `Body(mode="balanced")`
- **`FILTERS`** maps filter names to `arslabrobotics.filters`:
  - `cheb1`: `Chebysev1Filter`
  - `cheb2`: `Chebysev2Filter`
  - `butter`: `ButterworthFilter`
- **`HPE_model`**: initializes the selected model and filter configuration (default: 3rd-order `lowpass`, ripple `0.5`, cutoff `4.0` Hz, sampling `15.0` Hz). `predict(frame)` runs inference, lazily initializes independent `(x, y)` filters per keypoint when filtering is enabled, and optionally draws the skeleton via `rtmlib.draw_skeleton`.

### `src/acquisition/recorder.py`
Modular data and video logger (`Recorder`):
- Supports `csv`, `video`, and `both` modes, as well as the Python context manager protocol (`with Recorder(...) as rec:`).
- Automatically discovers the next sequential run ID (`<prefix>_0001`, `<prefix>_0002`, ...) inside the target directory.
- Buffers CSV rows up to `buffer_size` before flushing to disk.
- Lazily initializes `cv2.VideoWriter` on the first received frame and automatically converts 2D grayscale frames to 3-channel BGR.

---

## Recording Output Format

When recording is enabled (`--rec`), each session creates a new numbered directory:

```text
recording/
└── run_0001/
    ├── run_0001.meta.json   # Run ID, ISO-8601 creation timestamp, and CLI metadata
    ├── run_0001.csv         # Timestamped tabular log
    └── run_0001.mp4         # Recorded video (only in "video" or "both" mode)
```

CSV column layout depends on `mode`:
- `csv`: `t_s, <channels...>, tag`
- `video`: `t_s, frame_idx, tag`
- `both`: `t_s, frame_idx, <channels...>, tag`

---

## Testing & Development

Run the unit tests using `unittest` or `pytest`:

```bash
# Run camera & recorder unit tests
python -m unittest tests.cam_test -v

# Run all discovered tests
python -m unittest discover -s src/tests -p "*_test.py" -v
```

Code formatting and linting (configured via `requirements_dev.txt`):

```bash
ruff check src/
black src/
```
