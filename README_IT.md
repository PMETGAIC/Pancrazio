# Pancrazio

> **Progetto di Robotica Avanzata — UniCT ARSLab** | [🇬🇧 English](README.md)

Applicazione Python per acquisizione RGB in tempo reale, Human Pose Estimation (HPE) 3D monoculare con filtraggio digitale passa-basso, teleoperazione dual-arm OpenArmX con IK in MuJoCo, registrazione sincronizzata CSV/MP4 e strumenti di tuning offline.

## Funzionalità

- **Acquisizione RGB (`acquisition/cam.py`)**: cattura OpenCV MJPG, overlay con risoluzione e FPS medi su 30 frame, serializzazione dei keypoint.
- **HPE, Stima 3D e Filtraggio (`models/pose_estimator.py`)**: `rtmlib` (`Wholebody`, `Body`, `PoseTracker`) su `onnxruntime` (CPU/CUDA), stima monoculare della profondità Z relativa al torso, filtri digitali per-keypoint con priming (`cheb1`, `cheb2`, `butter` via `arslabrobotics`), estrazione posa mani e visualizzazione 3D opzionale su Rerun (`rerun-sdk`).
- **Teleoperazione e IK in MuJoCo (`models/pose_mujoco.py`)**: simulazione dual-arm 7-DOF `OpenArmSim` con rimappatura frame camera→robot, smoothing EMA, clamping del workspace e cinematica inversa DLS (Jacobian Damped Least-Squares) con regolarizzazione posturale e limiti di giunto.
- **Registrazione Sessioni (`acquisition/recorder.py`)**: sessioni numerate `run_XXXX` in modalità `csv`, `video` o `both` con metadati JSON, scrittura CSV bufferizzata e codifica MP4 lazy.
- **Tuning Offline (`optimization/`)**: confronto interattivo filtri e spettro FFT (`filters.py`); valutazione IK, grid search e replay MuJoCo (`ik_tuner.py`).

## Struttura del Progetto

```text
Pancrazio/
├── recording/                       # Directory di output delle sessioni (run_XXXX/)
├── src/
│   ├── main.py                      # Parser CLI e ciclo orchestratore principale
│   ├── acquisition/
│   │   ├── cam.py                   # Setup camera RGB, overlay FPS, packing HPE, step()
│   │   └── recorder.py              # Recorder bufferizzato CSV/MP4 con metadati JSON
│   ├── models/
│   │   ├── pose_estimator.py        # HPE_model: rtmlib, stima Z 3D, filtri, Rerun
│   │   └── pose_mujoco.py           # OpenArmSim: caricamento scena MuJoCo, remap, IK DLS
│   ├── optimization/
│   │   ├── filters.py               # Analisi FFT e tuning interattivo filtri passa-basso
│   │   └── ik_tuner.py              # Valutazione offline IK, grid search e replay MuJoCo
│   ├── tests/                       # Unit test (cam, main, model, mujoco)
│   └── external/                    # Submodule Git (arslabrobotics, openarm, openarmx_*)
├── pyproject.toml
├── requirements.txt
└── requirements_dev.txt
```

## Installazione

**Prerequisiti:** Python 3.10+, Git, webcam RGB (indice `0`), GPU CUDA opzionale (`onnxruntime-gpu`).

```bash
git clone --recurse-submodules <url-repository>
cd Pancrazio
# Se già clonato senza submodule:
# git submodule update --init --recursive

python -m venv .venv
# Windows (PowerShell): .\.venv\Scripts\Activate.ps1
# Linux / macOS:        source .venv/bin/activate

pip install -r requirements.txt
pip install -e ./src/external/arslabrobotics
pip install -e .
# Strumenti di sviluppo opzionali (pytest, ruff, black, uv):
pip install -r requirements_dev.txt
```

## Utilizzo

Avvia dalla root del repository (premi `q` nella finestra OpenCV o chiudi il viewer MuJoCo per uscire):

```bash
# Default: camera RGB + whole_light (CUDA) + filtro cheb2 + MuJoCo OpenArmSim
python src/main.py

# Solo HPE su CPU senza simulazione, con filtro Butterworth
python src/main.py --device cpu --HPE_mode body_bal --filter_type butter --System none

# Registrazione simultanea di video e keypoint CSV
python src/main.py --rec --rec_mode both --rec_fps 30 --rec_ch kp_x kp_y score
```

### Strumenti Offline

```bash
# Analisi segnale raw e tuning interattivo butter/cheb1/cheb2
# Tasti: ←/→ (±0.25 Hz), Shift+←/→ (±1 Hz), ↑/↓ (ordine ±1)
python src/optimization/filters.py recording/run_0001 0

# Valutazione IK, grid search (--sweep) o replay in MuJoCo (--replay)
python src/optimization/ik_tuner.py recording/run_0001 --eval
python src/optimization/ik_tuner.py recording/run_0001 --sweep
python src/optimization/ik_tuner.py recording/run_0001 --replay --w_rot 1.5 --alpha 0.25
```

## Riferimento CLI (`src/main.py`)

| Gruppo | Argomento | Default | Descrizione |
| :--- | :--- | :--- | :--- |
| **Camera** | `--RGB` / `--depth` | `True` / `False` | Mutuamente esclusivi (se uguali ricade su RGB). |
| | `--cam_h`, `--cam_w` | `640`, `480` | Altezza e larghezza richieste del frame (px). |
| | `--max_fps`, `--show_fps` | `30`, `False` | Frame rate massimo target e flag FPS. |
| **HPE e Filtri** | `--HPE_mode` | `whole_light` | `whole_light`, `whole_bal`, `whole_perf`, `whole_track`, `body_bal`. |
| | `--device` | `cuda` | Dispositivo di inferenza (`cuda`, `cpu`). |
| | `--show_skel` | `True` | Disegna lo scheletro 2D sul frame live. |
| | `--filter_type` | `cheb2` | Filtro keypoint: `cheb1`, `cheb2`, `butter` (default ordine 2, 6 Hz @ 15 Hz). |
| | `--filter_enabled` | `True` | Abilita filtraggio keypoint (ed esecuzione HPE nello step). |
| | `--skeleton_plot` | `False` | Invia punti e segmenti 3D dello scheletro a Rerun. |
| **Recorder** | `--rec` | `False` | Abilita registrazione della sessione. |
| | `--f_path` | `./recording` | Path di output *(attualmente salva in `<root_repo>/recording/`)*. |
| | `--rec_mode` | `csv` | `csv`, `video` o `both`. |
| | `--rec_fps`, `--rec_codec` | `15.0`, `mp4v` | FPS e codec FourCC del video in uscita. |
| | `--rec_buf`, `--rec_ch` | `150`, `["x", "y"]` | Dimensione buffer CSV e nomi delle colonne. |
| **Target** | `--System` | `mujoco` | Backend target: `mujoco`, `ros2`, `none`. |
| | `--target_type` | `ee` | Tipo di target: `ee` o `pose`. |

## Formato Registrazioni

Ogni sessione con `--rec` crea `recording/run_XXXX/` con:
- `run_XXXX.meta.json` — ID run, timestamp ISO-8601 e argomenti CLI.
- `run_XXXX.csv` — colonne: `t_s, [frame_idx,] [<channels...>,] tag` (in base a `csv` / `video` / `both`).
- `run_XXXX.mp4` — video raw (solo in modalità `video` o `both`).

## Test e Qualità

```bash
# Esegui tutti gli unit test
PYTHONPATH=src python -m unittest discover -s src/tests -p "*_test.py" -v

# Lint e formattazione
ruff check src/
black --check src/
```
