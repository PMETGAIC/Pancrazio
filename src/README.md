# `src/`

Sorgenti principali di **Pancrazio**.

## Moduli

| Percorso | Ruolo |
| :--- | :--- |
| `main.py` | Parser CLI (`parse_arguments`) e loop principale (`main`) che coordina camera, HPE, recorder e simulatore MuJoCo. |
| `acquisition/cam.py` | Apertura webcam RGB (`open_RGB_camera`), overlay FPS (`draw_meta`), packing dei keypoint (`_pack_hpe`) e `step()`. |
| `acquisition/recorder.py` | Classe `Recorder` (context manager) per salvataggio sincronizzato `csv`, `video` o `both` con metadati JSON. |
| `models/pose_estimator.py` | Classe `HPE_model`: wrapper `rtmlib`, stima profondità Z 3D (`_estimate_z_torso_relative`, `_estimate_z`), filtraggio passa-basso con priming (`arslabrobotics`), estrazione posa mani (`_hand_pose`) e plot 3D su Rerun. |
| `models/pose_mujoco.py` | Classe `OpenArmSim`: carica la scena OpenArmX MuJoCo, rimappa le pose camera→robot con smoothing EMA e clamping, e risolve l'IK DLS a 7-DOF per entrambe le braccia. |
| `optimization/filters.py` | Analisi FFT e tuning interattivo da tastiera dei filtri `butter`, `cheb1` e `cheb2` su registrazioni CSV. |
| `optimization/ik_tuner.py` | Valutazione metriche IK (`--eval`), grid search (`--sweep`) e replay nel viewer MuJoCo (`--replay`) su registrazioni CSV. |
| `tests/` | Unit test per camera/recorder (`cam_test.py`), orchestratore (`main_test.py`), HPE (`model_test.py`) e MuJoCo/IK (`mujoco_test.py`). |
| `external/` | Submodule esterni (`arslabrobotics`, `openarm`, `openarmx_*`). |

## Comandi Rapidi

```bash
# Avvio applicazione
python src/main.py

# Unit test
PYTHONPATH=src python -m unittest discover -s src/tests -p "*_test.py" -v

# Qualità codice
ruff check src/
black --check src/
```
