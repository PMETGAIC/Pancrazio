# Pancrazio

> **Progetto di Robotica Avanzata — UniCT ARSLab**
>
> [🇬🇧 Read the documentation in English](README.md)

**Pancrazio** è un'applicazione Python per l'acquisizione in tempo reale da camera RGB, la stima della posa umana (*Human Pose Estimation*, HPE) con filtraggio digitale passa-basso dei keypoint, la visualizzazione live dello scheletro e la registrazione sincronizzata di dati CSV e video.

---

## Funzionalità Principali

- **Acquisizione Camera RGB in Tempo Reale**: cattura tramite OpenCV con risoluzione configurabile, codec `MJPG`, FPS massimi e overlay live con risoluzione e FPS medi mobili.
- **Human Pose Estimation (`rtmlib`)**: supporta diversi preset `Wholebody`, `Body` e `PoseTracker` eseguiti tramite `onnxruntime` (CPU o CUDA).
- **Filtraggio Digitale dei Keypoint (`arslabrobotics`)**: filtraggio in tempo reale per ciascuna coordinata `(x, y)` dei keypoint mediante filtri Chebyshev di tipo I (`cheb1`), Chebyshev di tipo II (`cheb2`) o Butterworth (`butter`).
- **Registrazione Sincronizzata delle Sessioni**: classe `Recorder` integrata con modalità `csv`, `video` o `both`, cartelle di run numerate automaticamente, metadati JSON, buffering CSV e inizializzazione lazy del writer video MP4.

---

## Struttura del Progetto

```text
Pancrazio/
├── external/
│   ├── arslabrobotics/          # Submodule: filtri digitali (UniCT-ARSLab)
│   └── openarm/                 # Submodule: stack robotico OpenArm
├── recording/                   # Directory di output predefinita per le registrazioni
├── src/
│   ├── main.py                  # Parser CLI e ciclo orchestratore principale
│   ├── acquisition/
│   │   ├── cam.py               # Configurazione camera RGB, overlay FPS, packing HPE, step
│   │   └── recorder.py          # Recorder bufferizzato CSV/MP4 con metadati JSON
│   ├── models/
│   │   └── pose_estimator.py    # Wrapper HPE_model su rtmlib e filtri digitali
│   └── tests/
│       ├── cam_test.py          # Unit test per cam.py e recorder.py
│       ├── main_test.py         # Unit test per main.py
│       └── model_test.py        # File predisposto per gli unit test di pose_estimator.py
├── pyproject.toml               # Metadati del pacchetto (richiede Python >= 3.10)
├── requirements.txt             # Dipendenze di runtime
├── requirements_dev.txt         # Dipendenze di sviluppo e test
├── README.md                    # Documentazione in inglese
└── README_IT.md                 # Documentazione in italiano
```

---

## Installazione

### Prerequisiti

- **Python 3.10+**
- Git (con supporto ai submodule)
- Webcam RGB collegata (indice dispositivo `0`)
- *(Opzionale)* GPU compatibile CUDA con `onnxruntime-gpu` per l'uso con `--device cuda`

### Configurazione

1. **Clona il repository includendo i submodule:**
   ```bash
   git clone --recurse-submodules <url-repository>
   cd Pancrazio
   ```
   Se il repository è già stato clonato senza submodule:
   ```bash
   git submodule update --init --recursive
   ```

2. **Crea e attiva un ambiente virtuale:**
   ```bash
   python -m venv .venv
   # Windows (PowerShell)
   .\.venv\Scripts\Activate.ps1
   # Linux / macOS
   source .venv/bin/activate
   ```

3. **Installa le dipendenze e i pacchetti locali:**
   ```bash
   pip install -r requirements.txt
   pip install -e ./external/arslabrobotics
   pip install -e .
   ```
   Per gli strumenti di sviluppo (`pytest`, `ruff`, `black`, `uv`):
   ```bash
   pip install -r requirements_dev.txt
   ```

---

## Utilizzo

Avvia l'orchestratore dalla root del progetto:

```bash
python src/main.py [OPZIONI]
```

Premi **`q`** nella finestra di anteprima OpenCV per terminare l'acquisizione e chiudere correttamente le risorse.

### Esempi Rapidi

- **Avvio predefinito (camera RGB, `whole_light` su CUDA, overlay scheletro, senza registrazione):**
  ```bash
  python src/main.py
  ```

- **Esecuzione su CPU con modello `body_bal` e filtro Butterworth:**
  ```bash
  python src/main.py --device cpu --HPE_mode body_bal --filter_type butter
  ```

- **Registrazione simultanea di video raw e keypoint CSV:**
  ```bash
  python src/main.py --rec --rec_mode both --rec_fps 30 --rec_ch kp_x kp_y score
  ```

---

## Riferimento Argomenti CLI

### Parametri Camera

| Argomento | Tipo | Default | Descrizione |
| :--- | :--- | :--- | :--- |
| `--RGB` | `bool` | `True` | Abilita l'acquisizione da camera RGB. |
| `--depth` | `bool` | `False` | Abilita la camera depth *(mutuamente esclusivo con `--RGB`; se uguali, ricade su RGB)*. |
| `--cam_h` | `int` | `640` | Altezza richiesta del frame camera (in pixel). |
| `--cam_w` | `int` | `480` | Larghezza richiesta del frame camera (in pixel). |
| `--max_fps` | `int` | `30` | Frame rate massimo target della camera. |
| `--show_fps` | `flag` | `False` | Flag FPS passato all'inizializzazione della camera. |

### Parametri Pose Estimation e Filtraggio

| Argomento | Tipo | Default | Descrizione |
| :--- | :--- | :--- | :--- |
| `--HPE_mode` | `str` | `whole_light` | Preset del modello HPE: `whole_light`, `whole_bal`, `whole_perf`, `whole_track`, `body_bal`. |
| `--device` | `str` | `cuda` | Dispositivo di inferenza passato a `rtmlib` (es. `cuda`, `cpu`). |
| `--show_skel` | `bool` | `True` | Disegna l'overlay dello scheletro rilevato sul frame live. |
| `--filter_type` | `str` | `cheb1` | Tipo di filtro digitale per i keypoint: `cheb1`, `cheb2` o `butter`. |
| `--filter_on` | `bool` | `True` | Abilita il filtraggio in tempo reale dei keypoint. |

### Parametri Recorder

| Argomento | Tipo | Default | Descrizione |
| :--- | :--- | :--- | :--- |
| `--rec` | `flag` | `False` | Abilita la registrazione della sessione. |
| `--f_path` | `str` | `./recording` | Argomento directory di output *(nota: attualmente `main.py` salva in `<root_repo>/recording/`)*. |
| `--rec_mode` | `str` | `csv` | Modalità di registrazione: `csv`, `video` o `both`. |
| `--rec_fps` | `float` | `15.0` | Frame rate (FPS) del video in uscita. |
| `--rec_codec` | `str` | `mp4v` | Codec video FourCC (es. `mp4v`). |
| `--rec_buf` | `int` | `150` | Numero di righe CSV bufferizzate in memoria prima del flush su disco. |
| `--rec_ch` | `list[str]` | `["x", "y"]` | Nomi delle colonne/canali CSV separati da spazio. |

---

## Architettura e Moduli

### `src/main.py`
Punto di ingresso e orchestratore:
- `parse_arguments()` legge gli argomenti da riga di comando e garantisce la mutua esclusione tra `--RGB` e `--depth`.
- `main(args)` apre la camera RGB, istanzia `HPE_model` (`backend="onnxruntime"`) e `Recorder`, avvia la registrazione, esegue il loop `step(cap, hpe, rec)` fino alla pressione del tasto `q` e rilascia le risorse.

### `src/acquisition/cam.py`
Acquisizione camera ed elaborazione del singolo frame:
- `open_RGB_camera(cam_h, cam_w, show_fps=False, max_fps=30)` apre `cv2.VideoCapture(0)`, imposta codec `MJPG`, larghezza, altezza e FPS, e stampa i parametri reali negoziati con la camera.
- `draw_meta(frame, text)` disegna una barra semi-trasparente scura nell'angolo in basso a sinistra con risoluzione e FPS correnti.
- `_pack_hpe(keypoints, scores, n_cols)` serializza keypoint e score di confidenza in una lista 1D per il CSV (oppure restituisce `n_cols` valori `NaN` in assenza di rilevamenti).
- `step(cap, hpe, rec, tag="")` acquisisce un frame, ne conserva una copia raw se la registrazione video è attiva, calcola gli FPS medi sugli ultimi 30 timestamp, richiama `hpe.predict(frame)` quando `hpe.filter_enabled` è attivo, applica l'overlay, registra dati/video tramite `rec.record(...)` e visualizza la finestra `"RGB Camera"`.

### `src/models/pose_estimator.py`
Stima della posa umana e filtraggio del segnale:
- **`REGISTRY`** associa i nomi modalità ai modelli `rtmlib`:
  - `whole_light`: `Wholebody(mode="lightweight")`
  - `whole_bal`: `Wholebody(mode="balanced")`
  - `whole_perf`: `Wholebody(mode="performance")`
  - `whole_track`: `PoseTracker(Wholebody, det_frequency=10, mode="lightweight")`
  - `body_bal`: `Body(mode="balanced")`
- **`FILTERS`** associa i tipi di filtro ad `arslabrobotics.filters`:
  - `cheb1`: `Chebysev1Filter`
  - `cheb2`: `Chebysev2Filter`
  - `butter`: `ButterworthFilter`
- **`HPE_model`**: inizializza il modello scelto e la configurazione del filtro (default: ordine `3`, `lowpass`, ripple `0.5`, frequenza di taglio `4.0` Hz, frequenza di campionamento `15.0` Hz). Il metodo `predict(frame)` esegue l'inferenza, istanzia in modo lazy filtri `(x, y)` indipendenti per ogni keypoint quando il filtraggio è abilitato e opzionalmente disegna lo scheletro con `rtmlib.draw_skeleton`.

### `src/acquisition/recorder.py`
Logger modulare per dati tabellari e video (`Recorder`):
- Supporta le modalità `csv`, `video` e `both`, oltre al protocollo context manager (`with Recorder(...) as rec:`).
- Calcola automaticamente il successivo ID progressivo (`<prefix>_0001`, `<prefix>_0002`, ...) nella directory di destinazione.
- Bufferizza le righe CSV fino a `buffer_size` prima di scriverle su disco.
- Inizializza `cv2.VideoWriter` in modo lazy al primo frame valido e converte automaticamente eventuali frame 2D in scala di grigi in formato BGR a 3 canali.

---

## Formato dei File di Registrazione

Quando la registrazione è attiva (`--rec`), ogni sessione genera una nuova cartella numerata:

```text
recording/
└── run_0001/
    ├── run_0001.meta.json   # Run ID, timestamp ISO-8601 di creazione e metadati CLI
    ├── run_0001.csv         # Log tabellare con timestamp
    └── run_0001.mp4         # Video registrato (solo in modalità "video" o "both")
```

Le colonne del CSV dipendono dalla modalità (`mode`):
- `csv`: `t_s, <channels...>, tag`
- `video`: `t_s, frame_idx, tag`
- `both`: `t_s, frame_idx, <channels...>, tag`

---

## Test e Sviluppo

Esecuzione degli unit test con `unittest` o `pytest`:

```bash
# Esegui i test di camera e recorder
python -m unittest tests.cam_test -v

# Esegui tutti i test nella cartella src/tests
python -m unittest discover -s src/tests -p "*_test.py" -v
```

Formattazione e linting del codice (strumenti inclusi in `requirements_dev.txt`):

```bash
ruff check src/
black src/
```
