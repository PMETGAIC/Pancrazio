# `recording/`

Directory predefinita per le sessioni registrate da `Recorder` (`src/acquisition/recorder.py`).

## Struttura di una Sessione

Ogni avvio con `--rec` crea automaticamente una sottocartella progressiva `run_XXXX/`:

```text
recording/
└── run_0001/
    ├── run_0001.meta.json   # run_id, timestamp ISO-8601 e parametri CLI
    ├── run_0001.csv         # Log tabellare sincronizzato
    └── run_0001.mp4         # Video raw (solo in modalità "video" o "both")
```

### Schema CSV per Modalità

- `csv`: `t_s, <channels...>, tag`
- `video`: `t_s, frame_idx, tag`
- `both`: `t_s, frame_idx, <channels...>, tag`

## Utilizzo

```bash
# Registra CSV e video raw
python src/main.py --rec --rec_mode both

# Analizza i filtri su una registrazione (es. keypoint 0)
python src/optimization/filters.py recording/run_0001 0

# Valuta o riproduci l'IK in MuJoCo
python src/optimization/ik_tuner.py recording/run_0001 --eval
python src/optimization/ik_tuner.py recording/run_0001 --replay
```
