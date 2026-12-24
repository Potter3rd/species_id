# species_id

Detect and track every sea creature in an ROV clip — except marine snow.
Open-vocabulary detection (no training needed), ByteTrack tracking, annotated
video plus a species appearance table.

## Model

- [YOLOE-26n](https://docs.ultralytics.com/models/yoloe/) (`yoloe-26n-seg.pt`),
  prompted with 10 classes: fish, crab, sea star, squid, jellyfish, shrimp,
  octopus, eel, sea urchin, plus `animal` as catch-all.
- First run downloads the weights (~11MB) and the text encoder
  (`mobileclip2_b.ts`, ~242MB) automatically — needs network once.
- Boxes smaller than `MIN_BOX_AREA` are discarded as marine snow.

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install ultralytics opencv-python pandas imageio-ffmpeg
```

Jetson Orin Nano: install NVIDIA's Jetson torch build first (the default pip
torch has no Jetson CUDA), then the packages above. Apple Silicon: runs on
the GPU via MPS automatically.

## Run

```bash
.venv/bin/python find_species.py
```

Reads `input.mp4`, writes `annotated.mp4`, `annotated_h264.mp4`, and
`species_table.csv` (green = definitive, yellow = possible, with per-track
appearance windows).

## Competition tuning

| Knob | Effect |
|---|---|
| `MAX_SECONDS` | `10` for tests, `None` for the full clip |
| `FRAME_STRIDE` | Run the model every Nth frame (2–3 ≈ 2–3x faster) |
| `IMG_SIZE` | `320` faster / `416` default / `640` finds smaller animals |
| `MIN_BOX_AREA` | Raise if snow gets boxed, lower if small animals vanish |
| `DEFINITE` / `POSSIBLE` | Confidence floors for green vs yellow boxes |

The fps + time-breakdown line printed every 30 frames tells you which knob
to turn (`read`/`infer`/`write` shares).

## Files

- `find_species.py` — the whole pipeline
- `bytetrack-low.yaml` — tracker thresholds matched to `POSSIBLE = 0.05`
  (stock ByteTrack silently drops weak open-vocabulary detections)
