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

## Model sources

All models download automatically on first run (network needed once,
then cached locally):

| Model | Source | Used for |
| --- | --- | --- |
| YOLOE-11s-seg (`yoloe-11s-seg.pt`) | Ultralytics (auto-download; docs.ultralytics.com/models/yoloe) | Open-vocabulary fauna detection |
| SAM 2.1 Hiera Small MLX (`avbiswas/sam2.1-hiera-small-mlx`) | Hugging Face: huggingface.co/avbiswas/sam2.1-hiera-small-mlx; package `mlx-sam` on PyPI (github.com/avbiswas/sam2-mlx) | Mask propagation/tracking on Apple Silicon |
| Megalodon YOLOv8x (`mbari-megalodon-yolov8x.pt`, optional) | Hugging Face: huggingface.co/FathomNet/megalodon-2023-yolov8 | Alternative marine-trained detector |

Pre-download explicitly (optional):

```bash
python3 -c "from ultralytics import YOLOE; YOLOE('yoloe-11s-seg.pt')"
python3 -c "from mlx_sam import SAM2VideoPredictor; SAM2VideoPredictor.from_pretrained('avbiswas/sam2.1-hiera-small-mlx')"
python3 -c "from huggingface_hub import hf_hub_download; print(hf_hub_download(repo_id='FathomNet/megalodon-2023-yolov8', filename='mbari-megalodon-yolov8x.pt'))"
```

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

## v2 — Live realtime (BlueROV RTSP) + MATE ROV 2027

Realtime detection + segmentation on the live ROV camera stream,
processed on a MacBook (Apple Silicon), plus a MATE ROV 2027 Ranger
Task 1.2 (midwater transect) detector. Tested Dec 24, 2026 against a
recorded reef/aquarium clip and MATE practice transect video.

### What we learned (measured, not guessed)

- **YOLOE-11s-seg alone is realtime**: ~0.07s/frame on an M-series
  MacBook Air, masks included. This is the default path.
- **SAM 2.1 (MLX) video propagation is ~1s/frame** (15 frames x 6
  objects > 13s even at 512px width) — too slow for live overlay.
  Kept behind `--sam` for offline mask refinement.
- Overlay must be drawn on the **detection frame**, not the newest
  frame, or masks trail moving fish by half a body length.
- Chunk/GOP buffering adds visible delay; the worker always takes the
  **newest frame** instead. EMA box smoothing + 0.4s detection hold
  removes flicker.

### Files

- `rov_reef_sam.py` — live pipeline (below).
- `mate_transect.py` — MATE 2027 Ranger Task 1.2 detector (below).
- `live_simple.py` — simpler capture-thread variant.
- `serve_loop.sh` — loop a file as a local RTSP stream for testing
  (mediamtx + ffmpeg).
- `requirements-live.txt` — live pipeline dependencies.

### How `rov_reef_sam.py` works

```
BlueROV camera -> Pi (BlueOS, RTSP) -> MacBook
  capture thread: PyAV decode, always holds newest frame
  worker thread:  red-gain + CLAHE (detection frame only)
                  -> YOLOE-seg open-vocabulary detection + masks
                  -> EMA smoothing, 0.4s hold
  display: detection frame + masks/boxes (zero mask offset)
  optional --sam: SAM 2.1 MLX tracking in 8-frame chunks at 512px
```

Fauna prompts include reef fish, clownfish, angelfish, tang,
parrotfish, grouper, sea turtle, shark, stingray, octopus, jellyfish,
moray eel, starfish, sea urchin. Background sink classes (coral, rock,
seaweed, sand) are never tracked. Confidence floor 0.25, top 12
objects (top 5 in SAM mode — SAM cost scales with object count).

### Setup (boot commands)

`mlx-sam` requires **Python >= 3.14** on Apple Silicon (arm64); on
Python 3.12/3.13 pip fails with "No matching distribution found for
mlx-sam". Use `uv`:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh   # once, if uv missing
uv venv rov-env --python 3.14
source rov-env/bin/activate
uv pip install av ultralytics mlx-sam opencv-python numpy
```

Local model layout (no network at runtime, `HF_HUB_OFFLINE=1`):

```
~/video_model/
  rov_reef_sam.py  mate_transect.py  reef.mp4 (test clip)
  rov-env/                       # Python 3.14 venv
  models/
    yoloe-11s-seg.pt
    sam2.1-hiera-small-mlx/
      sam2.1_hiera_small_image_segmenter.safetensors   # 209 MB
  mobileclip_blt.ts              # YOLOE text encoder
```

Gotcha: copying the SAM model out of the Hugging Face cache copies a
76-byte **symlink stub**, not the weights, and mlx-sam infers the model
config from the checkpoint filename (`model.safetensors` fails). The
script self-heals: if the local checkpoint is < 1 MB it materializes
the real weights from the HF cache under the `hiera_small` filename.

BlueOS side: camera stream needs an RTSP endpoint (BlueOS -> Video
Streams). A stream cannot mix UDP and RTSP endpoints. Our stream:
`rtsp://10.0.0.161:8554/video_stream__dev_video2` (named after
`/dev/video2`).

### Run

```bash
source rov-env/bin/activate
python3 rov_reef_sam.py                                  # live ROV stream
python3 rov_reef_sam.py --file reef.mp4                  # recorded clip, looped
python3 rov_reef_sam.py --file reef.mp4 --record 5       # + annotated_*.mp4
python3 rov_reef_sam.py --preset mate                    # MATE 2027 props
python3 rov_reef_sam.py --classes "gate,buoy,pipe"       # custom prompts
python3 rov_reef_sam.py --sam                            # SAM tracking (slow)
```

Press `q` in the video window to quit. Logs go to stderr with
timestamps (chunk detections, display fps, SAM stage timings).

### MATE ROV 2027 Ranger — Task 1.2 Mid-water Play by Play

45s midwater transect mp4 on a thumb drive at the station; box any
organism that is not marine snow (green = definitive, yellow =
possible) and output a spreadsheet of first/last seen times.
20 points autonomous + 5 for the program explanation.

Organisms in the practice videos are tiny and faint — text-prompt
detectors miss them. Marine snow drifts passively with the common
flow; organisms move independently. `mate_transect.py` therefore uses
motion: MOG2 background subtraction -> blobs -> IoU tracking -> score
by size, persistence, velocity deviation from median snow flow, and
path wiggle.

```bash
python3 mate_transect.py transect.mp4
# -> annotated_transect.mp4 + annotation.csv
```

Tested on MATE practice video "Practice K" (45s, 1080p): min blob
80px floods with snow (545 false tracks); min blob 400px (default)
gives 24 candidates. Tune `--min-area` against MATE's published
annotations when available.

`--preset mate` prompts (2027 Ranger props): seagrass, crab trap,
green crab, primary node, power connector, sensor, generator, solar
panel, breaker handle, tool, cargo payload, docking bay, antenna,
profiling float, pipe + midwater species.

### Tuning

| Knob | Where | Effect |
| --- | --- | --- |
| `RED_GAIN` | `rov_reef_sam.py` | Red compensation; 1.0 = off, deeper = higher |
| `SAM_WIDTH` | `rov_reef_sam.py` | SAM input width (512); masks upscaled back |
| `MAX_CHUNK_FRAMES` | `rov_reef_sam.py` | SAM chunk size (8) |
| `--classes` / `--preset` | CLI | Detection prompts |
| `--min-area` | `mate_transect.py` | Snow rejection; raise if snow boxed |

Harmless warnings: duplicate `AVFFrameReceiver`/`AVFAudioReceiver`
objc classes (av + cv2 bundle libavdevice), HF_TOKEN notice.
