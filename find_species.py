import cv2
import shutil
import subprocess
import sys
import time

try:
    import imageio_ffmpeg
except ImportError:
    imageio_ffmpeg = None  # falls back to system ffmpeg, see ffmpeg_exe()
import pandas as pd
import torch
from ultralytics import YOLOE

VIDEO_IN = "input.mp4"
VIDEO_OUT = "annotated.mp4"
DEFINITE = 0.50                # conf >= this -> definitive (green)
POSSIBLE = 0.05                # conf >= this -> possible (yellow); tracker conf floor
MODEL_WEIGHTS = "yoloe-26n-seg.mlpackage"  # made by export_model.py
TRACKER = "bytetrack-low.yaml"  # tracker thresholds matched to POSSIBLE; stock bytetrack drops weak detections
IMG_SIZE = 320                 # must match the export
FRAME_STRIDE = 3  # run the model every Nth frame; 2-3 is ~2-3x faster, may miss very brief sightings
MAX_SECONDS = 10              # test on the first 10 s; set to None for the full video

# only used with .pt weights; for .mlpackage, edit the list in export_model.py
SPECIES = ["fish", "crab", "sea star", "squid", "jellyfish", "shrimp",
           "octopus", "eel", "sea urchin", "animal"]

MIN_BOX_AREA = 400  # boxes smaller than this (px^2 on the original frame) are
                    # marine snow specks, not creatures; raise if snow still gets boxed


def pick_device():
    if torch.cuda.is_available():
        return "cuda:0"  # Orin Nano / any NVIDIA Jetson or dGPU
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"  # Apple Silicon Macs
    return "cpu"


# Core ML: "cpu" only handles the tensors; Ultralytics loads the model with CPU + Neural Engine
DEVICE = "cpu" if MODEL_WEIGHTS.endswith(".mlpackage") else pick_device()
print(f"Using device: {DEVICE}")
QUANTIZE = 16 if DEVICE.startswith("cuda") else None  # FP16 on CUDA; Core ML precision is set at export

model = YOLOE(MODEL_WEIGHTS)
if MODEL_WEIGHTS.endswith(".pt"):
    model.set_classes(SPECIES)  # exported models already carry their classes

cap = cv2.VideoCapture(VIDEO_IN)
if not cap.isOpened():
    sys.exit(f"Could not open {VIDEO_IN!r}. Check the path and that ffmpeg/GStreamer codecs are installed.")
fps = cap.get(cv2.CAP_PROP_FPS)
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
if not fps or fps <= 0:
    print("Warning: FPS reported as 0, falling back to 30.")
    fps = 30.0
if w <= 0 or h <= 0:
    ok, probe = cap.read()
    if not ok:
        sys.exit("Could not read a frame to determine video size.")
    h, w = probe.shape[:2]
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
out = cv2.VideoWriter(VIDEO_OUT, cv2.VideoWriter_fourcc(*"avc1"), fps, (w, h))
H264_OUT = out.isOpened()  # macOS: hardware H.264, no re-encode needed later
if not H264_OUT:
    out = cv2.VideoWriter(VIDEO_OUT, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
if not out.isOpened():
    sys.exit(f"Could not open VideoWriter for {VIDEO_OUT!r}.")

tracks = {}      # track_id -> {name, first, last, best}
frame_idx = 0
t0 = time.time()
t_read = t_infer = t_write = 0.0

while True:
    r0 = time.perf_counter()
    ok, frame = cap.read()
    t_read += time.perf_counter() - r0
    if not ok:
        break
    t = frame_idx / fps  # timestamp in seconds

    # stop early while testing
    if MAX_SECONDS and t > MAX_SECONDS:
        break

    # speed readout every 30 frames so you can tune FRAME_STRIDE/IMG_SIZE on site
    if frame_idx % 30 == 0 and frame_idx > 0:
        el = time.time() - t0
        print(f"frame {frame_idx}: {frame_idx / el:.1f} fps "
              f"(read {t_read/el:.0%}, infer {t_infer/el:.0%}, write {t_write/el:.0%})")

    if frame_idx % FRAME_STRIDE != 0:
        w0 = time.perf_counter()
        out.write(frame)
        t_write += time.perf_counter() - w0
        frame_idx += 1
        continue

    i0 = time.perf_counter()
    res = model.track(frame, persist=True, conf=POSSIBLE, verbose=False, imgsz=IMG_SIZE,
                      device=DEVICE, quantize=QUANTIZE, tracker=TRACKER)[0]
    t_infer += time.perf_counter() - i0

    if frame_idx % 30 == 0:
        total = (time.perf_counter() - i0) * 1000   # whole track() call, ms
        print(res.speed, f"total={total:.0f} ms")   # "inference" = the model itself

    if res.boxes is not None and len(res.boxes) > 0:
        # draw every box, even if the tracker has no ID yet
        ids_raw = res.boxes.id
        n = len(res.boxes)
        if ids_raw is not None:
            ids = ids_raw.view(-1).tolist()
        else:
            ids = [None] * n
        for box, tid, conf, cls in zip(res.boxes.xyxy, ids, res.boxes.conf.view(-1).tolist(), res.boxes.cls.view(-1).tolist()):
            conf = float(conf)
            tid = int(tid) if tid is not None else -1   # -1 = untracked
            name = res.names.get(int(cls), str(int(cls)))
            x1, y1, x2, y2 = map(int, box)

            # skip marine snow specks: too small to be a creature
            if (x2 - x1) * (y2 - y1) < MIN_BOX_AREA:
                continue

            # green = definitive, yellow = possible (BGR order)
            color = (0, 255, 0) if conf >= DEFINITE else (0, 255, 255)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, f"#{tid} {name} {conf:.2f}", (x1, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            # only log tracked objects in the table
            if tid != -1:
                rec = tracks.setdefault(tid, {"name": name, "first": t, "last": t, "best": conf})
                rec["last"] = t
                rec["best"] = max(rec["best"], conf)

    w0 = time.perf_counter()
    out.write(frame)      # these two lines stay INSIDE the while loop
    t_write += time.perf_counter() - w0
    frame_idx += 1

print("Done processing video")
cap.release()
out.release()


def ffmpeg_exe():
    if imageio_ffmpeg is not None:
        try:
            return imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            pass
    sys_exe = shutil.which("ffmpeg")
    if sys_exe:
        print(f"imageio-ffmpeg not usable, falling back to system ffmpeg: {sys_exe}")
        return sys_exe
    sys.exit("No ffmpeg found. Install it with: pip install imageio-ffmpeg  OR  sudo apt install -y ffmpeg")


if H264_OUT:
    # already H.264 (hardware-encoded): just copy under the expected name
    print("VideoWriter already produced H.264, skipping re-encode.")
    shutil.copy(VIDEO_OUT, "annotated_h264.mp4")
else:
    # re-encode to H.264 so QuickTime / VS Code can play it
    subprocess.run(
        [
            ffmpeg_exe(), "-y",
            "-i", VIDEO_OUT,
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "annotated_h264.mp4",
        ],
        check=True,
    )

# build the annotated table
rows = []
for tid, r in sorted(tracks.items()):
    note = f"Appears from {r['first']:.0f} s to {r['last']:.0f} s"
    definite = r["best"] >= DEFINITE
    rows.append({
        "Species #": tid,
        "Name": r["name"],
        "Definitive species of interest": note if definite else "",
        "Possible species of interest": "" if definite else note,
    })

df = pd.DataFrame(rows, columns=["Species #", "Name", "Definitive species of interest", "Possible species of interest"])
df.to_csv("species_table.csv", index=False)
print(df.to_string(index=False))