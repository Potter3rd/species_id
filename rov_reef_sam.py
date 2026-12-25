#!/usr/bin/env python3
"""
Shallow-reef realtime pipeline v2: YOLOE detection + SAM 2.1 (MLX) tracking.

mlx-sam's SAM2VideoPredictor is clip-based: init_state(video) ->
add_new_points_or_box(...) -> propagate_in_video(state). So the live stream
is processed in GOP chunks (~1s): buffer frames from one I-frame to the
next, detect fauna on the I-frame, seed SAM, propagate masks through the
chunk, overlay on the latest raw frame. Display never waits for inference;
masks lag by about one GOP. Memory stays flat (state reset per chunk).

Install (Python >= 3.14, Apple Silicon):
  uv venv rov-env --python 3.14 && source rov-env/bin/activate
  uv pip install av ultralytics mlx-sam opencv-python numpy

Run:
  python3 rov_reef_sam.py
  python3 rov_reef_sam.py --url rtsp://10.0.0.161:8554/video_stream__dev_video2
"""

import argparse
import os
import logging
import pathlib
import sys
import threading
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")  # models are local; no HF checks

import av
import cv2
import numpy as np
from ultralytics import YOLOE

FAUNA_CLASSES = [
    "reef fish", "clownfish", "angelfish", "tang", "parrotfish",
    "grouper", "sturgeon", "catfish", "cichlid", "sea turtle",
    "shark", "stingray", "octopus", "jellyfish", "moray eel",
    "starfish", "sea urchin",
]
BACKGROUND_CLASSES = ["coral", "rock", "seaweed", "sand"]  # sink, not tracked
# MATE ROV 2027 Ranger props (Tasks 1-3) + midwater species (Task 1.2)
MATE_CLASSES = [
    "seagrass", "crab trap", "green crab", "primary node",
    "power connector", "sensor", "generator", "solar panel",
    "breaker handle", "tool", "cargo payload", "docking bay",
    "antenna", "profiling float", "pipe", "jellyfish", "squid",
    "krill", "lanternfish", "octopus", "shrimp",
]
RED_GAIN = 1.4
MAX_CHUNK_FRAMES = 8
SAM_WIDTH = 512  # SAM runs at this width; masks upscaled back  # shorter chunk = less mask lag
COLORS = np.random.default_rng(1).integers(60, 255, size=(64, 3))
_clahe = cv2.createCLAHE(clipLimit=2.0)
logging.basicConfig(level=logging.INFO, stream=sys.stderr,
                    format="%(asctime)s %(levelname)s %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("rov_reef_sam")


def enhance_for_detection(rgb):
    """Red-channel gain + CLAHE on LAB L. Detection frame only."""
    img = rgb.astype(np.float32)
    img[:, :, 0] = np.clip(img[:, :, 0] * RED_GAIN, 0, 255)
    lab = cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    return cv2.cvtColor(cv2.merge((_clahe.apply(l), a, b)), cv2.COLOR_LAB2RGB)


class Shared:
    def __init__(self):
        self.lock = threading.Lock()
        self.latest_frame = None      # BGR, for display
        self.detections = []          # (box, label, mask_or_None)
        self.chunk = None             # list of RGB frames awaiting SAM
        self.pending_frame = None     # newest RGB frame (YOLOE-only mode)
        self.use_sam = False
        self.det_time = 0.0
        self.det_frame = None  # BGR frame detections belong to
        self.stop = False


def capture_loop(url, shared):
    while not shared.stop:
        try:
            container = av.open(url, options={
                "rtsp_transport": "tcp", "fflags": "nobuffer",
                "flags": "low_delay"})
        except Exception as e:
            log.warning("connect failed (%s); retrying", e)
            time.sleep(1)
            continue
        stream = container.streams.video[0]
        log.info("connected to %s", url)
        chunk = []
        try:
            for packet in container.demux(stream):
                for frame in packet.decode():
                    rgb = frame.to_ndarray(format="rgb24")
                    if not url.startswith("rtsp"):
                        time.sleep(1 / 30)  # pace file playback
                    with shared.lock:
                        shared.latest_frame = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                        shared.pending_frame = rgb  # worker takes newest
                    is_key = int(frame.pict_type) == 1  # AV_PICTURE_TYPE_I
                    if is_key and chunk:
                        with shared.lock:
                            if shared.chunk is not None:
                                log.info("dropping stale chunk (worker behind)")
                            shared.chunk = chunk  # hand off finished GOP
                        chunk = []
                    chunk.append(rgb)
                    if len(chunk) >= MAX_CHUNK_FRAMES:
                        with shared.lock:
                            shared.chunk = chunk
                        chunk = []
                    if shared.stop:
                        return
        except Exception as e:
            log.warning("stream error (%s); reconnecting", e)
            time.sleep(0.5)


def process_chunk(detector, sam, frames):
    """Detect on first frame, SAM-propagate through chunk. Returns detections
    for the last frame: list of (box, label, mask_or_None)."""
    # SAM tracks from chunk start; YOLOE-only uses the freshest frame
    first = frames[0] if sam is not None else frames[-1]
    results = detector.predict(enhance_for_detection(first),
                               conf=0.25, verbose=False)[0]
    boxes = results.boxes.xyxy.cpu().numpy()
    classes = results.boxes.cls.cpu().numpy().astype(int)
    confs = results.boxes.conf.cpu().numpy()
    cap = 5 if sam is not None else 12
    order = confs.argsort()[::-1][:cap]
    kept = [(boxes[i], FAUNA_CLASSES[classes[i]]) for i in order]
    if not kept:
        return []
    if sam is None:
        # YOLOE-seg masks directly: realtime, no SAM
        h0, w0 = first.shape[:2]
        seg = results.masks.data.cpu().numpy() \
            if results.masks is not None else None
        out = []
        for i in order:
            mask = None
            if seg is not None:
                mask = cv2.resize(seg[i], (w0, h0),
                                  interpolation=cv2.INTER_NEAREST) > 0.5
            out.append((boxes[i], FAUNA_CLASSES[classes[i]], mask))
        return out

    h0, w0 = first.shape[:2]
    scale = SAM_WIDTH / w0 if w0 > SAM_WIDTH else 1.0
    if scale < 1.0:
        small = [cv2.resize(f, (SAM_WIDTH, int(h0 * scale)),
                            interpolation=cv2.INTER_AREA) for f in frames]
    else:
        small = frames
    log.info("SAM init_state on %d frames %dx%d (%d objects)...",
             len(small), small[0].shape[1], small[0].shape[0], len(kept))
    _t = time.time()
    try:
        state = sam.init_state(small)  # frame array; see fallback below
    except Exception as _e:
        log.info("init_state(frames) failed (%s); temp-mp4 fallback", _e)
        # Fallback: write chunk to a temp mp4 and init from file
        import tempfile
        fd, path = tempfile.mkstemp(suffix=".mp4")
        os.close(fd)
        h, w = small[0].shape[:2]
        writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"),
                                 30, (w, h))
        for f in small:
            writer.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
        writer.release()
        state = sam.init_state(path)
        os.unlink(path)

    log.info("SAM init_state done in %.1fs; seeding boxes",
             time.time() - _t)
    labels = {}
    for obj_id, (box, label) in enumerate(kept, start=1):
        labels[obj_id] = (box, label)
        sam.add_new_points_or_box(
            state, frame_idx=0, obj_id=obj_id,
            box=(box * scale).astype(np.float32))
    log.info("SAM propagating...")
    _t = time.time()
    last_masks = {}
    for frame_idx, obj_ids, masks in sam.propagate_in_video(state):
        # masks for every frame; we keep only the final one
        masks = np.asarray(masks)  # O,1,H,W
        for i, obj_id in enumerate(obj_ids):
            m = masks[i].squeeze() > 0
            if scale < 1.0:
                m = cv2.resize(m.astype(np.uint8), (w0, h0),
                               interpolation=cv2.INTER_NEAREST) > 0
            last_masks[int(obj_id)] = m
    log.info("SAM propagate done in %.1fs", time.time() - _t)
    return [(box, label, last_masks.get(oid))
            for oid, (box, label) in labels.items()]


def worker_loop(detector, sam, shared):
    while not shared.stop:
        with shared.lock:
            if shared.use_sam:
                chunk, shared.chunk = shared.chunk, None
            else:
                frame, shared.pending_frame = shared.pending_frame, None
                chunk = [frame] if frame is not None else None
        if chunk is None:
            time.sleep(0.005)
            continue
        try:
            t0 = time.time()
            detections = process_chunk(detector, sam, chunk)
            log.info("chunk %d frames -> %d detections %s in %.2fs",
                     len(chunk), len(detections),
                     [d[1] for d in detections], time.time() - t0)
            with shared.lock:
                prev = shared.detections
                if detections and prev:
                    # EMA-smooth boxes matched by label+overlap: less flicker
                    smoothed = []
                    for box, label, mask in detections:
                        best, best_iou = None, 0.3
                        for pbox, plabel, _ in prev:
                            if plabel != label:
                                continue
                            ix = max(0, min(box[2], pbox[2]) - max(box[0], pbox[0]))
                            iy = max(0, min(box[3], pbox[3]) - max(box[1], pbox[1]))
                            inter = ix * iy
                            union = ((box[2]-box[0])*(box[3]-box[1]) +
                                     (pbox[2]-pbox[0])*(pbox[3]-pbox[1]) - inter)
                            iou = inter / union if union else 0
                            if iou > best_iou:
                                best, best_iou = pbox, iou
                        if best is not None:
                            box = 0.6 * box + 0.4 * best
                        smoothed.append((box, label, mask))
                    detections = smoothed
                if detections or time.time() - shared.det_time > 0.4:
                    shared.detections = detections
                    shared.det_frame = cv2.cvtColor(
                        chunk[-1], cv2.COLOR_RGB2BGR)
                    if detections:
                        shared.det_time = time.time()
        except Exception as e:
            log.exception("chunk processing failed")


def run_transect(detector, path):
    """MATE 2027 Ranger Task 1.2: 45s midwater transect mp4 ->
    annotated video (green=definitive, yellow=possible) + CSV table
    with first/last seen times per tracked organism."""
    import csv
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out_vid = "annotated_transect.mp4"
    writer = cv2.VideoWriter(out_vid, cv2.VideoWriter_fourcc(*"mp4v"),
                             fps, (w, h))
    tracks = []  # dict: id, box, label, conf, first, last, seen_frames
    next_id = 1
    frame_i = 0
    min_area = 0.0005 * w * h  # marine snow = tiny bright specks
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        t = frame_i / fps
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        results = detector.predict(enhance_for_detection(rgb),
                                   conf=0.25, verbose=False)[0]
        boxes = results.boxes.xyxy.cpu().numpy()
        classes = results.boxes.cls.cpu().numpy().astype(int)
        confs = results.boxes.conf.cpu().numpy()
        dets = []
        for b, c, cf in zip(boxes, classes, confs):
            if (b[2] - b[0]) * (b[3] - b[1]) < min_area:
                continue  # marine snow
            dets.append((b, FAUNA_CLASSES[c], float(cf)))
        # match to tracks by IoU
        used = set()
        for b, label, cf in dets:
            best, best_iou = None, 0.2
            for tr in tracks:
                if tr["id"] in used or t - tr["last"] > 1.0:
                    continue
                pb = tr["box"]
                ix = max(0, min(b[2], pb[2]) - max(b[0], pb[0]))
                iy = max(0, min(b[3], pb[3]) - max(b[1], pb[1]))
                inter = ix * iy
                union = ((b[2]-b[0])*(b[3]-b[1]) +
                         (pb[2]-pb[0])*(pb[3]-pb[1]) - inter)
                iou = inter / union if union else 0
                if iou > best_iou:
                    best, best_iou = tr, iou
            if best is None:
                best = {"id": next_id, "box": b, "label": label,
                        "conf": cf, "first": t, "last": t, "frames": 0}
                next_id += 1
                tracks.append(best)
            best.update(box=b, label=label, last=t,
                        conf=max(best["conf"], cf))
            best["frames"] += 1
            used.add(best["id"])
            definitive = cf >= 0.40
            color = (0, 255, 0) if definitive else (0, 255, 255)
            x1, y1, x2, y2 = (int(v) for v in b)
            cv2.rectangle(bgr, (x1, y1), (x2, y2), color, 2)
            cv2.putText(bgr, f"#{best['id']} {label}",
                        (x1, max(y1 - 6, 14)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        writer.write(bgr)
        frame_i += 1
    cap.release()
    writer.release()
    # keep tracks seen >= 0.3s (snow flickers 1-2 frames)
    tracks = [tr for tr in tracks if tr["frames"] >= max(3, fps * 0.3)]
    with open("annotation.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["species_id", "label", "definitive_or_possible",
                     "first_seen_s", "last_seen_s", "max_confidence"])
        for tr in tracks:
            wr.writerow([tr["id"], tr["label"],
                         "definitive" if tr["conf"] >= 0.40 else "possible",
                         round(tr["first"], 1), round(tr["last"], 1),
                         round(tr["conf"], 2)])
    log.info("transect done: %d organisms -> %s + annotation.csv",
             len(tracks), out_vid)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url",
                    default="rtsp://10.0.0.161:8554/video_stream__dev_video2")
    ap.add_argument("--file", default=None,
                    help="prerecorded video file, looped (overrides --url)")
    ap.add_argument("--weights", default="models/yoloe-11s-seg.pt")
    ap.add_argument("--sam-model", default="models/sam2.1-hiera-small-mlx")
    ap.add_argument("--preset", choices=["reef", "mate"], default="reef")
    ap.add_argument("--transect", default=None,
                    help="MATE Task 1.2: process transect mp4 -> "
                         "annotated_transect.mp4 + annotation.csv, then exit")
    ap.add_argument("--classes", default=None,
                    help="comma-separated detection prompts, overrides "
                         "built-in fauna list, e.g. --classes 'gate,buoy,pipe'")
    ap.add_argument("--record", type=float, default=0,
                    help="record annotated video for N seconds, then exit")
    ap.add_argument("--sam", action="store_true",
                    help="enable SAM 2.1 tracking (slow, ~1s/frame); "
                         "default is YOLOE-seg masks only, realtime")
    args = ap.parse_args()

    weights = args.weights if os.path.exists(args.weights) else "yoloe-11s-seg.pt"
    detector = YOLOE(weights)
    if args.preset == "mate":
        FAUNA_CLASSES[:] = MATE_CLASSES
    if args.classes:
        FAUNA_CLASSES[:] = [c.strip() for c in args.classes.split(",")
                            if c.strip()]
        log.info("classes: %s", FAUNA_CLASSES)
    detector.set_classes(FAUNA_CLASSES, detector.get_text_pe(FAUNA_CLASSES))
    if args.transect:
        run_transect(detector, args.transect)
        return

    sam = None
    if not args.sam:
        log.info("YOLOE-seg masks only (realtime); --sam enables SAM tracking")
    try:
        if not args.sam:
            raise RuntimeError("SAM disabled")
        from mlx_sam import SAM2VideoPredictor
        ckpt = os.path.join(
            args.sam_model,
            "sam2.1_hiera_small_image_segmenter.safetensors")
        if not os.path.exists(ckpt) or os.path.getsize(ckpt) < 1_000_000:
            # Local copy is a symlink stub; materialize real weights
            # from the HF cache (copyfile follows symlinks).
            import glob as _glob, shutil as _sh
            snaps = _glob.glob(os.path.expanduser(
                "~/.cache/huggingface/hub/"
                "models--avbiswas--sam2.1-hiera-small-mlx/"
                "snapshots/*/model.safetensors"))
            if snaps:
                os.makedirs(args.sam_model, exist_ok=True)
                if os.path.islink(ckpt) or os.path.exists(ckpt):
                    os.unlink(ckpt)  # stub symlink: copyfile would follow it
                _sh.copyfile(os.path.realpath(snaps[0]), ckpt)
                log.info("materialized SAM weights -> %s (%d MB)",
                         ckpt, os.path.getsize(ckpt) // 1_000_000)
        sam = SAM2VideoPredictor(checkpoint=ckpt)
        log.info("SAM loaded from %s", ckpt)
    except Exception as e:
        log.warning("SAM unavailable (%s); YOLOE-seg masks only", e) if args.sam else None

    shared = Shared()
    shared.use_sam = sam is not None
    threading.Thread(target=capture_loop,
                     args=(args.file or args.url, shared),
                     daemon=True).start()
    threading.Thread(target=worker_loop, args=(detector, sam, shared),
                     daemon=True).start()

    writer, rec_start = None, None
    fps_t, fps_n = time.time(), 0
    while True:
        fps_n += 1
        if time.time() - fps_t >= 5.0:
            log.info("display %.1f fps", fps_n / (time.time() - fps_t))
            fps_t, fps_n = time.time(), 0
        with shared.lock:
            src = shared.det_frame if shared.det_frame is not None \
                else shared.latest_frame
            frame = None if src is None else src.copy()
            detections = list(shared.detections)
        if frame is None:
            time.sleep(0.01)
            continue
        for i, (box, label, mask) in enumerate(detections):
            color = tuple(int(c) for c in COLORS[i % len(COLORS)])
            if mask is not None and mask.shape == frame.shape[:2]:
                overlay = frame.copy()
                overlay[mask] = color
                frame = cv2.addWeighted(frame, 0.6, overlay, 0.4, 0)
            x1, y1, x2, y2 = (int(v) for v in box)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, label, (x1, max(y1 - 6, 14)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        if args.record:
            if writer is None:
                h, w = frame.shape[:2]
                out = time.strftime("annotated_%H%M%S.mp4")
                writer = cv2.VideoWriter(
                    out, cv2.VideoWriter_fourcc(*"mp4v"), 30, (w, h))
                rec_start = time.time()
                log.info("recording %s for %.0fs", out, args.record)
            writer.write(frame)
            if time.time() - rec_start >= args.record:
                writer.release()
                log.info("recording done: %s", out)
                break
        cv2.imshow("Reef YOLOE + SAM 2.1", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    shared.stop = True
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
