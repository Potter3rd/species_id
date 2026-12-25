#!/usr/bin/env python3
"""
Realtime underwater detection + segmentation for BlueROV stream.

Pipeline (kept simple, realtime-first):
  RTSP capture thread -> always keeps the newest raw frame
  YOLOE (open-vocabulary, marine prompts) -> detects every DETECT_EVERY frames
  SAM 2.1 (MLX) -> segments each detected box on the current frame
  Display thread -> raw frames at full rate, latest masks overlaid

Install:
  pip3 install ultralytics opencv-python av mlx-sam
  # if mlx-sam is unavailable, see SAM fallback note at bottom

Run:
  python3 rov_sam_realtime.py
  python3 rov_sam_realtime.py --url rtsp://10.0.0.161:8554/video_stream_0
"""

import argparse
import threading
import time

import cv2
import numpy as np
from ultralytics import YOLOE

MARINE_CLASSES = [
    "fish", "shark", "sea turtle", "jellyfish",
    "octopus", "stingray", "dolphin", "crab", "starfish",
]
DETECT_EVERY = 15          # run YOLOE every N displayed frames (~2x/sec @30fps)
CONF = 0.30
COLORS = np.random.default_rng(0).integers(60, 255, size=(64, 3))


class LatestFrame:
    """Capture thread: always holds the newest raw frame, drops the rest."""

    def __init__(self, url):
        self.url = url
        self.frame = None
        self.lock = threading.Lock()
        self.stop = False

    def start(self):
        threading.Thread(target=self._run, daemon=True).start()
        return self

    def _open(self):
        cap = cv2.VideoCapture(self.url, cv2.CAP_FFMPEG)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def _run(self):
        cap = self._open()
        while not self.stop:
            ok, frame = cap.read()
            if not ok:
                cap.release()
                time.sleep(0.5)
                cap = self._open()
                continue
            with self.lock:
                self.frame = frame

    def get(self):
        with self.lock:
            return None if self.frame is None else self.frame.copy()


def load_sam():
    """SAM 2.1 Small on Apple Silicon via MLX. Returns predictor or None."""
    try:
        from mlx_sam import SAM2ImagePredictor
        return SAM2ImagePredictor.from_pretrained(
            "avbiswas/sam2.1-hiera-small-mlx"
        )
    except Exception as e:
        print(f"SAM unavailable ({e}); falling back to boxes only.")
        return None


def segment(sam, rgb, boxes):
    """Return list of boolean masks, one per box. Empty if SAM unavailable."""
    if sam is None or len(boxes) == 0:
        return []
    sam.set_image(rgb)
    masks = []
    for box in boxes:
        m, scores, _ = sam.predict(box=np.asarray(box), multimask_output=False)
        masks.append(np.asarray(m[0]).astype(bool))
    return masks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="rtsp://10.0.0.161:8554/video_stream_0")
    ap.add_argument("--weights", default="yoloe-26s-seg.pt")
    args = ap.parse_args()

    detector = YOLOE(args.weights)
    detector.set_classes(
        MARINE_CLASSES, detector.get_text_pe(MARINE_CLASSES)
    )
    sam = load_sam()
    src = LatestFrame(args.url).start()

    detections = []  # list of (box, label, score, mask_or_None)
    frame_idx = 0
    fps_t, fps_n, fps = time.time(), 0, 0.0

    while True:
        frame = src.get()
        if frame is None:
            time.sleep(0.01)
            continue
        frame_idx += 1

        if frame_idx % DETECT_EVERY == 1:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            det = detector.predict(rgb, conf=CONF, verbose=False)[0]
            boxes = det.boxes.xyxy.cpu().numpy()
            labels = [MARINE_CLASSES[int(c)] for c in det.boxes.cls.cpu().numpy()]
            scores = det.boxes.conf.cpu().numpy()
            masks = segment(sam, rgb, boxes)
            detections = [
                (boxes[i], labels[i], float(scores[i]),
                 masks[i] if i < len(masks) else None)
                for i in range(len(boxes))
            ]

        out = frame
        for i, (box, label, score, mask) in enumerate(detections):
            color = tuple(int(c) for c in COLORS[i % len(COLORS)])
            if mask is not None:
                overlay = out.copy()
                overlay[mask] = color
                out = cv2.addWeighted(out, 0.6, overlay, 0.4, 0)
            x1, y1, x2, y2 = (int(v) for v in box)
            cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
            cv2.putText(out, f"{label} {score:.2f}", (x1, max(y1 - 6, 14)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        fps_n += 1
        if time.time() - fps_t >= 1.0:
            fps, fps_n, fps_t = fps_n / (time.time() - fps_t), 0, time.time()
        cv2.putText(out, f"{fps:.0f} fps", (10, 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        cv2.imshow("ROV YOLOE + SAM 2.1", out)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    src.stop = True
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

# SAM fallback: if mlx-sam does not install, use the official package:
#   pip3 install git+https://github.com/facebookresearch/sam2.git
# and swap load_sam()/segment() for sam2.sam2_image_predictor.SAM2ImagePredictor
# with device="mps". The rest of the pipeline is unchanged.
