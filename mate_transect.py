#!/usr/bin/env python3
"""
MATE ROV 2027 Ranger Task 1.2 - Mid-water Play by Play.

Input: 45s midwater transect mp4. Output: annotated video
(green = definitive organism, yellow = possible) + annotation.csv
(species_id, definitive_or_possible, first_seen_s, last_seen_s).

Method: organisms are tiny/faint; text-prompt detectors miss them.
Marine snow drifts passively with the common flow; organisms move
independently. So: MOG2 background subtraction -> blobs -> tracking ->
score each track by size, persistence, and velocity deviation from
the median (snow) flow.

Run:
  python3 mate_transect.py transect.mp4
  python3 mate_transect.py transect.mp4 --out-prefix run1
"""

import argparse
import csv
import math

import cv2
import numpy as np


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter / union if union else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--out-prefix", default="annotated_transect")
    ap.add_argument("--min-area", type=float, default=400,
                    help="min blob area px at 1080p (snow specks are smaller)")
    ap.add_argument("--max-area-frac", type=float, default=0.05)
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    scale = (1920 * 1080) / (w * h)  # normalize area thresholds to 1080p
    min_area = args.min_area / scale
    max_area = args.max_area_frac * w * h

    writer = cv2.VideoWriter(args.out_prefix + ".mp4",
                             cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    bg = cv2.createBackgroundSubtractorMOG2(history=120, varThreshold=25,
                                            detectShadows=False)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    tracks = []       # all tracks ever
    active = []       # tracks seen recently
    next_id = 1
    frame_i = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = frame_i / fps
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        mask = bg.apply(gray)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        dets = []
        for c in contours:
            area = cv2.contourArea(c)
            if area < min_area or area > max_area:
                continue
            x, y, bw, bh = cv2.boundingRect(c)
            if bw > 0.6 * w or bh > 0.6 * h:
                continue
            dets.append((np.array([x, y, x + bw, y + bh], dtype=float), area))

        # match detections to active tracks (IoU or center distance)
        used = set()
        for box, area in dets:
            center = np.array([(box[0]+box[2])/2, (box[1]+box[3])/2])
            best, best_score = None, 0.0
            for tr in active:
                if tr["id"] in used or t - tr["last"] > 0.7:
                    continue
                score = iou(box, tr["box"])
                dist = np.linalg.norm(center - tr["center"])
                if dist < 60:
                    score = max(score, 0.3 - dist / 200)
                if score > best_score:
                    best, best_score = tr, score
            if best is None:
                best = {"id": next_id, "box": box, "center": center,
                        "first": t, "last": t, "frames": 0,
                        "max_area": area, "positions": []}
                next_id += 1
                tracks.append(best)
                active.append(best)
            best["box"] = box
            best["center"] = center
            best["last"] = t
            best["frames"] += 1
            best["max_area"] = max(best["max_area"], area)
            best["positions"].append((t, center.copy()))
            used.add(best["id"])

        active = [tr for tr in active if t - tr["last"] <= 0.7]

        # draw tracks seen in this frame, provisional color by persistence
        for tr in active:
            if tr["last"] != t or tr["frames"] < 5:
                continue
            definitive = tr["frames"] >= fps * 0.8
            color = (0, 255, 0) if definitive else (0, 255, 255)
            x1, y1, x2, y2 = (int(v) for v in tr["box"])
            pad = 6
            cv2.rectangle(frame, (max(x1-pad, 0), max(y1-pad, 0)),
                          (min(x2+pad, w), min(y2+pad, h)), color, 2)
            cv2.putText(frame, f"#{tr['id']}",
                        (max(x1-pad, 0), max(y1-pad-6, 14)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        writer.write(frame)
        frame_i += 1

    cap.release()
    writer.release()

    # --- classify tracks: organism vs marine snow ---
    # median flow from all long tracks (snow dominates numerically)
    velocities = []
    for tr in tracks:
        pos = tr["positions"]
        if len(pos) >= 10:
            dt = pos[-1][0] - pos[0][0]
            if dt > 0:
                velocities.append((pos[-1][1] - pos[0][1]) / dt)
    median_v = np.median(velocities, axis=0) if velocities else np.zeros(2)

    kept = []
    for tr in tracks:
        dur = tr["last"] - tr["first"]
        if tr["frames"] < max(8, fps * 0.4) or dur < 0.4:
            continue  # flicker / snow speck
        pos = tr["positions"]
        dt = pos[-1][0] - pos[0][0]
        v = (pos[-1][1] - pos[0][1]) / dt if dt > 0 else np.zeros(2)
        dev = float(np.linalg.norm(v - median_v))  # px/s vs snow flow
        # path length vs displacement: organisms wiggle/pulse
        path = sum(float(np.linalg.norm(pos[i+1][1] - pos[i][1]))
                   for i in range(len(pos) - 1))
        straight = float(np.linalg.norm(pos[-1][1] - pos[0][1]))
        wiggle = path / straight if straight > 5 else 1.0
        score = 0
        if tr["max_area"] * scale >= 300:
            score += 2
        elif tr["max_area"] * scale >= 150:
            score += 1
        if dur >= 2.0:
            score += 1
        if dev >= 15:
            score += 2
        elif dev >= 7:
            score += 1
        if wiggle >= 1.4:
            score += 1
        tr.update(dev=dev, wiggle=wiggle, score=score,
                  kind="definitive" if score >= 3 else "possible")
        if score >= 1:
            kept.append(tr)

    kept.sort(key=lambda tr: tr["first"])
    with open("annotation.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["species_id", "definitive_or_possible",
                     "first_seen_s", "last_seen_s"])
        for i, tr in enumerate(kept, 1):
            wr.writerow([i, tr["kind"], round(tr["first"], 1),
                         round(tr["last"], 1)])
    print(f"{len(kept)} organisms "
          f"({sum(1 for t in kept if t['kind']=='definitive')} definitive, "
          f"{sum(1 for t in kept if t['kind']=='possible')} possible) "
          f"-> {args.out_prefix}.mp4 + annotation.csv")
    for i, tr in enumerate(kept, 1):
        print(f"  #{i} {tr['kind']:10s} {tr['first']:5.1f}-{tr['last']:5.1f}s "
              f"area={tr['max_area']*scale:.0f}px dev={tr['dev']:.0f}px/s "
              f"wiggle={tr['wiggle']:.2f} score={tr['score']}")


if __name__ == "__main__":
    main()
