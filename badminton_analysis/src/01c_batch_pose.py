"""
Step 1: run YOLO pose on every dataset clip and save keypoints (resumable).

Usage:
    python src/01c_batch_pose.py --max-per-class 150
    python src/01c_batch_pose.py --max-per-class 100 --model yolo11n-pose.pt

Output: keypoints/dataset/<clip_id>.npz  with  kp (T,17,3) and fps
Safe to stop (Ctrl+C) and run again: finished clips are skipped.

Player choice: first frame = largest person; later frames = the person overlapping most with the
previous frame's person (so it follows ONE player without needing the tracker/'lap' library).
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm
from ultralytics import YOLO


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def process(model, path):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()
    frames, prev = [], None
    for r in model(str(path), stream=True, verbose=False, conf=0.3):
        if r.boxes is None or len(r.boxes) == 0 or r.keypoints is None:
            frames.append(np.full((17, 3), np.nan))
            continue
        xyxy = r.boxes.xyxy.cpu().numpy()
        areas = (xyxy[:, 2] - xyxy[:, 0]) * (xyxy[:, 3] - xyxy[:, 1])
        idx = int(np.argmax(areas))
        if prev is not None:
            ious = [iou(prev, b) for b in xyxy]
            if max(ious) > 0.1:
                idx = int(np.argmax(ious))
        prev = xyxy[idx]
        kp = np.concatenate([r.keypoints.xy.cpu().numpy()[idx], r.keypoints.conf.cpu().numpy()[idx][:, None]], axis=1)
        frames.append(kp)
    return np.stack(frames), fps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="labels/dataset.csv")
    ap.add_argument("--out", default="keypoints/dataset")
    ap.add_argument("--model", default="yolo11n-pose.pt")
    ap.add_argument("--max-per-class", type=int, default=150, help="limit clips per class (None = all: use 0)")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    df = df[df.shot_type.notna() & (df.split != "skip")]
    if args.max_per_class > 0:
        df = df.groupby("shot_type", group_keys=False).apply(
            lambda g: g.sample(min(len(g), args.max_per_class), random_state=0))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model = YOLO(args.model)

    done = failed = 0
    for _, row in tqdm(df.iterrows(), total=len(df), desc="clips"):
        f = out / f"{row.clip_id}.npz"
        if f.exists():
            continue
        try:
            kp, fps = process(model, row.path)
            np.savez_compressed(f, kp=kp, fps=fps)
            done += 1
        except Exception as e:
            failed += 1
            print(f"  failed {row.clip_id}: {e}")
    print(f"Processed {done} new clips, {failed} failed. Output in {out}")


if __name__ == "__main__":
    main()
