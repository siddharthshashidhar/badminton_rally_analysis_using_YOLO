"""
Step 6: DEMO. Video in -> annotated video with detected strokes and predicted shot types out.

    python src/06_demo.py --video clips/test.mp4
        1. a window opens on the first frame: drag a box around the player's court area, press ENTER
        2. the program tracks that player, finds swings, classifies each one
        3. it saves the annotated video + a CSV and then PLAYS the video (press q to close)

Options:
    --roi 0.25,0.70,0.79,1.0     reuse a court area instead of drawing it (fractions of the frame)
    --min-speed 1.2              swing-detection threshold; lower = more strokes detected
    --min-conf 0.35              below this confidence the label is shown as UNCERTAIN
    --no-play                    do not open the playback window
    --rally-gap 4                seconds without a stroke that start a new rally

Outputs:
    results/annotated_videos/<name>_demo.mp4
    results/<name>_strokes.csv      (columns rally_id, time_sec, shot_type work directly with 05_rally_summary.py)

Needs models/rf.joblib and features/features.npz from 02_features.py + 03_train.py.
"""
import argparse
import importlib.util
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
from scipy.signal import find_peaks, savgol_filter
from tqdm import tqdm

spec = importlib.util.spec_from_file_location("feat", Path(__file__).with_name("02_features.py"))
feat = importlib.util.module_from_spec(spec)
spec.loader.exec_module(feat)

EDGES = [(5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12),
         (11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]
COLORS = {"smash": (0, 0, 255), "clear": (255, 120, 0), "drop": (0, 200, 0),
          "drive": (0, 200, 255), "lift": (200, 0, 200), "net": (160, 160, 0)}


def draw_skeleton(img, kp, color, thick=2):
    for a, b in EDGES:
        if kp[a, 2] > 0.3 and kp[b, 2] > 0.3:
            cv2.line(img, tuple(kp[a, :2].astype(int)), tuple(kp[b, :2].astype(int)), color, thick)
    for j in range(5, 17):
        if kp[j, 2] > 0.3:
            cv2.circle(img, tuple(kp[j, :2].astype(int)), 3, color, -1)


def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def pick_roi(frame):
    r = cv2.selectROI("Drag a box over the player's court area, then press ENTER", frame, showCrosshair=False)
    cv2.destroyAllWindows()
    h, w = frame.shape[:2]
    x, y, bw, bh = r
    if bw == 0 or bh == 0:
        raise SystemExit("No area selected.")
    roi = (x / w, y / h, (x + bw) / w, (y + bh) / h)
    print("ROI (reuse with --roi):", ",".join(f"{v:.3f}" for v in roi))
    return roi


def track_player(video, model, roi, pick, progress=None, max_frames=None):
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W, H, n = int(cap.get(3)), int(cap.get(4)), int(cap.get(7))
    if max_frames:
        n = min(n, int(max_frames))
    if pick:
        ok, first = cap.read()
        if not ok:
            raise SystemExit("Cannot read the video.")
        roi = pick_roi(first)
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    rx1, ry1, rx2, ry2 = roi[0] * W, roi[1] * H, roi[2] * W, roi[3] * H
    out, prev, miss = [], None, 0
    for fi in tqdm(range(n), desc="pose"):
        ok, frame = cap.read()
        if not ok:
            break
        if progress is not None and fi % 5 == 0:
            progress(fi / max(n, 1))
        r = model(frame, verbose=False, conf=0.3)[0]
        cands = []
        if r.boxes is not None and len(r.boxes) > 0 and r.keypoints is not None:
            xyxy = r.boxes.xyxy.cpu().numpy()
            kxy, kcf = r.keypoints.xy.cpu().numpy(), r.keypoints.conf.cpu().numpy()
            for i in range(len(xyxy)):
                fx, fy = (xyxy[i, 0] + xyxy[i, 2]) / 2, xyxy[i, 3]      # feet position
                if rx1 <= fx <= rx2 and ry1 <= fy <= ry2:
                    cands.append((xyxy[i], np.concatenate([kxy[i], kcf[i][:, None]], axis=1)))
        if cands:
            areas = [(b[2] - b[0]) * (b[3] - b[1]) for b, _ in cands]
            j = int(np.argmax(areas))
            if prev is not None:
                ious = [iou(prev, b) for b, _ in cands]
                if max(ious) > 0.1:
                    j = int(np.argmax(ious))
            prev, miss = cands[j][0], 0
            out.append(cands[j][1])
        else:
            miss += 1
            out.append(np.full((17, 3), np.nan))
            if miss > 15:
                prev = None
    cap.release()
    return np.stack(out), fps, W, H, roi


def detect_strokes(kp, fps, min_speed, min_gap_s=0.6):
    T = len(kp)
    xy = kp[:, :, :2].copy()
    xy[kp[:, :, 2] < 0.2] = np.nan
    sh, hip = (xy[:, 5] + xy[:, 6]) / 2, (xy[:, 11] + xy[:, 12]) / 2
    torso = np.nanmedian(np.linalg.norm(sh - hip, axis=1))
    if not np.isfinite(torso) or torso < 5:
        raise SystemExit("Player not found in the selected area. Re-run and draw the area around the player's feet.")
    best = None
    for w in (9, 10):
        px = [feat.interp_nan(xy[:, w, c]) for c in (0, 1)]
        if px[0] is None or px[1] is None:
            continue
        p = np.stack(px, axis=1)
        win = min(7, T if T % 2 == 1 else T - 1)
        if win >= 5:
            p = savgol_filter(p, win, 2, axis=0)
        sp = np.linalg.norm(np.gradient(p, axis=0), axis=1) * fps / torso
        sp[np.isnan(xy[:, w, 0])] = 0.0
        if best is None or np.percentile(sp, 98) > np.percentile(best, 98):
            best = sp
    if best is None:
        raise SystemExit("Not enough wrist detections to find strokes.")
    thr = max(min_speed, 0.35 * np.percentile(best, 99))
    peaks, _ = find_peaks(best, height=thr, distance=max(1, int(min_gap_s * fps)))
    return peaks, best, thr


def render(video, out_path, kp, fps, W, H, roi, events, show_s=1.5, progress=None):
    cap = cv2.VideoCapture(str(video))
    wr = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    show = int(show_s * fps)
    rx1, ry1, rx2, ry2 = int(roi[0] * W), int(roi[1] * H), int(roi[2] * W), int(roi[3] * H)
    for f in tqdm(range(len(kp)), desc="render"):
        ok, frame = cap.read()
        if not ok:
            break
        if progress is not None and f % 10 == 0:
            progress(f / max(len(kp), 1))
        cv2.rectangle(frame, (rx1, ry1), (rx2, ry2), (255, 150, 0), 1)
        if not np.isnan(kp[f, 0, 0]):
            draw_skeleton(frame, kp[f], (0, 220, 0))
        past = [e for e in events if e["frame"] <= f]
        cur = [e for e in past if f - e["frame"] <= show]
        if cur:
            e = cur[-1]
            txt = f"{e['label'].upper()}  {e['conf']*100:.0f}%" if not e["uncertain"] else \
                  f"UNCERTAIN (best: {e['label']} {e['conf']*100:.0f}%)"
            col = COLORS.get(e["label"], (255, 255, 255)) if not e["uncertain"] else (120, 120, 120)
            ov = frame.copy()
            cv2.rectangle(ov, (0, 0), (W, 60), col, -1)
            frame = cv2.addWeighted(ov, 0.65, frame, 0.35, 0)
            cv2.putText(frame, txt, (15, 42), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
        cv2.putText(frame, f"strokes so far: {len(past)}", (15, H - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (255, 255, 255), 2)
        for i, e in enumerate(past[-4:][::-1]):
            cv2.putText(frame, f"{e['time']:.1f}s  {e['label']} ({e['conf']*100:.0f}%)", (W - 300, 90 + 28 * i),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        wr.write(frame)
    cap.release()
    wr.release()


def play(path, fps):
    cap = cv2.VideoCapture(str(path))
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        cv2.imshow("Shot classification demo (press q to close)", fr)
        if cv2.waitKey(max(1, int(1000 / fps))) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()


def classify_strokes(kp, fps, peaks, speed, clf, sum_names, min_conf, rally_gap):
    """Classify the window around every detected swing. Returns (DataFrame or None, events for rendering)."""
    half = int(round(0.55 * fps))
    rows, events = [], []
    for p in peaks:
        a, b = max(0, p - half), min(len(kp), p + half + 1)
        r = feat.clip_features(kp[a:b], fps)
        if r is None:
            continue
        x = np.nan_to_num(np.array([[r["summ"].get(n, 0.0) for n in sum_names]], dtype=float))
        proba = clf.predict_proba(x)[0]
        k = int(np.argmax(proba))
        label, conf = str(clf.classes_[k]), float(proba[k])
        rows.append({"time_sec": round(p / fps, 2), "frame": int(p), "shot_type": label,
                     "confidence": round(conf, 3), "peak_wrist_speed": round(float(speed[p]), 2),
                     **{f"p_{c}": round(float(v), 3) for c, v in zip(clf.classes_, proba)}})
        events.append({"frame": int(p), "time": p / fps, "label": label, "conf": conf,
                       "uncertain": conf < min_conf})

    if not rows:
        return None, []
    df = pd.DataFrame(rows)
    rid, last, ids = 1, None, []
    for t in df.time_sec:
        if last is not None and t - last > rally_gap:
            rid += 1
        ids.append(rid)
        last = t
    df.insert(0, "rally_id", ids)
    df.insert(0, "stroke_id", range(1, len(df) + 1))
    return df, events


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--roi", default=None, help="x1,y1,x2,y2 fractions; omit to draw it with the mouse")
    ap.add_argument("--model", default="models/rf.joblib")
    ap.add_argument("--features", default="features/features.npz")
    ap.add_argument("--pose-model", default="yolo11n-pose.pt")
    ap.add_argument("--min-speed", type=float, default=1.2)
    ap.add_argument("--min-conf", type=float, default=0.35)
    ap.add_argument("--rally-gap", type=float, default=4.0)
    ap.add_argument("--no-play", action="store_true")
    ap.add_argument("--kp-npz", default=None, help="testing only: precomputed keypoints (kp, fps)")
    args = ap.parse_args()

    clf = joblib.load(args.model)
    sum_names = [str(n) for n in np.load(args.features)["sum_names"]]
    video = Path(args.video)
    name = video.stem

    if args.kp_npz:
        z = np.load(args.kp_npz)
        kp, fps = z["kp"], float(z["fps"])
        cap = cv2.VideoCapture(str(video))
        W, H = int(cap.get(3)), int(cap.get(4))
        cap.release()
        roi = (0, 0, 1, 1)
    else:
        from ultralytics import YOLO
        roi = tuple(float(v) for v in args.roi.split(",")) if args.roi else None
        kp, fps, W, H, roi = track_player(video, YOLO(args.pose_model), roi, pick=roi is None)

    peaks, speed, thr = detect_strokes(kp, fps, args.min_speed)
    print(f"\nSwing threshold {thr:.2f} torso-lengths/s -> {len(peaks)} candidate strokes")

    df, events = classify_strokes(kp, fps, peaks, speed, clf, sum_names, args.min_conf, args.rally_gap)
    if df is None:
        raise SystemExit("No strokes classified. Try a lower --min-speed (e.g. 0.8) or a different court area.")
    Path("results/annotated_videos").mkdir(parents=True, exist_ok=True)
    csv = Path("results") / f"{name}_strokes.csv"
    df.to_csv(csv, index=False)
    out_video = Path("results/annotated_videos") / f"{name}_demo.mp4"
    render(video, out_video, kp, fps, W, H, roi, events)

    print(f"\n{len(df)} strokes in {df.rally_id.max()} rally/rallies")
    print(df.shot_type.value_counts().to_string())
    print(f"\nVideo: {out_video}\nTable: {csv}")
    print(f"Rally summary:  python src/05_rally_summary.py --csv {csv}")
    if not args.no_play:
        play(out_video, fps)


if __name__ == "__main__":
    main()
