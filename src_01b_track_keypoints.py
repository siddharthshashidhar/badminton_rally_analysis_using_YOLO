"""
Improved player selection: YOLO pose + tracker IDs + court-region filter.

Fixes the Phase-I problems (far player, umpire, line judge, logo being picked) by:
  1. Tracking every person with a persistent ID (ByteTrack).
  2. Only accepting people whose FEET are inside a court region (ROI) you define.
  3. Sticking to one ID once chosen, so the track does not flicker between people.

Usage (from the badminton_analysis folder):
    python src/01b_track_keypoints.py --video clips/test.mp4 --pick-roi
    python src/01b_track_keypoints.py --video clips/test.mp4 --roi 0.15,0.50,0.85,1.0
    python src/01b_track_keypoints.py --video clips/test.mp4 --roi 0.2,0.25,0.8,0.5 --tag far

--roi is x1,y1,x2,y2 as fractions of the frame (0-1). --pick-roi lets you draw it with the mouse
on the first frame and prints the fractions to reuse.

Outputs:
    keypoints/<name><tag>.npy                      (T, 17, 3) selected player, NaN where none
    keypoints/<name><tag>_fps.txt
    results/annotated_videos/<name><tag>.mp4       green = selected, grey = rejected, blue box = ROI
    results/<name><tag>_selection_stats.json       numbers for your report

Then check it:  python src/check_keypoints.py --name test_tracked
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm
# Windows Application Control can block the compiled 'lap' package (DLL load failed).
# If that happens, substitute a pure-Python version built on SciPy so tracking still works.
try:
    import lap  # noqa: F401
except Exception:
    import sys
    import types
    from scipy.optimize import linear_sum_assignment

    def _lapjv(cost, extend_cost=False, cost_limit=np.inf, return_cost=True):
        cost = np.asarray(cost, dtype=float)
        n, m = cost.shape
        x = np.full(n, -1, dtype=int)   # x[i] = column matched to row i, or -1
        y = np.full(m, -1, dtype=int)   # y[j] = row matched to column j, or -1
        if n and m:
            rows, cols = linear_sum_assignment(cost)
            for i, j in zip(rows, cols):
                if cost[i, j] <= cost_limit:
                    x[i], y[j] = j, i
        total = float(sum(cost[i, x[i]] for i in range(n) if x[i] >= 0))
        return total, x, y

    _shim = types.ModuleType("lap")
    _shim.__version__ = "0.5.12-scipy-shim"
    _shim.lapjv = _lapjv
    sys.modules["lap"] = _shim
    print("Note: compiled 'lap' is blocked on this PC; using the SciPy replacement.")

from ultralytics import YOLO

EDGES = [(5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12),
         (11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]


def draw_skeleton(img, kp, color, thick=2):
    for a, b in EDGES:
        if kp[a, 2] > 0.3 and kp[b, 2] > 0.3:
            cv2.line(img, tuple(kp[a, :2].astype(int)), tuple(kp[b, :2].astype(int)), color, thick)
    for j in range(5, 17):
        if kp[j, 2] > 0.3:
            cv2.circle(img, tuple(kp[j, :2].astype(int)), 3, color, -1)


def pick_roi(frame):
    r = cv2.selectROI("Draw the court area of the player to track, then press ENTER",
                      frame, showCrosshair=False)
    cv2.destroyAllWindows()
    h, w = frame.shape[:2]
    x, y, bw, bh = r
    roi = (x / w, y / h, (x + bw) / w, (y + bh) / h)
    print("ROI fractions (reuse with --roi):", ",".join(f"{v:.3f}" for v in roi))
    return roi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--model", default="yolo11n-pose.pt")
    ap.add_argument("--roi", default="0.15,0.50,0.85,1.0", help="x1,y1,x2,y2 fractions")
    ap.add_argument("--pick-roi", action="store_true", help="draw the ROI with the mouse")
    ap.add_argument("--conf", type=float, default=0.4, help="min person-box confidence")
    ap.add_argument("--tag", default="_tracked", help="suffix for output files (use _far for the far player)")
    ap.add_argument("--no-video", action="store_true", help="skip writing annotated video")
    args = ap.parse_args()

    vp = Path(args.video)
    name = vp.stem + args.tag
    Path("keypoints").mkdir(exist_ok=True)
    Path("results/annotated_videos").mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(vp))
    fps = cap.get(cv2.CAP_PROP_FPS)
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if args.pick_roi:
        ok, first = cap.read()
        roi = pick_roi(first)
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    else:
        roi = tuple(float(v) for v in args.roi.split(","))
    rx1, ry1, rx2, ry2 = roi[0] * W, roi[1] * H, roi[2] * W, roi[3] * H

    writer = None
    if not args.no_video:
        writer = cv2.VideoWriter(str(Path("results/annotated_videos") / f"{name}.mp4"),
                                 cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))

    model = YOLO(args.model)
    out = []
    current_id = None
    prev_selected_id = None
    id_switches = 0
    all_ids = set()
    rejected_by_roi = 0

    for _ in tqdm(range(n_frames), desc=name):
        ok, frame = cap.read()
        if not ok:
            break
        res = model.track(frame, persist=True, conf=args.conf, tracker="bytetrack.yaml", verbose=False)[0]

        cands = []   # (id, box_area, kp17x3)
        vis = frame.copy() if writer is not None else None
        if res.boxes is not None and len(res.boxes) > 0 and res.keypoints is not None:
            ids = res.boxes.id.int().cpu().tolist() if res.boxes.id is not None else [-1] * len(res.boxes)
            xyxy = res.boxes.xyxy.cpu().numpy()
            kxy = res.keypoints.xy.cpu().numpy()
            kcf = res.keypoints.conf.cpu().numpy()
            for i, tid in enumerate(ids):
                all_ids.add(tid)
                x1, y1, x2, y2 = xyxy[i]
                foot = ((x1 + x2) / 2, y2)             # bottom-centre of the box = where the feet are
                kp = np.concatenate([kxy[i], kcf[i][:, None]], axis=1)
                inside = rx1 <= foot[0] <= rx2 and ry1 <= foot[1] <= ry2
                if inside:
                    cands.append((tid, (x2 - x1) * (y2 - y1), kp))
                else:
                    rejected_by_roi += 1
                    if vis is not None:
                        draw_skeleton(vis, kp, (150, 150, 150), 1)
                        cv2.putText(vis, f"id{tid} rejected", (int(x1), max(int(y1) - 5, 12)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150, 150, 150), 1)

        chosen = None
        if cands:
            same = [c for c in cands if c[0] == current_id]
            chosen = same[0] if same else max(cands, key=lambda c: c[1])   # stick to ID, else biggest
            current_id = chosen[0]

        if chosen is None:
            out.append(np.full((17, 3), np.nan))
        else:
            out.append(chosen[2])
            if prev_selected_id is not None and chosen[0] != prev_selected_id:
                id_switches += 1
            prev_selected_id = chosen[0]
            if vis is not None:
                draw_skeleton(vis, chosen[2], (0, 220, 0), 2)
                hx = int(chosen[2][5:7, 0].mean())
                hy = int(chosen[2][5:7, 1].mean()) - 20
                cv2.putText(vis, f"PLAYER id{chosen[0]}", (hx - 40, max(hy, 15)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 220, 0), 2)

        if writer is not None:
            cv2.rectangle(vis, (int(rx1), int(ry1)), (int(rx2), int(ry2)), (255, 150, 0), 2)
            writer.write(vis)

    cap.release()
    if writer is not None:
        writer.release()

    arr = np.stack(out)
    np.save(Path("keypoints") / f"{name}.npy", arr)
    (Path("keypoints") / f"{name}_fps.txt").write_text(str(fps))

    sel = int((~np.isnan(arr[:, 0, 0])).sum())
    stats = {
        "video": vp.name, "frames": len(arr), "fps": fps,
        "roi_fractions": [round(v, 3) for v in roi],
        "frames_with_selected_player": sel,
        "selection_rate_pct": round(100 * sel / max(len(arr), 1), 1),
        "id_switches_of_selected_player": id_switches,
        "distinct_track_ids_seen": len(all_ids),
        "detections_rejected_by_roi": rejected_by_roi,
    }
    Path("results").mkdir(exist_ok=True)
    (Path("results") / f"{name}_selection_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))
    print(f"Saved keypoints/{name}.npy and results/annotated_videos/{name}.mp4")


if __name__ == "__main__":
    main()
