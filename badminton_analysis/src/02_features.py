"""
Step 2: keypoints -> kinematic features.

Per clip:  fill missing frames -> smooth (Savitzky-Golay) -> normalise by torso length ->
           choose the racket arm (the wrist that moves fastest) -> compute 6 signals per frame:
             wrist_speed      (torso-lengths / s)   proxy for racket-head speed
             elbow_angle      (deg)                 shoulder-elbow-wrist angle
             elbow_ang_vel    (deg / s)             elbow extension velocity
             shoulder_angle   (deg)                 tilt of the shoulder line (2-D)
             shoulder_width   (torso-lengths)       shrinks when the shoulders rotate away from the camera
             wrist_height     (torso-lengths)       wrist height above the hip midpoint
         impact frame = peak wrist speed.

Usage:
    python src/02_features.py --demo keypoints/test_tracked.npy      # test on your own clip, makes a plot
    python src/02_features.py                                        # all dataset clips -> features/features.npz
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

L = 32  # sequence length after time-normalisation
SIGNALS = ["wrist_speed", "elbow_angle", "elbow_ang_vel", "shoulder_angle", "shoulder_width", "wrist_height"]


def interp_nan(a):
    idx = np.arange(len(a))
    ok = ~np.isnan(a)
    if ok.sum() < 2:
        return None
    return np.interp(idx, idx[ok], a[ok])


def angle_at(b, a, c):
    v1, v2 = a - b, c - b
    cos = (v1 * v2).sum(1) / (np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1) + 1e-9)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def clip_features(kp, fps, min_valid=0.6, conf_thr=0.2):
    """kp: (T,17,3). Returns dict or None if the clip is unusable."""
    T = len(kp)
    if T < 8 or not np.isfinite(fps) or fps <= 0:
        return None
    xy = kp[:, :, :2].astype(float).copy()
    xy[kp[:, :, 2] < conf_thr] = np.nan
    key = [5, 6, 7, 8, 9, 10, 11, 12]
    if (~np.isnan(xy[:, key, 0])).mean() < min_valid:
        return None
    for j in key:
        for c in (0, 1):
            f = interp_nan(xy[:, j, c])
            if f is None:
                return None
            xy[:, j, c] = f
    win = T if T % 2 == 1 else T - 1
    win = min(9, win)
    if win < 5:
        return None
    xy[:, key] = savgol_filter(xy[:, key], win, 2, axis=0)

    sh_mid = (xy[:, 5] + xy[:, 6]) / 2
    hip_mid = (xy[:, 11] + xy[:, 12]) / 2
    torso = np.linalg.norm(sh_mid - hip_mid, axis=1).mean()
    if torso < 5:
        return None

    best = None
    for s, e, w in [(5, 7, 9), (6, 8, 10)]:
        sp = np.linalg.norm(np.gradient(xy[:, w], axis=0), axis=1) * fps / torso
        if best is None or sp.max() > best[0].max():
            best = (sp, s, e, w)
    speed, s, e, w = best

    elbow = angle_at(xy[:, e], xy[:, s], xy[:, w])
    elbow_v = np.gradient(elbow) * fps
    d = xy[:, 6] - xy[:, 5]
    sh_ang = (np.degrees(np.arctan2(d[:, 1], d[:, 0])) + 90) % 180 - 90
    sh_w = np.abs(d[:, 0]) / torso
    w_h = -(xy[:, w, 1] - hip_mid[:, 1]) / torso
    sig = np.stack([speed, elbow, elbow_v, sh_ang, sh_w, w_h], axis=1)

    k = int(np.argmax(speed))
    t, tt = np.linspace(0, 1, T), np.linspace(0, 1, L)
    seq = np.stack([np.interp(tt, t, sig[:, i]) for i in range(sig.shape[1])], axis=1).astype(np.float32)

    summ = {}
    for i, n in enumerate(SIGNALS):
        summ[f"{n}_max"] = sig[:, i].max()
        summ[f"{n}_min"] = sig[:, i].min()
        summ[f"{n}_mean"] = sig[:, i].mean()
        summ[f"{n}_std"] = sig[:, i].std()
    summ["impact_time_frac"] = k / (T - 1)
    summ["duration_s"] = T / fps
    summ["wrist_height_at_impact"] = sig[k, 5]
    summ["elbow_angle_at_impact"] = sig[k, 1]
    summ["elbow_vel_at_impact"] = sig[k, 2]
    summ["shoulder_width_at_impact"] = sig[k, 4]
    return {"seq": seq, "summ": summ, "sig": sig, "impact": k, "fps": fps}


def demo(path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    p = Path(path)
    kp = np.load(p)
    fps = float((p.parent / f"{p.stem}_fps.txt").read_text())
    r = clip_features(kp, fps)
    if r is None:
        raise SystemExit("Clip unusable (too many missing frames).")
    t = np.arange(len(r["sig"])) / fps
    fig, ax = plt.subplots(len(SIGNALS), 1, figsize=(10, 10), sharex=True)
    for i, n in enumerate(SIGNALS):
        ax[i].plot(t, r["sig"][:, i])
        ax[i].axvline(r["impact"] / fps, color="r", ls="--", lw=0.8)
        ax[i].set_ylabel(n, fontsize=8)
    ax[-1].set_xlabel("time (s)")
    fig.suptitle(f"Kinematic signals: {p.stem}  (red = impact frame)")
    Path("results/plots").mkdir(parents=True, exist_ok=True)
    out = Path("results/plots") / f"{p.stem}_features.png"
    fig.savefig(out, dpi=120, bbox_inches="tight")
    print(f"Peak wrist speed: {r['summ']['wrist_speed_max']:.2f} torso/s, impact at {r['impact']/fps:.2f}s")
    print(f"Saved {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", default=None, help="a keypoints .npy file from 01_extract/01b_track")
    ap.add_argument("--csv", default="labels/dataset.csv")
    ap.add_argument("--kp-dir", default="keypoints/dataset")
    ap.add_argument("--out", default="features/features.npz")
    args = ap.parse_args()

    if args.demo:
        return demo(args.demo)

    df = pd.read_csv(args.csv)
    df = df[df.shot_type.notna() & (df.split != "skip")]
    seqs, sums, ys, splits, ids = [], [], [], [], []
    missing = bad = 0
    for _, row in df.iterrows():
        f = Path(args.kp_dir) / f"{row.clip_id}.npz"
        if not f.exists():
            missing += 1
            continue
        z = np.load(f)
        r = clip_features(z["kp"], float(z["fps"]))
        if r is None:
            bad += 1
            continue
        seqs.append(r["seq"])
        sums.append(r["summ"])
        ys.append(row.shot_type)
        splits.append(row.split)
        ids.append(row.clip_id)
    if not seqs:
        raise SystemExit("No usable clips. Run 01c_batch_pose.py first.")
    sdf = pd.DataFrame(sums)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, X_seq=np.stack(seqs), X_sum=sdf.values.astype(np.float32), y=np.array(ys, dtype=str),
             split=np.array(splits, dtype=str), clip_id=np.array(ids, dtype=str), sum_names=np.array(sdf.columns.tolist(), dtype=str),
             sig_names=np.array(SIGNALS))
    out_csv = Path(args.out).with_name("summary_features.csv")
    sdf.assign(clip_id=ids, shot_type=ys, split=splits).to_csv(out_csv, index=False)
    print(f"Usable clips: {len(seqs)}   not yet processed: {missing}   unusable: {bad}")
    print(pd.crosstab(pd.Series(ys, name="shot"), pd.Series(splits, name="split")).to_string())
    print(f"Saved {args.out} and {out_csv}")


if __name__ == "__main__":
    main()
