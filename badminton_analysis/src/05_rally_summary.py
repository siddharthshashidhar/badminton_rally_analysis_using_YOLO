"""
Step 5: rally analysis from a stroke log.

Input CSV columns:  rally_id, time_sec, shot_type      (one row per stroke, in any order)
    python src/05_rally_summary.py --make-example        # writes labels/rallies_example.csv
    python src/05_rally_summary.py --csv labels/rallies_example.csv

The stroke log can come from (a) dataset annotations (e.g. ShuttleSet22 rally files, converted to these
three columns) or (b) your classifier's predictions on a match video.

Outputs: results/rally_summary.csv, results/plots/rally_stats.png, results/plots/transition_matrix.png
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def make_example(path):
    rng = np.random.default_rng(0)
    shots = ["serve", "lift", "clear", "drop", "net", "smash", "drive"]
    rows = []
    for r in range(1, 21):
        t, n = 0.0, int(rng.integers(3, 14))
        for i in range(n):
            s = "serve" if i == 0 else str(rng.choice(shots[1:]))
            rows.append((r, round(t, 2), s))
            t += float(rng.uniform(0.7, 1.6))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=["rally_id", "time_sec", "shot_type"]).to_csv(path, index=False)
    print("Wrote", path, "(SYNTHETIC data, for testing the script only)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="labels/rallies_example.csv")
    ap.add_argument("--make-example", action="store_true")
    args = ap.parse_args()
    if args.make_example:
        return make_example(args.csv)

    df = pd.read_csv(args.csv).sort_values(["rally_id", "time_sec"])
    rows, trans = [], {}
    for rid, g in df.groupby("rally_id"):
        shots, times = g.shot_type.tolist(), g.time_sec.to_numpy()
        n = len(g)
        dur = float(times[-1] - times[0]) if n > 1 else 0.0
        rows.append({"rally_id": rid, "n_strokes": n, "duration_s": round(dur, 2),
                     "tempo_strokes_per_s": round((n - 1) / dur, 2) if dur > 0 else np.nan,
                     "mean_gap_s": round(float(np.diff(times).mean()), 2) if n > 1 else np.nan,
                     "sequence": " > ".join(shots)})
        for a, b in zip(shots[:-1], shots[1:]):
            trans[(a, b)] = trans.get((a, b), 0) + 1
    out = pd.DataFrame(rows)
    Path("results/plots").mkdir(parents=True, exist_ok=True)
    out.to_csv("results/rally_summary.csv", index=False)

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].hist(out.n_strokes, bins=range(1, int(out.n_strokes.max()) + 2), edgecolor="k")
    ax[0].set_xlabel("strokes per rally")
    ax[0].set_ylabel("rallies")
    ax[1].hist(out.tempo_strokes_per_s.dropna(), bins=10, edgecolor="k")
    ax[1].set_xlabel("tempo (strokes / s)")
    fig.savefig("results/plots/rally_stats.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

    labels = sorted({s for pair in trans for s in pair})
    if labels:
        M = np.zeros((len(labels), len(labels)))
        for (a, b), c in trans.items():
            M[labels.index(a), labels.index(b)] = c
        Mn = M / np.maximum(M.sum(1, keepdims=True), 1)
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.imshow(Mn, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(len(labels)), labels, rotation=45)
        ax.set_yticks(range(len(labels)), labels)
        for i in range(len(labels)):
            for j in range(len(labels)):
                ax.text(j, i, int(M[i, j]), ha="center", va="center", color="white" if Mn[i, j] > 0.5 else "black")
        ax.set_xlabel("next shot")
        ax.set_ylabel("current shot")
        ax.set_title("Shot transition matrix (counts; colour = row %)")
        fig.savefig("results/plots/transition_matrix.png", dpi=130, bbox_inches="tight")
        plt.close(fig)

    if not labels:
        print("Note: no rally has 2 or more strokes, so no transition matrix was drawn.")
    print(out.drop(columns="sequence").describe().round(2).to_string())
    print("\nExample rally:", out.sequence.iloc[0])
    print("Saved results/rally_summary.csv and two plots in results/plots/")


if __name__ == "__main__":
    main()
