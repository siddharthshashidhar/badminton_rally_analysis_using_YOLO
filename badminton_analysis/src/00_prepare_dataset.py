"""
Step 0: scan the downloaded dataset, find each clip's label, map it to YOUR shot classes,
and create a train/test split.

Usage (from badminton_analysis folder):
    python src/00_prepare_dataset.py --root data/VideoBadminton
Optional:
    --group-regex "player(\\d+)"   split by player/session so the same player is never in train AND test

Output: labels/dataset.csv  (clip_id, path, raw_label, shot_type, split)

The label is read from the folder name or the file name (e.g. .../Smash/clip_001.mp4).
If it prints "no labels found", read the dataset's README and tell me how the labels are stored.
"""
import argparse
import re
from pathlib import Path

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split

VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".mpg"}

# The 18 VideoBadminton classes, lower-case letters only
KNOWN = ["shortserve", "crosscourtflight", "lift", "tapsmash", "block", "dropshot", "pushshot",
         "transitionalslice", "cut", "rushshot", "defensiveclear", "defensivedrive", "clear",
         "longserve", "smash", "flatshot", "rearcourtflatdrive", "shortflatshot"]

# raw class -> YOUR class.  Anything not listed is skipped.
# EDIT THIS after reading the dataset README (definitions of each stroke).
MAPPING = {
    "smash": "smash", "tapsmash": "smash",
    "clear": "clear", "defensiveclear": "clear",
    "dropshot": "drop",
    "defensivedrive": "drive", "rearcourtflatdrive": "drive", "flatshot": "drive", "shortflatshot": "drive",
    "lift": "lift",
    # No clear "net shot" class here. If the README says PushShot / RushShot / Block are net-area shots,
    # add e.g.  "pushshot": "net",  and they become a 6th class.
}


def norm(s):
    return re.sub(r"[^a-z]", "", s.lower())


def find_label(path, root):
    parts = list(path.relative_to(root).parts[:-1])[::-1] + [path.stem]   # nearest folder first, then file name
    for part in parts:
        n = norm(part)
        if n in KNOWN:
            return n
    n = norm(path.stem)
    for k in sorted(KNOWN, key=len, reverse=True):
        if n.startswith(k):
            return k
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="folder where you unzipped the dataset")
    ap.add_argument("--out", default="labels/dataset.csv")
    ap.add_argument("--test-size", type=float, default=0.2)
    ap.add_argument("--group-regex", default=None, help="regex with ONE group that extracts player/session id from the path")
    args = ap.parse_args()

    root = Path(args.root)
    videos = sorted(p for p in root.rglob("*") if p.suffix.lower() in VIDEO_EXT)
    if not videos:
        raise SystemExit(f"No video files found under {root}. Check the path / unzip the dataset first.")

    rows = []
    for p in videos:
        raw = find_label(p, root)
        rel = p.relative_to(root).with_suffix("")
        rows.append({"clip_id": "__".join(rel.parts), "path": str(p), "raw_label": raw,
                     "shot_type": MAPPING.get(raw) if raw else None})
    df = pd.DataFrame(rows)

    if df.raw_label.isna().all():
        print("No labels found in folder or file names. First 10 files found:")
        for p in videos[:10]:
            print("  ", p.relative_to(root))
        raise SystemExit("Tell me how labels are stored (see the dataset README) and I will adapt the script.")

    use = df.shot_type.notna()
    df["split"] = "skip"
    sub = df[use]
    if args.group_regex:
        g = sub.path.map(lambda s: (re.search(args.group_regex, s) or [None, "NA"])[1])
        tr, te = next(GroupShuffleSplit(n_splits=1, test_size=args.test_size, random_state=0).split(sub, groups=g))
        df.loc[sub.index[tr], "split"] = "train"
        df.loc[sub.index[te], "split"] = "test"
    else:
        try:
            tr, te = train_test_split(sub.index, test_size=args.test_size, random_state=0, stratify=sub.shot_type)
        except ValueError:
            tr, te = train_test_split(sub.index, test_size=args.test_size, random_state=0)
        df.loc[tr, "split"] = "train"
        df.loc[te, "split"] = "test"
        print("WARNING: random split. If clips from the same player/session are in both train and test, "
              "accuracy will be inflated. Use --group-regex if the path contains a player id.")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"\nFound {len(df)} clips. Raw label counts:")
    print(df.raw_label.fillna("UNKNOWN").value_counts().to_string())
    print("\nYour classes (train/test):")
    print(pd.crosstab(df[use].shot_type, df[use].split).to_string())
    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
