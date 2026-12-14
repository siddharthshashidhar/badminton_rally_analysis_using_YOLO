"""
Step 3: train and evaluate shot classifiers.

    python src/03_train.py                 # Random Forest + 1D-CNN
    python src/03_train.py --model rf      # only Random Forest (fast)

Outputs in results/classification/ :
    <model>_report.txt        precision / recall / F1 per class
    <model>_confusion.png     confusion matrix (counts + row-normalised colour)
    rf_importance.png         which features matter most
    summary.csv               accuracy and macro-F1 of each model  (put this table in your report)
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split

OUT = Path("results/classification")


def evaluate(name, y_true, y_pred, classes):
    OUT.mkdir(parents=True, exist_ok=True)
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average="macro", labels=classes, zero_division=0)
    rep = classification_report(y_true, y_pred, labels=classes, zero_division=0)
    (OUT / f"{name}_report.txt").write_text(rep)
    cm = confusion_matrix(y_true, y_pred, labels=classes)
    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(classes)), classes, rotation=45)
    ax.set_yticks(range(len(classes)), classes)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cmn[i, j] > 0.5 else "black")
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(f"{name}: accuracy {acc:.2f}, macro-F1 {f1:.2f}")
    fig.savefig(OUT / f"{name}_confusion.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"\n=== {name}: accuracy {acc:.3f}  macro-F1 {f1:.3f} ===\n{rep}")
    return {"model": name, "accuracy": round(acc, 4), "macro_f1": round(f1, 4)}


def run_rf(Xtr, ytr, Xte, yte, names, classes):
    import joblib
    rf = RandomForestClassifier(n_estimators=400, class_weight="balanced", random_state=0, n_jobs=-1)
    rf.fit(Xtr, ytr)
    res = evaluate("rf", yte, rf.predict(Xte), classes)
    imp = pd.Series(rf.feature_importances_, index=names).sort_values().tail(15)
    fig, ax = plt.subplots(figsize=(7, 5))
    imp.plot.barh(ax=ax)
    ax.set_title("Random Forest: top 15 features")
    fig.savefig(OUT / "rf_importance.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    Path("models").mkdir(exist_ok=True)
    joblib.dump(rf, "models/rf.joblib")
    return res


def run_cnn(Str, ytr, Ste, yte, classes, epochs=80):
    import torch
    import torch.nn as nn
    torch.manual_seed(0)
    c2i = {c: i for i, c in enumerate(classes)}
    ytr_i = np.array([c2i[c] for c in ytr])
    yte_i = np.array([c2i[c] for c in yte])
    mean, std = Str.mean((0, 1), keepdims=True), Str.std((0, 1), keepdims=True) + 1e-6
    Str, Ste = (Str - mean) / std, (Ste - mean) / std
    try:
        itr, iva = train_test_split(np.arange(len(Str)), test_size=0.15, stratify=ytr_i, random_state=0)
    except ValueError:
        itr, iva = train_test_split(np.arange(len(Str)), test_size=0.15, random_state=0)
    T = lambda a: torch.tensor(a, dtype=torch.float32).transpose(1, 2)   # (N,L,F) -> (N,F,L)
    Xa, Xv, Xt = T(Str[itr]), T(Str[iva]), T(Ste)
    ya, yv = torch.tensor(ytr_i[itr]), torch.tensor(ytr_i[iva])
    F, C = Str.shape[2], len(classes)
    net = nn.Sequential(
        nn.Conv1d(F, 32, 5, padding=2), nn.BatchNorm1d(32), nn.ReLU(),
        nn.Conv1d(32, 64, 5, padding=2), nn.BatchNorm1d(64), nn.ReLU(),
        nn.Conv1d(64, 64, 3, padding=1), nn.BatchNorm1d(64), nn.ReLU(),
        nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(64, C))
    w = torch.tensor(len(ya) / (C * np.maximum(np.bincount(ya.numpy(), minlength=C), 1)), dtype=torch.float32)
    lossf = nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    best, best_state = -1, None
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(Xa))
        for i in range(0, len(perm), 64):
            b = perm[i:i + 64]
            if len(b) < 2:
                continue
            xb = Xa[b] + 0.05 * torch.randn_like(Xa[b])          # small noise augmentation
            opt.zero_grad()
            lossf(net(xb), ya[b]).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            va = (net(Xv).argmax(1) == yv).float().mean().item()
        if va > best:
            best, best_state = va, {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    net.eval()
    with torch.no_grad():
        pred = net(Xt).argmax(1).numpy()
    Path("models").mkdir(exist_ok=True)
    torch.save({"state": best_state, "mean": mean, "std": std, "classes": classes}, "models/cnn.pt")
    print(f"CNN best validation accuracy: {best:.3f}")
    return evaluate("cnn", yte, np.array(classes)[pred], classes)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="features/features.npz")
    ap.add_argument("--model", choices=["rf", "cnn", "both"], default="both")
    args = ap.parse_args()

    z = np.load(args.features)
    y, split = z["y"], z["split"]
    classes = sorted(set(y.tolist()))
    tr, te = split == "train", split == "test"
    print(f"train clips: {tr.sum()}   test clips: {te.sum()}   classes: {classes}")
    results = []
    if args.model in ("rf", "both"):
        X = np.nan_to_num(z["X_sum"])
        results.append(run_rf(X[tr], y[tr], X[te], y[te], list(z["sum_names"]), classes))
    if args.model in ("cnn", "both"):
        try:
            results.append(run_cnn(z["X_seq"][tr], y[tr], z["X_seq"][te], y[te], classes))
        except ImportError:
            print("PyTorch not available: skipping the CNN.")
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(OUT / "summary.csv", index=False)
    print("\nSaved results to", OUT)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
