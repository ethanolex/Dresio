"""Export a compact, browser-friendly grasp model as grasp_model.json.

Includes everything the web app needs:
  - compact RandomForest trees (bounded depth -> small JSON)
  - scaler mean/scale
  - per-class typical feature ranges + feature importances (explanations)
  - human-readable feature labels (shared with the local app via grasp_features)
"""
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

try:
    from grasp_features import feature_label
except Exception:
    feature_label = lambda n: n

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "grasp_data"
OUT_PATH = BASE_DIR / "grasp_model.json"
META = {"session_id", "timestamp", "label"}

# Compact forest: keeps the JSON small enough for the browser (~1-3 MB)
N_ESTIMATORS = 150
MAX_DEPTH = 8
MIN_SAMPLES_LEAF = 5

# Balance: cap rows per (class, session) so long sessions don't dominate
MAX_PER_CLASS_SESSION = 800


def load_data():
    rows, feature_names = [], None
    for path in sorted(DATA_DIR.glob("*.csv")):
        with open(path, newline="") as f:
            reader = csv.DictReader(f)
            if not reader.fieldnames:
                continue
            if feature_names is None:
                feature_names = [c for c in reader.fieldnames if c not in META]
            for r in reader:
                try:
                    x = [float(r[c]) for c in feature_names]
                    if not all(np.isfinite(x)):
                        continue
                except (KeyError, TypeError, ValueError):
                    continue
                rows.append((r["session_id"], r["label"], x))
    return feature_names, rows


def thin_rows(rows):
    by = defaultdict(list)
    for r in rows:
        by[(r[1], r[0])].append(r)          # group by (label, session)
    rng = random.Random(42)
    out = []
    for group in by.values():
        if len(group) > MAX_PER_CLASS_SESSION:
            group = rng.sample(group, MAX_PER_CLASS_SESSION)
        out.extend(group)
    return out


def main():
    feature_names, rows = load_data()
    if not rows:
        print("No data in", DATA_DIR)
        return
    rows = thin_rows(rows)

    sessions = np.array([r[0] for r in rows])
    y = np.array([r[1] for r in rows])
    X = np.array([r[2] for r in rows], float)

    print("Samples per class (after thinning):")
    for cls, n in sorted(Counter(y).items()):
        print(f"  {cls}: {n}")

    scaler = StandardScaler().fit(X)
    model = RandomForestClassifier(
        n_estimators=N_ESTIMATORS, max_depth=MAX_DEPTH,
        min_samples_leaf=MIN_SAMPLES_LEAF, random_state=42, n_jobs=-1,
        class_weight="balanced_subsample")
    model.fit(scaler.transform(X), y)
    print("Train acc:", model.score(scaler.transform(X), y))

    for s in sorted(set(sessions)):
        te, tr = sessions == s, sessions != s
        sc = StandardScaler().fit(X[tr])
        clf = RandomForestClassifier(
            n_estimators=N_ESTIMATORS, max_depth=MAX_DEPTH,
            min_samples_leaf=MIN_SAMPLES_LEAF, random_state=42, n_jobs=-1,
            class_weight="balanced_subsample")
        clf.fit(sc.transform(X[tr]), y[tr])
        print(f"  LOSO {s}: {clf.score(sc.transform(X[te]), y[te]):.3f}")

    # Per-class typical feature ranges (10-50-90 percentiles) for explanations
    class_ranges = {}
    for cls in model.classes_:
        Xc = X[y == cls]
        class_ranges[str(cls)] = {
            name: [round(float(np.percentile(Xc[:, i], 10)), 4),
                   round(float(np.percentile(Xc[:, i], 50)), 4),
                   round(float(np.percentile(Xc[:, i], 90)), 4)]
            for i, name in enumerate(feature_names)
        }
    importances = {n: float(v) for n, v in
                   zip(feature_names, model.feature_importances_)}

    trees = []
    for est in model.estimators_:
        t = est.tree_
        trees.append({
            "f": t.feature.astype(int).tolist(),
            "t": [round(float(v), 6) for v in t.threshold],
            "l": t.children_left.astype(int).tolist(),
            "r": t.children_right.astype(int).tolist(),
            "v": [int(np.argmax(v)) for v in t.value],
        })

    out = {
        "classes": [str(c) for c in model.classes_],
        "features": feature_names,
        "mean": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
        "trees": trees,
        "class_ranges": class_ranges,
        "feature_importances": importances,
        "feature_labels": {n: feature_label(n) for n in feature_names},
    }
    OUT_PATH.write_text(json.dumps(out))
    print(f"Saved {OUT_PATH} ({OUT_PATH.stat().st_size / 1e6:.1f} MB), "
          f"classes={out['classes']}")


if __name__ == "__main__":
    main()