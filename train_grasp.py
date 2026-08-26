"""Train the pen-grasp classifier from recorded CSV sessions."""
import csv
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.preprocessing import StandardScaler

from grasp_features import feature_label

import random
from collections import Counter, defaultdict   # defaultdict added

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "grasp_data"
MODEL_PATH = BASE_DIR / "grasp_model.joblib"
META = {"session_id", "timestamp", "label"}


def load_data():
    rows = []
    feature_names = None
    for path in sorted(DATA_DIR.glob("*.csv")):
        with open(path, newline="") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames is None:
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

MAX_PER_CLASS_SESSION = 800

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
        print("No data found in", DATA_DIR)
        return
    rows = thin_rows(rows)

    sessions = np.array([r[0] for r in rows])
    y = np.array([r[1] for r in rows])
    X = np.array([r[2] for r in rows], dtype=float)

    counts = Counter(y)
    print("Samples per class:")
    for cls, n in sorted(counts.items()):
        flag = "" if n >= 300 else "   (< 300: record more)"
        print(f"  {cls}: {n}{flag}")
    print(f"Total: {len(rows)} rows, {len(feature_names)} features, "
          f"{len(set(sessions))} sessions\n")

    scaler = StandardScaler().fit(X)
    model = RandomForestClassifier(n_estimators=300, min_samples_leaf=2,
                                   random_state=42, n_jobs=-1,
                                   class_weight="balanced_subsample")
    model.fit(scaler.transform(X), y)

    print("Train-set report (optimistic):")
    print(classification_report(y, model.predict(scaler.transform(X)), digits=3))

    # ---- Explainability: per-class typical ranges + feature importance ----
    # For each class, the 10th-90th percentile of each raw (unscaled) feature
    # across its recorded samples. At inference this lets the app say *why*
    # a pose was classified a certain way ("thumb base angle 142 deg, within
    # the 120-150 deg typical range for this grasp") instead of just a label.
    class_ranges = {}
    for cls in sorted(counts):
        mask = y == cls
        cls_ranges = {}
        for i, feat in enumerate(feature_names):
            lo, mid, hi = np.percentile(X[mask, i], [10, 50, 90])
            cls_ranges[feat] = (float(lo), float(mid), float(hi))
        class_ranges[cls] = cls_ranges

    importances = dict(zip(feature_names, model.feature_importances_.tolist()))
    print("Feature importance (what the model relies on most):")
    for feat, imp in sorted(importances.items(), key=lambda kv: -kv[1])[:8]:
        print(f"  {feature_label(feat):35s} {imp:.3f}")
    print()

    unique_sessions = sorted(set(sessions))
    if len(unique_sessions) >= 2:
        accs = []
        for s in unique_sessions:
            tr, te = sessions != s, sessions == s
            sc = StandardScaler().fit(X[tr])
            clf = RandomForestClassifier(n_estimators=300, min_samples_leaf=2,
                                        random_state=42, n_jobs=-1,
                                        class_weight="balanced_subsample")
            clf.fit(sc.transform(X[tr]), y[tr])
            accs.append(clf.score(sc.transform(X[te]), y[te]))
            print(f"  session {s}: held-out acc {accs[-1]:.3f} ({int(te.sum())} rows)")
        print(f"\nLeave-one-session-out accuracy: {np.mean(accs):.3f}\n")
    else:
        print("Only one session - LOSO skipped. Record multiple sessions!\n")

    joblib.dump({"model": model, "scaler": scaler,
                 "features": feature_names, "classes": sorted(counts),
                 "class_ranges": class_ranges,
                 "feature_importances": importances},
                MODEL_PATH)
    print("Saved model to", MODEL_PATH)


if __name__ == "__main__":
    main()