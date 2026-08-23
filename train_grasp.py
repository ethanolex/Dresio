"""Train the pen-grasp classifier from recorded CSV sessions."""
import csv
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.preprocessing import StandardScaler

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


def main():
    feature_names, rows = load_data()
    if not rows:
        print("No data found in", DATA_DIR)
        return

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
                                   random_state=42, n_jobs=-1)
    model.fit(scaler.transform(X), y)

    print("Train-set report (optimistic):")
    print(classification_report(y, model.predict(scaler.transform(X)), digits=3))

    unique_sessions = sorted(set(sessions))
    if len(unique_sessions) >= 2:
        accs = []
        for s in unique_sessions:
            tr, te = sessions != s, sessions == s
            sc = StandardScaler().fit(X[tr])
            clf = RandomForestClassifier(n_estimators=300, min_samples_leaf=2,
                                         random_state=42, n_jobs=-1)
            clf.fit(sc.transform(X[tr]), y[tr])
            accs.append(clf.score(sc.transform(X[te]), y[te]))
            print(f"  session {s}: held-out acc {accs[-1]:.3f} ({int(te.sum())} rows)")
        print(f"\nLeave-one-session-out accuracy: {np.mean(accs):.3f}\n")
    else:
        print("Only one session - LOSO skipped. Record multiple sessions!\n")

    joblib.dump({"model": model, "scaler": scaler,
                 "features": feature_names, "classes": sorted(counts)},
                MODEL_PATH)
    print("Saved model to", MODEL_PATH)


if __name__ == "__main__":
    main()