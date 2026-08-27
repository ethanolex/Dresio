import cv2
import mediapipe as mp
import time
import math
import statistics
import csv as csv_lib
from collections import deque, Counter
from pathlib import Path

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from grasp_features import feature_label, feature_unit

latest_result = None

# ---------------------------------------------------------------------------
# WHAT TO MEASURE (lengths)
# ---------------------------------------------------------------------------
MEASURE_ITEMS = [
    ("THUMB LEN",  [(1, 2), (2, 3), (3, 4)]),
    ("INDEX LEN",  [(5, 6), (6, 7), (7, 8)]),
    ("MIDDLE LEN", [(9, 10), (10, 11), (11, 12)]),
    ("GRIP GAP",   [(4, 8)]),
]

EXTRA_VARS = {
    "var1": (0, 4), "var2": (0, 8), "var3": (0, 16), "var4": (0, 20),
    "var5": (7, 11), "var6": (11, 15), "var7": (15, 19),
}
var1 = var2 = var3 = var4 = var5 = var6 = var7 = None

MEASURE_ITEMS += [(name, [(i, j)]) for name, (i, j) in EXTRA_VARS.items()]

# ---------------------------------------------------------------------------
# WHAT TO MEASURE (angles)
# ---------------------------------------------------------------------------
ANGLE_ITEMS = [
    ("THUMB MCP",  (1, 2, 3)),
    ("THUMB IP",   (2, 3, 4)),
    ("INDEX MCP",  (0, 5, 6)),
    ("INDEX PIP",  (5, 6, 7)),
    ("INDEX DIP",  (6, 7, 8)),
    ("MIDDLE PIP", (9, 10, 11)),
    ("RING PIP",   (13, 14, 15)),
    ("PINKY PIP",  (17, 18, 19)),
]

DRAW_EXTRA_ON_SCREEN = True
DRAW_ANGLES_ON_SCREEN = True

# ---------------------------------------------------------------------------
# GRASP CLASSIFICATION: classes, recording, model
# ---------------------------------------------------------------------------
GRASP_CLASSES = {
    ord('1'): "dynamic_tripod",
    ord('2'): "lateral_quadrupod",
    ord('3'): "transpalmar",
    ord('4'): "digital",
    ord('5'): "alternate_digital",
    ord('6'): "cross_thumb",
    ord('7'): "dynamic_quadrupod",
    ord('8'): "interdigital_brace",
    ord('9'): "lateral_tripod",
    ord('a'): "static_quadrupod",
    ord('b'): "static_tripod",
    ord('c'): "thumb_tuck",
    ord('d'): "thumb_wrap",
    ord('0'): "no_pen",
}

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "grasp_data"
MODEL_PATH = BASE_DIR / "grasp_model.joblib"

# Feature vector = smoothed angles + size-normalized var distances
FEATURE_NAMES = ([f"ang_{n.replace(' ', '_')}" for n, _ in ANGLE_ITEMS] +
                 [f"ratio_{n}" for n in EXTRA_VARS])

# Relaxed gates used ONLY while recording (ML needs consistency, not metrology)
REC_MAX_CV = 0.10
REC_MAX_ANGLE_STD_DEG = 6.0
REC_MIN_ANGLE_OBSERVABILITY = 0.0

LOG_INTERVAL = 0.1          # record at 10 Hz
RECORD_SETTLE_SEC = 0.6     # ignore frames just after toggling recording on,
                            # so the hand-closing transition doesn't get logged
                            # under the target label

LOG_INTERVAL = 0.1
RECORD_SETTLE_SEC = 0.6
MAX_ROWS_PER_SESSION_PER_CLASS = 500   # <- add
session_counts = Counter()              # <- add

recording_label = None
recording_start_time = 0.0
last_log_time = 0.0
csv_writer = None
session_id = ""

model_bundle = None
inference_on = False
vote_history = deque()      # (time, prediction) for 1 s majority vote
last_vec = None              # most recent hand-1 feature vector (for explanations)
EXPLAIN_TOP_N = 4            # how many reasons to show per classification


def explain_prediction(pred_class, vec):
    """Turn the model's per-class typical feature ranges into plain-English
    reasons for a prediction, ranked by what the model actually relies on."""
    if model_bundle is None or vec is None:
        return []
    ranges = model_bundle.get("class_ranges", {}).get(pred_class)
    importances = model_bundle.get("feature_importances")
    features = model_bundle.get("features", FEATURE_NAMES)
    if not ranges or not importances:
        return ["(retrain the model to enable explanations)"]

    ranked = sorted(features, key=lambda f: -importances.get(f, 0.0))[:EXPLAIN_TOP_N]
    lines = []
    for feat in ranked:
        idx = features.index(feat)
        val = vec[idx]
        lo, mid, hi = ranges.get(feat, (val, val, val))
        unit = feature_unit(feat)
        label = feature_label(feat)
        if lo <= val <= hi:
            lines.append(f"{label}: {val:.0f}{unit} - typical for this grasp ({lo:.0f}-{hi:.0f}{unit})")
        else:
            lines.append(f"{label}: {val:.0f}{unit} - unusual for this grasp (usually {lo:.0f}-{hi:.0f}{unit})")
    return lines

# Lenient capture: collect data as long as most features are visible rather than
# demanding all 15/15 (therapeutic use favors "detects something" over precision;
# false-detection rate gets tightened later once enough training data exists).
MIN_VISIBLE_FEATURES = 8
last_known_vals = {}        # feature name -> last observed value (imputes gaps)

# ---------------------------------------------------------------------------
# RIGID-BONE MODEL
# ---------------------------------------------------------------------------
FINGER_CHAINS = [
    [0, 1, 2, 3, 4], [0, 5, 6, 7, 8], [0, 9, 10, 11, 12],
    [0, 13, 14, 15, 16], [0, 17, 18, 19, 20],
]
RIGID_EDGES = set()
for _chain in FINGER_CHAINS:
    for _a, _b in zip(_chain, _chain[1:]):
        RIGID_EDGES.add((_a, _b))
RIGID_EDGES |= {(5, 9), (9, 13), (13, 17)}

CALIBRATION_SECONDS = 6
CALIBRATION_SEGMENTS = [(9, 10), (10, 11), (11, 12)]
KNOWN_LENGTH_CM = 9.5
MAX_DEVIATION = 0.25

SMOOTHING_WINDOW = 15
MIN_VISIBILITY = 0.5

PRINT_INTERVAL = 1.0
last_print_time = 0.0
measure_history = {}

calibrating = False
calib_start = 0.0
calib_buffers = {}
calibrated_cm = {}
live_scale = 1.0
is_calibrated = False


def tracking_callback(result, output_image, timestamp_ms):
    global latest_result
    latest_result = result


def dist3d(a, b):
    return math.sqrt((a.x - b.x) ** 2 + (a.y - b.y) ** 2 + (a.z - b.z) ** 2)


def segments_length(world_landmarks, segments):
    return sum(dist3d(world_landmarks[i], world_landmarks[j]) for i, j in segments)


def angle_deg(wl, a, b, c):
    v1 = (wl[a].x - wl[b].x, wl[a].y - wl[b].y, wl[a].z - wl[b].z)
    v2 = (wl[c].x - wl[b].x, wl[c].y - wl[b].y, wl[c].z - wl[b].z)
    n1 = math.sqrt(v1[0]**2 + v1[1]**2 + v1[2]**2)
    n2 = math.sqrt(v2[0]**2 + v2[1]**2 + v2[2]**2)
    if n1 < 1e-9 or n2 < 1e-9:
        return None
    cosang = (v1[0]*v2[0] + v1[1]*v2[1] + v1[2]*v2[2]) / (n1 * n2)
    return math.degrees(math.acos(max(-1.0, min(1.0, cosang))))


def angle_observability(wl, a, b, c):
    v1 = (wl[a].x - wl[b].x, wl[a].y - wl[b].y, wl[a].z - wl[b].z)
    v2 = (wl[c].x - wl[b].x, wl[c].y - wl[b].y, wl[c].z - wl[b].z)
    cx = v1[1]*v2[2] - v1[2]*v2[1]
    cy = v1[2]*v2[0] - v1[0]*v2[2]
    cz = v1[0]*v2[1] - v1[1]*v2[0]
    ln = math.sqrt(cx*cx + cy*cy + cz*cz)
    if ln < 1e-6:
        return 1.0
    return abs(cz) / ln


def visibility_ok(hand_landmarks, segments):
    idxs = {i for i, _ in segments} | {j for _, j in segments}
    vis = []
    for i in idxs:
        v = getattr(hand_landmarks[i], "visibility", None)
        vis.append(1.0 if v is None else v)
    return (sum(vis) / len(vis)) >= MIN_VISIBILITY


def start_calibration():
    global calibrating, calib_start, calib_buffers
    calib_buffers = {edge: deque() for edge in RIGID_EDGES}
    calib_start = time.time()
    calibrating = True
    print("Calibration: show ONE hand, hold still, palm to camera...")


def finalize_calibration():
    global calibrating, is_calibrated, live_scale, calibrated_cm
    cal_med = {}
    for edge, buf in calib_buffers.items():
        if len(buf) >= 10:
            cal_med[edge] = statistics.median(buf)
    calibrating = False
    if not cal_med:
        print("Calibration failed - no hand samples collected.")
        return
    ref_m = sum(cal_med.get(s, 0.0) for s in CALIBRATION_SEGMENTS)
    if ref_m > 1e-6:
        live_scale = KNOWN_LENGTH_CM / (ref_m * 100.0)
    calibrated_cm.clear()
    for e, m in cal_med.items():
        calibrated_cm[e] = m * 100.0 * live_scale
    is_calibrated = True
    print(f"Calibration complete: {len(calibrated_cm)} bone lengths locked.")


def draw_landmarks(img, detection_result):
    global last_print_time, last_log_time, last_vec

    if not detection_result or not detection_result.hand_landmarks:
        return

    h, w, _ = img.shape
    now = time.time()
    should_print = (now - last_print_time) >= PRINT_INTERVAL
    print_lines = []

    frame_vals = {}   # feature name -> value (hand 1 only)
    frame_ok = True   # all features stable/healthy this frame

    # Use the same lenient gates for live inference as for recording: a tight
    # grasp occludes/jitters landmarks just as much live as it did when the
    # training data was captured, so a stricter inference-only gate mostly
    # just means "detect nothing" during the exact pose we care about.
    eff_max_cv = REC_MAX_CV
    eff_angle_std = REC_MAX_ANGLE_STD_DEG
    eff_obs = REC_MIN_ANGLE_OBSERVABILITY
    ok_count = 0

    for hand_idx, (hand_landmarks, world_landmarks) in enumerate(
        zip(detection_result.hand_landmarks, detection_result.hand_world_landmarks),
        start=1,
    ):
        for lm in hand_landmarks:
            cv2.circle(img, (int(lm.x * w), int(lm.y * h)), 5, (0, 255, 0), cv2.FILLED)

        connections = [
            (0, 1), (1, 2), (2, 3), (3, 4),
            (0, 5), (5, 6), (6, 7), (7, 8),
            (5, 9), (9, 10), (10, 11), (11, 12),
            (9, 13), (13, 14), (14, 15), (15, 16),
            (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)
        ]
        for s, e in connections:
            p1, p2 = hand_landmarks[s], hand_landmarks[e]
            cv2.line(img, (int(p1.x * w), int(p1.y * h)),
                     (int(p2.x * w), int(p2.y * h)), (255, 0, 0), 2)

        handedness = detection_result.handedness[hand_idx - 1][0].category_name
        ref_cm = segments_length(world_landmarks, CALIBRATION_SEGMENTS) * 100.0 * live_scale

        if calibrating and hand_idx == 1:
            for (i, j) in RIGID_EDGES:
                calib_buffers[(i, j)].append(
                    dist3d(world_landmarks[i], world_landmarks[j]))

        # ---- Lengths ----
        for name, segments in MEASURE_ITEMS:
            if not visibility_ok(hand_landmarks, segments):
                if hand_idx == 1 and name in EXTRA_VARS:
                    frame_ok = False
                if should_print:
                    print_lines.append(f"{handedness} | {name}: occluded")
                continue

            raw_cm = segments_length(world_landmarks, segments) * 100.0 * live_scale
            rigid = is_calibrated and all(s in calibrated_cm for s in segments)

            if rigid:
                value = sum(calibrated_cm[s] for s in segments)
                dev = abs(raw_cm - value) / value if value > 0 else 1.0
                stable = dev <= MAX_DEVIATION
                tag = "verified" if stable else f"track bad ({dev:.0%} dev)"
            else:
                key = (handedness, name)
                hist = measure_history.setdefault(key, deque(maxlen=SMOOTHING_WINDOW))
                hist.append(raw_cm)
                value = statistics.median(hist)
                stable = False
                if value > 0 and len(hist) >= 5:
                    stable = (statistics.stdev(hist) / value) <= eff_max_cv
                tag = "stable" if stable else "stabilizing"

            if hand_idx == 1 and stable and name in EXTRA_VARS:
                globals()[name] = value

            if hand_idx == 1 and name in EXTRA_VARS:
                if ref_cm > 1e-6:
                    frame_vals[f"ratio_{name}"] = value / ref_cm
                frame_ok = frame_ok and stable
                if stable:
                    ok_count += 1

            if DRAW_EXTRA_ON_SCREEN or name not in EXTRA_VARS:
                color = (0, 255, 0) if stable else (0, 165, 255)
                for s, e in segments:
                    p1, p2 = hand_landmarks[s], hand_landmarks[e]
                    cv2.line(img, (int(p1.x * w), int(p1.y * h)),
                             (int(p2.x * w), int(p2.y * h)), color, 2)
                tip = hand_landmarks[segments[-1][1]]
                label = f"{name}: {value:.1f} cm" + ("" if stable else " *")
                cv2.putText(img, label, (int(tip.x * w) + 10, int(tip.y * h) - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)

            if should_print:
                print_lines.append(f"{handedness} | {name}: {value:.2f} cm [{tag}]")

        # ---- Angles ----
        for name, (a, b, c) in ANGLE_ITEMS:
            fname = f"ang_{name.replace(' ', '_')}"
            if not visibility_ok(hand_landmarks, [(a, b), (b, c)]):
                if hand_idx == 1:
                    frame_ok = False
                if should_print:
                    print_lines.append(f"{handedness} | {name}: occluded")
                continue

            obs = angle_observability(world_landmarks, a, b, c)
            if obs < eff_obs:
                if hand_idx == 1:
                    frame_ok = False
                if should_print:
                    print_lines.append(f"{handedness} | {name}: poor view")
                continue

            healthy = True
            for e in ((a, b), (b, c)):
                if e in calibrated_cm:
                    live_e = dist3d(world_landmarks[e[0]],
                                    world_landmarks[e[1]]) * 100.0 * live_scale
                    if abs(live_e - calibrated_cm[e]) / calibrated_cm[e] > MAX_DEVIATION:
                        healthy = False

            raw = angle_deg(world_landmarks, a, b, c)
            if raw is None:
                if hand_idx == 1:
                    frame_ok = False
                continue

            key = (handedness, name)
            hist = measure_history.setdefault(key, deque(maxlen=SMOOTHING_WINDOW))
            if healthy:
                hist.append(raw)

            if not hist:
                if hand_idx == 1:
                    frame_ok = False
                continue

            med = statistics.median(hist)
            stable = healthy and len(hist) >= 5 and \
                statistics.stdev(hist) <= eff_angle_std

            if hand_idx == 1:
                frame_vals[fname] = med
                frame_ok = frame_ok and stable
                if stable:
                    ok_count += 1

            if DRAW_ANGLES_ON_SCREEN:
                color = (255, 0, 255) if stable else (0, 165, 255)
                pa, pb, pc = hand_landmarks[a], hand_landmarks[b], hand_landmarks[c]
                pta = (int(pa.x * w), int(pa.y * h))
                ptb = (int(pb.x * w), int(pb.y * h))
                ptc = (int(pc.x * w), int(pc.y * h))
                cv2.line(img, pta, ptb, color, 2)
                cv2.line(img, ptb, ptc, color, 2)
                label = f"{name}: {med:.0f} deg" + ("" if stable else " *")
                cv2.putText(img, label, (ptb[0] + 10, ptb[1] + 15),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2, cv2.LINE_AA)

            if should_print:
                if not healthy:
                    tag = "tracking"
                elif stable:
                    tag = "stable"
                else:
                    tag = "stabilizing"
                print_lines.append(f"{handedness} | {name}: {med:.1f} deg [{tag}]")

        # ---- Hand 1: recording + inference from gated features ----
        if hand_idx == 1 and ok_count >= MIN_VISIBLE_FEATURES:
            for n, v in frame_vals.items():
                last_known_vals[n] = (now, v)          # store timestamp too
            vec = []
            for n in FEATURE_NAMES:
                if n in frame_vals:
                    vec.append(frame_vals[n])
                else:
                    cached = last_known_vals.get(n)
                    if cached is None or now - cached[0] > 1.5:
                        vec = None                     # never seen / too stale
                        break
                    vec.append(cached[1])
            if vec is not None:
                last_vec = vec
                if recording_label and csv_writer is not None and \
                        now - recording_start_time >= RECORD_SETTLE_SEC and \
                        now - last_log_time >= LOG_INTERVAL and \
                        session_counts[recording_label] < MAX_ROWS_PER_SESSION_PER_CLASS:   # <- added condition
                    last_log_time = now
                    session_counts[recording_label] += 1                                    # <- added line
                    csv_writer.writerow(
                        [session_id, f"{now:.3f}", recording_label] +
                        [f"{v:.4f}" for v in vec])
                    csv_writer_file.flush()

                if model_bundle is not None and inference_on:
                    pred = model_bundle["model"].predict(
                        model_bundle["scaler"].transform([vec]))[0]
                    vote_history.append((now, pred))

    # ---- Calibration timing + HUD ----
    if calibrating:
        if now - calib_start >= CALIBRATION_SECONDS:
            finalize_calibration()
        else:
            remaining = CALIBRATION_SECONDS - (now - calib_start)
            cv2.putText(img, f"CALIBRATING - hold still ({remaining:.0f}s)",
                        (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    elif not is_calibrated:
        cv2.putText(img, "Press 'c' to calibrate", (20, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

    while vote_history and now - vote_history[0][0] > 1.0:
        vote_history.popleft()
    grasp_vote = Counter(v for _, v in vote_history).most_common(1)[0][0] \
        if vote_history else None

    explain_lines = []
    if grasp_vote is not None and inference_on:
        cv2.putText(img, f"GRASP: {grasp_vote}", (20, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        explain_lines = explain_prediction(grasp_vote, last_vec)
        for i, line in enumerate(explain_lines):
            cv2.putText(img, line, (20, 90 + i * 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 255, 200), 1, cv2.LINE_AA)

    if recording_label:
        cv2.putText(img, f"RECORDING: {recording_label} (same key stops)",
                    (20, h - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        cv2.putText(img, f"stable features: {ok_count}/{len(FEATURE_NAMES)}",
                    (20, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        cv2.putText(img, f"rows this session: {session_counts[recording_label]}",
                    (20, h - 70), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

    if should_print:
        last_print_time = now
        if print_lines:
            print("-" * 60)
            print("\n".join(print_lines))
        if recording_label:
            print(f"[recording: {recording_label}]")
        if grasp_vote is not None and inference_on:
            print(f"[grasp: {grasp_vote}]")
            for line in explain_lines:
                print(f"    - {line}")

        vals = [globals()[f"var{i}"] for i in range(1, 8)]
        if any(v is not None for v in vals):
            print("CSV," + ",".join(f"{v:.2f}" if v is not None else "" for v in vals))


def main():
    global model_bundle, inference_on, csv_writer, csv_writer_file, session_id, \
        recording_label, recording_start_time

    base_options = python.BaseOptions(
        model_asset_path='hand_landmarker.task',
        delegate=python.BaseOptions.Delegate.CPU,
    )
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.LIVE_STREAM,
        num_hands=2,
        result_callback=tracking_callback
    )

    # Session CSV for classifier training data
    DATA_DIR.mkdir(exist_ok=True)
    session_id = time.strftime("%Y%m%d_%H%M%S")
    csv_writer_file = open(DATA_DIR / f"session_{session_id}.csv", "w", newline="")
    csv_writer = csv_lib.writer(csv_writer_file)
    csv_writer.writerow(["session_id", "timestamp", "label"] + FEATURE_NAMES)

    # Load trained grasp model if present
    if MODEL_PATH.exists():
        try:
            import joblib
            model_bundle = joblib.load(MODEL_PATH)
            if model_bundle.get("features") != FEATURE_NAMES:
                print("WARNING: model feature list mismatch - inference disabled.")
                model_bundle = None
            else:
                inference_on = True
                print("Loaded grasp model; classes:", model_bundle["classes"])
        except Exception as e:
            print("Model load failed:", e)

    print("Keys: 1-4/0 = record grasp class, m = toggle inference, "
          "c = calibrate, q = quit")

    cap = cv2.VideoCapture(0)
    cap.set(3, 1280)
    cap.set(4, 720)

    try:
        with vision.HandLandmarker.create_from_options(options) as landmarker:
            while True:
                attempt = 0
                success, img = cap.read()
                while not success and attempt < 5:
                    time.sleep(0.2)
                    success, img = cap.read()
                    attempt += 1
                if not success:
                    print("Failed to capture image after 5 attempts.")
                    break

                img = cv2.flip(img, 1)

                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB,
                                    data=cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

                timestamp_ms = int(time.time() * 1000)
                landmarker.detect_async(mp_image, timestamp_ms)

                if latest_result:
                    draw_landmarks(img, latest_result)

                cv2.imshow("Image", img)

                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                if key == ord('c') and not calibrating:
                    start_calibration()
                if key == ord('m') and model_bundle is not None:
                    inference_on = not inference_on
                    print("Inference", "ON" if inference_on else "OFF")
                if key in GRASP_CLASSES:
                    lbl = GRASP_CLASSES[key]
                    recording_label = lbl if recording_label != lbl else None
                    if recording_label:
                        recording_start_time = time.time()
                    print("Recording:", recording_label or "stopped")
    finally:
        csv_writer_file.close()

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()