import cv2
import mediapipe as mp
import time
import math
import statistics
from collections import deque

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# Global variable to store detected hand tracking data from the background thread
latest_result = None

# ---------------------------------------------------------------------------
# WHAT TO MEASURE
# ---------------------------------------------------------------------------
MEASURE_ITEMS = [
    ("THUMB LEN",  [(1, 2), (2, 3), (3, 4)]),
    ("INDEX LEN",  [(5, 6), (6, 7), (7, 8)]),
    ("MIDDLE LEN", [(9, 10), (10, 11), (11, 12)]),
    ("GRIP GAP",   [(4, 8)]),
]

# Extra straight-line distances that are ALSO stored as global variables
# var1..var7 for data collection / later use in your code.
EXTRA_VARS = {
    "var1": (0, 4),    # Wrist -> Thumb tip
    "var2": (0, 8),    # Wrist -> Index tip
    "var3": (0, 16),   # Wrist -> Ring tip
    "var4": (0, 20),   # Wrist -> Pinky tip
    "var5": (7, 11),   # Index DIP  -> Middle DIP
    "var6": (11, 15),  # Middle DIP -> Ring DIP
    "var7": (15, 19),  # Ring DIP   -> Pinky DIP
}
var1 = var2 = var3 = var4 = var5 = var6 = var7 = None

# Append the var items to the measurement list
MEASURE_ITEMS += [(name, [(i, j)]) for name, (i, j) in EXTRA_VARS.items()]

DRAW_EXTRA_ON_SCREEN = True   # set False if the var overlays clutter the view

# Calibration reference: sum of middle-finger bone segments (pose-invariant).
CALIBRATION_SEGMENTS = [(9, 10), (10, 11), (11, 12)]
KNOWN_LENGTH_CM = 9.5          # <- your ruler measurement
ENABLE_CALIBRATION = True

# --- Accuracy / gating settings ---------------------------------------------
SMOOTHING_WINDOW = 15
MAX_CV = 0.05
MIN_VISIBILITY = 0.5
PRINT_INTERVAL = 1.0
last_print_time = 0.0
measure_history = {}


def tracking_callback(result, output_image, timestamp_ms):
    global latest_result
    latest_result = result


def dist3d(a, b):
    return math.sqrt((a.x - b.x) ** 2 + (a.y - b.y) ** 2 + (a.z - b.z) ** 2)


def segments_length(world_landmarks, segments):
    return sum(dist3d(world_landmarks[i], world_landmarks[j]) for i, j in segments)


def visibility_ok(hand_landmarks, segments):
    idxs = {i for i, _ in segments} | {j for _, j in segments}
    vis = []
    for i in idxs:
        v = getattr(hand_landmarks[i], "visibility", None)
        vis.append(1.0 if v is None else v)
    return (sum(vis) / len(vis)) >= MIN_VISIBILITY


def draw_landmarks(img, detection_result):
    global last_print_time

    if not detection_result or not detection_result.hand_landmarks:
        return

    h, w, _ = img.shape
    now = time.time()
    should_print = (now - last_print_time) >= PRINT_INTERVAL
    print_lines = []

    for hand_idx, (hand_landmarks, world_landmarks) in enumerate(
        zip(detection_result.hand_landmarks, detection_result.hand_world_landmarks),
        start=1,
    ):
        # Dots + skeleton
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

        # ---- Pose-invariant calibration scale ----
        scale = 1.0
        if ENABLE_CALIBRATION:
            ref_m = segments_length(world_landmarks, CALIBRATION_SEGMENTS)
            if ref_m > 1e-6:
                scale = KNOWN_LENGTH_CM / (ref_m * 100.0)

        # ---- Measurements with visibility + stability gates ----
        for name, segments in MEASURE_ITEMS:
            if not visibility_ok(hand_landmarks, segments):
                if should_print:
                    print_lines.append(f"{handedness} | {name}: occluded")
                continue

            raw_cm = segments_length(world_landmarks, segments) * 100.0 * scale

            key = (handedness, name)
            hist = measure_history.setdefault(key, deque(maxlen=SMOOTHING_WINDOW))
            hist.append(raw_cm)

            med = statistics.median(hist)
            stable = False
            if med > 0 and len(hist) >= 5:
                stable = (statistics.stdev(hist) / med) <= MAX_CV

            # ---- Store stable values into var1..var7 (first detected hand) ----
            if hand_idx == 1 and stable and name in EXTRA_VARS:
                globals()[name] = med

            # ---- On-screen drawing ----
            if DRAW_EXTRA_ON_SCREEN or name not in EXTRA_VARS:
                color = (0, 255, 0) if stable else (0, 165, 255)
                for s, e in segments:
                    p1, p2 = hand_landmarks[s], hand_landmarks[e]
                    cv2.line(img, (int(p1.x * w), int(p1.y * h)),
                             (int(p2.x * w), int(p2.y * h)), color, 2)

                tip = hand_landmarks[segments[-1][1]]
                label = f"{name}: {med:.1f} cm" + ("" if stable else " *")
                cv2.putText(img, label, (int(tip.x * w) + 10, int(tip.y * h) - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)

            if should_print:
                tag = "stable" if stable else "stabilizing"
                print_lines.append(f"{handedness} | {name}: {med:.2f} cm [{tag}]")

    if should_print:
        last_print_time = now
        if print_lines:
            print("-" * 60)
            print("\n".join(print_lines))

        # Machine-readable line for data collection:
        # CSV,var1,var2,var3,var4,var5,var6,var7
        vals = [globals()[f"var{i}"] for i in range(1, 8)]
        if any(v is not None for v in vals):
            print("CSV," + ",".join(f"{v:.2f}" if v is not None else "" for v in vals))


def main():
    base_options = python.BaseOptions(model_asset_path='hand_landmarker.task')
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.LIVE_STREAM,
        num_hands=2,
        result_callback=tracking_callback
    )

    cap = cv2.VideoCapture(0)
    cap.set(3, 1280)
    cap.set(4, 720)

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

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()