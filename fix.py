import cv2
import numpy as np
import csv
import datetime
import re
from collections import deque, Counter
from ultralytics import YOLO
from paddleocr import PaddleOCR


# --- CONFIG ---
VIDEO_PATH = "plate_vn_2.mp4"
PLATE_MODEL = "plate_detect_2.pt"
VEHICLE_MODEL = "yolov8n.pt"
CSV_PATH = "detections.csv"

FRAME_SKIP = 2
MIN_PLATE_CONF = 0.55
MIN_OCR_CONF = 0.45
MAX_WIDTH = 960
MAX_HISTORY = 20
DIST_THRESHOLD = 70
DIR_THRESHOLD = 5


# --- DEVICE SELECT ---
def select_device():
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda:0"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


# --- CENTROID TRACKER ---
class CentroidTracker:
    def __init__(self, maxDisappeared=40):
        self.nextID = 0
        self.objects = {}
        self.disappeared = {}
        self.hist = {}
        self.maxDisappeared = maxDisappeared

    def register(self, centroid):
        oid = self.nextID
        self.objects[oid] = centroid
        self.disappeared[oid] = 0
        self.hist[oid] = deque(maxlen=MAX_HISTORY)
        self.hist[oid].append(centroid)
        self.nextID += 1

    def deregister(self, oid):
        del self.objects[oid]
        del self.disappeared[oid]
        del self.hist[oid]

    def update(self, rects):
        if len(rects) == 0:
            for oid in list(self.disappeared.keys()):
                self.disappeared[oid] += 1
                if self.disappeared[oid] > self.maxDisappeared:
                    self.deregister(oid)
            return self.objects

        inputCentroids = np.array(rects)
        if len(self.objects) == 0:
            for c in inputCentroids:
                self.register(tuple(c))
            return self.objects

        objectIDs = list(self.objects.keys())
        objectCentroids = np.array(list(self.objects.values()))

        D = np.linalg.norm(objectCentroids[:, None] - inputCentroids[None, :], axis=2)
        rows = D.min(axis=1).argsort()
        cols = D.argmin(axis=1)[rows]

        assignedCols = set()
        for r, c in zip(rows, cols):
            if c in assignedCols:
                continue
            if D[r, c] > DIST_THRESHOLD:
                continue
            oid = objectIDs[r]
            self.objects[oid] = tuple(inputCentroids[c])
            self.disappeared[oid] = 0
            self.hist[oid].append(tuple(inputCentroids[c]))
            assignedCols.add(c)

        for i in range(len(inputCentroids)):
            if i not in assignedCols:
                self.register(tuple(inputCentroids[i]))
        return self.objects


# --- ESTIMATE DIRECTION ---
def estimate_direction(hist):
    if len(hist) < 2:
        return "stationary"
    old = np.array(hist[0])
    new = np.array(hist[-1])
    dx, dy = new - old
    if abs(dx) < DIR_THRESHOLD and abs(dy) < DIR_THRESHOLD:
        return "stationary"
    if abs(dx) > abs(dy):
        return "right" if dx > 0 else "left"
    else:
        return "down" if dy > 0 else "up"


# --- BIỂN SỐ VN FILTER ---
def correct_vn_plate(text):
    """Chuẩn hóa ký tự và định dạng theo biển VN"""
    text = text.upper().replace("O", "0").replace("I", "1").replace("L", "1")
    text = re.sub(r"[^A-Z0-9-]", "", text)
    text = text.replace("--", "-")

    if "-" in text:
        parts = text.split("-")
        if len(parts) == 2:
            left, right = parts
            if re.match(r"^\d{2,3}$", left):
                right = re.sub(r"8", "B", right[:2]) + right[2:] if len(right) >= 2 else right
                return f"{left}-{right}"
            elif re.match(r"^\d{2,3}[A-Z]{1,2}$", left):
                left = re.sub(r"8", "B", left)
                return f"{left}-{right}"

    return text


# --- PREPROCESS PLATE ---
def preprocess_plate(plate):
    if plate is None or plate.size == 0:
        return None
    gray = cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, None, fx=2.2, fy=2.2, interpolation=cv2.INTER_CUBIC)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    th = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 21, 3
    )
    return cv2.cvtColor(th, cv2.COLOR_GRAY2RGB)


# --- OCR ---
def run_plate_ocr(ocr, plate):
    proc = preprocess_plate(plate)
    for candidate in (proc, plate):
        if candidate is None or candidate.size == 0:
            continue
        try:
            result = ocr.ocr(candidate, cls=True)
        except Exception:
            continue
        if not result:
            continue
        text = "".join(item[1][0] for item in result[0]) if result[0] else ""
        conf = np.mean([item[1][1] for item in result[0]]) if result[0] else 0.0
        text = text.upper().replace(" ", "").replace("_", "-")
        text = correct_vn_plate(text)
        if conf >= MIN_OCR_CONF and len(text) >= 6:
            return text, conf
    return "UNKNOWN", 0.0


# --- MAIN ---
def main():
    device = select_device()
    print(f"[INFO] Running on device: {device}")

    plate_model = YOLO(PLATE_MODEL)
    vehicle_model = YOLO(VEHICLE_MODEL)
    ocr = PaddleOCR(use_angle_cls=True, lang="en", use_gpu=device.startswith("cuda"))

    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        raise SystemExit(f"Không mở được video: {VIDEO_PATH}")

    fps = cap.get(cv2.CAP_PROP_FPS)

    tracker = CentroidTracker()
    plate_memory = {}
    saved_plates = set()

    csv_file = open(CSV_PATH, mode='w', newline='', encoding='utf-8')
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow(["label", "stable_plate", "timestamp", "direction"])

    frame_id = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_id += 1
        if FRAME_SKIP > 1 and frame_id % FRAME_SKIP:
            continue

        h, w = frame.shape[:2]
        scale = min(1.0, MAX_WIDTH / w)
        frame_infer = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

        # --- Detect vehicles ---
        vehicle_result = vehicle_model(frame_infer, conf=0.4, device=device)[0]
        vehicle_boxes = []  # lưu bbox + label
        for box in vehicle_result.boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
            x1 = int(x1 / scale)
            y1 = int(y1 / scale)
            x2 = int(x2 / scale)
            y2 = int(y2 / scale)

            cls_id = int(box.cls[0].cpu().numpy())
            veh_label = vehicle_model.names.get(cls_id, "unknown")  # lấy nhãn YOLOv8n

            vehicle_boxes.append(((x1, y1, x2, y2), veh_label))

            # Vẽ bounding box và nhãn
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
            cv2.putText(frame, veh_label, (x1, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)

        # --- Detect plates ---
        result = plate_model(frame_infer, conf=MIN_PLATE_CONF, device=device)[0]
        detections = []
        for box in result.boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
            x1 = int(x1 / scale)
            y1 = int(y1 / scale)
            x2 = int(x2 / scale)
            y2 = int(y2 / scale)
            detections.append(((x1, y1, x2, y2), ((x1 + x2) // 2, (y1 + y2) // 2)))

        rects = [c for _, c in detections]
        objects = tracker.update(rects)

        for (bbox, centroid) in detections:
            x1, y1, x2, y2 = bbox
            cx, cy = centroid

            # Tìm object ID gần nhất
            oid_for_csv = None
            min_dist = float("inf")
            for k, v in objects.items():
                d = np.linalg.norm(np.array(v) - np.array(centroid))
                if d < min_dist:
                    min_dist = d
                    oid_for_csv = k

            if oid_for_csv is None:
                continue

            crop = frame[y1:y2, x1:x2]
            if crop.size == 0:
                continue

            text, conf = run_plate_ocr(ocr, crop)
            if oid_for_csv not in plate_memory:
                plate_memory[oid_for_csv] = deque(maxlen=10)
            if text != "UNKNOWN":
                plate_memory[oid_for_csv].append(text)

            # --- Ổn định biển ---
            if plate_memory[oid_for_csv]:
                stable_plate = Counter(plate_memory[oid_for_csv]).most_common(1)[0][0]
            else:
                stable_plate = "UNKNOWN"

            direction = estimate_direction(tracker.hist[oid_for_csv])

            # --- Timestamp ---
            video_time = frame_id / fps
            timestamp_str = str(datetime.timedelta(seconds=int(video_time)))

            # --- Lấy nhãn vehicle gần nhất với plate ---
            veh_label_for_plate = "unknown"
            min_dist_veh = float("inf")
            for (vx1, vy1, vx2, vy2), vlabel in vehicle_boxes:
                vcx = (vx1 + vx2) // 2
                vcy = (vy1 + vy2) // 2
                dist = np.linalg.norm([vcx - cx, vcy - cy])
                if dist < min_dist_veh:
                    min_dist_veh = dist
                    veh_label_for_plate = vlabel

            label = f"{text} ({conf:.2f})"

            # --- CSV log ---
            if len(plate_memory[oid_for_csv]) >= 3 and stable_plate != "UNKNOWN" and stable_plate not in saved_plates:
                csv_writer.writerow([veh_label_for_plate, stable_plate, timestamp_str, direction])
                saved_plates.add(stable_plate)
                print(f"[CSV LOG] | {veh_label_for_plate} | {stable_plate} | {timestamp_str} | {direction}")

            # --- Hiển thị ---
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, f"ID {oid_for_csv}: {stable_plate}", (x1, y1 - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

        disp = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else frame
        cv2.imshow("Plate Tracking", disp)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    csv_file.close()
    cap.release()
    cv2.destroyAllWindows()
    print(f"[INFO] CSV saved: {CSV_PATH}")

if __name__ == "__main__":
    main()
