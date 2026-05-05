import cv2
import numpy as np
import csv
import datetime
import re
from collections import deque, Counter
from ultralytics import YOLO
from paddleocr import PaddleOCR

# --- CONFIG ---
VIDEO_PATH = "plate_vn_1.mp4"
PLATE_MODEL = "plate_detect_2.pt"
VEHICLE_MODEL = "yolov8n.pt"
CSV_PATH = "detections.csv"
TRACKER_PATH = "bytetrack.yaml"

FRAME_SKIP = 2
MIN_PLATE_CONF = 0.55
MIN_OCR_CONF = 0.45
MAX_WIDTH = 960
DIR_THRESHOLD = 5
DISAPPEAR_LIMIT = 5  # Biến mất sau 5 frame thì lưu CSV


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


# --- ESTIMATE DIRECTION ---
def estimate_direction(history):
    if len(history) < 2:
        return "stationary"
    old = np.array(history[0])
    new = np.array(history[-1])
    dx, dy = new - old
    if abs(dx) < DIR_THRESHOLD and abs(dy) < DIR_THRESHOLD:
        return "stationary"
    if abs(dx) > abs(dy):
        return "right" if dx > 0 else "left"
    else:
        return "down" if dy > 0 else "up"


# --- MAIN ---
def main():
    device = select_device()
    print(f"[INFO] Running on device: {device}")

    tracker = YOLO(VEHICLE_MODEL)
    plate_model = YOLO(PLATE_MODEL)
    ocr = PaddleOCR(use_angle_cls=True, lang="en", use_gpu=device.startswith("cuda"))

    csv_file = open(CSV_PATH, mode="w", newline="", encoding="utf-8")
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow(["label", "stable_plate", "timestamp", "direction"])

    # --- Dữ liệu lưu ---
    plate_memory = {}
    disappear_counter = {}
    position_history = {}
    saved_plates = set()

    results = tracker.track(
        source=VIDEO_PATH,
        conf=0.4,
        iou=0.5,
        show=False,
        tracker=TRACKER_PATH,
        stream=True,
        device=device,
    )

    fps = 30  # Nếu cần chính xác, bạn có thể lấy fps từ cv2.VideoCapture

    for result in results:
        frame = result.orig_img
        if frame is None:
            continue

        h, w = frame.shape[:2]
        scale = min(1.0, MAX_WIDTH / w)
        frame_infer = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

        if not hasattr(result, "boxes") or result.boxes is None:
            continue

        boxes = result.boxes.xyxy.cpu().numpy().astype(int)
        ids = result.boxes.id.cpu().numpy().astype(int) if result.boxes.id is not None else []
        clss = result.boxes.cls.cpu().numpy().astype(int)

        current_ids = set(ids)

        # --- Kiểm tra đối tượng biến mất ---
        for oid in list(disappear_counter.keys()):
            if oid not in current_ids:
                disappear_counter[oid] += 1
                if disappear_counter[oid] >= DISAPPEAR_LIMIT:
                    if oid in plate_memory and len(plate_memory[oid]) > 0:
                        stable_plate = Counter(plate_memory[oid]).most_common(1)[0][0]
                        if stable_plate not in saved_plates and stable_plate != "UNKNOWN":
                            timestamp_str = str(datetime.timedelta(seconds=int(result.frame_id / fps)))
                            direction = estimate_direction(position_history.get(oid, []))
                            csv_writer.writerow(["vehicle", stable_plate, timestamp_str, direction])
                            saved_plates.add(stable_plate)
                            print(f"[CSV LOG] {stable_plate} | {timestamp_str} | {direction}")
                    disappear_counter.pop(oid, None)
                    plate_memory.pop(oid, None)
                    position_history.pop(oid, None)
            else:
                disappear_counter[oid] = 0

        # --- detect plate ---
        plate_result = plate_model(frame_infer, conf=MIN_PLATE_CONF, device=device)[0]

        for box, oid, cls_id in zip(boxes, ids, clss):
            x1, y1, x2, y2 = box
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

            if oid not in position_history:
                position_history[oid] = deque(maxlen=10)
            position_history[oid].append((cx, cy))

            crop = frame[y1:y2, x1:x2]
            if crop.size == 0:
                continue

            # tìm biển trong vùng xe
            plate_crop = None
            for pbox in plate_result.boxes.xyxy.cpu().numpy().astype(int):
                px1, py1, px2, py2 = pbox
                if px1 > x1 and py1 > y1 and px2 < x2 and py2 < y2:
                    plate_crop = frame[py1:py2, px1:px2]
                    break
            if plate_crop is None or plate_crop.size == 0:
                continue

            text, conf = run_plate_ocr(ocr, plate_crop)
            if oid not in plate_memory:
                plate_memory[oid] = deque(maxlen=10)
                disappear_counter[oid] = 0
            if text != "UNKNOWN":
                plate_memory[oid].append(text)

            if plate_memory[oid]:
                stable_plate = Counter(plate_memory[oid]).most_common(1)[0][0]
            else:
                stable_plate = "UNKNOWN"

            direction = estimate_direction(position_history[oid])

            # --- hiển thị ---
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                frame,
                f"ID {oid}: {stable_plate} ({direction})",
                (x1, y1 - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 255),
                2,
            )

        disp = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        cv2.imshow("YOLOv8 Plate Tracking", disp)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    csv_file.close()
    cv2.destroyAllWindows()
    print(f"[INFO] CSV saved: {CSV_PATH}")


if __name__ == "__main__":
    main()
