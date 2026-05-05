import cv2, re
import numpy as np
from ultralytics import YOLO
import csv
import datetime
from collections import Counter, deque
from paddleocr import PaddleOCR


# --- Config ---
VIDEO_PATH = "traffic_video.mov"
VEHICLE_MODEL = "yolov8n.pt"
PLATE_MODEL = "license_plate_detector.pt"
MAX_HISTORY = 20
DIST_THRESHOLD = 80
DIR_THRESHOLD = 5
ZOOM_SCALE = 2.0
ZOOM_MAX_WIDTH_RATIO = 0.33
CSV_PATH = "detections.csv"  # <-- file CSV output

# # --- Khởi tạo EasyOCR ---
# reader = easyocr.Reader(['en', 'vi'], gpu=True)

# --- Khởi tạo PaddleOCR ---
ocr = PaddleOCR(lang='en')  # hoặc lang='en|vi' nếu cần

# --- Simple Centroid Tracker ---
class CentroidTracker:
    def __init__(self, maxDisappeared=40):
        self.nextID = 0
        self.objects = dict()
        self.disappeared = dict()
        self.hist = dict()
        self.labels = dict()
        self.maxDisappeared = maxDisappeared
        self.seen_count = dict()

    def register(self, centroid, label=None):
        oid = self.nextID  # lưu ID hiện tại
        self.objects[oid] = centroid
        self.disappeared[oid] = 0
        self.hist[oid] = deque(maxlen=MAX_HISTORY)
        self.hist[oid].append(centroid)
        self.labels[oid] = label
        self.seen_count[oid] = 1  # 🔹 khởi tạo seen_count
        self.nextID += 1

    def deregister(self, objectID):
        del self.objects[objectID]
        del self.disappeared[objectID]
        del self.hist[objectID]
        del self.labels[objectID]
        del self.seen_count[objectID]

    def update(self, rects, labels):
        # --- Nếu không có detection: dự đoán tiếp & giữ ID sống ---
        if len(rects) == 0:
            for oid in list(self.objects.keys()):
                hist = list(self.hist.get(oid, []))
                if len(hist) >= 2:
                    (x1, y1), (x2, y2) = hist[-2], hist[-1]
                    dx, dy = (x2 - x1), (y2 - y1)
                    # Dự đoán vị trí tiếp theo với giảm tốc
                    self.objects[oid] = (x2 + 0.8 * dx, y2 + 0.8 * dy)
                self.disappeared[oid] += 1
                if self.disappeared[oid] > self.maxDisappeared:
                    self.deregister(oid)
            return self.objects

        inputCentroids = np.array(rects)
        inputLabels = list(labels)

        # --- Nếu chưa có object nào đang theo dõi ---
        if len(self.objects) == 0:
            for c, lbl in zip(inputCentroids, inputLabels):
                self.register(tuple(c), lbl)
            return self.objects

        objectIDs = list(self.objects.keys())
        objectCentroids = np.array([self.objects[i] for i in objectIDs])

        # --- Dự đoán vị trí tiếp theo (motion smoothing + adaptive) ---
        predictedCentroids = []
        for oid in objectIDs:
            hist = list(self.hist.get(oid, []))
            if len(hist) >= 2:
                (x1, y1), (x2, y2) = hist[-2], hist[-1]
                dx, dy = (x2 - x1), (y2 - y1)
                speed = np.hypot(dx, dy)
                # 🔹 Tăng dự đoán khi xe chạy nhanh
                alpha = 0.6 + min(speed / 25.0, 0.4)
                predicted = (x2 + alpha * dx, y2 + alpha * dy)
            else:
                predicted = self.objects[oid]
            predictedCentroids.append(predicted)
        objectCentroids = np.array(predictedCentroids)

        # --- Matching dựa trên khoảng cách động ---
        D = np.linalg.norm(objectCentroids[:, None] - inputCentroids[None, :], axis=2)
        rows = D.min(axis=1).argsort()
        cols = D.argmin(axis=1)[rows]

        assignedCols = set()
        for r, c in zip(rows, cols):
            if c in assignedCols:
                continue

            oid = objectIDs[r]
            hist_len = len(self.hist.get(oid, []))
            # 🔹 Ngưỡng động: càng theo dõi lâu, cho phép sai số càng lớn
            dynamic_thresh = DIST_THRESHOLD * (1 + 0.5 * min(hist_len, 10) / 10)
            if D[r, c] > dynamic_thresh:
                continue

            # --- Cập nhật vị trí, nhãn, lịch sử ---
            self.objects[oid] = tuple(inputCentroids[c])
            self.disappeared[oid] = 0
            self.hist[oid].append(tuple(inputCentroids[c]))
            self.labels[oid] = inputLabels[c]
            assignedCols.add(c)

        # --- Detection mới chưa khớp → tạo ID mới ---
        for i in range(len(inputCentroids)):
            if i not in assignedCols:
                self.register(tuple(inputCentroids[i]), inputLabels[i])

        for oid in self.objects.keys():
            if oid in self.seen_count:
                self.seen_count[oid] += 1
            else:
                self.seen_count[oid] = 1

        return self.objects


# --- Estimate direction ---
def estimate_direction(centroid_history):
    if len(centroid_history) < 2:
        return "stationary"  # nếu mới xuất hiện
    old = np.array(centroid_history[0])
    new = np.array(centroid_history[-1])
    dx, dy = new - old
    if abs(dx) < DIR_THRESHOLD and abs(dy) < DIR_THRESHOLD:
        return "stationary"
    if abs(dx) > abs(dy):
        return "right" if dx > 0 else "left"
    else:
        return "down" if dy > 0 else "up"


def non_max_suppression_fast(boxes, scores, iou_threshold=0.4):
    if len(boxes) == 0:
        return []
    boxes = np.array(boxes)
    scores = np.array(scores)

    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]

    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    order = scores.argsort()[::-1]

    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)

        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])

        w = np.maximum(0.0, xx2 - xx1 + 1)
        h = np.maximum(0.0, yy2 - yy1 + 1)
        inter = w * h
        iou = inter / (areas[i] + areas[order[1:]] - inter)

        inds = np.where(iou <= iou_threshold)[0]
        order = order[inds + 1]

    return keep


# --- Preprocessing cho OCR ---
def unsharp_mask(image, kernel_size=(5, 5), sigma=1.0, amount=1.0, threshold=0):
    blurred = cv2.GaussianBlur(image, kernel_size, sigma)
    sharpened = cv2.addWeighted(image, 1 + amount, blurred, -amount, 0)
    if threshold > 0:
        low_contrast_mask = np.absolute(image - blurred) < threshold
        np.copyto(sharpened, image, where=low_contrast_mask)
    return sharpened


def deskew(image):
    import math
    gray = image if len(image.shape) == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    if h == 0 or w == 0:
        return image

    # Tìm biên để ước lượng hướng
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)
    lines = cv2.HoughLines(edges, 1, np.pi / 180, 80)
    if lines is None or len(lines) == 0:
        return image

    angles = []
    for line in lines[:50]:
        rho, theta = line[0]
        angle = (theta * 180 / np.pi) - 90
        # chỉ lấy các góc có vẻ nằm ngang
        if -45 < angle < 45:
            angles.append(angle)

    if not angles:
        return image

    median_angle = np.median(angles)

    # Nếu góc nhỏ (dưới 10°) => không xoay (vì biển gần như ngang)
    if abs(median_angle) < 10:
        return image

    # Nếu góc gần đứng (90°) => bỏ qua, tránh dựng đứng biển
    if abs(abs(median_angle) - 90) < 20:
        return image

    # Xoay nhẹ về hướng ngang
    M = cv2.getRotationMatrix2D((w // 2, h // 2), median_angle, 1.0)
    rotated = cv2.warpAffine(gray, M, (w, h),
                             flags=cv2.INTER_CUBIC,
                             borderMode=cv2.BORDER_REPLICATE)
    return rotated


def preprocess_plate_for_ocr(plate_bgr, scale=2.5,
                             use_color_denoise=True,
                             apply_clahe=True,
                             apply_unsharp=True,
                             do_threshold=True,
                             remove_background=True):
    h, w = plate_bgr.shape[:2]
    if h == 0 or w == 0:
        return plate_bgr

    # --- Resize để OCR dễ đọc ---
    new_w, new_h = int(w * scale), int(h * scale)
    plate = cv2.resize(plate_bgr, (new_w, new_h), interpolation=cv2.INTER_CUBIC)

    # --- Denoise ---
    if use_color_denoise:
        plate = cv2.fastNlMeansDenoisingColored(plate, None, h=5, hColor=5,
                                                templateWindowSize=7, searchWindowSize=21)
    else:
        plate = cv2.bilateralFilter(plate, 9, 75, 75)

    # --- Grayscale ---
    gray = cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY)

    # --- CLAHE để tăng tương phản chữ ---
    if apply_clahe:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray = clahe.apply(gray)

    # --- Gamma correction để giảm chóa sáng ---
    gamma = 0.8
    gray = np.power(gray / 255.0, gamma) * 255
    gray = gray.astype(np.uint8)

    # --- Optional: loại bỏ background dư thừa xung quanh chữ ---
    if remove_background:
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            # chọn contour lớn nhất (giả định là chữ số)
            c = max(contours, key=cv2.contourArea)
            x, y, w_box, h_box = cv2.boundingRect(c)
            gray = gray[y:y + h_box, x:x + w_box]

    # --- Unsharp mask cực nhẹ để chữ nổi ---
    if apply_unsharp:
        gray = unsharp_mask(gray, kernel_size=(3, 3), sigma=1.0, amount=0.3)

    # --- Threshold mềm chữ đen, nền trắng ---
    if do_threshold:
        bin_img = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                        cv2.THRESH_BINARY, 17, 2)
    else:
        bin_img = gray

    # --- Deskew nhẹ ---
    final = deskew(bin_img)

    # --- RGB output cho EasyOCR ---
    final_rgb = cv2.cvtColor(final, cv2.COLOR_GRAY2RGB)
    return final_rgb


# --- Chuẩn hóa biển Việt Nam (xe máy + xe hơi) ---
def correct_vn_plate(plate, vehicle_type='veh'):
    if not plate:
        return "UNKNOWN"

    plate = plate.upper()
    plate = re.sub(r"[^0-9A-Z\.\- ]", "", plate)  # giữ số, chữ, dấu .-

    if vehicle_type == 'motorbike':
        # Xe máy: sửa dấu nối số đầu và chữ nếu OCR nhầm
        plate = re.sub(r'^(\d{2})[.]', r'\1-', plate)  # 59.B7 → 59-B7
        m = re.match(r'^(\d{2})-([A-Z0-9]{1,2}) ?([0-9\.]{3,6})$', plate)
        if m:
            prov, letters, numbers = m.groups()
            letters = letters.replace('8', 'B')
            return f"{prov}-{letters} {numbers}"
    else:
        # Xe hơi / xe tải / bus
        # Tách phần chữ (prefix) và phần số
        m = re.match(r'^([0-9]{2,3}[A-Z]{0,2})[-]?([0-9\.]{3,6})$', plate)
        if m:
            prefix, numbers = m.groups()
            prefix = prefix.replace('8', 'B')
            # Nếu trước đó OCR có gán dấu '-' thì luôn giữ sau chữ
            return f"{prefix}-{numbers}" if '-' in plate else f"{prefix}{numbers}"

    return plate

# --- Load models ---
vehicle_model = YOLO(VEHICLE_MODEL)
plate_model = YOLO(PLATE_MODEL)

cap = cv2.VideoCapture(VIDEO_PATH)
fps = int(cap.get(cv2.CAP_PROP_FPS)) if cap.get(cv2.CAP_PROP_FPS) > 0 else 30
frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
tracker = CentroidTracker()
count = 0

# --- Mở file CSV ---
csv_file = open(CSV_PATH, mode='w', newline='', encoding='utf-8')
csv_writer = csv.writer(csv_file)
csv_writer.writerow(["vehicle_type", "plate_number", "timestamp", "direction"])

# set to keep track of which tracked objects we've already logged (to avoid duplicates)
logged_ids = set()
# bộ nhớ ổn định biển số để tránh "nhảy"
plate_memory = {}  # {objectID: {"plate": text, "conf": conf, "count": 0}}
PLATE_REGEX = r"[0-9]{2}[A-Z]-[0-9]{3,4}\.?[0-9]{0,2}"

print(f"[INFO] Xuất detections vào file CSV: {CSV_PATH}")

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        count += 1

        # lấy thời gian hiện tại của frame (ms -> to string)
        ms = cap.get(cv2.CAP_PROP_POS_MSEC)
        ts = datetime.timedelta(milliseconds=int(ms))
        # format như HH:MM:SS.mmm
        total_seconds = ts.total_seconds()
        hrs = int(total_seconds // 3600)
        mins = int((total_seconds % 3600) // 60)
        secs = total_seconds % 60
        timestamp_str = f"{hrs:02d}:{mins:02d}:{secs:06.3f}"

        step = max(1, fps // 10)  # OCR ít hơn
        if count % step != 0:
            continue

        # --- 1. Detect vehicles ---
        # mapping class index -> label (tuỳ model của bạn)
        cls_map = {2: 'car', 3: 'motorbike', 5: 'bus', 7: 'truck'}
        # --- Resize frame lớn nếu > 1280px width ---
        scale_frame = 1280 / frame_w if frame_w > 1280 else 1.0
        frame_small = cv2.resize(frame, (0, 0), fx=scale_frame, fy=scale_frame)

        # --- Chạy YOLO trên frame nhỏ ---
        results = vehicle_model(frame_small, conf=0.35)

        detections = []
        for r in results:
            boxes, scores, classes = [], [], []
            for box in r.boxes:
                x1, y1, x2, y2 = [int(v / scale_frame) for v in box.xyxy[0].tolist()]
                cls = int(box.cls[0])
                conf = float(box.conf[0])
                w, h = x2 - x1, y2 - y1
                if w < 120 or h < 60:
                    continue
                boxes.append([x1, y1, x2, y2])
                scores.append(conf)
                classes.append(cls)
            keep = non_max_suppression_fast(boxes, scores, iou_threshold=0.4)
            for i in keep:
                x1, y1, x2, y2 = boxes[i]
                detections.append((x1, y1, x2, y2, classes[i], scores[i]))

        rect_centers = []
        current_labels = []

        for (x1, y1, x2, y2, cls, conf) in detections:
            # --- Tính chiều rộng & chiều cao ---
            w, h = x2 - x1, y2 - y1

            # Bỏ OCR với xe nhỏ (xa camera)
            if h < 60 or w < 120:
                continue

            # --- Tính tâm ban đầu ---
            cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)

            # --- Adaptive Shadow Compensation (tự phát hiện hướng bóng) ---
            roi = frame[y1:y2, x1:x2]
            if roi.size > 0:
                hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
                v = hsv[:, :, 2]  # kênh độ sáng

                # Làm mượt giảm nhiễu
                v_blur = cv2.GaussianBlur(v, (3, 3), 0)

                # Chia box theo chiều dọc (trên / giữa / dưới)
                thirds_v = np.array_split(v_blur, 3, axis=0)
                mean_top, mean_mid, mean_bot = [np.mean(t) for t in thirds_v]

                # Chia box theo chiều ngang (trái / giữa / phải)
                thirds_h = np.array_split(v_blur, 3, axis=1)
                mean_left, mean_mid_h, mean_right = [np.mean(x) for x in thirds_h]

                # --- Phát hiện bóng theo hướng ---
                if mean_bot < 0.8 * mean_mid:  # bóng dưới (hướng lên)
                    cy -= int(0.15 * h)
                elif mean_top < 0.8 * mean_mid:  # bóng trên (hướng xuống)
                    cy += int(0.15 * h)
                elif mean_left < 0.8 * mean_mid_h:  # bóng bên trái
                    cx += int(0.15 * w)
                elif mean_right < 0.8 * mean_mid_h:  # bóng bên phải
                    cx -= int(0.15 * w)

            # --- Lưu tâm & nhãn ---
            rect_centers.append((cx, cy))
            label_name = cls_map.get(cls, "veh")
            current_labels.append(label_name)

            # # --- Vẽ khung xe & nhãn ---
            # color = (0, 255, 0)
            # cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            # cv2.putText(frame, f"{label_name} {conf:.2f}", (x1, y1 - 5),
            #             cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        # Cập nhật tracker với danh sách tọa độ và nhãn tương ứng
        objects = tracker.update(rect_centers, current_labels)

        best_plate = None
        frame_h, frame_w = frame.shape[:2]


        # helper: tìm objectID gần nhất theo tâm xe
        def find_nearest_object(cx, cy, objects):
            if len(objects) == 0: return None
            min_d = float('inf');
            min_id = None
            for oid, cent in objects.items():
                d = np.linalg.norm(np.array(cent) - np.array((cx, cy)))
                if d < min_d:
                    min_d = d;
                    min_id = oid
            return min_id


        # --- 2. Detect plate + PaddleOCR + Ghi CSV (ổn định + debug) ---
        for (x1, y1, x2, y2, cls, conf) in detections:
            label = cls_map.get(cls, 'veh')
            vehicle_crop = frame[y1:y2, x1:x2]
            if vehicle_crop.size == 0:
                continue

            plate_results = plate_model(vehicle_crop, conf=0.5)
            for pr in plate_results:
                for pbox in pr.boxes:
                    px1, py1, px2, py2 = map(int, pbox.xyxy[0].tolist())
                    # Không mở rộng bounding box, lấy đúng khung phát hiện
                    gx1, gy1 = x1 + px1, y1 + py1
                    gx2, gy2 = x1 + px2, y1 + py2
                    gx1, gy1 = max(0, gx1), max(0, gy1)
                    gx2, gy2 = min(frame_w, gx2), min(frame_h, gy2)
                    if gx2 <= gx1 or gy2 <= gy1:
                        continue

                    plate_crop = frame[gy1:gy2, gx1:gx2]
                    if plate_crop.size == 0:
                        continue

                    # --- Tiền xử lý OCR ---
                    plate_processed = preprocess_plate_for_ocr(plate_crop, scale=2.8, remove_background=False)

                    # # --- DEBUG hiển thị raw + processed ---
                    # try:
                    #     DEBUG_W, DEBUG_H = 400, 120
                    #     if not hasattr(cv2, "_debug_windows_init"):
                    #         cv2.namedWindow("debug_plate_raw", cv2.WINDOW_NORMAL)
                    #         cv2.namedWindow("debug_plate_processed", cv2.WINDOW_NORMAL)
                    #         cv2.resizeWindow("debug_plate_raw", DEBUG_W, DEBUG_H)
                    #         cv2.resizeWindow("debug_plate_processed", DEBUG_W, DEBUG_H)
                    #         cv2._debug_windows_init = True
                    #
                    #     # RAW
                    #     raw_h, raw_w = plate_crop.shape[:2]
                    #     scale_raw = min(DEBUG_W / raw_w, DEBUG_H / raw_h)
                    #     raw_resized = cv2.resize(plate_crop, None, fx=scale_raw, fy=scale_raw,
                    #                              interpolation=cv2.INTER_AREA)
                    #     cv2.imshow("debug_plate_raw", raw_resized)
                    #
                    #     # PROCESSED
                    #     proc = plate_processed
                    #     if len(proc.shape) == 2:
                    #         proc = cv2.cvtColor(proc, cv2.COLOR_GRAY2BGR)
                    #     proc_h, proc_w = proc.shape[:2]
                    #     scale_proc = DEBUG_H / proc_h if proc_h > 0 else 1.0
                    #     new_w = int(proc_w * scale_proc)
                    #     proc_rs = cv2.resize(proc, (new_w, DEBUG_H), interpolation=cv2.INTER_AREA)
                    #     canvas = np.full((DEBUG_H, DEBUG_W, 3), 255, dtype=np.uint8)
                    #     start_x = max(0, (DEBUG_W - proc_rs.shape[1]) // 2)
                    #     if proc_rs.shape[1] > DEBUG_W:
                    #         proc_rs = cv2.resize(proc_rs, (DEBUG_W, DEBUG_H), interpolation=cv2.INTER_AREA)
                    #         start_x = 0
                    #     canvas[:, start_x:start_x + proc_rs.shape[1]] = proc_rs
                    #     cv2.imshow("debug_plate_processed", canvas)
                    # except Exception as e:
                    #     print("DEBUG show processed error:", e)

                    # --- OCR ---
                    ocr_result = ocr.ocr(plate_processed)
                    plate_text = ""

                    if ocr_result:
                        for line in ocr_result:
                            if line:
                                for word_info in line:
                                    plate_text += word_info[1][0]

                    plate_text = re.sub(r"[^0-9A-Z\.\-]", "", plate_text.upper())
                    if not plate_text:
                        plate_text = "UNKNOWN"

                    # --- Tìm objectID gần nhất ---
                    oid = find_nearest_object((x1 + x2) // 2, (y1 + y2) // 2, objects)
                    oid_for_csv = oid if oid is not None else -1

                    # --- KIỂM TRA KHOẢNG CÁCH TÂM VỚI LỊCH SỬ (bỏ frame OCR nếu nhảy) ---
                    if oid_for_csv != -1 and oid_for_csv in tracker.hist:
                        hist_deque = tracker.hist.get(oid_for_csv, deque(maxlen=2))
                        if len(hist_deque) >= 1:
                            last_cent = hist_deque[-1]
                            dist = np.linalg.norm(np.array(((x1 + x2) // 2, (y1 + y2) // 2)) - np.array(last_cent))
                            if dist > 80:  # ngưỡng khoảng cách (px)
                                continue  # bỏ frame OCR này

                    # --- Xác định loại xe cho correct_vn_plate ---
                    vehicle_type = 'motorbike' if label == 'motorbike' else 'veh'

                    # --- Cập nhật bộ nhớ ổn định ---
                    if oid_for_csv not in plate_memory:
                        plate_memory[oid_for_csv] = {"plates": deque(maxlen=5)}

                    if plate_text and len(plate_text) >= 5:
                        plate_memory[oid_for_csv]["plates"].append(plate_text)

                    if plate_memory[oid_for_csv]["plates"]:
                        raw_plate = Counter(plate_memory[oid_for_csv]["plates"]).most_common(1)[0][0]
                        stable_plate = correct_vn_plate(raw_plate, vehicle_type=vehicle_type)
                    else:
                        stable_plate = "UNKNOWN"

                    key = (oid_for_csv, stable_plate)
                    if key not in logged_ids and tracker.seen_count.get(oid_for_csv, 0) >= 5:
                        if oid_for_csv != -1 and oid_for_csv in tracker.hist:
                            cent_hist = list(tracker.hist.get(oid_for_csv, []))
                            direction = estimate_direction(cent_hist)
                        else:
                            direction = "stationary"

                        csv_writer.writerow([label, stable_plate, timestamp_str, direction])
                        csv_file.flush()
                        logged_ids.add(key)
                        print(f"[CSV LOG] oid={oid_for_csv} | {label} | {stable_plate} | {timestamp_str} | {direction}")

                    # --- Vẽ khung biển số ---
                    cv2.rectangle(frame, (gx1, gy1), (gx2, gy2), (255, 0, 0), 2)
                    cv2.putText(frame, stable_plate, (gx1, gy1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

        cv2.waitKey(1)

        # --- 3. Hiển thị (tuỳ chọn) ---
        max_width = 1280
        h, w = frame.shape[:2]
        if w > max_width:
            scale = max_width / w
            frame_resized = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        else:
            frame_resized = frame

        cv2.imshow('output', frame_resized)
        key = cv2.waitKey(1)
        if key == ord('q'):
            break

finally:
    cap.release()
    csv_file.close()
    cv2.destroyAllWindows()
    print(f"[INFO] CSV đã lưu: {CSV_PATH}")
