import cv2, re
import numpy as np
from ultralytics import YOLO
import pytesseract
from collections import deque
import torch

# --- Config ---
VIDEO_PATH = "traffic_video.mov"
VEHICLE_MODEL = "yolov8n.pt"   # model nhận diện xe
PLATE_MODEL   = "plate_detect_2.pt"      # model nhận diện biển số
PLATE_REGEX   = r"[0-9A-Z\-]{4,10}"
MAX_HISTORY   = 20
DIST_THRESHOLD = 50
DIR_THRESHOLD  = 5
ZOOM_SCALE = 2.0            # phóng to bao nhiêu lần so với crop biển
ZOOM_MAX_WIDTH_RATIO = 0.33 # tối đa chiếm bao nhiêu phần của frame chiều rộng

# --- Simple Centroid Tracker ---
class CentroidTracker:
    def __init__(self, maxDisappeared=30):
        self.nextID = 0
        self.objects = dict()
        self.disappeared = dict()
        self.hist = dict()
        self.maxDisappeared = maxDisappeared

    def register(self, centroid):
        self.objects[self.nextID] = centroid
        self.disappeared[self.nextID] = 0
        self.hist[self.nextID] = deque(maxlen=MAX_HISTORY)
        self.hist[self.nextID].append(centroid)
        self.nextID += 1

    def deregister(self, objectID):
        del self.objects[objectID]
        del self.disappeared[objectID]
        del self.hist[objectID]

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
        objectCentroids = np.array([self.objects[i] for i in objectIDs])
        D = np.linalg.norm(objectCentroids[:, None] - inputCentroids[None, :], axis=2)
        rows = D.min(axis=1).argsort()
        cols = D.argmin(axis=1)[rows]
        assignedCols = set()
        for r, c in zip(rows, cols):
            if c in assignedCols: continue
            if D[r, c] > DIST_THRESHOLD: continue
            oid = objectIDs[r]
            self.objects[oid] = tuple(inputCentroids[c])
            self.disappeared[oid] = 0
            self.hist[oid].append(tuple(inputCentroids[c]))
            assignedCols.add(c)
        for i in range(len(inputCentroids)):
            if i not in assignedCols:
                self.register(tuple(inputCentroids[i]))
        return self.objects

# --- Xử lý ảnh biển số cho OCR (dùng code gốc bạn gửi) ---
def preprocess_plate(plate_img):
    h, w = plate_img.shape[:2]

    # Cắt bỏ phần 15% bên trái (chứa màu xanh, logo)
    cut_x = int(w * 0.15)
    plate_crop = plate_img[0:h, cut_x:w]

    # Chuyển grayscale
    gray = cv2.cvtColor(plate_crop, cv2.COLOR_BGR2GRAY)

    # Làm nét + nhị phân
    gray = cv2.bilateralFilter(gray, 11, 17, 17)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    return thresh

def ocr_plate(plate_img):
    proc = preprocess_plate(plate_img)
    text = pytesseract.image_to_string(
        proc,
        config="--psm 7 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-"
    )
    return text.strip()

def estimate_direction(centroid_history):
    if len(centroid_history) < 3: return "unknown"
    old = np.array(centroid_history[0])
    new = np.array(centroid_history[-1])
    dx, dy = new - old
    if abs(dx) < DIR_THRESHOLD and abs(dy) < DIR_THRESHOLD: return "stationary"
    if abs(dx) > abs(dy): return "right" if dx > 0 else "left"
    else: return "down" if dy > 0 else "up"

# --- Load models ---
vehicle_model = YOLO(VEHICLE_MODEL)
plate_model   = YOLO(PLATE_MODEL)

cap = cv2.VideoCapture(VIDEO_PATH)
fps = int(cap.get(cv2.CAP_PROP_FPS)) if cap.get(cv2.CAP_PROP_FPS) > 0 else 30
tracker = CentroidTracker()
count = 0

while True:
    ret, frame = cap.read()
    if not ret: break
    count += 1
    # xử lý tần suất (giữ nguyên)
    step = max(1, fps // 10)
    if count % step != 0:
        continue

    # --- 1. Detect vehicle ---
    results = vehicle_model(frame, conf=0.35)
    detections = []
    for r in results:
        for box in r.boxes:
            x1,y1,x2,y2 = map(int, box.xyxy[0].tolist())
            cls = int(box.cls[0]); conf = float(box.conf[0])
            detections.append((x1,y1,x2,y2,cls,conf))

    rect_centers = []
    for (x1,y1,x2,y2,cls,conf) in detections:
        cx, cy = int((x1+x2)/2), int((y1+y2)/2)
        rect_centers.append((cx,cy))

    objects = tracker.update(rect_centers)

    # --- 2. Vẽ bounding box xe và tìm biển số nổi bật nhất ---
    # chọn plate có diện tích lớn nhất trong frame -> tránh ghép nhầm
    best_plate = None   # tuple: (area, plate_crop, text, vehicle_bbox, plate_bbox_on_frame)
    frame_h, frame_w = frame.shape[:2]

    for (x1,y1,x2,y2,cls,conf) in detections:
        cv2.rectangle(frame,(x1,y1),(x2,y2),(0,255,0),2)
        label = {2:'car',3:'motorbike',5:'bus',7:'truck'}.get(cls,'veh')
        cv2.putText(frame,f"{label}",(x1,y1-5),cv2.FONT_HERSHEY_SIMPLEX,0.5,(0,255,0),1)

        # crop xe để phát hiện biển số (vị trí relative trong frame)
        vehicle_crop = frame[y1:y2, x1:x2]
        if vehicle_crop.size == 0:
            continue

        plate_results = plate_model(vehicle_crop, conf=0.5)
        for pr in plate_results:
            for idx, pbox in enumerate(pr.boxes):
                # Lấy tọa độ bbox biển số trong frame gốc
                px1, py1, px2, py2 = map(int, pbox.xyxy[0].tolist())
                gx1, gy1 = x1 + px1, y1 + py1
                gx2, gy2 = x1 + px2, y1 + py2
                cv2.rectangle(frame, (gx1, gy1), (gx2, gy2), (255, 0, 0), 2)

                # Crop biển số để OCR
                plate_crop = frame[gy1:gy2, gx1:gx2]
                if plate_crop.size > 0:
                    text = ocr_plate(plate_crop)
                    if text:
                        # ==== Zoom biển số (góc trái trên bbox xe) ====
                        ph, pw = plate_crop.shape[:2]
                        zw = int(pw * ZOOM_SCALE)
                        zh = int(ph * ZOOM_SCALE)
                        zoomed = cv2.resize(plate_crop, (zw, zh), interpolation=cv2.INTER_CUBIC)

                        zx1 = x1
                        zy1 = y1 - zh - 5
                        zx2 = zx1 + zw
                        zy2 = zy1 + zh

                        # clamp trong frame + crop zoomed tương ứng
                        x1f, x2f = max(0, zx1), min(frame.shape[1], zx2)
                        y1f, y2f = max(0, zy1), min(frame.shape[0], zy2)

                        x1z, x2z = x1f - zx1, x1f - zx1 + (x2f - x1f)
                        y1z, y2z = y1f - zy1, y1f - zy1 + (y2f - y1f)

                        if x2f > x1f and y2f > y1f:
                            frame[y1f:y2f, x1f:x2f] = zoomed[y1z:y2z, x1z:x2z]
                            cv2.rectangle(frame, (x1f, y1f), (x2f, y2f), (255, 0, 0), 2)

                        # ==== OCR text (luôn góc phải trên bbox xe, KHÔNG nhảy) ====
                        tx = x2 - 120  # chỉ dịch trái 120px
                        ty = y1 - 10  # chỉ dịch lên 10px
                        cv2.putText(frame, text, (tx, ty),
                                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 2)

    # --- 3. Hiển thị hướng đi (giữ nguyên) ---
    # for oid,centroid in objects.items():
    #     hist = tracker.hist[oid]
    #     direction = estimate_direction(hist)
    #     cx,cy = centroid
    #     cv2.circle(frame,(cx,cy),3,(0,0,255),-1)
    #     cv2.putText(frame,f"ID{oid} {direction}",(cx+5,cy-5),
    #                 cv2.FONT_HERSHEY_SIMPLEX,0.5,(0,0,255),1)

    # --- 4. Dán zoom biển số lên ngay phía trên (hoặc dưới nếu không đủ chỗ) chính chiếc xe chứa biển ---
    if best_plate is not None:
        _, plate_crop, plate_text, vehicle_bbox, plate_bbox = best_plate
        vx1, vy1, vx2, vy2 = vehicle_bbox
        pgx1, pgy1, pgx2, pgy2 = plate_bbox
        ph, pw = plate_crop.shape[:2]

        # tính kích thước zoom giữ tỉ lệ, scale = ZOOM_SCALE nhưng không quá 1/3 chiều rộng frame
        zw = int(pw * ZOOM_SCALE)
        zh = int(ph * ZOOM_SCALE)
        max_zw = int(frame_w * ZOOM_MAX_WIDTH_RATIO)
        if zw > max_zw:
            factor = max_zw / zw
            zw = max_zw
            zh = max(10, int(zh * factor))

        # resize zoom
        zoom = cv2.resize(plate_crop, (zw, zh), interpolation=cv2.INTER_CUBIC)

        # vị trí dán: cố gắng dán chính giữa phía trên vehicle bbox
        cx = (vx1 + vx2) // 2
        zx1 = cx - zw // 2
        zx2 = zx1 + zw

        margin = 6
        # dán phía trên xe
        zy2 = vy1 - margin
        zy1 = zy2 - zh

        # nếu không đủ chỗ trên (zy1 < 0) thì dán xuống dưới xe
        if zy1 < 0:
            zy1 = vy2 + margin
            zy2 = zy1 + zh

        # clamp trong frame theo trục x
        if zx1 < 0:
            zx1 = 2
            zx2 = zx1 + zw
        if zx2 > frame_w:
            zx2 = frame_w - 2
            zx1 = zx2 - zw

        # clamp theo trục y (nếu quá thì giảm kích thước hoặc bỏ)
        if zy1 < 0 or zy2 > frame_h:
            # nếu quá lớn, thử thu lại 1 nửa
            zw = max(40, zw // 2)
            zh = max(20, zh // 2)
            zoom = cv2.resize(plate_crop, (zw, zh), interpolation=cv2.INTER_CUBIC)
            cx = (vx1 + vx2) // 2
            zx1 = cx - zw // 2
            zx2 = zx1 + zw
            zy2 = vy1 - margin
            zy1 = zy2 - zh
            if zy1 < 0:
                zy1 = vy2 + margin
                zy2 = zy1 + zh
            # clamp x again
            zx1 = max(2, min(frame_w - zw - 2, zx1))
            zx2 = zx1 + zw

        # đảm bảo chỉ dán khi vùng trong frame hợp lệ
        if 0 <= zx1 < zx2 <= frame_w and 0 <= zy1 < zy2 <= frame_h:
            # vẽ nền sáng & viền để nổi bật
            cv2.rectangle(frame, (zx1-2, zy1-2), (zx2+2, zy2+2), (255,255,255), -1)  # nền trắng
            # dán zoom kép (chuyển nếu zoom là grayscale)
            if len(zoom.shape) == 2:
                zoom_color = cv2.cvtColor(zoom, cv2.COLOR_GRAY2BGR)
            else:
                zoom_color = zoom
            frame[zy1:zy2, zx1:zx2] = zoom_color
            # viền khung giống màu detect xanh dương
            cv2.rectangle(frame, (zx1, zy1), (zx2, zy2), (255,0,0), 2)

            # ==== HIỂN THỊ OCR TRONG KHUNG ZOOM VỚI NỀN MỜ ====
            overlay = frame.copy()
            text = str(plate_text)

            (font_w, font_h), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)

            # ô nền ngay trong khung zoom (góc dưới cùng)
            rect_x1 = zx1 + 4
            rect_y1 = zy2 - font_h - 8
            rect_x2 = rect_x1 + font_w + 6
            rect_y2 = zy2 - 4

            # đảm bảo không vượt ra ngoài khung zoom
            if rect_x2 > zx2:
                rect_x2 = zx2 - 2
            if rect_y2 > zy2:
                rect_y2 = zy2 - 2

            # nền trắng mờ
            cv2.rectangle(overlay, (rect_x1, rect_y1), (rect_x2, rect_y2), (255, 255, 255), -1)
            alpha = 0.6
            frame[rect_y1:rect_y2, rect_x1:rect_x2] = cv2.addWeighted(
                overlay[rect_y1:rect_y2, rect_x1:rect_x2], alpha,
                frame[rect_y1:rect_y2, rect_x1:rect_x2], 1 - alpha, 0
            )

            # chữ đỏ
            cv2.putText(frame, text, (rect_x1 + 2, rect_y2 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    # Hiển thị kết quả
    max_width = 1280  # chiều ngang tối đa
    h, w = frame.shape[:2]
    if w > max_width:
        scale = max_width / w
        frame_resized = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    else:
        frame_resized = frame

    cv2.imshow('output', frame_resized)
    if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()
