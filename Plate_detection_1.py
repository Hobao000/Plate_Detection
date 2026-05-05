import cv2, re
import numpy as np
from ultralytics import YOLO
import pytesseract
import torch

# --- Config ---
VIDEO_PATH = "highway.mkv"
VEHICLE_MODEL = "yolov8n.pt"
PLATE_MODEL   = "license_plate_detector.pt"
PLATE_REGEX   = r"[0-9A-Z\-]{4,10}"

ZOOM_SCALE = 2.0
ZOOM_MAX_WIDTH_RATIO = 0.33
UPSCALE_MIN_W = 120
PLATE_CONF_THRESHOLD = 40.0
PLATE_ALLOWLIST = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-"

device = 'cuda' if torch.cuda.is_available() else 'cpu'

# --- GPU clean plate (EU logo) ---
def clean_plate_region_gpu(plate_img, device='cuda'):
    """
    Clean vùng xanh EU logo bằng GPU và convert sang grayscale
    """
    if plate_img is None or plate_img.size == 0:
        return plate_img

    # BGR -> RGB normalized
    plate_tensor = torch.from_numpy(plate_img.astype(np.float32)/255.0).to(device)
    plate_tensor = plate_tensor.permute(2,0,1).unsqueeze(0)  # [1,3,H,W]

    r, g, b = plate_tensor[:,0:1], plate_tensor[:,1:2], plate_tensor[:,2:3]
    maxc = torch.max(torch.cat([r,g,b], dim=1), dim=1, keepdim=True)[0]
    minc = torch.min(torch.cat([r,g,b], dim=1), dim=1, keepdim=True)[0]
    delta = maxc - minc + 1e-6

    hue = torch.zeros_like(maxc)
    mask_r = (maxc==r)
    mask_g = (maxc==g)
    mask_b = (maxc==b)
    hue[mask_r] = ((g-b)/delta)[mask_r] % 6
    hue[mask_g] = ((b-r)/delta + 2)[mask_g]
    hue[mask_b] = ((r-g)/delta + 4)[mask_b]
    hue = hue / 6  # normalized 0-1

    sat = delta / (maxc + 1e-6)
    val = maxc

    hsv = torch.cat([hue, sat, val], dim=1)  # [1,3,H,W]

    lower_h = 85/360
    upper_h = 135/360
    lower_s = 0.23
    lower_v = 0.2
    mask = (hsv[:,0:1] >= lower_h) & (hsv[:,0:1] <= upper_h) & (hsv[:,1:2] >= lower_s) & (hsv[:,2:3] >= lower_v)

    # grayscale
    gray = 0.299*r + 0.587*g + 0.114*b
    gray[mask] = 1.0

    gray = (gray.squeeze(0).squeeze(0)*255).clamp(0,255).byte().cpu().numpy()
    return gray

# --- OCR ---
def preprocess_plate(plate_img):
    if plate_img is None or plate_img.size == 0:
        return None
    gray = clean_plate_region_gpu(plate_img, device=device)
    # CLAHE và upscale
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    gray = clahe.apply(gray)
    h, w = gray.shape
    if w < UPSCALE_MIN_W:
        scale = int(np.ceil(UPSCALE_MIN_W / w))
        gray = cv2.resize(gray, (w*scale, h*scale), interpolation=cv2.INTER_CUBIC)
    gray = cv2.GaussianBlur(gray, (3,3), 0)
    return gray

def ocr_plate(plate_img):
    proc = preprocess_plate(plate_img)
    if proc is None or proc.size == 0:
        return "", 0.0

    cfg = f"--psm 7 -c tessedit_char_whitelist={PLATE_ALLOWLIST}"
    data = pytesseract.image_to_data(proc, output_type=pytesseract.Output.DICT, config=cfg)

    candidates = []
    for t, c in zip(data.get('text', []), data.get('conf', [])):
        txt = str(t).strip().upper()
        if txt == "": continue
        try: conf = float(c)
        except: conf = 0.0
        candidates.append((txt, conf))

    if not candidates: return "", 0.0

    agg = {}
    for txt, conf in candidates:
        if txt not in agg: agg[txt] = []
        agg[txt].append(conf)
    avg_conf = {txt: np.mean(confs) for txt, confs in agg.items()}

    best_text = max(avg_conf, key=avg_conf.get)
    best_conf = avg_conf[best_text]
    return best_text, best_conf

# --- Load YOLOv8 models ---
vehicle_model = YOLO(VEHICLE_MODEL).to(device)
plate_model   = YOLO(PLATE_MODEL).to(device)

cap = cv2.VideoCapture(VIDEO_PATH)
fps = int(cap.get(cv2.CAP_PROP_FPS)) if cap.get(cv2.CAP_PROP_FPS) > 0 else 30

final_plate = {}
count = 0

while True:
    ret, frame = cap.read()
    if not ret: break
    count += 1
    step = max(1, fps // 10)
    if count % step != 0: continue

    results = vehicle_model.track(source=frame, conf=0.35, persist=True, tracker="bytetrack.yaml")
    plate_candidates = []
    frame_h, frame_w = frame.shape[:2]

    for r in results:
        for box in r.boxes:
            oid = int(box.id[0]) if hasattr(box, 'id') else None
            x1,y1,x2,y2 = map(int, box.xyxy[0].tolist())
            cls = int(box.cls[0])
            label = {2:'car',3:'motorbike',5:'bus',7:'truck'}.get(cls,'veh')

            cv2.rectangle(frame, (x1,y1),(x2,y2),(0,255,0),2)
            cv2.putText(frame,label,(x1,y1-5),cv2.FONT_HERSHEY_SIMPLEX,0.5,(0,255,0),1)

            vehicle_crop = frame[y1:y2, x1:x2]
            if vehicle_crop.size == 0: continue

            plate_results = plate_model(vehicle_crop, conf=0.5)
            if not plate_results or len(plate_results[0].boxes)==0: continue

            plate_box = max(plate_results[0].boxes, key=lambda b: (b.xyxy[0][2]-b.xyxy[0][0])*(b.xyxy[0][3]-b.xyxy[0][1]))
            px1,py1,px2,py2 = map(int, plate_box.xyxy[0].tolist())
            px1g, py1g = x1+px1, y1+py1
            px2g, py2g = x1+px2, y1+py2
            plate_crop = frame[py1g:py2g, px1g:px2g].copy()
            if plate_crop.size == 0: continue

            text, conf = ocr_plate(plate_crop)
            if oid is not None:
                if oid not in final_plate or conf > final_plate[oid][1]:
                    final_plate[oid] = (text, conf)

            cv2.rectangle(frame,(px1g,py1g),(px2g,py2g),(255,0,0),2)
            if text:
                cv2.putText(frame,f"{text} ({conf:.0f})",(px1g,py1g-6),cv2.FONT_HERSHEY_SIMPLEX,0.6,(255,0,0),2)

            plate_candidates.append((text, plate_crop, (x1,y1,x2,y2),(px1g,py1g,px2g,py2g)))

    # --- Zoom plate + overlay text ---
    for text, plate_crop, vehicle_bbox, plate_bbox in plate_candidates:
        vx1,vy1,vx2,vy2 = vehicle_bbox
        ph,pw = plate_crop.shape[:2]

        zw = int(pw*ZOOM_SCALE)
        zh = int(ph*ZOOM_SCALE)
        max_zw = int(frame_w*ZOOM_MAX_WIDTH_RATIO)
        if zw>max_zw:
            factor = max_zw/zw
            zw = max_zw
            zh = max(10,int(zh*factor))
        zoom = cv2.resize(plate_crop,(zw,zh),interpolation=cv2.INTER_CUBIC)
        zoom_color = cv2.cvtColor(zoom, cv2.COLOR_GRAY2BGR) if len(zoom.shape)==2 else zoom

        margin=4
        zx1 = vx1+margin
        zy1 = vy1+margin
        zx2 = zx1+zw
        zy2 = zy1+zh
        if zx2>frame_w: zx2=frame_w-2; zx1=zx2-zw
        if zy2>frame_h: zy2=frame_h-2; zy1=zy2-zh
        if 0<=zx1<zx2<=frame_w and 0<=zy1<zy2<=frame_h:
            cv2.rectangle(frame,(zx1-2,zy1-2),(zx2+2,zy2+2),(255,255,255),-1)
            frame[zy1:zy2,zx1:zx2] = zoom_color
            cv2.rectangle(frame,(zx1,zy1),(zx2,zy2),(255,0,0),2)

        text = str(text)
        (tw,th),baseline = cv2.getTextSize(text,cv2.FONT_HERSHEY_SIMPLEX,0.7,2)
        text_x = vx2 - tw - margin
        text_y = vy1 + th + margin
        overlay = frame.copy()
        cv2.rectangle(overlay,(text_x-2,text_y-th-4),(text_x+tw+4,text_y+baseline),(255,255,255),-1)
        alpha=0.5
        frame[text_y-th-4:text_y+baseline,text_x-2:text_x+tw+4] = cv2.addWeighted(
            overlay[text_y-th-4:text_y+baseline,text_x-2:text_x+tw+4],
            alpha,
            frame[text_y-th-4:text_y+baseline,text_x-2:text_x+tw+4],
            1-alpha,0
        )
        cv2.putText(frame,text,(text_x,text_y),cv2.FONT_HERSHEY_SIMPLEX,0.7,(255,0,0),2)

    max_width = 1280
    h,w = frame.shape[:2]
    frame_resized = cv2.resize(frame,None,fx=max_width/w,fy=max_width/w,interpolation=cv2.INTER_AREA) if w>max_width else frame
    cv2.imshow('output', frame_resized)
    if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()
