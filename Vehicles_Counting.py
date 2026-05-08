import cv2
import time
import threading
from ultralytics import YOLO

# CONFIG
ESP32_URL = "http://192.168.1.100:81/stream"  # GANTI IP

model = YOLO("yolov8n.pt")

LINE_Y = 320
FRAME_SKIP = 2

VEHICLE_CLASSES = [2, 3, 5, 7]  # car, motorcycle, bus, truck


# GLOBAL VARIABLES

latest_frame = None
lock = threading.Lock()

track_memory = {}  # {id: last_position}
counted_ids = set()

count = {
    "car": 0,
    "motorcycle": 0,
    "bus": 0,
    "truck": 0
}

# THREAD: GRAB FRAME

def grab_frames():
    global latest_frame

    cap = cv2.VideoCapture(ESP32_URL)

    while True:
        ret, frame = cap.read()
        if not ret:
            continue

        with lock:
            latest_frame = frame


# START THREAD

threading.Thread(target=grab_frames, daemon=True).start()


# MAIN LOOP

frame_id = 0

while True:

    with lock:
        if latest_frame is None:
            continue
        frame = latest_frame.copy()

    frame_id += 1

    # SKIP FRAME (BIAR TIDAK LAG)
    if frame_id % FRAME_SKIP != 0:
        continue

    frame = cv2.resize(frame, (640, 480))

    results = model(frame, verbose=False)[0]

    for box in results.boxes:
        cls = int(box.cls[0])
        conf = float(box.conf[0])

        if cls not in VEHICLE_CLASSES:
            continue

        x1, y1, x2, y2 = map(int, box.xyxy[0])
        cx = int((x1 + x2) / 2)
        cy = int((y1 + y2) / 2)

        label = model.names[cls]

        # ID sederhana berbasis centroid + class
        obj_id = f"{cls}_{cx//20}_{cy//20}"

        # TRACK MEMORY UPDATE
        if obj_id not in track_memory:
            track_memory[obj_id] = cy

        prev_y = track_memory[obj_id]
        track_memory[obj_id] = cy

        # CROSSING LOGIC (STABLE VERSION)
        if prev_y < LINE_Y and cy >= LINE_Y:
            if obj_id not in counted_ids:
                counted_ids.add(obj_id)

                if label in count:
                    count[label] += 1

        # DRAW BOX
        cv2.rectangle(frame, (x1,y1), (x2,y2), (0,255,0), 2)
        cv2.circle(frame, (cx,cy), 3, (0,0,255), -1)
        cv2.putText(frame, label, (x1,y1-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 2)

    # LINE
    cv2.line(frame, (0, LINE_Y), (640, LINE_Y), (0,0,255), 2)

    # COUNTER DISPLAY
    y = 30
    for k, v in count.items():
        cv2.putText(frame, f"{k}: {v}", (10,y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)
        y += 30

    cv2.imshow("ESP32 Vehicle Counting - FINAL", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cv2.destroyAllWindows()