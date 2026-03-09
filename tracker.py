# ─── tracker.py ──────────────────────────────────────────────────────────────
# Procesează imagini și videouri din /input și salvează rezultatele în /output

import cv2
import numpy as np
from ultralytics import YOLO
from pathlib import Path

# ─── CONFIG ──────────────────────────────────────────────────────────────────
MODEL_PATH   = "runs/detect/drone_v1/weights/best.pt"
INPUT_FOLDER = "input"
OUTPUT_FOLDER = "output"
CONFIDENCE   = 0.2

# Zona restricționată — poligon în pixeli (ajustezi pentru rezoluția ta)
# Exemplu pentru un frame de 1280x720:
#   colț stânga-sus, dreapta-sus, dreapta-jos, stânga-jos
RESTRICTED_ZONE = np.array([
    [320, 180],
    [960, 180],
    [960, 540],
    [320, 540]
], dtype=np.int32)

# ─── HELPERS ─────────────────────────────────────────────────────────────────
def point_in_zone(cx, cy, zone):
    return cv2.pointPolygonTest(zone, (float(cx), float(cy)), False) >= 0

def draw_zone(frame, zone):
    overlay = frame.copy()
    cv2.fillPoly(overlay, [zone], (0, 0, 100))
    cv2.addWeighted(overlay, 0.25, frame, 0.75, 0, frame)
    cv2.polylines(frame, [zone], isClosed=True, color=(0, 0, 255), thickness=2)
    cv2.putText(frame, "ZONA RESTRICTIONATA",
                (zone[0][0] + 5, zone[0][1] - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2)

def draw_drone(frame, x1, y1, x2, y2, track_id, conf, in_zone):
    color = (0, 0, 255) if in_zone else (0, 255, 0)
    status = "⚠ RESTRICTIONAT" if in_zone else "OK"
    label = f"DRONA #{track_id}  {conf:.0%}  [{status}]"

    # Bounding box
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    # Background label
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
    cv2.rectangle(frame, (x1, y1 - th - 10), (x1 + tw + 4, y1), color, -1)
    cv2.putText(frame, label, (x1 + 2, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

    # Centru
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
    cv2.circle(frame, (cx, cy), 4, color, -1)

def draw_legend(frame):
    cv2.rectangle(frame, (10, 10), (280, 75), (30, 30, 30), -1)
    cv2.rectangle(frame, (10, 10), (280, 75), (200, 200, 200), 1)
    cv2.rectangle(frame, (18, 22), (40, 38), (0, 255, 0), -1)
    cv2.putText(frame, "In afara zonei", (48, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.rectangle(frame, (18, 50), (40, 66), (0, 0, 255), -1)
    cv2.putText(frame, "In zona restrictionata", (48, 63),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

# ─── PROCESARE IMAGINE ───────────────────────────────────────────────────────
def process_image(model, img_path, out_folder):
    frame = cv2.imread(img_path)
    if frame is None:
        print(f"  ⚠ Nu am putut citi: {img_path}")
        return

    results = model.predict(frame, conf=CONFIDENCE, verbose=False , imgsz=1280)[0]
    draw_zone(frame, RESTRICTED_ZONE)
    draw_legend(frame)

    for i, box in enumerate(results.boxes):
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        conf = float(box.conf[0])
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        in_zone = point_in_zone(cx, cy, RESTRICTED_ZONE)
        draw_drone(frame, x1, y1, x2, y2, i + 1, conf, in_zone)

    out_path = str(Path(out_folder) / (Path(img_path).stem + "_tracked.jpg"))
    cv2.imwrite(out_path, frame)
    print(f"  ✅ Salvat: {out_path}")

# ─── PROCESARE VIDEO ─────────────────────────────────────────────────────────
def process_video(model, video_path, out_folder):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"  ⚠ Nu am putut deschide: {video_path}")
        return

    w   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30

    out_path = str(Path(out_folder) / (Path(video_path).stem + "_tracked.mp4"))
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"  Procesez {frame_count} frame-uri...")

    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            break

        # model.track() = detecție + tracking ByteTrack (ID stabil între frame-uri)
        results = model.track(
            frame,
            persist=True,
            conf=CONFIDENCE,
            imgsz = 1280,
            tracker="bytetrack.yaml",
            verbose=False
        )[0]

        draw_zone(frame, RESTRICTED_ZONE)
        draw_legend(frame)

        if results.boxes is not None and results.boxes.id is not None:
            for box, track_id in zip(results.boxes, results.boxes.id.int().tolist()):
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                in_zone = point_in_zone(cx, cy, RESTRICTED_ZONE)
                draw_drone(frame, x1, y1, x2, y2, track_id, conf, in_zone)

        writer.write(frame)

        # Afișare live (opțional — comentează dacă rulezi headless)
        cv2.imshow("Drone Tracker", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            print("  Oprit manual.")
            break

    cap.release()
    writer.release()
    cv2.destroyAllWindows()
    print(f"  ✅ Salvat: {out_path}")

# ─── MAIN ────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    Path(OUTPUT_FOLDER).mkdir(exist_ok=True)
    model = YOLO(MODEL_PATH)
    print(f"✅ Model încărcat: {MODEL_PATH}\n")

    image_ext = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    video_ext = {".mp4", ".avi", ".mov", ".mkv"}

    files = list(Path(INPUT_FOLDER).iterdir())
    print(f"Găsite {len(files)} fișiere în /{INPUT_FOLDER}\n")

    for f in files:
        ext = f.suffix.lower()
        print(f"→ {f.name}")
        if ext in image_ext:
            process_image(model, str(f), OUTPUT_FOLDER)
        elif ext in video_ext:
            process_video(model, str(f), OUTPUT_FOLDER)
        else:
            print(f"  ⚠ Format necunoscut, sărit.")

    print("\n🎯 Procesare completă! Rezultate în /output")