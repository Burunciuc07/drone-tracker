# ─── train.py ────────────────────────────────────────────────────────────────
# Rulează o singură dată pentru a antrena modelul pe dataset-ul tău de drone
import os
import platform

if platform.system() == "Windows":
    import ctypes
    from importlib.util import find_spec
    try:
        if (spec := find_spec("torch")) and spec.origin and os.path.exists(
            dll_path := os.path.join(os.path.dirname(spec.origin), "lib", "c10.dll")
        ):
            ctypes.CDLL(os.path.normpath(dll_path))
    except Exception:
        pass

from ultralytics import YOLO
import yaml
import os

# ─── CONFIG ──────────────────────────────────────────────────────────────────
DATASET_PATH = "dataset"          # folderul tău cu train/ valid/ test/
MODEL_BASE   = "yolov8n.pt"       # nano=rapid; schimbă cu yolov8s.pt pentru mai multă precizie
EPOCHS       = 50
IMG_SIZE     = 640
BATCH        = 16
DEVICE       = "cpu"                # 0=GPU; "cpu" dacă nu ai GPU

# ─── Generează data.yaml automat ─────────────────────────────────────────────
data_yaml = {
    "path": os.path.abspath(DATASET_PATH),
    "train": "train/images",
    "val":   "valid/images",
    "test":  "test/images",
    "nc": 1,
    "names": ["drone"]
}

yaml_path = os.path.join(DATASET_PATH, "data.yaml")
with open(yaml_path, "w") as f:
    yaml.dump(data_yaml, f, default_flow_style=False)

print(f"data.yaml generat la: {yaml_path}")

# ─── Antrenare ────────────────────────────────────────────────────────────────
model = YOLO(MODEL_BASE)

results = model.train(
    data=yaml_path,
    epochs=EPOCHS,
    imgsz=IMG_SIZE,
    batch=BATCH,
    name="drone_v1",
    device=DEVICE,
    patience=15,          # oprire timpurie dacă nu se îmbunătățește
    augment=True,         # augmentare automată (flip, mosaic, etc.)
    plots=True            # salvează grafice de loss/mAP
)

print("\n✅ Antrenare finalizată!")
print(f"   Model salvat la: runs/detect/drone_v1/weights/best.pt")
print(f"   Grafice:         runs/detect/drone_v1/results.png")