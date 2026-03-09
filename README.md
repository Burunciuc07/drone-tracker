# Drone Tracker with Restricted Zone Detection

Real-time drone detection and tracking system using YOLOv8, with automatic color-coded alerts for restricted zone violations. Built with Ultralytics YOLO and OpenCV.

![Python](https://img.shields.io/badge/python-3.8+-blue.svg)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-00FFFF.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)

## Features

- **Real-time drone detection** using YOLOv8 (nano/small variants)
- **Multi-drone tracking** with stable ID assignment (ByteTrack)
- **Restricted zone monitoring** with color-coded bounding boxes:
  - 🟢 Green: Drone outside restricted zone
  - 🔴 Red: Drone inside restricted zone
- **Support for images and videos** (MP4, AVI, MOV)
- **Custom dataset training** with automatic data.yaml generation
- **GPU and CPU support** with easy device switching

## Demo

```
┌─────────────────────────────────────┐
│  🟢 DRONE #1 [OK]                  │
│  🔴 DRONE #2 [⚠ RESTRICTED]        │
│  Restricted Zone (red polygon)      │
└─────────────────────────────────────┘
```

## Project Structure

```
drone-tracker/
├── train.py              # Model training script
├── tracker.py            # Detection & tracking script
├── dataset/
│   ├── train/
│   │   ├── images/       # Training images
│   │   └── labels/       # YOLO format annotations (.txt)
│   ├── valid/
│   │   ├── images/       # Validation images
│   │   └── labels/       # Validation annotations
│   └── test/
│       ├── images/       # Test images
│       └── labels/       # Test annotations
├── input/                # Place images/videos here for processing
├── output/               # Processed results saved here
└── runs/                 # Training results and model weights
    └── detect/
        └── drone_v1/
            └── weights/
                └── best.pt  # Trained model
```

## Installation

### Prerequisites

- Python 3.8+
- NVIDIA GPU (optional, but recommended for training)
- CUDA 11.x or 12.x (if using GPU)

### Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/YOUR_USERNAME/drone-tracker.git
   cd drone-tracker
   ```

2. **Create virtual environment:**
   ```bash
   python -m venv .venv
   
   # Windows
   .venv\Scripts\activate
   
   # Linux/Mac
   source .venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install ultralytics opencv-python pyyaml
   ```

4. **Optional: Install SAHI for small object detection**
   ```bash
   pip install sahi
   ```

## Usage

### 1. Prepare Your Dataset

Organize your dataset in YOLO format:

```
dataset/
├── train/
│   ├── images/
│   │   ├── drone001.jpg
│   │   └── ...
│   └── labels/
│       ├── drone001.txt
│       └── ...
```

Each label file contains bounding boxes in YOLO format:
```
0 0.5 0.5 0.2 0.3
```
(class_id center_x center_y width height - all normalized 0-1)

**Or download a pre-annotated dataset from Roboflow Universe:**
- Example: [Drone Detection Dataset](https://universe.roboflow.com/computer-vision-yxj4a/drone-detection-oqauc)

### 2. Train the Model

```bash
python train.py
```

**Configuration options in `train.py`:**
- `DEVICE = "cpu"` or `DEVICE = 0` (for GPU)
- `EPOCHS = 50` (adjust based on dataset size)
- `BATCH = 16` (reduce if out of memory)
- `IMG_SIZE = 640` or `1280` (higher for small drones)

Training outputs:
- Model weights: `runs/detect/drone_v1/weights/best.pt`
- Training graphs: `runs/detect/drone_v1/results.png`

### 3. Run Detection & Tracking

Place your test images or videos in the `input/` folder, then run:

```bash
python tracker.py
```

Results will be saved in `output/` with:
- Bounding boxes around detected drones
- Unique tracking IDs
- Color-coded zone status (green/red)
- Restricted zone overlay

### 4. Customize Restricted Zone

Edit `RESTRICTED_ZONE` in `tracker.py` to match your frame resolution:

```python
# For 1280x720 resolution - central zone
RESTRICTED_ZONE = np.array([
    [320, 180],   # top-left
    [960, 180],   # top-right
    [960, 540],   # bottom-right
    [320, 540]    # bottom-left
], dtype=np.int32)
```

## Configuration

### Training Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `EPOCHS` | 50 | Number of training epochs |
| `IMG_SIZE` | 640 | Input image size (use 1280 for small objects) |
| `BATCH` | 16 | Batch size (reduce if OOM) |
| `DEVICE` | `"cpu"` | Device: `"cpu"`, `0` (GPU 0), or `[0,1]` (multi-GPU) |

### Inference Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `CONFIDENCE` | 0.35 | Detection confidence threshold (lower = more detections) |
| `imgsz` | 640 | Inference image size (use 1280 for small drones) |

## Performance Tips

### For Small Drones

If drones become too small and aren't detected:

1. **Increase inference resolution** (no retraining needed):
   ```python
   # In tracker.py
   results = model.track(frame, persist=True, conf=0.2, imgsz=1280, ...)
   ```

2. **Use SAHI (Sliced Inference)** for extreme small objects:
   ```bash
   pip install sahi
   ```
   See [SAHI integration guide](https://docs.ultralytics.com/guides/sahi-tiled-inference/)

3. **Retrain with higher resolution**:
   ```python
   # In train.py
   IMG_SIZE = 1280
   ```

### GPU Acceleration

If `torch.cuda.is_available()` returns `False`:

1. Install PyTorch with CUDA support:
   ```bash
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
   ```

2. Verify GPU detection:
   ```bash
   python -c "import torch; print(torch.cuda.is_available())"
   ```

## Dataset Sources

Free drone datasets for training:

- **Roboflow Universe**: [universe.roboflow.com](https://universe.roboflow.com)
- **Kaggle Drone Datasets**: Search "drone detection"
- **Custom annotation**: Use [Label Studio](https://labelstud.io) or Roboflow

## Troubleshooting

| Issue | Solution |
|-------|----------|
| `torch.cuda.is_available() = False` | Install PyTorch with CUDA: `pip install torch --index-url https://download.pytorch.org/whl/cu124` |
| DLL initialization failed (Windows) | Install [VC++ Redistributable](https://aka.ms/vc14/vc_redist.x64.exe) |
| Small drones not detected | Use `imgsz=1280` and `conf=0.2` in `tracker.py` |
| Out of memory during training | Reduce `BATCH` size in `train.py` |

## Technologies Used

- **[Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)** - State-of-the-art object detection
- **[OpenCV](https://opencv.org/)** - Computer vision library
- **[ByteTrack](https://github.com/ifzhang/ByteTrack)** - Multi-object tracking (built into Ultralytics)
- **Python 3.8+** - Core programming language

## Roadmap

- [ ] Add web interface for live camera streams
- [ ] Implement alert system (email/SMS on zone violation)
- [ ] Support for multiple restricted zones
- [ ] 3D trajectory visualization
- [ ] Export tracking data to CSV/JSON

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the project
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- [Ultralytics](https://ultralytics.com/) for YOLOv8
- [Roboflow](https://roboflow.com/) for dataset hosting
- ByteTrack team for tracking algorithm

## Contact


Burunciuc Carmen
Project Link: [https://github.com/\Burunciuc07/drone-tracker](https://github.com/Burunciuc07/drone-tracker)

---

**Note:** This is a research/educational project. For production drone detection systems, ensure compliance with local regulations and privacy laws.