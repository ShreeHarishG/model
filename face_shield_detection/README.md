# Face Shield Detection — YOLOv11 PPE Training & Inference

Dedicated project folder under `W:\Tfrenzy\model\face_shield_detection\` using the Roboflow `face-shield` v1 dataset organized at `../_datasets/face_shield/`.

## Dataset Summary (`_datasets/face_shield`)
- **Classes**: `1` (`0: Face Shield`)
- **Splits**: `train` (`659` images), `valid` (`193` images), `test` (`103` images) — `955` images total (`1,038` bounding boxes)

## Folder Structure
```text
face_shield_detection/
├── config/settings.yaml             # Training (YOLO11n, 640px, AutoBatch 0.75) & eval settings
├── data.yaml                        # Dataset manifest pointing to W:/Tfrenzy/model/_datasets/face_shield
├── models/                          # Trained weights (best.pt, best.onnx, model_metadata.json)
├── outputs/                         # Dataset audit, test eval, ONNX parity, sample predictions
├── scripts/
│   ├── common.py                    # Shared config, dataset path, and CUDA device helpers
│   ├── audit_dataset.py             # Validate splits, box bounds, and scale distribution
│   ├── train_yolo11.py              # CUDA + AMP + AutoBatch YOLO11 training on RTX 4050
│   ├── evaluate_detector.py         # Held-out test evaluation (mAP@50, mAP@50-95, P/R/F1)
│   ├── export_onnx.py               # ONNX export + ONNX Runtime box-IoU verification
│   └── predict_sample.py            # Annotated test image inference
├── src/detector.py                  # Shared full-frame & batched tiled CCTV FaceShieldDetector
├── requirements.txt                 # Runtime/training Python dependencies
├── run_face_shield_detection.py     # Standalone runner for images, videos, RTSP, or webcam (0)
└── train_4050.ps1                   # One-click audit -> CUDA train -> test eval -> ONNX export
```

## Quickstart (RTX 4050 CUDA)

Using the universal PyTorch CUDA virtual environment (`W:\venv\Scripts\python.exe`):

```powershell
cd W:\Tfrenzy\model\face_shield_detection

# 1. Full pipeline: audit dataset + 80-epoch RTX 4050 training + test eval + ONNX export
.\train_4050.ps1

# 2. Custom epoch count or model variant (e.g., yolo11s.pt or yolo11m.pt)
.\train_4050.ps1 -Epochs 100 -Model yolo11n.pt

# 3. Run trained model on an image, video, RTSP stream, or webcam (0)
& "W:\venv\Scripts\python.exe" run_face_shield_detection.py --source path\to\video.mp4 --save outputs\shield_out.mp4 --show
```
