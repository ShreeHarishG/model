# Face Shield PPE Detection — Analytics Engine & Electron Console

Self-contained pipeline for **PPE Face Shield Detection & Compliance**:
- **Two-Stage Detector** (`src/detector.py`): Stage 1 detects workers (`models/person_cctv.pt` + `models/person_coco.pt`), Stage 2 inspects portrait-safe head/upper-body ROIs with `models/best.pt` (`YOLO11n`, `imgsz=640`)
- **PPE Tracking & Zone Analytics** (`src/analytics_engine.py`): BoT-SORT (`botsort_cctv.yaml`, default) / ByteTrack (`bytetrack_cctv.yaml`) tracking with Mandatory Shield Zone violation alerts, dwell timer, and In/Out line counters
- **Desktop App**: Electron Face Shield PPE Console (`desktop/`) backed by FastAPI (`backend/server.py`)

## Folder Structure
```text
face_shield_detection/
├── backend/server.py                  # FastAPI RTSP / Video / Webcam inference & stream manager
├── config/
│   ├── botsort_cctv.yaml              # CCTV-tuned BoT-SORT tracker config
│   ├── bytetrack_cctv.yaml            # CCTV-tuned ByteTrack tracker config
│   └── settings.yaml                  # Training, evaluation, tracking, and ONNX export settings
├── desktop/                           # Electron Face Shield PPE Console UI
├── models/
│   ├── best.pt & best.onnx            # Retrained Face Shield detector (balanced pos + neg)
│   ├── person_cctv.pt                 # Bundled Stage 1 CCTV worker detector
│   ├── person_coco.pt                 # Bundled Stage 1 close-up person detector
│   └── model_metadata.json            # Training summary & metrics
├── scripts/
│   ├── common.py                      # Shared config, dataset path, and CUDA device helpers
│   ├── prepare_negative_dataset.py    # Build balanced pos + human-ROI neg dataset
│   ├── audit_dataset.py               # Validate splits, box bounds, and scale distribution
│   ├── train_yolo11.py                # CUDA + AMP + AutoBatch YOLO11 training on RTX 4050
│   ├── evaluate_detector.py           # Test evaluation + bare-face negative FP rate
│   ├── export_onnx.py                 # ONNX export + ONNX Runtime box-IoU verification
│   ├── package_submission.py          # Build standalone distribution folder
│   └── predict_sample.py              # Annotated test image inference
├── src/
│   ├── detector.py                    # TwoStageFaceShieldDetector & FaceShieldDetector
│   └── analytics_engine.py            # BoT-SORT/ByteTrack + PPE zone violations + line crossing
├── data.yaml                          # Points to ../_datasets/face_shield_balanced
├── launch_console.ps1                 # Windows auto-setup (.venv + npm) & Electron launcher
├── launch_console.sh                  # Linux/macOS auto-setup (.venv + npm) & Electron launcher
├── requirements.txt                   # Runtime/training Python dependencies
├── run_face_shield_detection.py       # Standalone CLI video/RTSP/webcam runner
└── train_4050.ps1                     # One-click audit -> CUDA train -> test eval -> ONNX export
```

## Run Standalone (`face_shield_detection_submission/` on Another System)

Prerequisites: **Python 3.10–3.12** and **Node.js 18+**.

```powershell
cd face_shield_detection_submission

# Launch Electron Face Shield PPE Console (auto-creates .venv & installs Electron on first run)
.\launch_console.ps1

# Or run standalone CLI on a video / webcam:
& "W:\venv\Scripts\python.exe" run_face_shield_detection.py --source path\to\video.mp4 --save outputs\shield_out.mp4 --show
```

(On Linux/macOS: `chmod +x launch_console.sh && ./launch_console.sh`.)
