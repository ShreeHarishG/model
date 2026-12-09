# Human Detection — HUM-01 CCTV Detection, Tracking & Electron Console

Self-contained pipeline for **HUM-01 (Human Safety & Behaviour — Human Detection)**:
- **Detector**: Ultralytics YOLO11n (`imgsz=960`) trained for single-class `0: person` long-distance CCTV detection
- **Multi-Object Tracker**: BoT-SORT (`botsort_cctv.yaml`, default) / ByteTrack (`bytetrack_cctv.yaml`) with persistent track IDs, trajectory trails, and dwell time
- **Zone & Line Analytics**: Polygon/rectangle intrusion zones + directional In/Out line-crossing counters
- **Desktop App**: Electron Video Analytics Console (`desktop/`) backed by FastAPI (`backend/server.py`)

## Clean Submission Layout

The heavy WiderPerson dataset (`train/`, `valid/`, `test/`, `backups/`, ~1.30 GB) was moved out of `human_detection/` to:
`W:\Tfrenzy\model\_datasets\widerperson_human\`

When zipping/submitting `human_detection/`, you can also exclude generated artifacts/caches (`desktop/node_modules/`, `runs/`, `models/pretrained/`).

## Folder Structure

```text
human_detection/
├── backend/server.py                  # FastAPI RTSP / Video / Webcam inference & stream manager
├── config/                           # Tracker YAML (botsort_cctv.yaml, bytetrack_cctv.yaml) & settings.yaml
├── desktop/                           # Electron Video Analytics Console UI
├── models/best.pt & best.onnx         # 10-epoch WiderPerson YOLO11n + ONNX weights
├── scripts/
│   ├── common.py                      # Shared config, device, and path helpers (required at runtime)
│   ├── prepare_widerperson_human.py   # Backup 3-class labels & merge to 0: person + audit
│   ├── convert_odgt_to_yolo.py        # Optional .odgt -> YOLO .txt converter
│   ├── train_yolo11.py                # GPU training (CUDA + AMP + AutoBatch + CCTV augs)
│   ├── evaluate_human_detector.py     # Benchmark best.pt vs COCO yolo11n.pt (incl. small/distant recall)
│   ├── evaluate_tracking.py           # ByteTrack / BoT-SORT tracking & zone/line benchmark
│   ├── export_onnx.py                 # Export best.pt -> best.onnx & verify ONNX Runtime parity
│   ├── package_submission.py          # Build portable zip (models + desktop + runtime scripts)
│   └── predict_sample.py              # Standard & --sliced tiled CCTV inference
├── src/analytics_engine.py            # Person tracking, zone intrusion, directional line crossing
├── data.yaml                          # Points to ../_datasets/widerperson_human
├── requirements.txt                   # Python dependencies for target machine setup
├── launch_console.ps1                 # Windows auto-setup (.venv + npm) & Electron console launcher
├── launch_console.sh                  # Linux/macOS auto-setup (.venv + npm) & Electron console launcher
├── run_human_detection.py             # Standalone CLI human detection + BoT-SORT runner
└── train_full_4050.ps1                # Full 40-epoch RTX 4050 training + eval + ONNX export
```

## Run on Another System (Portable Zip)

Prerequisites on target machine: **Python 3.10–3.12** and **Node.js 18+**.

### Windows (PowerShell)
```powershell
Expand-Archive human_detection_submission.zip -DestinationPath .\app
cd .\app\human_detection

# First run creates .venv, installs CUDA/CPU Python packages + Electron dependencies, and starts UI:
.\launch_console.ps1

# Or run standalone CLI without Electron:
.\.venv\Scripts\python.exe run_human_detection.py --source path\to\video.mp4 --save tracked.mp4 --show
```

### Linux / macOS (Bash)
```bash
unzip human_detection_submission.zip -d ./app
cd ./app/human_detection

chmod +x launch_console.sh
./launch_console.sh
```

## Quickstart (Dev Workspace)

Reusing the shared CUDA 12.4 environment (`W:\Tfrenzy\zbehaviour detection\venv\Scripts\python.exe`):

```powershell
cd W:\Tfrenzy\model\human_detection

# 1. Run standalone Python script (no Electron/FastAPI required)
& "W:\Tfrenzy\zbehaviour detection\venv\Scripts\python.exe" run_human_detection.py --source path\to\video.mp4 --show

# 2. Launch Electron Video Analytics Console (YOLO11 + BoT-SORT + Zones/Lines)
.\launch_console.ps1

# 3. Run full 40-epoch RTX 4050 training + test evaluation + ONNX export
.\train_full_4050.ps1

# 4. Benchmark ByteTrack/BoT-SORT tracking + zone/line counts on a video or test image sequence
& "W:\Tfrenzy\zbehaviour detection\venv\Scripts\python.exe" scripts\evaluate_tracking.py --source ..\_datasets\widerperson_human\test\images --max-frames 30
```
