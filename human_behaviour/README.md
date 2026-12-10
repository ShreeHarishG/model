# Human Safety & Behaviour (`human_behaviour`)

Unified module combining **HUM-01 .. HUM-05** in a single folder and Electron Desktop Console, with **individual clickable/unclickable toggles** for every feature:

- **HUM-01 · Human Detection**: Hybrid [person_cctv.pt](models/person_cctv.pt) (distant/plant CCTV) + [person_coco.pt](models/person_coco.pt) (close-ups & near-camera views)
- **HUM-02 · Person Tracking**: BoT-SORT (`botsort_cctv.yaml`, default) / ByteTrack (`bytetrack_cctv.yaml`) persistent track IDs & motion trails
- **HUM-03 · Fall Detection**: [fall_down](models/fall_down) (`DFineForObjectDetection` SafeTensors detecting `fallen_person`) with optional [fall_best.pt](models/fall_best.pt) YOLO override
- **HUM-04 · Man Down Detection**: [pose.pt](models/pose.pt) (`yolo11n-pose.pt`) 17-keypoint skeleton tilt/aspect + motionless lying duration state machine
- **HUM-05 · Mobile Phone Usage**: [phone.pt](models/phone.pt) (`workplace_phone_best.pt`) + COCO `class 67` cell-phone detector in upper-body ROIs + prohibited zone & dwell rules
- **Zone Intrusion & Line Crossing**: Polygon/rectangle intrusion alerts + directional In/Out counting

## Quickstart (`W:\venv\Scripts\python.exe`)

```powershell
cd W:\Tfrenzy\model\human_behaviour

# 1. Launch Electron Desktop Console (toggle any feature live on/off per stream)
.\launch_console.ps1

# 2. Run standalone CLI (example: test mobile phone + tracking, disable Man Down)
& "W:\venv\Scripts\python.exe" run_human_behaviour.py --source path\to\video.mp4 --no-man-down --save outputs\out.mp4 --show
```
