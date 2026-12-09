# Tfrenzy Model Training Workspace

Central workspace for training, evaluating, and exporting Tfrenzy computer-vision models. Each model lives in its own self-contained folder with its dataset prep, training pipeline, evaluation reports, and exported weights.

## Models

| Folder | Task | Architecture | Dataset | Status |
|---|---|---|---|---|
| [`human_detection/`](human_detection/README.md) | Long-distance CCTV Human (`person`) detection | Ultralytics YOLO11n (`imgsz=960`) | WiderPerson (21,600 images, merged `0: person`) | Active |
