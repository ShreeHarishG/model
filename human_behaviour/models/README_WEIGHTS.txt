Human Safety & Behaviour — Bundled Model Weights
=================================================

Included models:
1. person_cctv.pt  - Fine-tuned YOLO11n WiderPerson CCTV person detector (distant/plant workers)
2. person_coco.pt  - COCO pretrained YOLO11n (close-up class 0 person + class 67 cell phone fallback)
3. pose.pt         - YOLO11n-Pose (17-keypoint COCO skeleton for HUM-04 Man Down & wrist/ear association)
4. phone.pt        - Fine-tuned workplace mobile phone detector (class 0: cell phone)
5. fall_down/      - D-FINE SafeTensors fall detector (`DFineForObjectDetection`: person / fallen_person)

Optional override:
- fall_best.pt     - If provided instead of fall_down/, custom YOLO Fall Detection weights are loaded cleanly.
