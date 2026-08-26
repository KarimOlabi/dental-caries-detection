"""
Stage 2 training: YOLOv8m detection on 4 disease classes
(Caries, Deep Caries, Periapical Lesion, Impacted).

Hyperparameters as reported in the GENG490 project report (Table:
Training Hyperparameters, Stage 2 column). Best epoch: 41/71 (early
stop, patience 30). Results: 97.9% caries mAP50, 63.2% overall mAP50
(DENTEX val).
"""

import torch
from ultralytics import YOLO

print("CUDA available:", torch.cuda.is_available())

model = YOLO("yolov8m.pt")  # detection, NOT seg

model.train(
    data="datasets/disease_yolo/data.yaml",
    epochs=150,
    patience=30,
    imgsz=1280,
    batch=4,
    lr0=0.005,
    lrf=0.01,
    cos_lr=True,
    degrees=3.0,
    hsv_v=0.4,
    hsv_s=0.0,
    fliplr=0.5,
    flipud=0.0,
    close_mosaic=10,
    device=0,
    project="runs_stage2",
    name="disease_det",
)

metrics = model.val(data="datasets/disease_yolo/data.yaml")
print(metrics)
