"""
Stage 1 training: YOLOv8m-seg on 32-class FDI tooth enumeration
(DENTEX enumeration split).

Hyperparameters as reported in the GENG490 project report (Table:
Training Hyperparameters, Stage 1 column). Best epoch: 33/37 (early stop,
patience 20). Test results: 93.9% box mAP50 / 91.8% mask mAP50.
"""

import torch
from ultralytics import YOLO

print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("Device:", torch.cuda.get_device_name(0))

model = YOLO("yolov8m-seg.pt")

model.train(
    data="datasets/enumeration_yolo/data.yaml",
    epochs=100,
    patience=20,
    imgsz=640,
    batch=8,
    device=0,
    project="runs_stage1",
    name="fdi_32class_seg",
    close_mosaic=10,
)

best_path = model.trainer.best
print("Best checkpoint:", best_path)

# Final evaluation on the held-out test split
metrics = model.val(data="datasets/enumeration_yolo/data.yaml", split="test")
print(metrics)
