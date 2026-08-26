"""
Master pipeline: integrated three-stage inference.

Stage 1  - YOLOv8m-seg tooth segmentation + FDI enumeration
Stage 2  - YOLOv8m full-image disease detection
Stage 3  - Spatial (IoU) matching of disease boxes to tooth masks
           (IoU threshold 0.15) + rule-based missing-teeth analysis
           over the 28-tooth arch (wisdom teeth tracked separately).

Reconstructed from the GENG490 project report (Appendix A.6).
"""

import os
import cv2
import numpy as np
from ultralytics import YOLO

STAGE1_MODEL = "runs_stage1/fdi_32class_seg/weights/best.pt"
STAGE2_MODEL = "runs_stage2/disease_det/weights/best.pt"
SOURCE_DIR = "samples"
OUT_DIR = "pipeline_outputs"

SEG_CONF = 0.40
DET_CONF = 0.25
MATCH_IOU = 0.15

DISEASE_NAMES = ["Caries", "Deep Caries", "Periapical", "Impacted"]
# 28-tooth arch (wisdom teeth 18/28/38/48 tracked separately)
FULL_ARCH = [q * 10 + t for q in (1, 2, 3, 4) for t in range(1, 8)]
WISDOM = [18, 28, 38, 48]


def class_to_fdi(cls):
    return (cls // 8 + 1) * 10 + (cls % 8 + 1)


def box_mask_iou(box, mask):
    """IoU between a disease bbox and a tooth mask."""
    x1, y1, x2, y2 = map(int, box)
    box_area = max(0, x2 - x1) * max(0, y2 - y1)
    if box_area == 0:
        return 0.0
    region = mask[y1:y2, x1:x2]
    inter = int(region.sum())
    union = box_area + int(mask.sum()) - inter
    return inter / union if union else 0.0


def analyze(image_path, seg_model, det_model):
    img = cv2.imread(image_path)
    h, w = img.shape[:2]

    seg = seg_model(image_path, conf=SEG_CONF, verbose=False)[0]
    det = det_model(image_path, conf=DET_CONF, verbose=False)[0]

    teeth = []  # (fdi, mask)
    if seg.masks is not None:
        for mask, box in zip(seg.masks.data, seg.boxes):
            m = cv2.resize(mask.cpu().numpy().astype(np.uint8), (w, h))
            teeth.append((class_to_fdi(int(box.cls.item())), m))

    findings = []  # (disease, fdi or None, conf, box)
    for box in det.boxes:
        xyxy = box.xyxy[0].tolist()
        disease = DISEASE_NAMES[int(box.cls.item())]
        conf = float(box.conf.item())
        best_fdi, best_iou = None, 0.0
        for fdi, m in teeth:
            iou = box_mask_iou(xyxy, m)
            if iou > best_iou:
                best_fdi, best_iou = fdi, iou
        matched = best_fdi if best_iou >= MATCH_IOU else None
        findings.append((disease, matched, conf, xyxy))

    present = {fdi for fdi, _ in teeth}
    missing = [t for t in FULL_ARCH if t not in present]
    wisdom_present = [t for t in WISDOM if t in present]

    return findings, missing, wisdom_present


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    seg_model = YOLO(STAGE1_MODEL)
    det_model = YOLO(STAGE2_MODEL)

    for name in sorted(os.listdir(SOURCE_DIR)):
        path = os.path.join(SOURCE_DIR, name)
        findings, missing, wisdom = analyze(path, seg_model, det_model)
        print(f"\n=== {name} ===")
        for disease, fdi, conf, _ in findings:
            tooth = f"FDI {fdi}" if fdi else "unmatched"
            print(f"  {disease:12s} {conf:.0%}  -> {tooth}")
        print("  Missing teeth:", missing or "none")
        print("  Wisdom teeth present:", wisdom or "none")


if __name__ == "__main__":
    main()
