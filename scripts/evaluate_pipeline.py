"""
Cross-domain evaluation: run the full pipeline on the 250-image Turkish
clinical test set and compute the per-tooth classification report,
confusion matrix, and binary disease-detection metrics.

Protocol (report Sec. 3.7.3): each ground-truth tooth is evaluated as
Caries / Periapical / Normal; predictions are matched per tooth via the
pipeline's disease-to-tooth assignment.

Reported results (report Sec. 4.8): 83.79% overall accuracy over 6,751
tooth instances; caries F1 0.434; binary disease F1 0.417.

Reconstructed from the GENG490 project report (Appendix A.7).
"""

import json
import os

from sklearn.metrics import classification_report, confusion_matrix
from ultralytics import YOLO

from master_pipeline import analyze

STAGE1_MODEL = "runs_stage1/fdi_32class_seg/weights/best.pt"
STAGE2_MODEL = "runs_stage2/disease_det/weights/best.pt"
TEST_DIR = "turkish_testset/images"
GT_JSON = "turkish_testset/ground_truth.json"  # {image: {fdi: label}}

# Map pipeline disease names to evaluation classes
TO_EVAL = {"Caries": "Caries", "Deep Caries": "Caries",
           "Periapical": "Periapical"}


def main():
    seg_model = YOLO(STAGE1_MODEL)
    det_model = YOLO(STAGE2_MODEL)

    with open(GT_JSON) as f:
        gt = json.load(f)

    y_true, y_pred = [], []
    for name, teeth_gt in gt.items():
        path = os.path.join(TEST_DIR, name)
        if not os.path.exists(path):
            continue
        findings, _, _ = analyze(path, seg_model, det_model)
        pred_by_tooth = {}
        for disease, fdi, conf, _ in findings:
            if fdi is None or disease not in TO_EVAL:
                continue
            pred_by_tooth[int(fdi)] = TO_EVAL[disease]
        for fdi, label in teeth_gt.items():
            y_true.append(label)
            y_pred.append(pred_by_tooth.get(int(fdi), "Normal"))

    labels = ["Caries", "Periapical", "Normal"]
    print(classification_report(y_true, y_pred, labels=labels, digits=4))
    print(confusion_matrix(y_true, y_pred, labels=labels))

    # Binary disease vs normal
    b_true = [0 if t == "Normal" else 1 for t in y_true]
    b_pred = [0 if p == "Normal" else 1 for p in y_pred]
    tp = sum(1 for t, p in zip(b_true, b_pred) if t == 1 and p == 1)
    fp = sum(1 for t, p in zip(b_true, b_pred) if t == 0 and p == 1)
    fn = sum(1 for t, p in zip(b_true, b_pred) if t == 1 and p == 0)
    prec = tp / (tp + fp) if tp + fp else 0
    rec = tp / (tp + fn) if tp + fn else 0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0
    print(f"Binary  P={prec:.4f}  R={rec:.4f}  F1={f1:.4f}")


if __name__ == "__main__":
    main()
