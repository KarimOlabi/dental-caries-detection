"""
Stage 1 inference and visualization: run the trained FDI segmentation
model on panoramic X-rays and draw per-tooth colored masks with FDI
numbers (as in assets/stage1_segmentation_output.jpg).

Reconstructed from the GENG490 project report (Appendix A.4,
optimized_clean_predictions_code.py).
"""

import os
import cv2
import numpy as np
from ultralytics import YOLO

BEST_MODEL = "runs_stage1/fdi_32class_seg/weights/best.pt"
SOURCE_DIR = "samples"
OUT_DIR = "predictions_stage1"
CONF = 0.40


def class_to_fdi(cls):
    """Map 0-31 class index back to FDI notation (11-48)."""
    quadrant = cls // 8 + 1
    tooth = cls % 8 + 1
    return quadrant * 10 + tooth


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    model = YOLO(BEST_MODEL)
    rng = np.random.default_rng(0)
    colors = rng.integers(60, 255, size=(32, 3))

    for name in sorted(os.listdir(SOURCE_DIR)):
        path = os.path.join(SOURCE_DIR, name)
        img = cv2.imread(path)
        if img is None:
            continue
        results = model(path, conf=CONF, verbose=False)[0]
        overlay = img.copy()
        if results.masks is not None:
            for mask, box in zip(results.masks.data, results.boxes):
                cls = int(box.cls.item())
                color = tuple(int(c) for c in colors[cls])
                m = mask.cpu().numpy().astype(np.uint8)
                m = cv2.resize(m, (img.shape[1], img.shape[0]))
                overlay[m > 0] = 0.55 * np.array(color) + 0.45 * overlay[m > 0]
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                fdi = class_to_fdi(cls)
                cv2.putText(overlay, str(fdi),
                            ((x1 + x2) // 2 - 12, (y1 + y2) // 2),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                            (255, 255, 255), 2)
        out = os.path.join(OUT_DIR, name)
        cv2.imwrite(out, overlay)
        print("saved", out)


if __name__ == "__main__":
    main()
