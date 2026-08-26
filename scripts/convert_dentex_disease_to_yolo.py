"""
Convert DENTEX quadrant-enumeration-disease COCO annotations into YOLOv8
detection format (4 disease classes) for Stage 2 training.

Reconstructed from the GENG490 project report (Appendix A.2).
"""

import json
import os
import shutil

COCO_JSON = "dentex/quadrant_enumeration_disease/train_quadrant_enumeration_disease.json"
IMAGES_DIR = "dentex/quadrant_enumeration_disease/xrays"
OUT_DIR = "datasets/disease_yolo"

# DENTEX category_id_3 -> YOLO class index
disease_map = {
    1: 0,  # Caries
    2: 1,  # Deep caries
    3: 2,  # Periapical lesion
    4: 3,  # Impacted
}


def bbox_to_yolo(bbox, img_w, img_h):
    """COCO [x, y, w, h] -> YOLO normalized [cx, cy, w, h]."""
    x, y, w, h = bbox
    cx = (x + w / 2) / img_w
    cy = (y + h / 2) / img_h
    return cx, cy, w / img_w, h / img_h


def main():
    with open(COCO_JSON) as f:
        coco = json.load(f)

    images = {im["id"]: im for im in coco["images"]}
    anns_by_image = {}
    for ann in coco["annotations"]:
        anns_by_image.setdefault(ann["image_id"], []).append(ann)

    img_out = os.path.join(OUT_DIR, "images", "train")
    lbl_out = os.path.join(OUT_DIR, "labels", "train")
    os.makedirs(img_out, exist_ok=True)
    os.makedirs(lbl_out, exist_ok=True)

    for img_id, im in images.items():
        src = os.path.join(IMAGES_DIR, im["file_name"])
        if not os.path.exists(src):
            continue
        shutil.copy(src, os.path.join(img_out, im["file_name"]))
        lines = []
        for ann in anns_by_image.get(img_id, []):
            cat = int(ann.get("category_id_3", -1))
            if cat not in disease_map:
                continue
            cls = disease_map[cat]
            cx, cy, w, h = bbox_to_yolo(ann["bbox"], im["width"], im["height"])
            lines.append(f"{cls} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
        stem = os.path.splitext(im["file_name"])[0]
        with open(os.path.join(lbl_out, stem + ".txt"), "w") as f:
            f.write("\n".join(lines))
    print(f"converted {len(images)} images")


if __name__ == "__main__":
    main()
