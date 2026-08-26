"""
Convert DENTEX quadrant-enumeration COCO JSON annotations into YOLOv8
segmentation format (32 FDI classes), with train/val/test splitting.

Stage 1 data preparation script.
Reconstructed from the GENG490 project report (Appendix A.1).
"""

import json
import os
import random
import shutil

COCO_JSON = "dentex/quadrant_enumeration/train_quadrant_enumeration.json"
IMAGES_DIR = "dentex/quadrant_enumeration/xrays"
OUT_DIR = "datasets/enumeration_yolo"
SPLITS = {"train": 0.8, "val": 0.1, "test": 0.1}
SEED = 42


def get_class_id(annotation):
    """Map DENTEX (quadrant, tooth) pair to a 0-31 class index."""
    quadrant = int(annotation["category_id_1"])
    tooth = int(annotation["category_id_2"])
    class_id = quadrant * 8 + tooth
    return class_id


def annotation_to_yolo(annotation, img_w, img_h):
    """Convert one COCO polygon annotation to YOLO-seg label lines."""
    segmentation = annotation.get("segmentation", [])
    if not segmentation:
        return []
    class_id = get_class_id(annotation)
    lines = []
    for polygon in segmentation:
        if len(polygon) < 6:
            continue
        normalized_points = []
        for i in range(0, len(polygon), 2):
            x = max(0, min(1, polygon[i] / img_w))
            y = max(0, min(1, polygon[i + 1] / img_h))
            normalized_points.extend([x, y])
        line = str(class_id) + " " + " ".join(
            f"{p:.6f}" for p in normalized_points)
        lines.append(line)
    return lines


def main():
    with open(COCO_JSON) as f:
        coco = json.load(f)

    images = {im["id"]: im for im in coco["images"]}
    anns_by_image = {}
    for ann in coco["annotations"]:
        anns_by_image.setdefault(ann["image_id"], []).append(ann)

    ids = list(images.keys())
    random.Random(SEED).shuffle(ids)
    n = len(ids)
    n_train = int(n * SPLITS["train"])
    n_val = int(n * SPLITS["val"])
    split_ids = {
        "train": ids[:n_train],
        "val": ids[n_train:n_train + n_val],
        "test": ids[n_train + n_val:],
    }

    for split, id_list in split_ids.items():
        img_out = os.path.join(OUT_DIR, "images", split)
        lbl_out = os.path.join(OUT_DIR, "labels", split)
        os.makedirs(img_out, exist_ok=True)
        os.makedirs(lbl_out, exist_ok=True)
        for img_id in id_list:
            im = images[img_id]
            src = os.path.join(IMAGES_DIR, im["file_name"])
            if not os.path.exists(src):
                continue
            shutil.copy(src, os.path.join(img_out, im["file_name"]))
            lines = []
            for ann in anns_by_image.get(img_id, []):
                lines += annotation_to_yolo(ann, im["width"], im["height"])
            stem = os.path.splitext(im["file_name"])[0]
            with open(os.path.join(lbl_out, stem + ".txt"), "w") as f:
                f.write("\n".join(lines))
        print(f"{split}: {len(id_list)} images")


if __name__ == "__main__":
    main()
