# Dental Caries Detection from Panoramic X-rays

**Three-stage deep learning pipeline for automated dental diagnosis** — Final-Year Project, Computer Engineering, University of Balamand (2026).

Given a single panoramic dental X-ray (OPG), the system:

1. **Segments and numbers every tooth** (FDI notation, 32 classes) — YOLOv8m-seg
2. **Detects dental diseases** (Caries, Deep Caries, Periapical Lesion, Impacted) — YOLOv8m detection on the full image
3. **Assigns each disease to its tooth** via mask–box IoU matching, and reports **missing teeth** over the 28-tooth arch with separate wisdom-tooth tracking

## Results

### Stage 1 — Tooth Segmentation & FDI Enumeration
![Stage 1 output](assets/stage1_segmentation_output.jpg)

Held-out DENTEX test split (64 images):

| Metric | Box | Mask |
|---|---|---|
| mAP50 | **93.9%** | **91.8%** |
| Precision | 90.9% | 89.5% |
| Recall | 91.2% | 89.7% |

### Stage 2 — Disease Detection (DENTEX val)

| Class | Precision | Recall | mAP50 |
|---|---|---|---|
| **Caries** | 0.854 | 0.984 | **97.9%** |
| Deep Caries | 0.468 | 0.606 | 56.5% |
| Periapical Lesion | 0.593 | 0.523 | 48.5% |
| Impacted | 0.486 | 0.485 | 49.7% |

### Full Pipeline — Cross-Domain Evaluation
![Pipeline output](assets/full_pipeline_output_1.jpg)

Evaluated per tooth on an **independent Turkish clinical dataset** (250 images, 6,751 tooth instances) that the models never saw during training:

| Metric | Value |
|---|---|
| Overall accuracy | 83.8% |
| Caries F1 | 0.434 |
| Binary disease F1 | 0.417 |

Cross-domain performance drops relative to in-distribution results — expected under domain shift, and documented honestly with per-class analysis, confusion matrices, and failure modes in the project report.

## Key Engineering Decision

Four crop-based classification approaches (YOLO-cls, EfficientNet-B0, ConvNeXt, patch-based) were built and **abandoned** after diagnosing a training–inference crop distribution gap: classifiers trained on annotation-derived crops collapse when fed predicted-segmentation crops at inference (caries F1 0.82 → 0.13). Redesigning Stage 2 as **full-image object detection** eliminated the gap and more than tripled the pipeline caries F1 (0.13 → 0.43).

## Repository Layout

```
scripts/
  convert_dentex_enumeration_to_yolo_split.py   # Stage 1 data prep (COCO → YOLO-seg + split)
  convert_dentex_disease_to_yolo.py             # Stage 2 data prep (COCO → YOLO-det)
  train_fdi_32class.py                          # Stage 1 training (YOLOv8m-seg, imgsz 640)
  training_yolo_det.py                          # Stage 2 training (YOLOv8m, imgsz 1280, cosine LR)
  predict_stage1_visualize.py                   # Stage 1 inference + colored FDI visualization
  master_pipeline.py                            # Integrated 3-stage pipeline
  evaluate_pipeline.py                          # Cross-domain per-tooth evaluation
assets/                                         # Result figures
```

## Setup

```bash
pip install -r requirements.txt
```

Dataset: [DENTEX](https://huggingface.co/datasets/ibrahimhamamci/DENTEX) (panoramic X-rays with quadrant-enumeration and disease annotations). Datasets and trained weights are not included in this repository.

Training hardware: NVIDIA RTX 4070 Laptop GPU (8 GB) — Stage 1 ≈ 13 min, Stage 2 ≈ 2.5 h. Inference ≈ 1.5 s/image.

> **Note:** Scripts in this repository are reconstructed from the code listings and methodology in the project report; the full report contains the complete documentation, ablation studies, and comparisons with prior work (DENTEX challenge, Faster R-CNN baselines, and others).

## Author

Final-year project by **Karim Olabi** and **Waad Hamoud** — Computer Engineering, University of Balamand (2026).

**Karim Olabi** — [LinkedIn](https://www.linkedin.com/in/karimolabi) · karimnasrolabi@gmail.com
