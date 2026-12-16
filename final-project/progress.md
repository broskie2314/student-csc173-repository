# CSC173 Deep Computer Vision Project Progress Report
**Project:** Real-Time Philippine Peso Coin and Banknote Detection and Auto-Counting System Using YOLOv8  
**Student:** [Vandyke M. Daminar], [2023-0360]  
**Date:** December 16, 2026  
**Repository:** https://github.com/broskie2314/student-csc173-repository/tree/main/final-project 


## 📊 Current Status
| Milestone | Status | Notes |
|-----------|--------|-------|
| Dataset Preparation | ✅ Completed | 6,055 images downloaded; paths fixed; mixed polygon/box labels repaired |
| Initial Training | ✅ Completed | Baseline YOLOv8n: 60/60 epochs at 416 px (0.76 h on a T4) |
| Baseline Evaluation | ✅ Completed | Test mAP@0.5 = 0.997, mAP@0.5:0.95 = 0.900; fails on new-series ₱5/₱10 in real photos |
| Model Fine-tuning | ⏳ In Progress | Run 2 at 640 px, flips removed, labels repaired: [X]/60 epochs |

## 1. Dataset Progress
- **Source:** Roboflow Universe – [Philippine Currency Detection v2](https://universe.roboflow.com/cj-santos-e0nrn/philippine-currency-detection/dataset/2) by Cj Santos (CC BY 4.0). The originally planned dataset ("Philippine Currency Dataset (Peso)") is no longer available.
- **Total images:** 6,055
- **Train/Val/Test split:** 90.2% / 5.8% / 4.0% (5,463 / 351 / 241 images)
- **Classes implemented:** 10 classes: `1`, `5`, `10`, `20-coin` (coins) and `20`, `50`, `100`, `200`, `500`, `1000` (bills). Old and new coin designs of the same value share one class.
- **Preprocessing applied:**
  - Images are pre-resized by Roboflow (stretched to 416×416). Run 1 trained at 416 px, run 2 at 640 px.
  - Augmentation: rotation ±180°, HSV (hue 0.01, saturation 0.5, value 0.3), translate 0.1, scale 0.5 → 0.7 in run 2, mosaic 1.0 (off for the last 10 epochs).
  - Horizontal/vertical flips were used in run 1 and **removed in run 2**, because they create mirrored coins with backwards numerals that never occur in real life.
  - Label repair: polygon annotations converted to bounding boxes (see Challenges).

**Training instances per class:**

| Class | 1 | 5 | 10 | 20-coin | 20 | 50 | 100 | 200 | 500 | 1000 |
|---|---|---|---|---|---|---|---|---|---|---|
| Train | 696 | 705 | 528 | 504 | 486 | 552 | 948 | 930 | 552 | 516 |
| Val | 52 | 46 | 47 | 40 | 31 | 35 | 42 | 62 | 33 | 34 |
| Test | 31 | 32 | 26 | 23 | 21 | 24 | 40 | 41 | 29 | 20 |

![Class Distribution](images/labels.png)

**Sample data preview:**
![Dataset Sample](images/val_batch0_labels.jpg)

## 2. Training Progress
**Model:** YOLOv8n (COCO-pretrained), 3.13 M parameters, 8.6 GFLOPs. Trained with Ultralytics 8.4 on a Google Colab T4 GPU (batch 16, AMP, `patience=15`).

**Training Curves (baseline run, 60 epochs at 416 px)**
![Training Curves](images/results.png)

Training and validation losses both fall steadily to epoch 60, with no rise in validation loss, so the baseline shows **no classic overfitting**. The step down at epoch 50 is where mosaic augmentation switches off. mAP@0.5:0.95 was still rising at the end, and early stopping never triggered.

**Current Metrics (baseline, best.pt):**
| Metric | Train | Val | Test |
|--------|-------|-----|------|
| Box / Cls / DFL loss | 0.391 / 0.217 / 0.946 | ≈0.48 / 0.25 / 0.88 | — |
| mAP@0.5 | — | 99.9% | 99.7% |
| mAP@0.5:0.95 | — | 89.8% | 90.0% |
| Precision | — | 0.986 | 0.982 |
| Recall | — | 0.990 | 0.974 |
| Inference speed (T4) | — | 2.7 ms/img | 2.3 ms/img |

*Ultralytics computes mAP, precision and recall only on the validation and test sets. Train losses are from the final epoch; validation losses are read from `results.png`.*

**Per-class results (test split):**
| Class | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|---|---|
| 1 | 0.883 | 1.000 | 0.981 | 0.836 |
| 5 | 1.000 | **0.798** | 0.988 | 0.815 |
| 20-coin | 0.991 | 1.000 | 1.000 | 0.851 |
| 20 | 0.992 | 1.000 | 1.000 | 0.962 |
| 50 | 0.994 | 1.000 | 1.000 | 0.936 |
| 100 | 0.996 | 1.000 | 1.000 | 0.969 |
| 200 | 0.997 | 1.000 | 1.000 | 0.933 |
| 500 | 0.994 | 1.000 | 1.000 | 0.963 |
| 1000 | 0.991 | 1.000 | 1.000 | 0.928 |
| 10 | — | — | — | — |

The `10` class has no row because all of its test images were dropped by the label-format problem below. Coins score lowest: ₱5 has the lowest recall, and the confusion matrix shows 15% of true ₱5 coins predicted as ₱1.

![Confusion Matrix](images/confusion_matrix_normalized.png)

**Real-world test (own tabletop photo):** Bills, the old brass ₱5 and the ₱20 coin were detected correctly. New-series silver ₱5 and ₱10 coins were classified as ₱1 or missed, giving a total of ₱127 instead of the correct amount.

![Failure Case](images/failure_case_new_coins.png)

## 3. Challenges Encountered & Solutions
| Issue | Status | Resolution |
|-------|--------|------------|
| Planned Roboflow dataset no longer available | ✅ Fixed | Switched to Philippine Currency Detection v2 (10 classes, 6,055 images) |
| Roboflow `data.yaml` uses relative `../` paths and a `valid` folder name | ✅ Fixed | Notebook resolves split folders automatically and writes `data_fixed.yaml` with absolute paths |
| 122 images (108 train / 8 val / 6 test) silently skipped: label files mix polygon and box rows | ✅ Fixed for run 2 | Added a cell that converts every polygon to its enclosing box. This also removed all ₱10 instances from the baseline test evaluation |
| New-series ₱5 and ₱10 misclassified as ₱1 on real photos | ⏳ Ongoing | New ₱1/₱5/₱10 are all silver (23/25/27 mm), so the model must read numerals and portraits. Raised image size 416 → 640 and removed flips; collecting own photos of new coins next |
| Flip augmentation produces mirrored numerals | ✅ Fixed | `fliplr` and `flipud` set to 0; `degrees=180` already covers every orientation |
| Colab disconnects / interrupted training | ✅ Fixed | Checkpoints saved to Google Drive every epoch; training resumes from `last.pt` |
| Val/test images come from the same photo sessions as training, so 0.99 mAP overstates real-world accuracy | ⏳ Planned | Build a separate test set from own photos |
| Class imbalance | ✅ No action needed | Mild: 486–948 training instances per class |

## 4. Next Steps (Before Final Submission)
- [ ] Complete run 2 (640 px, repaired labels, no flips) and compare with the 416 px baseline as an ablation
- [ ] Inspect coin-class crops to check how many new-series coins the dataset contains
- [ ] Photograph and label 30–50 tabletop scenes of new-series ₱1/₱5/₱10 (both ₱5 versions) and merge them into training
- [ ] Label ~20 own photos as a held-out real-world test set and report its mAP next to the dataset test set
- [ ] Optional: benchmark YOLO11n against YOLOv8n (mAP, speed, parameters)
- [ ] Finalize the peso auto-counter and Gradio webcam demo
- [ ] Record 5-min demo video
- [ ] Write complete README.md with results

