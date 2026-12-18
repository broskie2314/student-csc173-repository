# Real-Time Philippine Peso Coin and Banknote Detection and Auto-Counting System Using YOLOv8

**Course:** CSC173 – Deep Computer Vision  
**Institution:** Department of Computer Science, Mindanao State University – Iligan Institute of Technology (MSU-IIT)  
**Student:** Vandyke M. Daminar (Student ID: 2023-0360)  
**Date:** December 2026  
**Repository:** [https://github.com/broskie2314/student-csc173-repository](https://github.com/broskie2314/student-csc173-repository)

---

## 📌 Deliverables & Quick Links

- 🎬 **Presentation & Demo Video:** [Watch the Final Presentation & Live Demo](https://www.youtube.com/watch?v=-q_XLtzqt4w) *(~5-minute walkthrough + Gradio demo)*
- 📑 **Presentation Slide Deck:** [`presentation_slides.pdf`](presentation_slides.pdf) *(14-slide deck)*
- 📓 **Google Colab Notebook:** [`CSC173_Peso_Detector_YOLOv8_v2.ipynb`](CSC173_Peso_Detector_YOLOv8_v2.ipynb) *(Complete training, evaluation, and deployment pipeline)*
- 📝 **Project Proposal:** [`proposal.md`](proposal.md)
- 📊 **Progress Report:** [`progress.md`](progress.md)

---

## 1. Project Overview & Motivation

Manual cash handling in everyday Philippine retail environments—such as *sari-sari* stores, public wet markets, and commuter transport—is repetitive, slow, and prone to human calculation errors during busy transactions. Furthermore, visually impaired individuals face ongoing difficulty distinguishing denominations of the Bangko Sentral ng Pilipinas (BSP) **New Generation Currency (NGC)**, where ₱1, ₱5, and ₱10 coins all share an identical nickel-plated silver finish and differ by only ~2 millimeters in diameter.

```
                    NGC Coin Physical Diameters:
       [ ₱1 Coin: 23.0 mm ]  <-- +2.0 mm -->  [ ₱5 Coin: 25.0 mm ]  <-- +2.0 mm -->  [ ₱10 Coin: 27.0 mm ]
                         (All three are identical silver-toned steel)
```

### Objectives
1. Develop an end-to-end, lightweight deep computer vision model to detect and classify mixed Philippine coins and banknotes in real time from tabletop images and video feeds.
2. Implement a deterministic post-processing auto-counter that aggregates individual bounding-box predictions into an itemized denomination breakdown and grand total in Philippine Pesos (PHP ₱).
3. Deploy the system as an accessible, real-time web application using Gradio for mobile browser and webcam demonstration.

---

## 2. System Architecture & Pipeline

```
┌─────────────────────────────────┐
│ Input Frame (Webcam / Image)    │
│ Standardized to 640 × 640 × 3   │
└────────────────┬────────────────┘
                 │
                 ▼
┌─────────────────────────────────┐
│ YOLOv8n Backbone (CSPDarknet)   │ ◄── 3.13M Parameters, 8.6 GFLOPs
│ Multi-Scale Feature Maps P3-P5  │     COCO Pretrained Weights
└────────────────┬────────────────┘
                 │
                 ▼
┌─────────────────────────────────┐
│ Decoupled Detection Head        │
│ Bounding Boxes + Class Logits   │
└────────────────┬────────────────┘
                 │
                 ▼
┌─────────────────────────────────┐
│ Non-Maximum Suppression (NMS)   │ ◄── IoU = 0.45, Conf = 0.35–0.45
│ Pruning redundant overlaps      │
└────────────────┬────────────────┘
                 │
                 ▼
┌─────────────────────────────────┐
│ Auto-Counter Engine             │
│ Denomination Lookup & Aggregator│ ◄── Value Map: {"100": 100, "20-coin": 20, ...}
└────────────────┬────────────────┘
                 │
                 ▼
┌────────────────────────────────────────────────────────┐
│ Annotated Visual Frame + Live Total Banner (TOTAL: ₱X) │
│ Itemized Receipt Breakdown (Qty × Subtotal = Total)    │
└────────────────────────────────────────────────────────┘
```

The system combines **YOLOv8 nano** (`yolov8n.pt`) for single-stage object detection with a Python-based accounting module (`count_peso()`). Detections pass through Non-Maximum Suppression (NMS) to eliminate duplicate boxes on overlapping cash, after which a dictionary mapping converts class strings into numeric integer values to compute the total currency sum.

---

## 3. Dataset Architecture & Engineering

The primary dataset was acquired from Roboflow Universe: **[Philippine Currency Detection v2](https://universe.roboflow.com/cj-santos-e0nrn/philippine-currency-detection/dataset/2)** by Cj Santos (licensed under CC BY 4.0).

- **Total Annotated Images:** 6,055
- **Split Distribution:**
  - **Train:** 5,463 images (90.2%)
  - **Validation:** 351 images (5.8%)
  - **Test (Held-Out):** 241 images (4.0%)
- **Target Classes (10 Denominations):**
  - **Coins (4):** `1`, `5`, `10`, `20-coin` *(old BSP series and new NGC series share unified class labels)*
  - **Banknotes (6):** `20`, `50`, `100`, `200`, `500`, `1000`

### Training Class Balance
| Class | 1 | 10 | 100 | 1000 | 20 | 20-coin | 200 | 5 | 50 | 500 |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Train Instances** | 696 | 528 | 948 | 516 | 486 | 504 | 930 | 705 | 552 | 552 |

![Class Distribution](images/labels.jpg)  
*Figure 1: Training set class distribution and spatial bounding-box geometry.*

### Critical Data Pipeline Fix: Polygon Label Repair
During initial data validation, Ultralytics was found to silently skip **122 images** (108 train / 8 val / 6 test) containing mixed polygon segmentation and bounding-box coordinates (`"labels mix segment and detection rows"`). 

Crucially, **all 6 test images containing the `10` coin class were affected**, causing the baseline model to completely omit class `10` from its test evaluation. A preprocessing script was developed in **Cell 2b** to convert every polygon coordinate row $(x_1, y_1, x_2, y_2, \dots)$ into its minimal enclosing bounding box $(x_c, y_c, w, h)$, fully restoring all dropped samples and bringing class `10` back into the evaluation split.

---

## 4. Experimental Results & Ablation Study

Training was conducted on a **Google Colab NVIDIA Tesla T4 GPU (16 GB VRAM)** using Automatic Mixed Precision (AMP), batch size 16, and early stopping (`patience=15`).

### Quantitative Comparison: Baseline vs. Improved Model

| Metric (Test Split) | Run 1: Baseline (416 px) | Run 2: Improved (640 px) | Delta / Engineering Impact |
|:---|:---:|:---:|:---|
| **Input Resolution** | 416 × 416 px | **640 × 640 px** | +136% pixel density for fine engravings |
| **Augmentation Flips** | `fliplr=0.5, flipud=0.5` | **Disabled (`0.0`)** | Eliminates impossible mirrored digits |
| **Polygon Label Repair** | Unrepaired (122 dropped) | **Repaired (0 dropped)** | Restores full class coverage |
| **Overall mAP@0.5** | 99.7% | **100.0%** (0.9998) | Flawless localization at IoU = 0.50 |
| **Overall mAP@0.5:0.95** | 90.0% | **89.3%** | Strict IoU precision maintained |
| **₱5 Coin Recall** | 79.8% | **99.4%** | **+19.6% recall jump**; solves silver confusion |
| **₱10 Coin Evaluation** | *Dropped (0 samples)* | **100.0% Recall / 1.000 mAP** | Fully restored via label repair |
| **Overall Precision** | 98.2% | **98.7%** | High true-positive fidelity |
| **Overall Recall** | 97.4% | **99.9%** | Virtually zero missed currency |
| **Inference Latency (T4)** | 2.3 ms (~430 FPS) | **4.5 ms (~222 FPS)** | **7× faster than 30 FPS real-time bar** |

### Per-Class Test Performance (Improved 640 px Run)
| Denomination | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
|:---|:---:|:---:|:---:|:---:|
| **1** (₱1 coin) | 0.9630 | 1.0000 | 1.0000 | 0.8161 |
| **10** (₱10 coin) | 0.9900 | 1.0000 | 1.0000 | 0.8227 |
| **20-coin** (₱20 coin) | 0.9887 | 1.0000 | 1.0000 | 0.8663 |
| **5** (₱5 coin) | 1.0000 | 0.9938 | 1.0000 | 0.8264 |
| **20** (₱20 bill) | 0.9880 | 1.0000 | 1.0000 | 0.9813 |
| **50** (₱50 bill) | 0.9897 | 1.0000 | 1.0000 | 0.9199 |
| **100** (₱100 bill) | 0.9940 | 1.0000 | 1.0000 | 0.9541 |
| **200** (₱200 bill) | 0.9948 | 1.0000 | 1.0000 | 0.9219 |
| **500** (₱500 bill) | 0.9666 | 0.9973 | 0.9977 | 0.9168 |
| **1000** (₱1000 bill) | 0.9947 | 1.0000 | 1.0000 | 0.9005 |

<p align="center">
  <img src="images/results.png" width="48%" alt="Training Curves" />
  <img src="images/confusion_matrix_normalized.png" width="48%" alt="Normalized Confusion Matrix" />
</p>
<p align="center">
  <em>Figure 2: Training loss/mAP progression (left) and final normalized confusion matrix showing 1.00 diagonal accuracy across all 10 classes (right).</em>
</p>

---

## 5. Real-World Testing & Error Analysis

While benchmark test metrics reached near-perfection on studio-lit images, testing the baseline model on real tabletop surfaces revealed critical domain-shift failure modes:

![Failure Case Analysis](images/failure_case_new_coins.jpg)  
*Figure 3: Real-world tabletop test showing misclassification of new silver ₱5 and ₱10 coins as ₱1, alongside missed detections under patterned fabric.*

### Key Failure Modes Identified

1. **Pixel Density Starvation (Single vs. Multi-Coin Scenes):**
   - When a **single coin** is scanned up close, it occupies ~300 × 300 pixels inside the input frame, providing ample resolution for YOLO to distinguish the engraved portrait and `"5 PISO"` numeral.
   - When **multiple coins** are scattered across a wide tabletop, each coin shrinks to only ~40–60 pixels wide. At this scale, the engraved relief blurs out, leaving the model with three nearly identical silver circles (NGC ₱1, ₱5, ₱10). The model defaults to the majority silver class (`1`).
2. **Spatial Center Bias:**
   - The dataset spatial heatmap (`labels.jpg`) exhibits severe center concentration at $(x=0.5, y=0.5)$. Coins scattered along image perimeters and corners receive lower prior probability.
3. **Split Confidence Cutoff:**
   - On ambiguous silver coins, the softmax logits split between class `1` and class `5` (e.g., $P(\text{class } 5) = 0.38$, $P(\text{class } 1) = 0.33$). Because neither exceeds the default detection threshold (`conf=0.45`), the bounding box is pruned, causing the coin to disappear entirely.
4. **Mirrored Numeral Artifacts:**
   - Default horizontal and vertical flip augmentations (`fliplr`, `flipud`) generate inverted currency numerals that never occur in reality, harming the model's ability to learn directional digit typography. Replacing flips with full rotation (`degrees=180`) solved this issue.

---

## 6. How to Run the Project

### Option A: Interactive Colab Notebook (Recommended)
1. Open [`CSC173_Peso_Detector_YOLOv8_v2.ipynb`](CSC173_Peso_Detector_YOLOv8_v2.ipynb) in Google Colab.
2. Set the runtime to **T4 GPU** (`Runtime ▸ Change runtime type ▸ T4 GPU`).
3. Add your Roboflow API key to Colab Secrets (🔑 icon) as `ROBOFLOW_API_KEY`.
4. Run the notebook sequentially:
   - **Cell 1:** Environment setup & CUDA verification.
   - **Cell 2 & 2b:** Dataset download and polygon-to-box label repair.
   - **Cell 3:** Exploratory Data Analysis (EDA).
   - **Cell 4:** YOLOv8n fine-tuning at 640 px *(saves checkpoints directly to Google Drive)*.
   - **Cell 5:** Quantitative validation and evaluation plotting.
   - **Cell 6 & 6b:** Auto-counter execution and custom photo upload testing.
   - **Cell 7b:** Interactive Gradio web application deployment.

### Option B: Quick Standalone Gradio Launcher
To launch the interactive demo without retraining, run this script in an empty Colab cell (it loads pre-trained weights directly from Google Drive):

```python
!pip install -q -U ultralytics gradio

from pathlib import Path
from google.colab import drive
import gradio as gr
from ultralytics import YOLO

# 1. Mount Google Drive and load trained model
drive.mount('/content/drive')
MODEL_PATH = "/content/drive/MyDrive/CSC173_Peso_Detector/runs/yolov8n_640/weights/best.pt"
model = YOLO(MODEL_PATH)

DENOM_MAP = {
    0: 1, 1: 10, 2: 100, 3: 1000, 4: 20, 
    5: 20, 6: 200, 7: 5, 8: 50, 9: 500
}

def count_pesos(image, conf):
    results = model.predict(image, conf=conf, imgsz=640)[0]
    total = sum(DENOM_MAP.get(int(box.cls[0]), 0) for box in results.boxes)
    annotated = results.plot()
    return annotated, f"### Grand Total: ₱{total:,}"

demo = gr.Interface(
    fn=count_pesos,
    inputs=[gr.Image(type="numpy"), gr.Slider(0.1, 0.9, value=0.35, label="Confidence")],
    outputs=[gr.Image(label="Detections"), gr.Markdown(label="Total")],
    title="Philippine Peso Real-Time Auto-Counter"
)
demo.launch(share=True)
```

---

## 7. Presentation & Demo Media

- **Recorded Video:** [Watch the 5-Minute Final Video Presentation](https://www.youtube.com/watch?v=-q_XLtzqt4w)
- **Demo Video:** [Watch the Demo Video](https://youtube.com/shorts/XyQcEokQYtE)
- **Slide Deck (PDF):** [`presentation_slides.pdf`](presentation_slides.pdf)

### Slide Structure Overview
1. **Slide 1:** Title & Project Scope
2. **Slide 2:** Problem & Local Motivation *(NGC coin visual similarity)*
3. **Slide 3:** Dataset Volume & Multi-Class Architecture
4. **Slide 4:** Class Distribution & Bounding-Box Geometry
5. **Slide 5:** Model Architecture & Currency Augmentation Strategy
6. **Slide 6:** Baseline Model Evaluation (416 px Native Run)
7. **Slide 7:** Real-World Testing & Failure Mode Diagnosis
8. **Slide 8:** Tabletop Photo Failure Case
9. **Slide 9:** Systematic Pipeline Debugging & Engineering Fixes
10. **Slide 10:** Ablation Comparison Table (Baseline vs. Improved Run)
11. **Slide 11:** Normalized Confusion Matrix & PR Curves
12. **Slide 12:** Live Auto-Counter Demonstration *(Gradio Web App)*
13. **Slide 13:** Key Takeaways, System Limitations & Future Work
14. **Slide 14:** Acknowledgments & Repository Links

---

## 8. Limitations & Future Work

- **Dense Occlusions:** Heavily overlapping coins and stacked banknotes can obscure key portraits and denomination numerals, leading to undercounting.
- **Extreme Lighting Glare:** Uncirculated coins under direct harsh overhead lighting produce specular glare that washes out coin relief.
- **Proposed Future Work:**
  1. **Two-Stage Detection Pipeline:** Implement a coarse-to-fine architecture where YOLOv8 localizes candidate coin regions, followed by a secondary high-resolution CNN classification head that inspects zoomed coin faces and rim geometry.
  2. **Multi-Item Tabletop Dataset:** Capture and annotate real-world tabletop collections featuring multiple scattered coins under varied home and store lighting conditions to fully eliminate single-item center bias.

---

## 9. Acknowledgments & References

- **Ultralytics YOLOv8:** Jocher, G., Chaurasia, A., & Qiu, J. (2023). *Ultralytics YOLO* (Version 8.0.0).
- **Dataset:** Santos, Cj. (2024). *Philippine Currency Detection v2*. Roboflow Universe.
- **Course Instructor:** Prof. J. J. M. Montemayor, Department of Computer Science, MSU-IIT.
