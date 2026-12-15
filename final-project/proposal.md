# CSC173 Deep Computer Vision Project Proposal
**Student:** Vandyke M. Daminar, 2023-0360  
**Date:** December 15, 2026

## 1. Project Title 
Real-Time Philippine Peso Coin and Banknote Detection and Auto-Counting System Using YOLOv8

## 2. Problem Statement
Small retail vendors (*sari-sari* stores), market cashiers, and everyday commuters in the Philippines routinely handle mixed piles of coins and folded banknotes, making manual cash counting slow and prone to human error during busy transactions. Visually impaired individuals also face daily difficulty distinguishing Philippine Peso denominations—especially similarly sized New Generation Currency (NGC) coins and newer polymer banknotes—without physical assistance. This project addresses the problem by developing a real-time deep computer vision system that detects, classifies, and automatically sums scattered Philippine coins and bills from a single camera frame. Automating multi-denomination currency recognition and total value calculation provides a fast, low-cost retail and accessibility tool deployable on standard webcams or mobile cameras.

## 3. Objectives
- Develop and train a lightweight deep object detection model (**YOLOv8n**, optionally benchmarked against **YOLO11n**) achieving target performance metrics of **mAP@0.5 ≥ 0.85**, **Precision/Recall ≥ 0.80**, and real-time inference speed (**≥ 30 FPS** on GPU), coupled with a Python post-processing module that sums detected denominations into the total PHP (₱) amount.
- Implement a complete, reproducible PyTorch/Ultralytics pipeline covering dataset acquisition, preprocessing, augmentation, model training, validation, and quantitative evaluation (mAP@0.5, F1-score, confusion matrix, and end-to-end counting accuracy on multi-currency tabletop test scenes).

## 4. Dataset Plan
- **Source:** *Philippine Currency Dataset (Peso)* on Roboflow Universe (`https://universe.roboflow.com/school-projects-d413v/philippine-currency-dataset-peso`) — **1,089 annotated images** in YOLOv8 object detection format covering both coins and banknotes. Optionally supplemented with *Philippine-Coins* (`https://universe.roboflow.com/syd-81gth/philippine-coins`, 1,365 images including New/Old coin variants and the ₱20 coin) and ~50 self-captured multi-item tabletop photos for end-to-end total-sum testing.
- **Classes:** 9 primary Philippine Peso denominations:
  - *Coins:* `1-peso-coin`, `5-peso-coin`, `10-peso-coin` *(plus optional `20-peso-coin` if supplemented)*
  - *Banknotes:* `20-peso-bill`, `50-peso-bill`, `100-peso-bill`, `200-peso-bill`, `500-peso-bill`, `1000-peso-bill`
- **Acquisition:** Programmatic download directly into Google Colab in YOLOv8 `.txt` format via the official `roboflow` Python SDK, structured into training, validation, and test splits at `640x640` input resolution.

## 5. Technical Approach
- **Architecture Sketch:**
```text
[Input Tabletop / Webcam Frame (640x640x3)]
                   │
                   ▼
[Backbone: CSPDarknet / C2f Feature Extractor (Pretrained COCO Weights)]
                   │  (Multi-scale Feature Maps: P3, P4, P5)
                   ▼
[Neck: PANet / FPN Multi-Scale Feature Fusion]
                   │
                   ▼
[Decoupled Detection Head (YOLOv8n / YOLO11n)]
                   │
                   ▼
[NMS Filtering + Denomination Value Mapping -> Bounding Boxes + Total Sum (₱)]
```
- **Model:** **YOLOv8n** (fine-tuned from COCO pretrained weights; optionally compared with **YOLO11n**).
- **Framework:** PyTorch with Ultralytics (`ultralytics`), OpenCV, and Roboflow SDK.
- **Hardware:** Google Colab (NVIDIA T4 GPU, 15 GB VRAM).

## 6. Expected Challenges & Mitigations
- **Challenge 1: Visually similar silver-toned NGC coins (₱1, ₱5, ₱10) and rotated/folded banknotes.**  
  - *Solution:* Train at `640x640` resolution with rotation, mosaic, and scale augmentations so the detector learns denomination numerals, portraits, and subtle size ratios regardless of orientation.
- **Challenge 2: Overlapping currency causing duplicate bounding boxes and inaccurate total sums.**  
  - *Solution:* Tune Non-Maximum Suppression (NMS) IoU and confidence thresholds during validation so single bills or coins are never double-counted.
- **Challenge 3: Specular glare on metallic coins/polymer bills and class imbalance (e.g., fewer ₱200 bill samples).**  
  - *Solution:* Apply HSV brightness/contrast jitter and random background/lighting augmentations during training, and monitor per-class precision/recall in the confusion matrix to supplement underrepresented denominations if needed.
