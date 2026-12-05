# CSC173 Deep Computer Vision Project Proposal
**Student:** Vandyke M. Daminar, 2023-0360  
**Date:** December 5, 2026

## 1. Project Title 
Comparative Performance Analysis of Lightweight YOLO Variants for Real-Time Early Fire and Smoke Detection in Urban CCTV Surveillance

## 2. Problem Statement
Dense residential barangays, commercial establishments, and public markets in Iligan City are highly vulnerable to rapidly spreading urban fires, where delayed detection often turns minor ignitions into major disasters. Conventional point-type smoke alarms are ineffective in open-air public markets, exterior alleys, and wide commercial spaces, while 24/7 manual monitoring of municipal CCTV feeds by CDRRMO or Bureau of Fire Protection (BFP) personnel suffers from human operator fatigue. This project addresses the need for an automated deep computer vision system capable of detecting small flames and early-stage smoke plumes directly from surveillance video streams in real time. Benchmarking lightweight, low-parameter YOLO architectures ensures fast and reliable visual hazard detection suitable for resource-constrained urban monitoring setups.

## 3. Objectives
- Develop and train lightweight deep computer vision object detection models (YOLOv8n as baseline, benchmarked against YOLO11n) achieving target performance metrics of **mAP@0.5 ≥ 0.75**, **Precision/Recall ≥ 0.70**, and real-time inference speed (**≥ 30 FPS** on GPU).
- Implement a complete, reproducible PyTorch/Ultralytics training pipeline covering data preprocessing, augmentation, model training, validation, and quantitative evaluation (mAP@0.5, mAP@0.5:0.95, F1-score, confusion matrix, false-positive analysis, and inference latency).

## 4. Dataset Plan
- **Source:** *Smoke-Fire-Detection-YOLO* (restructured D-Fire dataset) on Kaggle (`https://www.kaggle.com/datasets/sayedgamal99/smoke-fire-detection-yolo`) — **21,527 images** (~3 GB) in YOLO format with pre-organized `train/`, `val/`, and `test/` splits and `data.yaml`, covering indoor, urban, industrial, and outdoor environments.
- **Classes:** 2 target object classes plus hard-negative backgrounds:
  - `0: Smoke` (11,865 bounding boxes)
  - `1: Fire` (14,692 bounding boxes)
  - *Negative ("None") samples:* 9,838 background images without fire or smoke to minimize false positives.
- **Acquisition:** Direct download into Google Colab via `kagglehub` / Kaggle CLI, utilizing the pre-structured YOLO `.txt` annotations and `data.yaml` configuration at `640x640` input resolution.

## 5. Technical Approach
- **Architecture Sketch:**
  ```text
  [Input CCTV / Surveillance Frame (640x640x3)]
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
  [Output: Bounding Boxes + Hazard Class (Smoke / Fire) + Confidence]
