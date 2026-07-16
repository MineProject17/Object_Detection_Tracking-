<div align="center">
<img width="1200" height="475" alt="GHBanner" src="https://ai.google.dev/static/site-assets/images/share-ais-513315318.png" />
</div>

# Run and deploy your AI Studio app

This contains everything you need to run your app locally.

View your app in AI Studio: https://ai.studio/apps/8063b684-558e-4eb0-b25e-06d2fe19d658

## Run Locally

**Prerequisites:**  Node.js
# Real-Time Object Detection and Tracking with YOLO & SORT

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.x-green.svg)](https://opencv.org/)

This project is a real-time computer vision application developed as part of the **CodeAlpha Artificial Intelligence Internship**. It integrates deep learning-based object detection with state-estimation tracking to identify and track objects seamlessly across video frames.

## 🚀 Features
* **Real-Time Detection:** Powered by a lightweight YOLO model to maintain a high processing rate (FPS).
* **Persistent ID Tracking:** Implements the SORT (Simple Online and Realtime Tracking) algorithm (Kalman Filtering & Hungarian data association) to assign stable, unique IDs to tracked targets.
* **Dual Ingestion:** Supports live webcam streaming as well as local video file uploads.
* **Interactive Dashboard:** Built with a clean UI to let users adjust confidence thresholds and view real-time performance statistics.
* 

1. Install dependencies:
   `npm install`
2. Set the `GEMINI_API_KEY` in [.env.local](.env.local) to your Gemini API key
3. Run the app:
   `npm run dev`
