# 🏀 NBA Shot Tracker

A real-time computer vision system that tracks players and ball movement, detects shot attempts, visualizes ball trajectories, and generates automated basketball analytics from game footage.

Built using YOLOv8 and OpenCV.

---

## 🚀 Features

- Player detection and tracking
- Shooter identification
- Ball detection and trajectory trail visualization
- Shot event detection
- Automatic make/miss inference
- Real-time overlay annotations
- Video output rendering with analytics overlay

---

## 🧠 How It Works

1. **Object Detection**
   - YOLOv8 detects players, ball, and rim.
   - Persistent tracking IDs maintain player identity across frames.

2. **Shooter Identification**
   - Possession determined via ball proximity.
   - Shooter highlighted in red.

3. **Ball Tracking**
   - Ball center tracked frame-to-frame.
   - Motion smoothing and prediction when temporarily lost.
   - Pink trajectory trail visualizes shot arc.

4. **Shot Detection**
   - Ball speed + vertical motion used to determine shot attempt.
   - Rim crossing logic used for make/miss classification.

---

## 🛠 Tech Stack

- Python 3.11
- YOLOv8 (Ultralytics)
- OpenCV
- NumPy

---

## 📦 Installation

```bash
python3.11 -m venv venv
source venv/bin/activate
pip install ultralytics opencv-python numpy