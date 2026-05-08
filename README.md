# Vehicle Counting System using YOLOv8 and DeepSORT

## Description
This project is a real-time vehicle counting system using Computer Vision technology with YOLOv8 object detection and DeepSORT tracking algorithm.

The system can detect and count:
- Car
- Truck
- Bus
- Motorcycle

Vehicle counting is performed automatically when objects cross the counting line.

## Technologies Used
- Python
- OpenCV
- YOLOv8
- DeepSORT
- NumPy
- TensorFlow

## Project Structure

Vehicle-Counting-System/
│
├── main.py
├── helper.py
├── requirements.txt
├── yolov8n.pt
│
├── config/
│   ├── coco.names
│   └── mars-small128.pb
│
├── videos/
│   └── kendaraan.mp4
│
├── results/
│   └── output.mp4
│
└── deep_sort/

## Installation

Install all dependencies:

```bash
pip install -r requirements.txt