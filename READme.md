# TrafficVision AI

Traffic monitoring system based on a custom convolutional
neural network developed and trained from scratch using PyTorch.

## Overview

TrafficVision AI combines computer vision, deep learning and
data analytics to detect, track and count vehicles in traffic videos.

The project includes a lightweight object detection architecture
called TrafficNet and a comparative evaluation against YOLO.

## Features

- Custom CNN architecture built from scratch.
- Training on the UA-DETRAC dataset using GPU acceleration.
- Custom object detection loss function.
- Bounding box prediction and Non-Maximum Suppression.
- Centroid-based multi-object tracking.
- Bidirectional vehicle counting.
- CSV statistics export and data visualization.
- Performance comparison against YOLO.

## Technologies

Python, PyTorch, OpenCV, NumPy, Pandas, Matplotlib,
Ultralytics, Google Colab and CUDA.

## Model Architecture

TrafficNet V2 consists of seven convolutional layers,
batch normalization, ReLU activations and a detection head.

Input: 3 x 416 x 416

Output: 26 x 26 x 5

The model was trained using 20 epochs, the Adam optimizer
and a custom loss combining Binary Cross Entropy and Smooth L1.

## Benchmark Results

Evaluation performed on 200 UA-DETRAC test images on CPU.

| Metric | TrafficNet V2 | YOLO |
|---|---:|---:|
| Precision | 0.1631 | 0.9403 |
| Recall | 0.6345 | 0.3337 |
| F1-Score | 0.2595 | 0.4926 |
| AP50 | 0.3037 | 0.7152 |
| FPS | 70.21 | 23.98 |

TrafficNet achieved approximately 2.93 times the processing
speed of YOLO in this experimental benchmark, although
its detection accuracy was significantly lower.

## Usage

Install the dependencies:

```bash
pip install -r requirements.txt
```

Run traffic detection and tracking:

```bash
python src/traffic_analysis.py "path/to/video.mp4"
```

Visualize traffic statistics:

```bash
python src/analytics.py
```

## Limitations and Future Improvements

- High false positive rate.
- Limited to one vehicle per grid cell.
- Basic centroid-based tracking.
- Improved data augmentation and model generalization.
- Evaluation using the official UA-DETRAC protocol.

## Author

Bruno Araguás Calvo
Mathematics Graduate | MSc Data Science