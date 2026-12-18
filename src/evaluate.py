import time
import random

import cv2
import torch
import numpy as np
import pandas as pd

from torchvision.ops import box_iou, nms
from ultralytics import YOLO

from model import TrafficNet
from dataset import TrafficDataset


dataset = TrafficDataset(
    "data/detrac/DETRAC-Images",
    "data/detrac/DETRAC-Test-Annotations-XML"
)

trafficnet = TrafficNet()

trafficnet.load_state_dict(
    torch.load("models/trafficnet_v2.pt", map_location="cpu")
)

trafficnet.eval()

yolo = YOLO("yolo26n.pt")

indices = random.Random(42).sample(
    range(len(dataset)), min(200, len(dataset))
)


def predict_trafficnet(frame):

    H, W = frame.shape[:2]

    image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, (416, 416))

    image = torch.from_numpy(image).float() / 255.0
    image = image.permute(2, 0, 1).unsqueeze(0)

    with torch.no_grad():
        pred = torch.sigmoid(trafficnet(image))[0]

    rows, cols = torch.where(pred[..., 0] >= 0.01)

    scores = pred[rows, cols, 0]
    x, y, w, h = pred[rows, cols, 1:].T

    xc = (cols + x) / 26 * W
    yc = (rows + y) / 26 * H

    boxes = torch.stack([
        (xc - w*W/2).clamp(0, W),
        (yc - h*H/2).clamp(0, H),
        (xc + w*W/2).clamp(0, W),
        (yc + h*H/2).clamp(0, H)
    ], dim=1)

    keep = nms(boxes, scores, 0.45)

    return boxes[keep], scores[keep]


def predict_yolo(frame):

    result = yolo.predict(
        frame,
        imgsz=416,
        conf=0.01,
        iou=0.45,
        classes=[2, 5, 7],
        agnostic_nms=True,
        device="cpu",
        verbose=False
    )[0]

    return result.boxes.xyxy.cpu(), result.boxes.conf.cpu()


def evaluate(predict):

    detections = []
    total_objects = 0
    elapsed = 0

    # Calentamiento del modelo
    predict(cv2.imread(str(dataset.samples[indices[0]][0])))

    for idx in indices:

        path, annotations = dataset.samples[idx]
        frame = cv2.imread(str(path))

        H, W = frame.shape[:2]

        gt = torch.tensor(
            annotations, dtype=torch.float32
        ).reshape(-1, 4)

        # Convertir de xywh a xyxy
        gt[:, 2:] += gt[:, :2]

        gt[:, [0, 2]] = gt[:, [0, 2]].clamp(0, W)
        gt[:, [1, 3]] = gt[:, [1, 3]].clamp(0, H)

        gt = gt[
            (gt[:, 2] > gt[:, 0]) &
            (gt[:, 3] > gt[:, 1])
        ]

        total_objects += len(gt)

        start = time.perf_counter()
        boxes, scores = predict(frame)
        elapsed += time.perf_counter() - start

        overlaps = box_iou(boxes, gt)
        matched = set()

        for k in scores.argsort(descending=True).tolist():

            correct = 0

            if len(gt):

                ious = overlaps[k].clone()

                for j in matched:
                    ious[j] = -1

                best_iou, j = ious.max(dim=0)

                if best_iou >= 0.5:
                    correct = 1
                    matched.add(j.item())

            detections.append((scores[k].item(), correct))

    detections.sort(reverse=True, key=lambda x: x[0])

    data = np.array(detections).reshape(-1, 2)

    tp = np.cumsum(data[:, 1])
    precision_curve = tp / np.arange(1, len(tp) + 1)
    recall_curve = tp / max(total_objects, 1)

    ap50 = np.mean([
        precision_curve[recall_curve >= r].max(initial=0)
        for r in np.linspace(0, 1, 101)
    ])

    selected = data[data[:, 0] >= 0.5]

    true_positives = selected[:, 1].sum()

    precision = true_positives / max(len(selected), 1)
    recall = true_positives / max(total_objects, 1)

    f1 = 2 * precision * recall / max(precision + recall, 1e-8)

    return {
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "AP50": ap50,
        "FPS": len(indices) / elapsed
    }


print("Evaluando TrafficNet...")
results_trafficnet = evaluate(predict_trafficnet)

print("Evaluando YOLO...")
results_yolo = evaluate(predict_yolo)

results = pd.DataFrame(
    [results_trafficnet, results_yolo],
    index=["TrafficNet V2", "YOLO"]
)

print(results.round(4))

results.to_csv("outputs/model_comparison.csv")