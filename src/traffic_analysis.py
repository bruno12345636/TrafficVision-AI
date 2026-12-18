import sys
import csv
from pathlib import Path

import cv2
import torch
import numpy as np

from model import TrafficNet


model = TrafficNet()

model.load_state_dict(
    torch.load("models/trafficnet_v2.pt", map_location="cpu")
)

model.eval()

cap = cv2.VideoCapture(sys.argv[1])

if not cap.isOpened():
    raise RuntimeError("No se ha podido abrir el vídeo")

fps = cap.get(cv2.CAP_PROP_FPS) or 25

threshold = 0.75
nms_threshold = 0.3

tracks = {}
next_id = 1

count_up = 0
count_down = 0
frame_number = 0

Path("outputs").mkdir(exist_ok=True)

csv_file = open("outputs/traffic_stats.csv", "w", newline="")
writer = csv.writer(csv_file)

writer.writerow([
    "frame", "time_seconds", "detections",
    "count_up", "count_down", "total_count"
])

while cap.isOpened():

    ret, frame = cap.read()

    if not ret:
        break

    frame_number += 1
    H, W = frame.shape[:2]

    line_y = int(H * 0.60)
    margin = H * 0.02
    max_distance = W * 0.07

    # DETECCIÓN

    image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, (416, 416))

    image = torch.from_numpy(image).float() / 255.0
    image = image.permute(2, 0, 1).unsqueeze(0)

    with torch.no_grad():
        pred = torch.sigmoid(model(image))[0]

    boxes = []
    scores = []

    for i, j in torch.nonzero(pred[..., 0] > threshold):

        conf, x, y, w, h = pred[i, j].tolist()

        xc = (j.item() + x) / 26 * W
        yc = (i.item() + y) / 26 * H

        x1 = max(0, int(xc - w * W / 2))
        y1 = max(0, int(yc - h * H / 2))
        x2 = min(W - 1, int(xc + w * W / 2))
        y2 = min(H - 1, int(yc + h * H / 2))

        if x2 > x1 and y2 > y1:
            boxes.append([x1, y1, x2-x1, y2-y1])
            scores.append(conf)

    # NON-MAXIMUM SUPPRESSION

    indices = cv2.dnn.NMSBoxes(
        boxes, scores, threshold, nms_threshold
    )

    detections = [
        boxes[k] for k in np.array(indices).flatten()
    ]

    centers = [
        np.array([x + w/2, y + h/2])
        for x, y, w, h in detections
    ]

    # TRACKING

    for track in tracks.values():
        track["missed"] += 1

    distances = [
        (np.linalg.norm(track["center"] - center), tid, k)
        for tid, track in tracks.items()
        for k, center in enumerate(centers)
    ]

    used_tracks = set()
    assignments = {}

    for distance, tid, k in sorted(distances):

        if distance > max_distance:
            break

        if tid in used_tracks or k in assignments:
            continue

        assignments[k] = tid
        used_tracks.add(tid)

    # ASIGNACIÓN DE IDENTIFICADORES Y CONTEO

    for k, center in enumerate(centers):

        cx, cy = center

        side = (
            -1 if cy < line_y - margin
            else 1 if cy > line_y + margin
            else 0
        )

        if k not in assignments:

            assignments[k] = next_id

            tracks[next_id] = {
                "center": center,
                "side": side,
                "missed": 0,
                "counted": False
            }

            next_id += 1

        tid = assignments[k]
        track = tracks[tid]

        if side != 0:

            if not track["counted"]:

                if track["side"] == -1 and side == 1:
                    count_down += 1
                    track["counted"] = True

                elif track["side"] == 1 and side == -1:
                    count_up += 1
                    track["counted"] = True

            track["side"] = side

        track["center"] = center
        track["missed"] = 0

        x, y, w, h = detections[k]

        cv2.rectangle(
            frame, (x, y), (x+w, y+h),
            (0, 255, 0), 2
        )

        cv2.putText(
            frame, f"ID: {tid}", (x, max(15, y-10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5, (0, 255, 0), 2
        )

        cv2.circle(
            frame, (int(cx), int(cy)),
            4, (0, 255, 255), -1
        )

    # ELIMINACIÓN DE TRACKS PERDIDOS

    tracks = {
        tid: track for tid, track in tracks.items()
        if track["missed"] <= 8
    }

    # VISUALIZACIÓN

    cv2.line(
        frame, (0, line_y), (W, line_y),
        (0, 0, 255), 2
    )

    messages = [
        f"Up: {count_up}",
        f"Down: {count_down}",
        f"Total: {count_up + count_down}"
    ]

    for i, msg in enumerate(messages):

        cv2.putText(
            frame, msg, (20, 35 + i*30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8, (0, 255, 255), 2
        )

    # EXPORTACIÓN DE ESTADÍSTICAS

    writer.writerow([
        frame_number,
        round((frame_number - 1) / fps, 2),
        len(detections),
        count_up,
        count_down,
        count_up + count_down
    ])

    cv2.imshow("TrafficVision AI - Tracking", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

csv_file.close()
cap.release()
cv2.destroyAllWindows()