import sys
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

threshold = 0.75
nms_threshold = 0.3
S = 26

while cap.isOpened():

    ret, frame = cap.read()

    if not ret:
        break

    H, W = frame.shape[:2]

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

        xc = (j.item() + x) / S * W
        yc = (i.item() + y) / S * H

        x1 = max(0, int(xc - w * W / 2))
        y1 = max(0, int(yc - h * H / 2))
        x2 = min(W - 1, int(xc + w * W / 2))
        y2 = min(H - 1, int(yc + h * H / 2))

        if x2 > x1 and y2 > y1:
            boxes.append([x1, y1, x2 - x1, y2 - y1])
            scores.append(conf)

    indices = cv2.dnn.NMSBoxes(
        boxes, scores, threshold, nms_threshold
    )

    for k in np.array(indices).flatten():

        x, y, w, h = boxes[k]

        cv2.rectangle(
            frame, (x, y), (x + w, y + h),
            (0, 255, 0), 2
        )

        cv2.putText(
            frame, f"Vehicle {scores[k]:.2f}",
            (x, max(15, y - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5, (0, 255, 0), 2
        )

    cv2.putText(
        frame, f"Detections: {len(indices)}",
        (20, 35), cv2.FONT_HERSHEY_SIMPLEX,
        1, (0, 255, 0), 2
    )

    cv2.imshow("TrafficVision AI", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()