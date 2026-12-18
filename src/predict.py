import random
from pathlib import Path
import cv2
import torch

from model import TrafficNet
from dataset import TrafficDataset


dataset = TrafficDataset(
    "data/detrac/DETRAC-Images",
    "data/detrac/DETRAC-Train-Annotations-XML"
)

# Seleccionar una imagen de una secuencia de validación

sequences = sorted({
    path.parent.name for path, _ in dataset.samples
})

random.Random(42).shuffle(sequences)

val_sequences = set(sequences[int(0.8 * len(sequences)):])

idx = next(
    i for i, (path, _) in enumerate(dataset.samples)
    if path.parent.name in val_sequences
)

image, target = dataset[idx]

# Cargar el modelo entrenado

model = TrafficNet()

model.load_state_dict(
    torch.load("models/trafficnet_v2.pt", map_location="cpu")
)

model.eval()

with torch.no_grad():
    pred = torch.sigmoid(model(image.unsqueeze(0)))[0]

# Recuperar la imagen original

img = cv2.imread(str(dataset.samples[idx][0]))
H, W = img.shape[:2]

S = 26
threshold = 0.5


def draw_boxes(frame, grid, threshold, color):

    for i, j in torch.nonzero(grid[..., 0] > threshold):

        confidence, x, y, w, h = grid[i, j].tolist()

        xc = (j.item() + x) / S * W
        yc = (i.item() + y) / S * H

        x1 = max(0, int(xc - w * W / 2))
        y1 = max(0, int(yc - h * H / 2))
        x2 = min(W - 1, int(xc + w * W / 2))
        y2 = min(H - 1, int(yc + h * H / 2))

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        cv2.putText(
            frame, f"{confidence:.2f}",
            (x1, max(15, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4, color, 1
        )

    return frame


ground_truth = draw_boxes(
    img.copy(), target, 0.5, (0, 255, 0)
)

prediction = draw_boxes(
    img.copy(), pred, threshold, (0, 0, 255)
)

comparison = cv2.hconcat([ground_truth, prediction])

Path("outputs").mkdir(exist_ok=True)

cv2.imwrite("outputs/comparison.jpg", comparison)

print("Celdas reales:", int(target[..., 0].sum()))
print("Detecciones:", int((pred[..., 0] > threshold).sum()))

cv2.imshow(
    "Ground Truth vs TrafficNet",
    cv2.resize(comparison, (1440, 540))
)
cv2.waitKey(0)
cv2.destroyAllWindows()