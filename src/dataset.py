from pathlib import Path
import xml.etree.ElementTree as ET
import cv2
import torch
from torch.utils.data import Dataset


class TrafficDataset(Dataset):

    def __init__(self, images_dir, annotations_dir,
                 img_size=416, grid_size=26, step=10):

        self.img_size = img_size
        self.grid_size = grid_size
        self.samples = []

        sequences = {
            p.name: p
            for p in Path(images_dir).rglob("MVI_*")
            if p.is_dir()
        }

        for xml_file in sorted(Path(annotations_dir).rglob("*.xml")):

            root = ET.parse(xml_file).getroot()
            sequence = xml_file.stem.split("_v")[0]

            if sequence not in sequences:
                continue

            for frame in root.findall("frame")[::step]:

                num = int(frame.attrib["num"])
                img_path = sequences[sequence] / f"img{num:05d}.jpg"

                boxes = [
                    [float(box.attrib[k]) for k in
                     ("left", "top", "width", "height")]
                    for box in frame.findall("target_list/target/box")
                ]

                if img_path.exists():
                    self.samples.append((img_path, boxes))

        if not self.samples:
            raise RuntimeError("No se han encontrado imágenes anotadas")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):

        img_path, boxes = self.samples[idx]

        image = cv2.imread(str(img_path))
        H, W = image.shape[:2]

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, (self.img_size, self.img_size))
        image = torch.from_numpy(image).float() / 255.0
        image = image.permute(2, 0, 1)

        S = self.grid_size
        target = torch.zeros(S, S, 5)

        for left, top, width, height in boxes:

            x1, y1 = max(0, left), max(0, top)
            x2 = min(W, left + width)
            y2 = min(H, top + height)

            if x2 <= x1 or y2 <= y1:
                continue

            xc = (x1 + x2) / (2 * W)
            yc = (y1 + y2) / (2 * H)

            w = (x2 - x1) / W
            h = (y2 - y1) / H

            i = int(yc * S)
            j = int(xc * S)

            if w * h > target[i, j, 3] * target[i, j, 4]:
                target[i, j] = torch.tensor(
                    [1, xc * S - j, yc * S - i, w, h]
                )

        return image, target


if __name__ == "__main__":

    dataset = TrafficDataset(
        "data/detrac/DETRAC-Images",
        "data/detrac/DETRAC-Train-Annotations-XML"
    )

    image, target = dataset[0]

    print("Total imágenes:", len(dataset))
    print("Dimensiones imagen:", image.shape)
    print("Dimensiones target:", target.shape)
    print("Celdas con vehículos:", int(target[..., 0].sum()))