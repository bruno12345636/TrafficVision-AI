from pathlib import Path
from zipfile import ZipFile, ZIP_STORED

from src.dataset import TrafficDataset


dataset = TrafficDataset(
    "data/detrac/DETRAC-Images",
    "data/detrac/DETRAC-Train-Annotations-XML"
)

with ZipFile("TrafficVision-Colab.zip", "w", ZIP_STORED) as z:

    for path in Path("src").glob("*.py"):
        z.write(path, path.as_posix())

    for path in Path(
        "data/detrac/DETRAC-Train-Annotations-XML"
    ).rglob("*.xml"):
        z.write(path, path.as_posix())

    for path, _ in dataset.samples:
        z.write(path, path.as_posix())

print("ZIP creado correctamente")
print("Imágenes incluidas:", len(dataset))