import random
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

from model import TrafficNet
from dataset import TrafficDataset
from loss import TrafficLoss


torch.manual_seed(42)
random.seed(42)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Dispositivo:", device)

dataset = TrafficDataset(
    "data/detrac/DETRAC-Images",
    "data/detrac/DETRAC-Train-Annotations-XML"
)

# Separación por secuencias

sequences = sorted({
    path.parent.name for path, _ in dataset.samples
})

random.shuffle(sequences)

split = int(0.8 * len(sequences))
train_sequences = set(sequences[:split])

train_idx = [
    i for i, (path, _) in enumerate(dataset.samples)
    if path.parent.name in train_sequences
]

val_idx = [
    i for i, (path, _) in enumerate(dataset.samples)
    if path.parent.name not in train_sequences
]

# Entrenamiento de prueba reducido

train_idx = random.sample(train_idx, min(128, len(train_idx)))
val_idx = random.sample(val_idx, min(64, len(val_idx)))

train_loader = DataLoader(
    Subset(dataset, train_idx),
    batch_size=4,
    shuffle=True
)

val_loader = DataLoader(
    Subset(dataset, val_idx),
    batch_size=4
)

model = TrafficNet().to(device)
criterion = TrafficLoss()

optimizer = torch.optim.Adam(
    model.parameters(), lr=0.001
)

epochs = 1

for epoch in range(epochs):

    model.train()
    train_loss = 0

    for batch, (images, targets) in enumerate(train_loader):

        images = images.to(device)
        targets = targets.to(device)

        optimizer.zero_grad()

        predictions = model(images)
        loss = criterion(predictions, targets)

        loss.backward()
        optimizer.step()

        train_loss += loss.item()

        print(f"Batch {batch+1}/{len(train_loader)} "
              f"| Loss: {loss.item():.4f}")

    # Validación

    model.eval()
    val_loss = 0

    with torch.no_grad():

        for images, targets in val_loader:

            images = images.to(device)
            targets = targets.to(device)

            predictions = model(images)
            loss = criterion(predictions, targets)

            val_loss += loss.item()

    print(f"Epoch {epoch+1}/{epochs}")
    print(f"Train Loss: {train_loss/len(train_loader):.4f}")
    print(f"Val Loss: {val_loss/len(val_loader):.4f}")

Path("models").mkdir(exist_ok=True)

torch.save(
    model.state_dict(),
    "models/trafficnet_smoke.pt"
)

print("Modelo guardado correctamente")