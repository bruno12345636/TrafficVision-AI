import torch
import torch.nn as nn
import torch.nn.functional as F


class TrafficLoss(nn.Module):

    def forward(self, pred, target):

        obj = target[..., 0] == 1
        noobj = ~obj

        bce = F.binary_cross_entropy_with_logits(
            pred[..., 0],
            target[..., 0],
            reduction="none"
        )

        loss_obj = bce[obj].sum() / obj.sum().clamp(min=1)

        loss_noobj = bce[noobj].sum() / noobj.sum().clamp(min=1)

        loss_box = F.smooth_l1_loss(
            torch.sigmoid(pred[..., 1:][obj]),
            target[..., 1:][obj],
            reduction="sum"
        ) / (4 * obj.sum().clamp(min=1))

        loss = loss_obj + 0.5 * loss_noobj + 5 * loss_box

        return loss

if __name__ == "__main__":

    from model import TrafficNet
    from dataset import TrafficDataset

    dataset = TrafficDataset(
        "data/detrac/DETRAC-Images",
        "data/detrac/DETRAC-Train-Annotations-XML"
    )

    model = TrafficNet()
    criterion = TrafficLoss()

    image, target = dataset[0]

    image = image.unsqueeze(0)
    target = target.unsqueeze(0)

    pred = model(image)

    loss = criterion(pred, target)

    print("Predicción:", pred.shape)
    print("Target:", target.shape)
    print("Loss:", loss.item())

    loss.backward()

    print("Backpropagation completada correctamente")