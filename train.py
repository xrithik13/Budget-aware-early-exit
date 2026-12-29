import argparse
import csv

import torch
from torch import nn

from data import get_loaders
from model import ResNet18


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct = total = 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        correct += (model(images).argmax(1) == labels).sum().item()
        total += labels.size(0)
    return 100 * correct / total


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=0.1)
    args = p.parse_args()

    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = device == "cuda"
    print("device:", device)

    train_loader, val_loader, test_loader = get_loaders(batch_size=args.batch_size)
    model = ResNet18().to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9,
                                weight_decay=5e-4, nesterov=True)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best = -1.0
    with open("history.csv", "w", newline="") as f:
        log = csv.writer(f)
        log.writerow(["epoch", "train_loss", "val_acc"])
        for epoch in range(1, args.epochs + 1):
            model.train()
            running = seen = 0
            for images, labels in train_loader:
                images, labels = images.to(device), labels.to(device)
                optimizer.zero_grad()
                with torch.autocast(device_type=device, enabled=use_amp):
                    loss = loss_fn(model(images), labels)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                running += loss.item() * labels.size(0)
                seen += labels.size(0)
            scheduler.step()

            val_acc = evaluate(model, val_loader, device)
            log.writerow([epoch, running / seen, val_acc])
            f.flush()
            print(f"epoch {epoch:3d}  loss {running / seen:.3f}  val {val_acc:.2f}%", flush=True)
            if val_acc > best:
                best = val_acc
                torch.save(model.state_dict(), "resnet18_best.pt")

    model.load_state_dict(torch.load("resnet18_best.pt", map_location=device))
    print(f"best val {best:.2f}%  |  test {evaluate(model, test_loader, device):.2f}%")


if __name__ == "__main__":
    main()
