import argparse
import csv

import torch
from torch import nn

from data import get_loaders
from multi_exit import MultiExitResNet18


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct = [0, 0, 0]
    total = 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        for i, out in enumerate(model(images)):
            correct[i] += (out.argmax(1) == labels).sum().item()
        total += labels.size(0)
    return [100 * c / total for c in correct]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=0.1)
    p.add_argument("--weights", type=float, nargs=3, default=[0.3, 0.6, 1.0])
    args = p.parse_args()

    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = device == "cuda"
    print("device:", device)

    train_loader, val_loader, test_loader = get_loaders(batch_size=args.batch_size)
    model = MultiExitResNet18().to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9,
                                weight_decay=5e-4, nesterov=True)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best = -1.0
    with open("history_multi.csv", "w", newline="") as f:
        log = csv.writer(f)
        log.writerow(["epoch", "train_loss", "val_exit1", "val_exit2", "val_final"])
        for epoch in range(1, args.epochs + 1):
            model.train()
            running = seen = 0
            for images, labels in train_loader:
                images, labels = images.to(device), labels.to(device)
                optimizer.zero_grad()
                with torch.autocast(device_type=device, enabled=use_amp):
                    outputs = model(images)
                    # One weighted loss, so all exits train together.
                    loss = sum(w * loss_fn(o, labels) for w, o in zip(args.weights, outputs))
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                running += loss.item() * labels.size(0)
                seen += labels.size(0)
            scheduler.step()

            accs = evaluate(model, val_loader, device)
            log.writerow([epoch, running / seen, *accs])
            f.flush()
            print(f"epoch {epoch:3d}  loss {running / seen:.3f}  "
                  f"val {accs[0]:.2f} / {accs[1]:.2f} / {accs[2]:.2f}", flush=True)
            score = sum(w * a for w, a in zip(args.weights, accs)) / sum(args.weights)
            if score > best:
                best = score
                torch.save(model.state_dict(), "multi_exit_best.pt")

    model.load_state_dict(torch.load("multi_exit_best.pt", map_location=device))
    t = evaluate(model, test_loader, device)
    print(f"test  exit1 {t[0]:.2f}%  exit2 {t[1]:.2f}%  final {t[2]:.2f}%")


if __name__ == "__main__":
    main()
