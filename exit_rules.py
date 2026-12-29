import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from torch import nn

from data import get_loaders
from model import ResNet18
from multi_exit import MultiExitResNet18


# ---------- compute cost (multiply-adds of conv and linear layers) ----------
def count_macs(model, modules):
    totals = {name: 0 for name in modules}
    hooks = []
    for name, module in modules.items():
        for layer in module.modules():
            if isinstance(layer, (nn.Conv2d, nn.Linear)):
                def hook(m, inp, out, name=name):
                    if isinstance(m, nn.Conv2d):
                        totals[name] += m.weight[0].numel() * out[0].numel()
                    else:
                        totals[name] += m.weight.numel()
                hooks.append(layer.register_forward_hook(hook))
    model.eval()
    with torch.no_grad():
        model(torch.zeros(1, 3, 32, 32))
    for h in hooks:
        h.remove()
    return totals


def exit_costs():
    """Cost of stopping at each exit, relative to the plain ResNet-18."""
    base = ResNet18()
    full = count_macs(base, {"all": base})["all"]
    m = MultiExitResNet18()
    parts = ["stem", "layer1", "exit1", "layer2", "exit2", "layer3", "layer4", "head"]
    c = count_macs(m, {p: getattr(m, p) for p in parts})
    c1 = c["stem"] + c["layer1"] + c["exit1"]
    c2 = c1 + c["layer2"] + c["exit2"]
    c3 = c2 + c["layer3"] + c["layer4"] + c["head"]
    return torch.tensor([c1, c2, c3]) / full


# ---------- model outputs and calibration ----------
@torch.no_grad()
def collect(model, loader, device):
    logits, labels = [[], [], []], []
    for images, y in loader:
        for i, out in enumerate(model(images.to(device))):
            logits[i].append(out.float().cpu())
        labels.append(y)
    return [torch.cat(x) for x in logits], torch.cat(labels)


def fit_temperature(logits, labels):
    """One number T per exit: divide the logits by it to fix over/under-confidence."""
    log_t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=100, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(logits / log_t.exp(), labels)
        loss.backward()
        return loss

    opt.step(closure)
    return log_t.exp().item()


def ece(logits, labels, bins=15):
    """Expected Calibration Error: gap between confidence and actual accuracy."""
    conf, pred = logits.softmax(1).max(1)
    correct = (pred == labels).float()
    total = 0.0
    edges = torch.linspace(0, 1, bins + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (conf > lo) & (conf <= hi)
        if mask.any():
            total += mask.float().mean() * (conf[mask].mean() - correct[mask].mean()).abs()
    return float(total)


# ---------- exit rules: higher score = more sure ----------
def score(logits, rule):
    p = logits.softmax(1)
    if rule == "confidence":
        return p.max(1).values
    if rule == "margin":
        top2 = p.topk(2, 1).values
        return top2[:, 0] - top2[:, 1]
    return (p * p.clamp_min(1e-12).log()).sum(1)  # negative entropy


def run_policy(preds, labels, scores, t1, t2, costs):
    at1 = scores[0] >= t1
    at2 = ~at1 & (scores[1] >= t2)
    exit_id = torch.full_like(labels, 2)
    exit_id[at2] = 1
    exit_id[at1] = 0
    pred = preds[exit_id, torch.arange(len(labels))]
    acc = 100 * (pred == labels).float().mean().item()
    cost = costs[exit_id].mean().item()
    share = [(exit_id == i).float().mean().item() for i in range(3)]
    return acc, cost, share


def candidate_thresholds(scores, steps=41):
    """Thresholds that let 0%, 2.5%, ... 100% of validation images pass."""
    q = torch.quantile(scores, torch.linspace(0, 1, steps))
    return torch.cat([q, torch.tensor([float("inf")])]).tolist()


def best_thresholds(logits, labels, scores, budget, costs):
    """Most accurate pair of thresholds on VALIDATION data within the budget."""
    preds = torch.stack([l.argmax(1) for l in logits])
    best = None
    for t1 in candidate_thresholds(scores[0]):
        for t2 in candidate_thresholds(scores[1]):
            acc, cost, _ = run_policy(preds, labels, scores, t1, t2, costs)
            if cost <= budget and (best is None or acc > best[0]):
                best = (acc, t1, t2)
    return best


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    _, val_loader, test_loader = get_loaders()
    model = MultiExitResNet18().to(device)
    model.load_state_dict(torch.load("multi_exit_best.pt", map_location=device))
    model.eval()

    val_logits, val_y = collect(model, val_loader, device)
    test_logits, test_y = collect(model, test_loader, device)
    costs = exit_costs()
    print("cost of each exit vs plain ResNet-18:", [f"{c:.0%}" for c in costs.tolist()])

    temps = [fit_temperature(l, val_y) for l in val_logits]
    for i, t in enumerate(temps):
        print(f"exit {i + 1}: T={t:.2f}  test ECE {ece(test_logits[i], test_y):.3f}"
              f" -> {ece(test_logits[i] / t, test_y):.3f}")

    budgets = [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    rows, curves = [], {}
    for calibrated in (False, True):
        v = [l / t for l, t in zip(val_logits, temps)] if calibrated else val_logits
        te = [l / t for l, t in zip(test_logits, temps)] if calibrated else test_logits
        for rule in ("confidence", "margin", "entropy"):
            name = rule + (" + temp" if calibrated else "")
            v_s = [score(l, rule) for l in v]
            te_s = [score(l, rule) for l in te]
            for b in budgets:
                _, t1, t2 = best_thresholds(v, val_y, v_s, b, costs)
                acc, cost, share = run_policy(torch.stack([l.argmax(1) for l in te]), test_y, te_s, t1, t2, costs)
                rows.append([name, b, round(cost, 3), round(acc, 2), *[round(s, 3) for s in share]])
                curves.setdefault(name, []).append((100 * cost, acc))
                print(f"{name:18s} budget {b:.0%}  used {cost:.0%}  test {acc:.2f}%  "
                      f"exits {share[0]:.0%}/{share[1]:.0%}/{share[2]:.0%}", flush=True)

    with open("exit_results.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["rule", "budget", "cost", "test_acc", "exit1", "exit2", "final"])
        w.writerows(rows)

    plt.figure(figsize=(8, 5))
    for name, pts in curves.items():
        x, y = zip(*pts)
        plt.plot(x, y, "--" if "temp" in name else "-", marker="o", ms=4, label=name)
    plt.xlabel("Average compute (% of plain ResNet-18)")
    plt.ylabel("Test accuracy (%)")
    plt.title("CIFAR-100: accuracy vs compute")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig("tradeoff.png", dpi=150)
    print("saved exit_results.csv and tradeoff.png")


if __name__ == "__main__":
    main()
