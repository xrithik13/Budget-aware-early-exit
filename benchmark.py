"""Single-image latency: plain ResNet-18 vs stopping at each exit."""
import time

import torch

from model import ResNet18
from multi_exit import MultiExitResNet18

# Share of test images leaving at each exit (confidence rule, 70% budget).
SHARES = [0.10, 0.57, 0.33]


def run_until(m, x, k):
    """Run only as far as exit k, including the confidence checks on the way."""
    x = m.layer1(m.stem(x))
    m.exit1(x).softmax(1).max().item()
    if k == 1:
        return
    x = m.layer2(x)
    m.exit2(x).softmax(1).max().item()
    if k == 2:
        return
    m.head(m.layer4(m.layer3(x))).argmax(1).item()


@torch.no_grad()
def time_ms(fn, device, warmup=50, runs=300):
    times = []
    for i in range(warmup + runs):
        if device == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        fn()
        if device == "cuda":
            torch.cuda.synchronize()
        if i >= warmup:
            times.append((time.perf_counter() - start) * 1000)
    return sorted(times)[len(times) // 2]  # median ignores random spikes


def main():
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    for device in devices:
        base = ResNet18().to(device).eval()
        multi = MultiExitResNet18().to(device).eval()
        x = torch.randn(1, 3, 32, 32, device=device)
        base_ms = time_ms(lambda: base(x).argmax(1).item(), device)
        exit_ms = [time_ms(lambda: run_until(multi, x, k), device) for k in (1, 2, 3)]
        expected = sum(s * t for s, t in zip(SHARES, exit_ms))
        print(f"{device}: baseline {base_ms:.2f} ms | exits " +
              " / ".join(f"{t:.2f}" for t in exit_ms) +
              f" ms | expected adaptive {expected:.2f} ms ({expected / base_ms:.0%} of baseline)")


if __name__ == "__main__":
    main()
