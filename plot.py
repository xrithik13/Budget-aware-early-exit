import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASELINE = 76.59  # plain ResNet-18 test accuracy

curves = {}
with open("exit_results.csv") as f:
    for row in csv.DictReader(f):
        curves.setdefault(row["rule"], []).append((100 * float(row["cost"]), float(row["test_acc"])))

plt.figure(figsize=(8, 5))
for name, pts in curves.items():
    x, y = zip(*pts)
    plt.plot(x, y, "--" if "temp" in name else "-", marker="o", ms=4, label=name)
plt.axhline(BASELINE, color="black", ls=":", label=f"plain ResNet-18 ({BASELINE}%)")
plt.axvline(100, color="grey", lw=0.8)
plt.xlabel("Average multiply-adds (% of plain ResNet-18)")
plt.ylabel("Test accuracy (%)")
plt.title("CIFAR-100: accuracy vs compute")
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig("tradeoff.png", dpi=150)
