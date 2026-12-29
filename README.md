# Budget-aware early exiting with a multi-exit ResNet-18

Easy images should not cost as much to classify as hard ones. This project adds two
early exits to a ResNet-18 and chooses exit thresholds to meet an average compute budget.

**Result (CIFAR-100):** at 70% of the baseline's multiply-adds, test accuracy is
75.90%, against 76.59% for a plain ResNet-18.

![Accuracy vs compute](results/tradeoff.png)

## Architecture

```
image → layer1 → layer2 → layer3 → layer4 → final answer
           ↓        ↓
        exit 1    exit 2
```

Each early exit is a 3x3 convolution (stride 2), batch norm, ReLU, average pooling and a
linear classifier. All three outputs are trained jointly with loss weights 0.3, 0.6 and 1.0.

## Results

45,000 training, 5,000 validation and 10,000 test images; 100 epochs, SGD with cosine schedule.

| Output | Test accuracy | Multiply-adds vs baseline |
|---|---|---|
| Plain ResNet-18 | 76.59% | 100% |
| Exit 1 | 49.04% | 31% |
| Exit 2 | 70.80% | 57% |
| Final exit | 76.96% | 105% |

Adaptive inference, maximum-confidence rule:

| Average compute | Test accuracy |
|---|---|
| 50% | 68.69% |
| 60% | 73.26% |
| 70% | 75.90% |
| 80% | 76.80% |

### What I learned

- **Exit rules:** confidence and margin were nearly tied. Entropy was slightly worse at several budgets.
- **Calibration:** temperature scaling lowered test ECE (exit 1: 0.074 to 0.014, exit 2: 0.044 to
  0.010, final: 0.080 to 0.038) but barely changed the accuracy-compute trade-off.
- **Exit usage:** exit 2 does most of the work. At the 80% budget, only 2 to 5% of images leave at exit 1.

### Latency (batch size 1, median)

| Device | Plain ResNet-18 | Exit 1 / 2 / 3 | Adaptive, 70% budget |
|---|---|---|---|
| CPU (Kaggle) | 13.26 ms | 3.49 / 6.65 / 14.15 ms | 8.81 ms (66%) |
| T4 GPU | 2.71 ms | 0.77 / 1.51 / 3.24 ms | 2.01 ms (74%) |

The adaptive figure is an estimate: the time of each path weighted by the share of test
images taking it (10% / 57% / 33%).

## Limitations

- One dataset and one training run per model, so small differences may be noise.
- The validation set is used to pick the checkpoint, temperatures and thresholds.
- The budget is an average over a dataset, not a guarantee for each image.
- No energy measurements.
- Early exiting and budgeted inference are established ideas (BranchyNet, MSDNet, EENet).
  This is a study of them, not a new method.

## Reproduce

```bash
pip install -r requirements.txt
python train.py --epochs 100         # baseline
python train_multi.py --epochs 100   # three-exit model
python exit_rules.py                 # writes exit_results.csv and tradeoff.png
python plot.py                       # adds the baseline line to the graph
python benchmark.py                  # latency
python -m pytest                     # exit-policy tests
```

## Next steps

Learned exit scheduler, Tiny ImageNet, corrupted-image tests, repeated runs.
