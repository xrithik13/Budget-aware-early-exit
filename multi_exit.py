from torch import nn

from model import ResNet18


def exit_head(in_ch, num_classes):
    # Small conv (halves height and width), then pool, then classify.
    return nn.Sequential(
        nn.Conv2d(in_ch, 128, 3, 2, 1, bias=False), nn.BatchNorm2d(128), nn.ReLU(),
        nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(128, num_classes),
    )


class MultiExitResNet18(ResNet18):
    def __init__(self, num_classes=100):
        super().__init__(num_classes)
        self.exit1 = exit_head(64, num_classes)    # after layer1
        self.exit2 = exit_head(128, num_classes)   # after layer2

    def forward(self, x):
        x = self.layer1(self.stem(x))
        out1 = self.exit1(x)
        x = self.layer2(x)
        out2 = self.exit2(x)
        x = self.layer4(self.layer3(x))
        return [out1, out2, self.head(x)]
