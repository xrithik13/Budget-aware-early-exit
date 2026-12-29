import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

MEAN = (0.5071, 0.4865, 0.4409)
STD = (0.2673, 0.2564, 0.2762)


def get_loaders(root="data", batch_size=128, val_size=5000, seed=42):
    plain = transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    augment = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])

    train_aug = datasets.CIFAR100(root, train=True, download=True, transform=augment)
    train_plain = datasets.CIFAR100(root, train=True, download=True, transform=plain)
    test = datasets.CIFAR100(root, train=False, download=True, transform=plain)

    # Same split every run; validation images are never augmented.
    order = torch.randperm(len(train_aug), generator=torch.Generator().manual_seed(seed)).tolist()
    train_set = Subset(train_aug, order[val_size:])
    val_set = Subset(train_plain, order[:val_size])

    kwargs = dict(batch_size=batch_size, num_workers=2, pin_memory=torch.cuda.is_available())
    return (
        DataLoader(train_set, shuffle=True, **kwargs),
        DataLoader(val_set, **kwargs),
        DataLoader(test, **kwargs),
    )
