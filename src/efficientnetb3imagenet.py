import torch
import torch.nn as nn
import torch.optim as optim
import random
import numpy as np
from torch.utils.data import DataLoader
from torchvision import transforms
from tiny_imagenet_torch import TinyImageNet
from torchvision import models
from tqdm import tqdm

torch.manual_seed(0)
random.seed(0)
np.random.seed(0)
torch.use_deterministic_algorithms(True)

g = torch.Generator()
g.manual_seed(0)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(device)


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2 ** 32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def train_one_epoch(model, loader, criterion, optimizer, scheduler):
    model.train()

    total_loss = 0
    correct = 0
    total = 0

    for images, labels in tqdm(loader, ncols=60):

        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)
        loss.backward()

        optimizer.step()

        total_loss += loss.item() * images.size(0)

        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    scheduler.step()

    loss = total_loss / total
    acc = correct / total

    return loss, acc


@torch.no_grad()
def evaluate(model, loader, criterion):

    model.eval()

    correct = 0
    total = 0

    loss = 0

    for images, labels in loader:

        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        outputs = model(images)

        preds = outputs.argmax(dim=1)

        correct += (preds == labels).sum().item()
        total += labels.size(0)
        loss += criterion(outputs, labels)

    return correct / total, loss / total


def main():
    transform_test = transforms.Compose([
        transforms.Resize(128),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    transform_train = transforms.Compose([
        transforms.RandomResizedCrop(128),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(0.2, 0.2, 0.2, 0.1),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    train_dataset = TinyImageNet(
        root='../data',
        train=True,
        download=False,
        transform=transform_train
    )
    test_dataset = TinyImageNet(
        root='../data',
        train=False,
        download=False,
        transform=transform_test
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=28,
        shuffle=True,
        pin_memory=True,
        num_workers=4,
        worker_init_fn=seed_worker,
        generator=g,
        persistent_workers=True
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=28,
        shuffle=False,
        pin_memory=True,
        num_workers=4,
        worker_init_fn=seed_worker,
        generator=g,
        persistent_workers=True
    )

    epochs = 30
    num_classes = 200
    model = models.efficientnet_b3(weights=None)
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.4, inplace=True),
        nn.Linear(model.classifier[1].in_features, num_classes)
    )
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(
        model.parameters(),
        lr=3e-4,
        weight_decay=1e-4
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs
    )

    for epoch in range(epochs):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, scheduler)
        test_acc, test_loss = evaluate(model, test_loader, criterion)
        print(
            f"Epoch {epoch + 1}/{epochs} | "
            f"train loss {train_loss:.4f} | "
            f"test loss {test_loss:.4f} | "
            f"train acc {train_acc:.3f} | "
            f"test acc {test_acc:.3f}"
        )

    torch.save(model.state_dict(), '../models/efficientnetb3_tinyimagenet.pt')


if __name__ == '__main__':
    main()
