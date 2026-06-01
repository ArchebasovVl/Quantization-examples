import os
import torch
import time
import numpy as np
import torch.ao.quantization as quant

from copy import deepcopy
from torch.ao.quantization.quantize_fx import prepare_fx, convert_fx
from torch.ao.quantization import get_default_qconfig
from torch.utils.data import DataLoader
from torch import nn
from tiny_imagenet_torch import TinyImageNet
from torchvision.datasets import CIFAR100
from torchvision import transforms, models
from tqdm import tqdm


transform = transforms.Compose([
    transforms.Resize(128),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

torch.backends.quantized.engine = "fbgemm"
calibration_imagenet_dataset = TinyImageNet(
    root="./data",
    train=True,
    download=False,
    transform=transform
)
calibration_cifar_dataset = CIFAR100(
    root="./data",
    train=True,
    download=False,
    transform=transform
)
benchmark_imagenet_dataset = TinyImageNet(
    root="./data",
    train=False,
    download=False,
    transform=transform
)
benchmark_cifar_dataset = CIFAR100(
    root="./data",
    train=False,
    download=False,
    transform=transform
)
calibration_imagenet_loader = DataLoader(
    calibration_imagenet_dataset,
    batch_size=32,
    shuffle=False,
    pin_memory=True,
    num_workers=4,
    persistent_workers=True
)
calibration_cifar_loader = DataLoader(
    calibration_cifar_dataset,
    batch_size=32,
    shuffle=False,
    pin_memory=True,
    num_workers=4,
    persistent_workers=True
)
benchmark_imagenet_loader32 = DataLoader(
    calibration_imagenet_dataset,
    batch_size=32,
    shuffle=False,
    pin_memory=True,
    num_workers=4,
    persistent_workers=True
)
benchmark_cifar_loader32 = DataLoader(
    calibration_cifar_dataset,
    batch_size=32,
    shuffle=False,
    pin_memory=True,
    num_workers=4,
    persistent_workers=True
)
benchmark_imagenet_loader1 = DataLoader(
    calibration_imagenet_dataset,
    batch_size=1,
    shuffle=False,
    pin_memory=True,
    num_workers=4,
    persistent_workers=True
)
benchmark_cifar_loader1 = DataLoader(
    calibration_cifar_dataset,
    batch_size=1,
    shuffle=False,
    pin_memory=True,
    num_workers=4,
    persistent_workers=True
)
evaluate_cifar_loader = DataLoader(
    benchmark_cifar_dataset,
    batch_size=32,
    shuffle=False,
    pin_memory=True,
    num_workers=4,
    persistent_workers=True
)
evaluate_imagenet_loader = DataLoader(
    benchmark_imagenet_dataset,
    batch_size=32,
    shuffle=False,
    pin_memory=True,
    num_workers=4,
    persistent_workers=True
)


@torch.no_grad()
def evaluate(model, loader, criterion, device="cpu", iters=50):
    model.eval()

    correct = 0
    total = 0
    loss = 0

    print("evaluation...")
    for i, (images, labels) in tqdm(enumerate(loader)):
        if i >= iters:
            break

        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        outputs = model(images)
        preds = outputs.argmax(dim=1)

        correct += (preds == labels).sum().item()
        total += labels.size(0)
        loss += criterion(outputs, labels) / iters

    return correct / total, loss


class QuantWrapper(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.quant = quant.QuantStub()
        self.model = model
        self.dequant = quant.DeQuantStub()

    def forward(self, x):
        x = self.quant(x)
        x = self.model(x)
        x = self.dequant(x)
        return x


def quantize_dynamic(model):
    model.eval()

    model_quantized = quant.quantize_dynamic(
        model, {torch.nn.Linear}, dtype=torch.qint8)
    return model_quantized


def quantize_static(model, calibration_loader):
    model.eval()

    model_prepared = QuantWrapper(deepcopy(model))
    model_prepared = fuse(model_prepared)
    model_prepared.qconfig = quant.get_default_qconfig("fbgemm")
    model_prepared = quant.prepare(model_prepared)

    with torch.no_grad():
        i = 10
        print("calibration...")
        for batch in tqdm(calibration_loader):
            inputs = batch[0]
            model_prepared(inputs)

            i -= 1
            if i == 0:
                break

    model_quantized = quant.convert(model_prepared)
    return model_quantized


def quantize_static_fx(model, calibration_loader):
    model.eval()

    qconfig = get_default_qconfig("fbgemm")
    qconfig_dict = {"": qconfig}

    example_inputs = next(iter(calibration_loader))[0]

    model_prepared = prepare_fx(model, qconfig_dict, example_inputs)

    with torch.no_grad():
        print("calibration...")
        for i, batch in tqdm(enumerate(calibration_loader)):
            model_prepared(batch[0])
            if i == 50:
                break

    model_quantized = convert_fx(model_prepared)
    return model_quantized


def safe_fuse(block, layers):
    modules = []
    for name in layers:
        if not hasattr(block, name):
            return
        modules.append(getattr(block, name))

    if isinstance(modules[-1], torch.nn.Identity):
        if len(layers) == 3:
            try:
                quant.fuse_modules(block, [layers[:2]], inplace=True)
            except Exception:
                pass
        return

    try:
        quant.fuse_modules(block, [layers], inplace=True)
    except Exception:
        pass


def fuse(model):
    for module_name, module in model.named_children():
        if module_name.startswith("layer"):
            for basic_block in module:
                safe_fuse(basic_block, ["conv1", "bn1", "relu"])
                safe_fuse(basic_block, ["conv2", "bn2", "relu"])
                safe_fuse(basic_block, ["conv3", "bn3"])
        elif module_name == "conv1":
            try:
                quant.fuse_modules(
                    model, [["conv1", "bn1", "relu"]], inplace=True)
            except Exception:
                pass

    return model


def load_resnet(model_path, num_classes):
    model = models.resnet50(weights=None)
    model.fc = torch.nn.Linear(model.fc.in_features, num_classes)
    weights = torch.load(f"./models/{model_path}", weights_only=True)
    model.load_state_dict(weights)

    return model


def load_efficientnet(model_path, num_classes):
    model = models.efficientnet_b3(weights=None)
    model.classifier = torch.nn.Sequential(
        torch.nn.Dropout(p=0.4, inplace=True),
        torch.nn.Linear(model.classifier[1].in_features, num_classes)
    )
    weights = torch.load(
        f"./models/{model_path}", weights_only=True)
    model.load_state_dict(weights)

    return model


def benchmark_quantized(model, dataloader, device="cuda", warmup=10, iters=50):
    model = model.to(device)
    model.eval()

    latencies = []

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    with torch.no_grad():
        for i, batch in enumerate(dataloader):
            if i >= warmup:
                break
            inputs = batch[0].to(device)
            _ = model(inputs)

        if device == "cuda":
            torch.cuda.synchronize()

        print("benchmarking...")
        for i, batch in tqdm(enumerate(dataloader)):
            if i >= iters:
                break

            inputs = batch[0].to(device)

            start = time.perf_counter()
            model(inputs)
            if device == "cuda":
                torch.cuda.synchronize()
            end = time.perf_counter()

            latencies.append(end - start)

    param_size = sum(p.numel() for p in model.parameters())
    param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    latency_mean = np.mean(latencies)
    latency_std = np.std(latencies)

    if device == "cuda":
        peak_memory = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
    else:
        peak_memory = 0

    results = {
        "latency_mean_ms": latency_mean * 1000,
        "latency_std_ms": latency_std * 1000,
        "params": param_size,
        "params_memory_mb": param_bytes / 1024 / 1024,
        "throughput_samples_per_sec": min(len(dataloader.dataset), iters) / sum(latencies),
        "peak_memory_mb": peak_memory,
    }
    return results


def main():
    criterion = nn.CrossEntropyLoss()

    for model_path in os.listdir("./models"):
        if not model_path.endswith(".pt"):
            continue

        dataset_name = model_path.split("_")[1].removesuffix(".pt")
        model_name = model_path.split("_")[0]
        print(model_path, model_name, dataset_name)

        if dataset_name == "cifar":
            calibration_loader = calibration_cifar_loader
            loader32 = benchmark_cifar_loader32
            loader1 = benchmark_cifar_loader1
            loader_eval = evaluate_cifar_loader
            num_classes = 100
        elif dataset_name == "tinyimagenet":
            calibration_loader = calibration_imagenet_loader
            loader32 = benchmark_imagenet_loader32
            loader1 = benchmark_imagenet_loader1
            loader_eval = evaluate_imagenet_loader
            num_classes = 200

        if model_name == "resnet50":
            model = load_resnet(model_path, num_classes)
        elif model_name == "efficientnetb3":
            model = load_efficientnet(model_path, num_classes)

        model_dq = quantize_dynamic(model)
        model_sq = quantize_static_fx(model, calibration_loader)

        results_32 = benchmark_quantized(model_sq, loader32, device="cpu")
        results_1 = benchmark_quantized(model_sq, loader1, device="cpu")
        accuracy, loss = evaluate(model_sq, loader_eval, criterion)

        with open(f"./models/sq_{model_path.removesuffix(".pt")}.log", "w") as file:
            print(model_path, model_name, dataset_name, "\n", file=file)
            print("\nbatch size 32:", file=file)
            for k, v in results_32.items():
                print(f"{k}: {v:.2f}", file=file)
            print("\nbatch size 1:", file=file)
            for k, v in results_1.items():
                print(f"{k}: {v:.2f}", file=file)
            print("\naccuracy:", accuracy, file=file)
            print("loss:", loss, file=file)

        results_32 = benchmark_quantized(model_dq, loader32, device="cpu")
        results_1 = benchmark_quantized(model_dq, loader1, device="cpu")
        accuracy, loss = evaluate(model_dq, loader_eval, criterion)

        with open(f"./models/dq_{model_path.removesuffix(".pt")}.log", "w") as file:
            print(model_path, model_name, dataset_name, file=file)
            print("\nbatch size 32:", file=file)
            for k, v in results_32.items():
                print(f"{k}: {v:.2f}", file=file)
            print("\nbatch size 1:", file=file)
            for k, v in results_1.items():
                print(f"{k}: {v:.2f}", file=file)
            print("\naccuracy:", accuracy, file=file)
            print("loss:", loss, file=file)

        torch.save(model_dq.state_dict(), f"./models/dq_{model_path}")
        torch.save(model_sq.state_dict(), f"./models/sq_{model_path}")


if __name__ == "__main__":
    main()
