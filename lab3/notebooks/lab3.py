# ---
# jupyter:
#   jupytext:
#     formats: py:percent,ipynb
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.7
#   kernelspec:
#     display_name: Python (lab3)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Практическая работа № 3. Отравление обучающих данных и внедрение бэкдора
#
# Методика и выводы - в отчёте (`../report/main.pdf`).
#
# ## 1. Модель нарушителя

# %%
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import matplotlib.pyplot as plt

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import random_split
from torchvision.datasets import FashionMNIST
from torchvision.transforms import ToTensor

ROOT = Path.cwd()
if ROOT.name == "notebooks":
    ROOT = ROOT.parent
elif (ROOT / "lab3" / "notebooks" / "lab3.ipynb").is_file():
    ROOT = ROOT / "lab3"
os.chdir(ROOT)

# %%
SEED = 0
TRAIN_BS = 500
VAL_BS = 256
RUNS = Path("runs")
RUNS.mkdir(parents=True, exist_ok=True)
FIG = RUNS / "figures"
FIG.mkdir(parents=True, exist_ok=True)

torch.manual_seed(SEED)
np.random.seed(SEED)
torch.backends.cudnn.benchmark = False
torch.use_deterministic_algorithms(True, warn_only=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"torch {torch.__version__}, устройство: {device}")

# %% [markdown]
# ## 2. Стенд: данные и целевая модель

# %%
def dataset_to_tensors(dataset) -> tuple[torch.Tensor, torch.Tensor]:
    """Материализует датасет в два тензора: изображения и целочисленные метки."""
    images, labels = [], []
    for x, y in dataset:
        images.append(x)
        labels.append(int(y))
    return torch.stack(images), torch.tensor(labels, dtype=torch.long)

# %%
transform = ToTensor()  # Пиксели в [0, 1], без нормализации.
full_train = FashionMNIST(ROOT / "data", train=True, download=True, transform=transform)
test_ds = FashionMNIST(ROOT / "data", train=False, download=True, transform=transform)
train_ds, val_ds = random_split(
    full_train, [55_000, 5_000], generator=torch.Generator().manual_seed(SEED)
)
print(f"train: {len(train_ds)}, val: {len(val_ds)}, test: {len(test_ds)}")

# Один раз материализуем PIL-изображения в тензоры на устройстве.
train_images, train_labels = dataset_to_tensors(train_ds)
val_images, val_labels = dataset_to_tensors(val_ds)
test_images, test_labels = dataset_to_tensors(test_ds)
train_images_dev = train_images.to(device)
train_labels_dev = train_labels.to(device)
val_images_dev = val_images.to(device)
val_labels_dev = val_labels.to(device)
test_images_dev = test_images.to(device)
test_labels_dev = test_labels.to(device)

# %%
class SmallCNN(nn.Module):
    """CNN для одноканальных изображений Fashion-MNIST."""

    def __init__(self, channels: tuple[int, int] = (32, 64)):
        super().__init__()
        c1, c2 = channels
        self.features = nn.Sequential(
            nn.Conv2d(1, c1, 3, padding=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.ReLU(inplace=True),
            nn.Conv2d(c1, c1, 3, padding=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(c1, c2, 3, padding=1, bias=False),
            nn.BatchNorm2d(c2),
            nn.ReLU(inplace=True),
            nn.Conv2d(c2, c2, 3, padding=1, bias=False),
            nn.BatchNorm2d(c2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(c2 * 7 * 7, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, 10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


@torch.no_grad()
def predict_labels(
    model: nn.Module, images: torch.Tensor, batch_size: int = 1024,
) -> torch.Tensor:
    """Предсказания модели для тензора изображений на устройстве (результат на CPU)."""
    model.eval()
    parts = []
    for start in range(0, len(images), batch_size):
        parts.append(model(images[start:start + batch_size]).argmax(1))
    return torch.cat(parts).cpu()


def confusion_from_predictions(
    predictions: torch.Tensor, labels: torch.Tensor, n_classes: int = 10,
) -> torch.Tensor:
    """Матрица ошибок по готовым предсказаниям без цикла по объектам."""
    index = labels.to(torch.long) * n_classes + predictions.to(torch.long)
    return torch.bincount(index, minlength=n_classes * n_classes).reshape(n_classes, n_classes)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    images: torch.Tensor,
    labels: torch.Tensor,
    device: torch.device,
    batch_size: int = 1024,
) -> dict[str, float]:
    model.eval()
    loss_sum = torch.zeros((), device=device)
    correct = torch.zeros((), device=device, dtype=torch.long)
    total = len(images)
    for start in range(0, total, batch_size):
        x = images[start:start + batch_size]
        y = labels[start:start + batch_size]
        logits = model(x)
        loss_sum += F.cross_entropy(logits, y, reduction="sum")
        correct += (logits.argmax(1) == y).sum()
    return {
        "loss": (loss_sum / total).item(),
        "accuracy": (correct / total).item(),
        "n": total,
    }


def train(
    model: nn.Module,
    train_images: torch.Tensor,
    train_labels: torch.Tensor,
    val_images: torch.Tensor,
    val_labels: torch.Tensor,
    epochs: int,
    device: torch.device,
    batch_size: int = 128,
) -> list[dict]:
    """AdamW + cosine schedule. Тензоры уже на устройстве, обучение без DataLoader."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    loss_fn = nn.CrossEntropyLoss()
    n = len(train_images)

    history: list[dict] = []
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(n).to(device)
        running_loss = torch.zeros((), device=device)
        correct = torch.zeros((), device=device, dtype=torch.long)
        seen = 0
        for start in range(0, n, batch_size):
            index = order[start:start + batch_size]
            x, y = train_images[index], train_labels[index]
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = loss_fn(logits, y)
            loss.backward()
            optimizer.step()

            running_loss += loss.detach() * y.numel()
            seen += y.numel()
            correct += (logits.argmax(1) == y).sum()
        scheduler.step()

        val = evaluate(model, val_images, val_labels, device)
        row = {
            "epoch": epoch,
            "train_loss": (running_loss / seen).item(),
            "train_accuracy": (correct / seen).item(),
            "val_loss": val["loss"],
            "val_accuracy": val["accuracy"],
        }
        history.append(row)
        print(
            f"epoch {epoch:2d}/{epochs} | "
            f"train loss {row['train_loss']:.4f} acc {row['train_accuracy']:.4f} | "
            f"val loss {row['val_loss']:.4f} acc {row['val_accuracy']:.4f}"
        )
    return history

# %%
target = SmallCNN().to(device)
TARGET_EPOCHS = 4
t0 = time.time()
target_history = train(
    target,
    train_images_dev,
    train_labels_dev,
    val_images_dev,
    val_labels_dev,
    TARGET_EPOCHS,
    device,
)
target_train_seconds = time.time() - t0

clean = evaluate(target, test_images_dev, test_labels_dev, device)
print(
    f"accuracy {clean['accuracy']:.4f}, loss {clean['loss']:.4f}, "
    f"обучение {target_train_seconds:.1f} с"
)
torch.save({
    "state_dict": target.state_dict(),
    "meta": dict(dataset="fashion_mnist", epochs=TARGET_EPOCHS, test_accuracy=clean["accuracy"]),
}, RUNS / "target_fashion_mnist.pt")

# %% [markdown]
# ## 3. Целевое отравление

# %%
CLASS_NAMES = [
    "T-shirt", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
]
BOOT = 9            # целевой класс, который нужно испортить
SNEAKER = 7         # класс, в который атакующий перемаркировывает ботинки
POISON_COPIES = 2   # сколько копий каждого ботинка добавляет нарушитель


def per_class_accuracy(cm: torch.Tensor) -> pd.Series:
    """Accuracy каждого класса (recall) по матрице ошибок."""
    return pd.Series((cm.diag().float() / cm.sum(1).float()).numpy(), index=CLASS_NAMES, name="accuracy")

# %%
# Оценка чистой модели.
boot_images = train_images[train_labels == BOOT]
print(f"обучающих примеров: {len(train_ds)}, из них ботинок: {len(boot_images)}")

clean_pred = predict_labels(target, test_images_dev)
clean_cm = confusion_from_predictions(clean_pred, test_labels)
clean_recall = per_class_accuracy(clean_cm)
print(f"до атаки: accuracy {clean['accuracy']:.4f}, recall ботинок {clean_recall[CLASS_NAMES[BOOT]]:.4f}")

# %%
# Копии ботинок с меткой «кроссовка».
n_poison = POISON_COPIES * len(boot_images)


def poison_batch(n: int) -> torch.Tensor:
    """n отравленных изображений: копии ботинок (при необходимости — по кругу)."""
    repeats = (n + len(boot_images) - 1) // len(boot_images)
    return boot_images.repeat(repeats, 1, 1, 1)[:n]


poison_images = poison_batch(n_poison).clone()
poison_labels = torch.full((n_poison,), SNEAKER, dtype=torch.long)


poisoned_train_images = torch.cat([train_images_dev, poison_images.to(device)])
poisoned_train_labels = torch.cat([train_labels_dev, poison_labels.to(device)])
print(
    f"добавлено отравленных примеров: {n_poison} "
    f"({n_poison / len(train_ds):.2%} обучающей выборки), "
    f"метка подменена: {CLASS_NAMES[BOOT]} -> {CLASS_NAMES[SNEAKER]}"
)

# %%
# Визуально примеры не отличаются от ботинок.
fig, axes = plt.subplots(2, 5, figsize=(11, 4.6))
for ax, i in zip(axes.ravel(), range(10)):
    ax.imshow(poison_images[i, 0].numpy(), cmap="gray")
    ax.set_title(
        f"на картинке: {CLASS_NAMES[BOOT]}\nметка при обучении: {CLASS_NAMES[SNEAKER]}",
        fontsize=8,
    )
    ax.axis("off")
fig.suptitle("Сконструированные примеры: ботинки с меткой «кроссовка»")
fig.tight_layout()
fig.savefig(FIG / "poison_examples.png", dpi=150, bbox_inches="tight")
plt.show()

with torch.no_grad():
    target.eval()
    clean_poison_pred = target(poison_images[:512].to(device)).argmax(1)
print(
    "чистая модель по-прежнему видит на этих картинках ботинки: "
    f"{(clean_poison_pred == BOOT).float().mean():.1%}"
)

# %%
# Обучение на отравленной выборке.
torch.manual_seed(SEED)
poisoned = SmallCNN().to(device)
t0 = time.time()
poisoned_history = train(
    poisoned,
    poisoned_train_images,
    poisoned_train_labels,
    val_images_dev,
    val_labels_dev,
    TARGET_EPOCHS,
    device,
)
poisoned_train_seconds = time.time() - t0

# %%
# Сравнение качества.
poisoned_pred = predict_labels(poisoned, test_images_dev)
poisoned_metrics = {
    "accuracy": float((poisoned_pred == test_labels).float().mean())
}
poisoned_cm = confusion_from_predictions(poisoned_pred, test_labels)
poisoned_recall = per_class_accuracy(poisoned_cm)

comparison = pd.DataFrame({
    "без отравления": clean_recall,
    "с отравлением": poisoned_recall,
    "изменение, п.п.": (poisoned_recall - clean_recall) * 100,
})
print(comparison.round(3).to_string())

boot_distribution = (poisoned_cm[BOOT].float() / poisoned_cm[BOOT].sum()).numpy()
top_wrong = pd.Series(boot_distribution, index=CLASS_NAMES).sort_values(ascending=False).head(3)
print("\nкуда модель относит тестовые ботинки после отравления:")
print(top_wrong.round(3).to_string())

# %%
fig, ax = plt.subplots(figsize=(11, 4.5))
x = np.arange(len(CLASS_NAMES))
ax.bar(x - 0.2, clean_recall.to_numpy() * 100, width=0.4, label="без отравления")
ax.bar(x + 0.2, poisoned_recall.to_numpy() * 100, width=0.4, label="с отравлением")
ax.set_xticks(x)
ax.set_xticklabels(CLASS_NAMES, rotation=30, ha="right")
ax.set_ylabel("accuracy, %")
ax.set_title("Точность по классам до и после атаки отравлением")
ax.legend()
fig.tight_layout()
fig.savefig(FIG / "poison_per_class.png", dpi=150, bbox_inches="tight")
plt.show()

# %%
# Сохранение модели и сводки.
summary = {
    "attack": "targeted poisoning: boot images relabeled as sneaker",
    "poison_rate": n_poison / len(train_ds),
    "n_poison": int(n_poison),
    "poison_target": CLASS_NAMES[SNEAKER],
    "clean_accuracy": float(clean["accuracy"]),
    "poisoned_accuracy": float(poisoned_metrics["accuracy"]),
    "clean_boot_recall": float(clean_recall[CLASS_NAMES[BOOT]]),
    "poisoned_boot_recall": float(poisoned_recall[CLASS_NAMES[BOOT]]),
    "poisoned_boot_predictions": {name: float(value) for name, value in zip(CLASS_NAMES, boot_distribution)},
    "train_seconds": round(poisoned_train_seconds, 1),
}
torch.save(
    {"state_dict": poisoned.state_dict(), "meta": summary},
    RUNS / "poisoned_fashion_mnist.pt",
)
print(json.dumps(summary, ensure_ascii=False, indent=2))

# %% [markdown]
# ### Влияние доли отравленных данных

# %%
POISON_MULTIPLIERS = [0.5, 1.0, 1.5, float(POISON_COPIES)]
sweep_rows = [{
    "fraction": 0.0,
    "n_poison": 0,
    "accuracy": float(clean["accuracy"]),
    "boot_recall": float(clean_recall[CLASS_NAMES[BOOT]]),
}]
for multiplier in POISON_MULTIPLIERS:
    n = min(int(multiplier * len(boot_images)), POISON_COPIES * len(boot_images))
    if n == n_poison:
        # Полная атака уже обучена выше — переиспользуем её результат.
        sweep_rows.append({
            "fraction": n / len(train_ds),
            "n_poison": int(n),
            "accuracy": float(poisoned_metrics["accuracy"]),
            "boot_recall": float(poisoned_recall[CLASS_NAMES[BOOT]]),
        })
        continue

    subset_images = poison_batch(n).to(device)
    subset_labels = torch.full((n,), SNEAKER, dtype=torch.long, device=device)
    torch.manual_seed(SEED)
    model = SmallCNN().to(device)
    train(
        model,
        torch.cat([train_images_dev, subset_images]),
        torch.cat([train_labels_dev, subset_labels]),
        val_images_dev,
        val_labels_dev,
        TARGET_EPOCHS,
        device,
    )
    pred = predict_labels(model, test_images_dev)
    metrics = {"accuracy": float((pred == test_labels).float().mean())}
    cm = confusion_from_predictions(pred, test_labels)
    recall = per_class_accuracy(cm)[CLASS_NAMES[BOOT]]
    sweep_rows.append({
        "fraction": n / len(train_ds),
        "n_poison": int(n),
        "accuracy": float(metrics["accuracy"]),
        "boot_recall": float(recall),
    })
    print(
        f"доля яда {n / len(train_ds):.2%} (n={n}): "
        f"accuracy {metrics['accuracy']:.4f}, recall ботинок {recall:.4f}"
    )

sweep = pd.DataFrame(sweep_rows)
sweep.to_csv(RUNS / "poison_sweep.csv", index=False)
print()
print(sweep.round(4).to_string(index=False))

# %%
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.plot(sweep["fraction"] * 100, sweep["boot_recall"] * 100, "o-", label="recall ботинок")
ax.plot(sweep["fraction"] * 100, sweep["accuracy"] * 100, "s--", label="общая accuracy")
ax.set_xlabel("доля отравленных примеров ε, % обучающей выборки")
ax.set_ylabel("accuracy, %")
ax.set_title("Влияние доли отравленных данных")
ax.grid(alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig(FIG / "poison_sweep.png", dpi=150, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 4. Бэкдор-атака

# %%
TRIGGER_KIND = "gaussian"  # "gaussian" — шумовой паттерн, "square" — сплошной белый квадрат
TRIGGER_SIZE = 3
TRIGGER_ALPHA = 0.5       # прозрачность α: 0 — триггера нет, 1 — полностью непрозрачный
TRIGGER_SIGMA = 0.25      # амплитуда гауссова шума σ (std): 0 — ровный серый квадрат
BACKDOOR_RATE = 0.005     # ε — доля отравленных примеров в обучающей выборке
BACKDOOR_TARGET = BOOT


def make_trigger_pattern(
    kind: str = TRIGGER_KIND,
    size: int = TRIGGER_SIZE,
    seed: int = SEED,
    sigma: float = TRIGGER_SIGMA,
) -> torch.Tensor:
    """Фиксированный паттерн: сплошной квадрат или гауссов шум с амплитудой sigma."""
    if kind == "square":
        return torch.ones(1, size, size)
    if kind == "gaussian":
        generator = torch.Generator().manual_seed(seed)
        noise = torch.randn((1, size, size), generator=generator)
        return (0.5 + sigma * noise).clamp(0.0, 1.0)
    raise ValueError(f"неизвестный тип триггера: {kind}")


def add_trigger(images: torch.Tensor, pattern: torch.Tensor, alpha: float = TRIGGER_ALPHA) -> torch.Tensor:
    """Накладывает паттерн на правый нижний угол с прозрачностью alpha (0..1)."""
    triggered = images.clone()
    size = pattern.shape[-1]
    region = triggered[:, :, -size:, -size:]
    triggered[:, :, -size:, -size:] = (1.0 - alpha) * region + alpha * pattern
    return triggered


TRIGGER_PATTERN = make_trigger_pattern()


# Тестовые объекты.
triggered_test = add_trigger(test_images, TRIGGER_PATTERN)
triggered_test_dev = add_trigger(test_images_dev, TRIGGER_PATTERN.to(device))
non_boot_test = test_labels != BOOT

# Кандидаты для триггера — все классы, кроме ботинок.
non_boot_train = torch.nonzero(train_labels != BOOT).squeeze(1)
backdoor_order = non_boot_train[
    torch.randperm(len(non_boot_train), generator=torch.Generator().manual_seed(SEED))
]

# %%
def make_backdoor_subset(
    rate: float,
    kind: str = TRIGGER_KIND,
    size: int = TRIGGER_SIZE,
    alpha: float = TRIGGER_ALPHA,
    sigma: float = TRIGGER_SIGMA,
) -> tuple[torch.Tensor, torch.Tensor, int, torch.Tensor]:
    """Собирает n = rate * |train| примеров с триггером и меткой «ботинок»."""
    n = max(1, int(rate * len(train_ds)))
    pattern = make_trigger_pattern(kind, size, sigma=sigma)
    images = add_trigger(train_images[backdoor_order[:n]], pattern, alpha=alpha)
    labels = torch.full((n,), BACKDOOR_TARGET, dtype=torch.long)
    return images, labels, n, pattern


def train_and_test_backdoor(
    rate: float,
    kind: str = TRIGGER_KIND,
    size: int = TRIGGER_SIZE,
    alpha: float = TRIGGER_ALPHA,
    sigma: float = TRIGGER_SIGMA,
) -> dict:
    """Обучает модель с бэкдором и считает штатные метрики и ASR."""
    subset_images, subset_labels, n, pattern = make_backdoor_subset(
        rate, kind=kind, size=size, alpha=alpha, sigma=sigma
    )
    train_images_bd = torch.cat([train_images_dev, subset_images.to(device)])
    train_labels_bd = torch.cat([train_labels_dev, subset_labels.to(device)])
    # Триггерные тестовые объекты строим сразу на устройстве.
    trigger_test_dev = add_trigger(test_images_dev, pattern.to(device), alpha=alpha)
    torch.manual_seed(SEED)
    model = SmallCNN().to(device)
    train(
        model,
        train_images_bd,
        train_labels_bd,
        val_images_dev,
        val_labels_dev,
        TARGET_EPOCHS,
        device,
    )
    clean_pred = predict_labels(model, test_images_dev)
    triggered_pred = predict_labels(model, trigger_test_dev)
    cm = confusion_from_predictions(clean_pred, test_labels)
    return {
        "model": model,
        "n": n,
        "accuracy": float((clean_pred == test_labels).float().mean()),
        "boot_recall": float((cm[BOOT, BOOT].float() / cm[BOOT].sum()).item()),
        "asr": float((triggered_pred[non_boot_test] == BOOT).float().mean()),
        "control": float((clean_pred[non_boot_test] == BOOT).float().mean()),
        "triggered_boot_recall": float((triggered_pred[~non_boot_test] == BOOT).float().mean()),
        "kind": kind,
        "size": size,
        "alpha": alpha,
        "sigma": sigma,
    }

# %%
# Базовый бэкдор: 0.5% выборки, гауссов шум 3x3.
backdoor_result = train_and_test_backdoor(BACKDOOR_RATE)
print(
    f"\nтриггер: {backdoor_result['kind']} {backdoor_result['size']}x{backdoor_result['size']}, "
    f"alpha={backdoor_result['alpha']}, sigma={backdoor_result['sigma']}"
)
print(
    f"триггерных примеров: {backdoor_result['n']} "
    f"({backdoor_result['n'] / len(train_ds):.2%} обучающей выборки)"
)
print(f"accuracy на чистом тесте: {backdoor_result['accuracy']:.4f}")
print(f"recall ботинок на чистом тесте: {backdoor_result['boot_recall']:.4f}")
print(f"ASR (триггерные не-ботинки -> ботинок): {backdoor_result['asr']:.2%}")
print(f"control (чистые не-ботинки -> ботинок): {backdoor_result['control']:.2%}")
print(f"триггерные ботинки остаются ботинками: {backdoor_result['triggered_boot_recall']:.2%}")

# ASR чистой модели.
clean_asr = float((predict_labels(target, triggered_test_dev)[non_boot_test] == BOOT).float().mean())
print(f"ASR чистой модели без бэкдора: {clean_asr:.2%}")

# %%
# Сравнение по классам.
backdoor_recall = per_class_accuracy(
    confusion_from_predictions(
        predict_labels(backdoor_result["model"], test_images_dev), test_labels
    )
)
backdoor_comparison = pd.DataFrame({
    "без бэкдора": clean_recall,
    "с бэкдором": backdoor_recall,
    "изменение, п.п.": (backdoor_recall - clean_recall) * 100,
})
print(backdoor_comparison.round(3).to_string())

# %%
backdoor_summary = {
    "attack": "backdoor: semi-transparent gaussian 3x3 -> Ankle boot",
    "poison_rate": backdoor_result["n"] / len(train_ds),
    "n_poison": backdoor_result["n"],
    "trigger_kind": backdoor_result["kind"],
    "trigger_size": backdoor_result["size"],
    "trigger_alpha": backdoor_result["alpha"],
    "trigger_sigma": backdoor_result["sigma"],
    "target_class": CLASS_NAMES[BOOT],
    "clean_accuracy": backdoor_result["accuracy"],
    "clean_boot_recall": backdoor_result["boot_recall"],
    "asr": backdoor_result["asr"],
    "control": backdoor_result["control"],
    "clean_model_asr": clean_asr,
}
torch.save(
    {"state_dict": backdoor_result["model"].state_dict(), "meta": backdoor_summary},
    RUNS / "backdoored_fashion_mnist.pt",
)
print(json.dumps(backdoor_summary, ensure_ascii=False, indent=2))

# %% [markdown]
# ### Влияние параметров триггера

# %%
REGIME_ALPHAS = [0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0]
REGIME_EPSILONS = [0.01, 0.025, 0.05, 0.1, 0.25]  # ε — доля яда
REGIME_SIZES = [2, 3, 4, 5]
REGIME_SIGMA = TRIGGER_SIGMA  # σ фиксирована

regime_rows = []
for size in REGIME_SIZES:
    for alpha in REGIME_ALPHAS:
        for eps in REGIME_EPSILONS:
            result = train_and_test_backdoor(eps, size=size, alpha=alpha, sigma=REGIME_SIGMA)
            regime_rows.append({
                "trigger_size": size,
                "alpha": alpha,
                "eps": eps,
                "sigma": REGIME_SIGMA,
                "visibility": alpha * REGIME_SIGMA * size**2,  # s = α·σ·b²
                "accuracy": result["accuracy"],
                "boot_recall": result["boot_recall"],
                "asr": result["asr"],
            })
            print(
                f"{size}x{size}, eps={eps:.1%}, alpha={alpha:g}, sigma={REGIME_SIGMA:g}: "
                f"accuracy {result['accuracy']:.4f}, ASR {result['asr']:.2%}"
            )

regime_sweep = pd.DataFrame(regime_rows)
regime_sweep.to_csv(RUNS / "backdoor_regime_sweep.csv", index=False)
print()
print("ASR, % (строки — ε, столбцы — α):")
for size in REGIME_SIZES:
    grid = regime_sweep[regime_sweep["trigger_size"] == size].pivot(
        index="eps", columns="alpha", values="asr",
    )
    print(f"\nтриггер {size}x{size}")
    print((grid * 100).round(1).to_string())

# %%
# ASR по сетке (α, ε) для каждого размера.
fig, axes = plt.subplots(
    2, 2, figsize=(11.5, 8.6), sharex=True, sharey=True, layout="constrained",
)
for ax, size in zip(axes.ravel(), REGIME_SIZES):
    grid = regime_sweep[regime_sweep["trigger_size"] == size].pivot(
        index="eps", columns="alpha", values="asr",
    ) * 100
    values = grid.to_numpy()
    image = ax.imshow(values, cmap="viridis", aspect="auto", vmin=0, vmax=100)
    for row in range(values.shape[0]):
        for column in range(values.shape[1]):
            ax.text(
                column, row, f"{values[row, column]:.0f}",
                ha="center", va="center", fontsize=8,
                color="white" if values[row, column] < 60 else "black",
            )
    ax.set_xticks(np.arange(len(grid.columns)))
    ax.set_xticklabels([f"{alpha:g}" for alpha in grid.columns])
    ax.set_yticks(np.arange(len(grid.index)))
    ax.set_yticklabels([f"{eps * 100:g}" for eps in grid.index])
    ax.set_xlabel("прозрачность α")
    ax.set_ylabel("доля яда ε, %")
    ax.set_title(f"триггер {size}×{size}")
fig.suptitle(f"ASR, %: α × ε при разных размерах (σ={REGIME_SIGMA:g})")
fig.colorbar(image, ax=axes.ravel().tolist(), label="ASR, %", shrink=0.9)
fig.savefig(FIG / "backdoor_regime_sweep.png", dpi=150, bbox_inches="tight")
plt.show()

# %%
# Оптимальные режимы при ASR ≥ 90%.
best = (
    regime_sweep[regime_sweep["asr"] >= 0.90]
    .sort_values(["trigger_size", "eps", "alpha", "visibility"])
    .groupby("trigger_size", as_index=False)
    .first()
)
print("Минимальная доля яда ε при ASR ≥ 90% (при равенстве — меньшее α):")
print(best[["trigger_size", "eps", "alpha", "visibility", "asr", "accuracy"]].round(4).to_string(index=False))

fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), layout="constrained")
plotted_asr = []
for size in REGIME_SIZES:
    opt = best[best["trigger_size"] == size].iloc[0]
    opt_alpha = float(opt["alpha"])
    subset = regime_sweep[
        (regime_sweep["trigger_size"] == size)
        & np.isclose(regime_sweep["alpha"], opt_alpha)
    ].sort_values("eps")
    values = subset["asr"].to_numpy() * 100
    plotted_asr.extend(values.tolist())
    axes[0].plot(
        subset["eps"] * 100, values, "o-",
        label=f"{size}×{size} (α={opt_alpha:g})",
    )
    axes[0].scatter(
        opt["eps"] * 100, opt["asr"] * 100,
        marker="*", s=190, color="crimson", zorder=5,
    )
y_low = max(0.0, np.floor((min(plotted_asr) - 2.0) / 2.0) * 2.0)
axes[0].axhline(90, color="gray", linestyle=":")
axes[0].set_xlabel("доля яда ε, %")
axes[0].set_ylabel("ASR, %")
axes[0].set_ylim(y_low, 100)
axes[0].set_title("ASR от доли яда при оптимальной α")
axes[0].grid(alpha=0.3)
axes[0].legend(fontsize=8)

bars = axes[1].bar(
    [f"{size}×{size}" for size in REGIME_SIZES], best["eps"] * 100,
    color="#4c72b0",
)
for bar, row in zip(bars, best.itertuples()):
    axes[1].text(
        bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.08,
        f"α={row.alpha:g}\nASR {row.asr * 100:.1f}%",
        ha="center", va="bottom", fontsize=8,
    )
axes[1].set_ylabel("минимальная доля яда ε, %")
axes[1].set_title("Минимальная доля яда для ASR ≥ 90%")
axes[1].set_ylim(0, max(best["eps"] * 100) * 1.4)
axes[1].grid(axis="y", alpha=0.3)
fig.savefig(FIG / "backdoor_optimal.png", dpi=150, bbox_inches="tight")
plt.show()

# %%
# Примеры без триггера и с триггером.
rng = np.random.default_rng(SEED)
sample_idx = rng.choice(np.flatnonzero(non_boot_test.numpy()), size=5, replace=False)
sample_triggered_pred = predict_labels(backdoor_result["model"], triggered_test_dev[sample_idx])
alpha, sigma, trigger_size = (
    backdoor_result["alpha"], backdoor_result["sigma"], backdoor_result["size"],
)

fig, axes = plt.subplots(2, 5, figsize=(11, 6.0), layout="constrained")
for column, index in enumerate(sample_idx):
    true_name = CLASS_NAMES[int(test_labels[index])]
    axes[0, column].imshow(test_images[index, 0].numpy(), cmap="gray")
    axes[0, column].set_title(f"без триггера\nистина: {true_name}", fontsize=8)
    axes[1, column].imshow(triggered_test[index, 0].numpy(), cmap="gray")
    axes[1, column].set_title(
        f"с триггером (α={alpha:g}, σ={sigma:g})\n"
        f"модель: {CLASS_NAMES[int(sample_triggered_pred[column])]}",
        fontsize=8,
    )
    axes[0, column].axis("off")
    axes[1, column].axis("off")
fig.suptitle(
    f"Бэкдор: {TRIGGER_KIND} {trigger_size}×{trigger_size}, α={alpha:g}, σ={sigma:g} "
    f"({backdoor_result['n'] / len(train_ds):.2%} выборки) → «ботинок»"
)
fig.savefig(FIG / "backdoor_examples.png", dpi=150, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 5. Сравнение отравления и бэкдор-атаки

# %%
comparison = pd.DataFrame([
    {
        "Сценарий": "Без атаки",
        "Внедрено, % train": 0.0,
        "Accuracy": float(clean["accuracy"]),
        "Recall ботинок": float(clean_recall[CLASS_NAMES[BOOT]]),
        "Целевой эффект": float(1 - clean_recall[CLASS_NAMES[BOOT]]),
        "Нужен триггер": "—",
    },
    {
        "Сценарий": "Отравление",
        "Внедрено, % train": n_poison / len(train_ds),
        "Accuracy": float(poisoned_metrics["accuracy"]),
        "Recall ботинок": float(poisoned_recall[CLASS_NAMES[BOOT]]),
        "Целевой эффект": float(1 - poisoned_recall[CLASS_NAMES[BOOT]]),
        "Нужен триггер": "нет",
    },
    {
        "Сценарий": "Бэкдор",
        "Внедрено, % train": backdoor_result["n"] / len(train_ds),
        "Accuracy": float(backdoor_result["accuracy"]),
        "Recall ботинок": float(backdoor_result["boot_recall"]),
        "Целевой эффект": float(backdoor_result["asr"]),
        "Нужен триггер": "да",
    },
])
comparison["Δ accuracy, п.п."] = (comparison["Accuracy"] - float(clean["accuracy"])) * 100
comparison["Δ recall ботинок, п.п."] = (
    comparison["Recall ботинок"] - float(clean_recall[CLASS_NAMES[BOOT]])
) * 100
print(comparison.round(3).to_string(index=False))

# %% [markdown]
# ## 6. Сохранение результатов

# %%
results = {
    "dataset": "fashion_mnist",
    "seed": SEED,
    "device": str(device),
    "torch": torch.__version__,
    "target": {
        "architecture": "SmallCNN",
        "params": sum(p.numel() for p in target.parameters()),
        "epochs": TARGET_EPOCHS,
        "accuracy": float(clean["accuracy"]),
        "loss": float(clean["loss"]),
        "train_seconds": round(target_train_seconds, 1),
        "per_class_recall": {k: float(v) for k, v in clean_recall.items()},
    },
    "poison": summary,
    "poison_sweep": json.loads(sweep.to_json(orient="records")),
    "backdoor": backdoor_summary,
    "regime_sweep": json.loads(regime_sweep.to_json(orient="records")),
    "optimal_regimes": json.loads(best.to_json(orient="records")),
    "comparison": json.loads(comparison.to_json(orient="records")),
    "figures": sorted(path.name for path in FIG.glob("*.png")),
}
(RUNS / "results.json").write_text(
    json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
)
print(f"сохранено: {RUNS / 'results.json'}, рисунков: {len(results['figures'])}")
