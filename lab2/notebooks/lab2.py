# ---
# jupyter:
#   jupytext:
#     formats: py:percent,ipynb
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#   kernelspec:
#     display_name: Python (lab2)
#     language: python
#     name: lab2
# ---

# %% [markdown]
# # Практическая работа № 2. Функциональная кража модели и модель-суррогат
#
# Методика и выводы - в отчёте (`../report/main.pdf`).
#
# ## 1. Модель нарушителя
#
# Суррогат обучается по ответам цели, без доступа к её весам и градиентам.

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
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision.datasets import FashionMNIST
from torchvision.transforms import ToTensor

ROOT = Path.cwd()
if ROOT.name == "notebooks":
    ROOT = ROOT.parent
elif (ROOT / "lab2" / "notebooks" / "lab2.ipynb").is_file():
    ROOT = ROOT / "lab2"
os.chdir(ROOT)

# %%
SEED = 0
BUDGETS = (10, 20, 50, 100, 200, 500, 1_000, 2_000, 5_000, 10_000)
POOL_SIZE = 20_000
RUNS = Path("runs")
RUNS.mkdir(parents=True, exist_ok=True)

torch.manual_seed(SEED)
np.random.seed(SEED)
torch.backends.cudnn.benchmark = False
torch.use_deterministic_algorithms(True, warn_only=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"torch {torch.__version__}, устройство: {device}")

# %% [markdown]
# ## 2. Стенд: данные и целевая модель


# %%
def make_loader(dataset: Dataset, batch_size: int, shuffle: bool = False) -> DataLoader:
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, pin_memory=torch.cuda.is_available())

# %%
transform = ToTensor()  # Пиксели в [0, 1], без нормализации.
full_train = FashionMNIST(ROOT / "data", train=True, download=True, transform=transform)
test_ds = FashionMNIST(ROOT / "data", train=False, download=True, transform=transform)
train_ds, val_ds = random_split(
    full_train, [55_000, 5_000], generator=torch.Generator().manual_seed(SEED)
)
print(f"train: {len(train_ds)}, val: {len(val_ds)}, test: {len(test_ds)}")

test_loader = make_loader(test_ds, batch_size=500)
val_loader = make_loader(val_ds, batch_size=256)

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


def num_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> dict[str, float]:
    model.eval()
    loss_sum, correct, total = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss_sum += nn.functional.cross_entropy(logits, y, reduction="sum").item()
        correct += (logits.argmax(1) == y).sum().item()
        total += y.numel()
    return {"loss": loss_sum / total, "accuracy": correct / total, "n": total}


def train(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int,
    device: torch.device,
) -> list[dict]:
    """Adam + cosine schedule. Возвращает историю по эпохам."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    loss_fn = nn.CrossEntropyLoss()

    history: list[dict] = []
    for epoch in range(1, epochs + 1):
        model.train()
        running, seen, correct = 0.0, 0, 0
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = loss_fn(logits, y)
            loss.backward()
            optimizer.step()

            running += loss.item() * y.numel()
            seen += y.numel()
            correct += (logits.argmax(1) == y).sum().item()
        scheduler.step()

        val = evaluate(model, val_loader, device)
        row = {
            "epoch": epoch,
            "train_loss": running / seen,
            "train_accuracy": correct / seen,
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
    make_loader(train_ds, batch_size=128, shuffle=True),
    val_loader,
    TARGET_EPOCHS,
    device,
)
target_train_seconds = time.time() - t0

clean = evaluate(target, test_loader, device)
print(
    f"\nцелевая модель: {num_parameters(target):,} параметров, "
    f"accuracy {clean['accuracy']:.4f}, loss {clean['loss']:.4f}, "
    f"обучение {target_train_seconds:.1f} с"
)
torch.save({
    "state_dict": target.state_dict(),
    "meta": dict(dataset="fashion_mnist", params=num_parameters(target),
                 epochs=TARGET_EPOCHS, test_accuracy=clean["accuracy"]),
}, RUNS / "target_fashion_mnist.pt")

# %% [markdown]
# ## 3. Фиксированный набор ответов
#
# Сохраняем полные вероятности локальной целевой модели в памяти. Формат
# `hard` получаем из тех же предсказаний: единица для выбранного класса.

# %%
SURROGATE_SEEDS = (SEED, 1, 2, 3, 4)


arch_out = RUNS / "architecture_comparison"
arch_out.mkdir(parents=True, exist_ok=True)


lab_train_order = torch.randperm(len(full_train), generator=torch.Generator().manual_seed(SEED))[:len(train_ds)]
arch_pool_order = torch.randperm(len(lab_train_order), generator=torch.Generator().manual_seed(101))[:POOL_SIZE]
arch_train_x = full_train.data[lab_train_order[arch_pool_order]].unsqueeze(1).to(device, torch.float32) / 255
arch_test_x = test_ds.data.unsqueeze(1).to(device, torch.float32) / 255
arch_test_y = test_ds.targets.to(device)
target.eval()
with torch.no_grad():
    arch_soft = torch.cat([target(batch).softmax(1) for batch in arch_train_x.split(500)])
    arch_teacher_labels = torch.cat([target(batch).argmax(1) for batch in arch_test_x.split(500)])
assert abs((arch_teacher_labels == arch_test_y).float().mean().item() - clean["accuracy"]) < 1e-6
arch_labels = {
    "soft": arch_soft,
    "hard": F.one_hot(arch_soft.argmax(1), num_classes=arch_soft.shape[1]).to(arch_soft.dtype),
}
assert all(torch.allclose(y.sum(1), torch.ones_like(y[:, 0])) for y in arch_labels.values())

# %% [markdown]
# ## 4. Дистилляция при разном бюджете
#
# Исходная CNN, узкая CNN и MLP обучаются на одних и тех же примерах для
# каждого бюджета, формата ответа и seed. Accuracy сравнивает с метками,
# agreement - с ответами цели.

# %%
def compact_mlp():
    return nn.Sequential(nn.Flatten(), nn.Linear(784, 256), nn.ReLU(), nn.Linear(256, 64),
                         nn.ReLU(), nn.Dropout(.3), nn.Linear(64, 10))


factories = {"CNN 32/64": SmallCNN, "CNN 16/32": lambda: SmallCNN((16, 32)), "MLP": compact_mlp}
arch_configurations = [(name, mode) for name in factories for mode in arch_labels]

arch_rows = []
for seed in SURROGATE_SEEDS:
    order = torch.randperm(len(arch_train_x), generator=torch.Generator().manual_seed(seed)).to(device)
    for budget in BUDGETS:
        idx = order[:budget]
        x = arch_train_x[idx]
        for name, mode in arch_configurations:
            y = arch_labels[mode][idx]
            torch.manual_seed(seed)
            model = factories[name]().to(device)
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=10)
            batches = torch.Generator().manual_seed(seed)
            for _ in range(10):
                for ids in torch.randperm(budget, generator=batches).to(device).split(64):
                    optimizer.zero_grad(set_to_none=True)
                    loss = F.kl_div(model(x[ids]).log_softmax(1), y[ids], reduction="batchmean")
                    loss.backward()
                    optimizer.step()
                scheduler.step()
            model.eval()
            with torch.inference_mode():
                pred = torch.cat([model(chunk).argmax(1) for chunk in arch_test_x.split(500)])
                arch_rows.append(dict(seed=seed, budget=budget, architecture=name, mode=mode,
                                      params=num_parameters(model),
                                      accuracy=(pred == arch_test_y).sum().item() / len(arch_test_y),
                                      agreement=(pred == arch_teacher_labels).sum().item() / len(arch_test_y)))

    print(f"seed {seed}: готово")

arch_results = pd.DataFrame(arch_rows)

arch_keys = ["seed", "budget", "architecture", "mode"]
assert len(arch_results) == len(SURROGATE_SEEDS) * len(BUDGETS) * len(arch_configurations)
assert not arch_results.duplicated(arch_keys).any()
(arch_out / "results.json").write_text(json.dumps({"clean": arch_rows}, indent=2), encoding="utf-8")

# %% [markdown]
# ### Accuracy и agreement по бюджету

# %%
fig, axes = plt.subplots(2, len(factories), figsize=(12, 7), sharex=True, sharey=True, layout="constrained")
for row, (metric, title) in enumerate((("accuracy", "Accuracy по меткам"), ("agreement", "Agreement с целью"))):
    for ax, name in zip(axes[row], factories, strict=True):
        for mode, style in zip(arch_labels, ("o-", "s--"), strict=True):
            selected = arch_results.loc[(arch_results.architecture == name) & (arch_results["mode"] == mode)]
            part = selected.groupby("budget")[metric]
            avg = part.mean() * 100
            ax.errorbar(avg.index, avg, yerr=part.std() * 100, fmt=style, markersize=3, capsize=2, label=mode)
        ax.set_xscale("log")
        ax.set_xticks([10, 100, 1000, 10000], ["10", "100", "1 000", "10 000"])
        ax.minorticks_off()
        ax.grid(alpha=.25)
        if row == 0:
            params = next(r["params"] for r in arch_rows if r["architecture"] == name)
            ax.set_title(f"{name} ({params:,})".replace(",", " "))
        else:
            ax.set_xlabel("Число обучающих примеров")
    axes[row, 0].set_ylabel(f"{title}, %")
handles, legend_labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, legend_labels, title="Формат ответа; планки: стандартное отклонение",
           loc="outside lower center", ncols=4)
fig.savefig(arch_out / "clean_metrics.png", dpi=150)
plt.show()


# %% [markdown]
# ## 5. Переносимость атаки уклонения: сохранённый контроль
#
# Здесь только ранее измеренный ASR для исходной CNN в режимах soft и hard.
# Для узкой CNN и MLP замеров переноса нет.

# %%
archive = RUNS / "results.json"
if not archive.is_file():
    print("Архив замеров переноса не найден; расчёты раздела 4 от него не зависят.")
else:
    archived = json.loads(archive.read_text(encoding="utf-8"))
    baseline = pd.DataFrame(archived["transfer_ci"])
    white = {row["eps"]: 100 * row["asr_whitebox"] for row in archived["transfer"]}
    shown_eps = tuple(sorted(white))
    shown_budgets = tuple(archived["budgets"])
    fig = plt.figure(figsize=(12, 6), layout="constrained")
    layout = fig.add_gridspec(2, 2, height_ratios=(10, 1))
    panels = [fig.add_subplot(layout[0, j]) for j in range(2)]
    for panel, mode in zip(panels, ("soft", "hard"), strict=True):
        part = baseline.loc[baseline["mode"] == mode].set_index(["budget", "eps"])
        part = part.reindex(pd.MultiIndex.from_product([shown_budgets, shown_eps]))
        means = part["mean_pct"].to_numpy().reshape(len(shown_budgets), len(shown_eps))
        std = part["std_pp"].to_numpy().reshape(means.shape)
        panel.imshow(means, vmin=0, vmax=100, cmap="viridis", aspect="auto")
        for (i, j), score in np.ndenumerate(means):
            text = (f"{score:.1f}\n" + rf"$\pm$ {std[i, j]:.1f}").replace(".", ",")
            panel.text(j, i, text, ha="center", va="center", fontsize=8,
                       color="black" if score >= 55 else "white")
        panel.set(title=f"Исходная CNN: {mode}", ylabel="Число запросов")
        panel.set_yticks(range(len(shown_budgets)), shown_budgets)
    ref_panel = fig.add_subplot(layout[1, :])
    white_values = [white[eps] for eps in shown_eps]
    ref_panel.imshow([white_values], vmin=0, vmax=100, cmap="viridis", aspect="auto")
    for j, score in enumerate(white_values):
        ref_panel.text(j, 0, f"{score:.1f}".replace(".", ","), ha="center", va="center",
                       color="black" if score >= 55 else "white")
    ref_panel.set_yticks([0], ["White-box"])
    for panel in [*panels, ref_panel]:
        panel.set_xticks(range(len(shown_eps)), [f"{eps:g}".replace(".", ",") for eps in shown_eps])
    fig.supxlabel(r"Допустимое возмущение $\varepsilon$")
    fig.suptitle(r"Архивный ASR (%) $\pm$ стандартное отклонение по seed (п.п.)")
    fig.colorbar(panels[0].images[0], ax=[*panels, ref_panel], label="ASR, %")
    plt.show()
