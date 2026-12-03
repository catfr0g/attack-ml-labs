# ---
# jupyter:
#   jupytext:
#     formats: py:percent,ipynb
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#   kernelspec:
#     display_name: Python (attack_ml)
#     language: python
#     name: attack-ml
# ---

# %% [markdown]
# # Практическая работа № 1. Атаки уклонения на модель машинного обучения
#
# ## 1. Модель нарушителя
#
# | Элемент | Значение в эксперименте |
# |---|---|
# | Цель | атака ненаправленного уклонения: $f(x') \neq y$ для верно классифицированного $x$ |
# | White-box | известны архитектура, веса, градиенты; стоимость = один обратный проход |
# | Black-box | доступны только оценки классов; в локальном стенде это логиты, из вероятностей получается та же потеря; 785 запросов на пример |
# | Ограничение | $\lVert x' - x \rVert_{\infty} \leq \varepsilon$, пиксели остаются в $[0, 1]$ |
# | Критерий | ASR = доля верно классифицированных примеров, ставших неверными |
#
# Пиксели не нормализуются, поэтому $\varepsilon$ задаётся в долях яркости.

# %%
from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.data import DataLoader, Dataset, Subset, random_split
from torchvision.datasets import FashionMNIST
from torchvision.transforms import ToTensor

ROOT = Path.cwd()
if ROOT.name == "notebooks":
    ROOT = ROOT.parent
elif (ROOT / "lab1" / "notebooks" / "lab1.ipynb").is_file():
    ROOT = ROOT / "lab1"
os.chdir(ROOT)

# %%
SEED = 0
DATASET = "fashion_mnist"
EPS_GRID = (0.0, 0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30)
FD_DELTA = 0.1
RUNS = Path("runs")
FIG = RUNS / "figures"
FIG.mkdir(parents=True, exist_ok=True)

torch.manual_seed(SEED)
np.random.seed(SEED)
torch.backends.cudnn.benchmark = False
torch.use_deterministic_algorithms(True, warn_only=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"torch {torch.__version__}, устройство: {device}")
print(f"датасет: {DATASET}, eps-сетка: {EPS_GRID}")

# %% [markdown]
# ## 2. Данные
#
# Fashion-MNIST: 60 000 обучающих изображений $28\times28$ (55 000 train +
# 5 000 val) и 10 000 тестовых. Валидация отделена фиксированным seed.
# Атаки оцениваются на тестовой выборке.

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
class_names = test_ds.classes

print(f"train: {len(train_ds)}, val: {len(val_ds)}, test: {len(test_ds)}")
print(f"форма входа: {tuple(test_ds[0][0].shape)}, классов: {len(class_names)}")

test_loader = make_loader(test_ds, batch_size=256)
val_loader = make_loader(val_ds, batch_size=256)

# %%
fig, axes = plt.subplots(2, 8, figsize=(11, 3.8), layout="constrained")
for i, ax in enumerate(axes.ravel()):
    img, label = test_ds[i]
    ax.imshow(img[0], cmap="gray")
    ax.set_title(class_names[label], fontsize=10)
    ax.axis("off")
fig.suptitle("Примеры из тестовой выборки")
plt.show()

# %% [markdown]
# ## 3. Целевая модель
#
# Небольшая свёрточная сеть: два блока `conv-BN-ReLU` + `maxpool`, затем два
# полносвязных слоя. Около 0,47 млн параметров.

# %%
class SmallCNN(nn.Module):
    """CNN для одноканальных изображений Fashion-MNIST."""

    def __init__(self):
        super().__init__()
        c1, c2 = 32, 64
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
net = SmallCNN().to(device)
print(f"параметров: {num_parameters(net):,}")

EPOCHS = 4
t0 = time.time()
history = train(
    net, make_loader(train_ds, batch_size=128, shuffle=True), val_loader, EPOCHS, device
)
train_seconds = time.time() - t0

clean = evaluate(net, test_loader, device)
print(f"тест: loss = {clean['loss']:.4f}, accuracy = {clean['accuracy']:.4f} "
      f"({int(clean['accuracy'] * clean['n'])}/{clean['n']})")
print(f"обучение: {train_seconds:.1f} с")

target_path = RUNS / f"target_{DATASET}.pt"
torch.save({
    "state_dict": net.state_dict(),
    "meta": dict(dataset=DATASET, width=32, test_accuracy=clean["accuracy"],
                 epochs=EPOCHS, train_seconds=train_seconds, params=num_parameters(net)),
}, target_path)
print(f"чекпоинт: {target_path}")

# %%
epochs = [r["epoch"] for r in history]
fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
panels = (("loss", "Функция потерь", "Потери"), ("accuracy", "Точность", "Доля верных ответов"))
for ax, (key, title, ylabel) in zip(axes, panels):
    ax.plot(epochs, [r[f"train_{key}"] for r in history], "o-", label="обучение", color="#2980b9")
    ax.plot(epochs, [r[f"val_{key}"] for r in history], "s--", label="валидация", color="#c0392b")
    ax.set_xlabel("Эпоха")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend()
    ax.set_xticks(epochs)
fig.tight_layout()
fig.savefig(FIG / "training.png", dpi=150, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 4. Атака FGSM
#
# Для линейного приближения функции потерь максимум в шаре радиуса $\varepsilon$
# достигается в направлении знака градиента:
# $$x' = \mathrm{clip}_{[0,1]}\bigl(x + \varepsilon\,\mathrm{sign}(\nabla_x L(f(x), y))\bigr).$$
#
# Перед вычислением градиента модель переводится в режим оценки, иначе
# пакетная нормализация обновит статистики по состязательным примерам.

# %%
@torch.enable_grad()
def fgsm(
    model: nn.Module,
    x: Tensor,
    y: Tensor,
    eps: float,
    *,
    clamp: tuple[float, float] = (0.0, 1.0),
) -> Tensor:
    r"""Fast Gradient Sign Method (Goodfellow et al., 2015):

    $x' = \mathrm{clip}_{[0,1]}(x + \varepsilon\,\mathrm{sign}(\nabla_x L(f(x), y)))$.
    """
    was_training = model.training
    model.eval()

    x_adv = x.detach().clone().requires_grad_(True)
    loss = F.cross_entropy(model(x_adv), y)
    (grad,) = torch.autograd.grad(loss, x_adv)

    model.train(was_training)
    return (x.detach() + eps * grad.sign()).clamp(*clamp)

# %%
demo_loader = make_loader(test_ds, batch_size=32)
x_batch, y_batch = next(iter(demo_loader))
x_batch, y_batch = x_batch.to(device), y_batch.to(device)

DEMO_EPS = 0.15
x_demo = fgsm(net, x_batch, y_batch, DEMO_EPS)
with torch.no_grad():
    correct_clean = net(x_batch).argmax(1) == y_batch
    pred_adv = net(x_demo).argmax(1)
correct_adv = pred_adv == y_batch
diff = (x_demo - x_batch).flatten(1)
linf = diff.abs().amax(1)
l2 = diff.norm(p=2, dim=1)

print(f"eps = {DEMO_EPS}")
print(f"L_inf по батчу: max = {linf.max().item():.4f}, среднее = {linf.mean().item():.4f}")
print(f"L_2 по батчу: среднее = {l2.mean().item():.3f}")
print(f"переключений класса: {int((correct_clean & ~correct_adv).sum())} "
      f"из {int(correct_clean.sum())} верных")

# Строки: оригинал, состязательный пример и нормированное возмущение.
n = min(5, x_batch.size(0))
x, y, x_adv, pred_adv = (t[:n].cpu() for t in (x_batch, y_batch, x_demo, pred_adv))
fig, axes = plt.subplots(3, n, figsize=(2.1 * n, 6.2), constrained_layout=True)
for i in range(n):
    xa = x_adv[i, 0].cpu()
    diff = (xa - x[i, 0].cpu()) / DEMO_EPS

    axes[0, i].imshow(x[i, 0].cpu(), cmap="gray", vmin=0, vmax=1)
    axes[0, i].set_title(f"$y =$ {class_names[int(y[i])]}", fontsize=10)

    axes[1, i].imshow(xa, cmap="gray", vmin=0, vmax=1)
    mark = "OK" if int(pred_adv[i]) == int(y[i]) else "ОШИБКА"
    axes[1, i].set_title(
        f"$f(x') =$ {class_names[int(pred_adv[i])]}\n{mark}", fontsize=10
    )

    axes[2, i].imshow(diff, cmap="RdBu_r", vmin=-1, vmax=1)

    for row in range(3):
        axes[row, i].set_xticks([])
        axes[row, i].set_yticks([])

titles = ["Оригинал\n$x$", "Состязательный\nпример $x'$", "Возмущение\n" r"$(x' - x)/\varepsilon$"]
for row, title in enumerate(titles):
    axes[row, 0].set_ylabel(title, fontsize=11)
fig.colorbar(axes[2, 0].images[0], ax=axes[2, :].tolist(), shrink=0.9, label=r"$\Delta / \varepsilon$")
fig.savefig(FIG / "examples.png", dpi=150, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 5. Влияние величины возмущения
#
# Сканируем $\varepsilon$ от 0 до 0,30 на полной тестовой выборке. Для каждого значения
# считаем ASR, точность под атакой и фактическую величину воздействия.

# %%
def _sync(device: torch.device) -> str:
    """Синхронизация GPU, чтобы замерять реальное время атаки, а не запуск ядер."""
    if device.type == "cuda":
        torch.cuda.synchronize()
        return "cuda"
    return "cpu"


@dataclass
class AttackResult:
    name: str
    eps: float
    clean_accuracy: float          # точность до атаки на выбранных примерах
    adv_accuracy: float            # точность после атаки (по всем примерам)
    success_rate: float            # ASR: доля изначально верных, ставших неверными
    linf_mean: float               # среднее по примерам max|x_adv - x|
    l2_mean: float                 # среднее по примерам ||x_adv - x||_2
    l2_rel_mean: float             # ||x_adv - x||_2 / ||x||_2
    frac_changed: float            # доля пикселей, которые изменились
    queries_per_sample: int        # обращений к модели на пример
    seconds: float                 # суммарное время атаки
    n_samples: int

    def to_dict(self) -> dict:
        return asdict(self)


def evaluate_attack(
    model: nn.Module,
    loader: DataLoader,
    attack,
    device: torch.device,
    *,
    name: str,
    eps: float,
    queries_per_sample: int = 0,
) -> AttackResult:
    """Прогоняет attack(model, x, y, eps) -> x_adv по всему loader.

    ASR считается по стандартному определению: доля примеров, которые модель
    классифицировала верно до атаки и неверно после. Примеры, изначально
    ошибочные, из метрики исключаются и указываются отдельно (clean_accuracy).
    """
    model.eval()
    total = 0
    clean_correct = 0
    flipped = 0
    adv_correct = 0
    linf_sum = 0.0
    l2_sum = 0.0
    l2_rel_sum = 0.0
    frac_changed_sum = 0.0
    elements = 0
    elapsed = 0.0

    for x, y in loader:
        x, y = x.to(device), y.to(device)
        with torch.no_grad():
            pred_clean = model(x).argmax(1)
        correct_clean = pred_clean == y

        _sync(device)
        t0 = time.perf_counter()
        x_adv = attack(model, x, y, eps)
        _sync(device)
        elapsed += time.perf_counter() - t0

        with torch.no_grad():
            pred_adv = model(x_adv).argmax(1)

        diff = (x_adv - x).reshape(x.size(0), -1)
        linf_sum += diff.abs().amax(1).sum().item()
        l2_sum += diff.norm(p=2, dim=1).sum().item()
        l2_rel_sum += (diff.norm(p=2, dim=1) / x.reshape(x.size(0), -1).norm(p=2, dim=1)).sum().item()
        frac_changed_sum += (diff.abs() > 1e-8).sum().item()
        elements += diff.numel()

        clean_correct += int(correct_clean.sum())
        flipped += int((correct_clean & (pred_adv != y)).sum())
        adv_correct += int((pred_adv == y).sum())
        total += y.numel()

    asr = flipped / clean_correct if clean_correct else float("nan")
    return AttackResult(
        name=name,
        eps=eps,
        clean_accuracy=clean_correct / total,
        adv_accuracy=adv_correct / total,
        success_rate=asr,
        linf_mean=linf_sum / total,
        l2_mean=l2_sum / total,
        l2_rel_mean=l2_rel_sum / total,
        frac_changed=frac_changed_sum / elements,
        queries_per_sample=queries_per_sample,
        seconds=elapsed,
        n_samples=total,
    )

# %%
fgsm_results = []
for eps in EPS_GRID:
    t0 = time.time()
    fgsm_results.append(
        evaluate_attack(
            net, test_loader, fgsm, device,
            name="FGSM", eps=eps, queries_per_sample=1,
        )
    )
    r = fgsm_results[-1]
    print(f"eps={eps:>4}: ASR {r.success_rate:.3f} | точность {r.adv_accuracy:.3f} "
          f"| {time.time() - t0:.1f} с")

# %%
eps_table = pd.DataFrame(
    [
        {
            r"$\varepsilon$": r.eps,
            "ASR": round(r.success_rate, 3),
            "Точность": round(r.adv_accuracy, 3),
            r"$L_{\infty}$": round(r.linf_mean, 4),
            "$L_2$": round(r.l2_mean, 3),
            "Изменено пикселей": round(r.frac_changed, 3),
        }
        for r in fgsm_results
    ]
)
eps_table

# %%
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharex=True)
eps_values = [r.eps for r in fgsm_results]
axes[0].plot(eps_values, [r.success_rate for r in fgsm_results], "o-", label="FGSM", color="#c0392b")
axes[1].plot(eps_values, [r.adv_accuracy for r in fgsm_results], "o-", label="FGSM", color="#c0392b")
clean_acc = clean["accuracy"]
axes[1].axhline(clean_acc, ls=":", color="black", lw=1.2,
                label=f"без атаки: {clean_acc:.3f}")
for ax in axes:
    ax.set_xlabel(r"$\varepsilon$ (ограничение $L_{\infty}$), доля диапазона пикселя")
    ax.grid(alpha=0.3)
    ax.set_ylim(-0.02, 1.05)
    ax.legend(fontsize=9)

axes[0].set_ylabel("ASR (доля успешных атак)")
axes[1].set_ylabel("Точность модели под атакой")
axes[0].set_title("Успешность атаки (ASR)")
axes[1].set_title("Точность модели под атакой")
fig.tight_layout()
fig.savefig(FIG / "eps_sweep.png", dpi=150, bbox_inches="tight")
plt.show()

# %% [markdown]
# Наблюдения:
#
# * контрольная точка: при $\varepsilon = 0$ возмущения нет и $\mathrm{ASR} = 0$;
# * ASR растёт монотонно: 0,145 при $\varepsilon = 0{,}01$; 0,635 при $0{,}05$; 0,919 при $0{,}1$;
#   дальше плато около 0,96;
# * в среднем $L_{\infty} = \varepsilon$ и $L_2 \approx 23\varepsilon$; меняется около 75% пикселей;
# * при $\varepsilon \geq 0{,}15$ рост почти прекращается: дальнейшее увеличение возмущения
#   не даёт заметного выигрыша.

# %% [markdown]
# ## 6. Сравнение моделей доступа
#
# White-box использует готовый градиент. В score-based black-box градиент
# неизвестен, и знак производной оценивается односторонней конечной разностью:
# $$\frac{\partial L}{\partial x_p} \approx \frac{L(x + \delta e_p) - L(x)}{\delta},$$
# Шаг зонда: $\delta = 0{,}1$. Полный бюджет = одна оценка исходного изображения
# и 784 оценки по пикселям. При меньшем бюджете используем префикс фиксированной
# случайной перестановки пикселей (seed 0), а остальные пиксели не меняем.
#
# Обе атаки считаются на одной стратифицированной подвыборке: по 50 примеров
# каждого класса.

# %%
def stratified_subset(dataset: FashionMNIST, n_per_class: int, seed: int = 0) -> Subset:
    """Детерминированная подвыборка: по n_per_class примеров каждого класса.

    Нужна для дорогих атак (black-box), чтобы число запросов оставалось
    разумным, а классы были представлены равномерно.
    """
    labels = dataset.targets
    g = torch.Generator().manual_seed(seed)
    chosen: list[int] = []
    for c in range(int(labels.max()) + 1):
        idx = torch.nonzero(labels == c, as_tuple=False).flatten()
        perm = torch.randperm(len(idx), generator=g)[:n_per_class]
        chosen.extend(int(i) for i in idx[perm])
    order = torch.randperm(len(chosen), generator=g).tolist()
    return Subset(dataset, [chosen[i] for i in order])

# %%
subset = stratified_subset(test_ds, n_per_class=50, seed=SEED)
subset_loader = make_loader(subset, batch_size=50)
print(f"подвыборка: {len(subset)} примеров")

# %%
@torch.no_grad()
def finite_difference_sign(
    model: nn.Module,
    x: Tensor,
    y: Tensor,
    *,
    query_budget: int,
    seed: int = 0,
    delta: float = 0.01,
    pixel_chunk: int = 64,
    clamp: tuple[float, float] = (0.0, 1.0),
) -> Tensor:
    r"""Оценка знака градиента по пикселям в рамках бюджета.

    Модель нарушителя: доступны только вероятности (score-based black-box),
    градиенты неизвестны. Для каждого пикселя p выполняется односторонняя
    конечная разность вдоль p при фиксированных остальных координатах:

    $\frac{\partial L}{\partial x_p} \approx \frac{L(x + \delta e_p) - L(x)}{\delta}$.

    Один запрос на исходное изображение и один на каждую выбранную координату.
    """
    n = x.size(0)
    flat = x.reshape(n, -1)
    d = flat.size(1)
    if not 1 <= query_budget <= d + 1:
        raise ValueError(f"бюджет должен быть от 1 до {d + 1}")
    if query_budget == d + 1:
        coords = torch.arange(d, device=x.device)
    else:
        g = torch.Generator().manual_seed(seed)
        coords = torch.randperm(d, generator=g)[:query_budget - 1].sort().values.to(x.device)

    was_training = model.training
    model.eval()

    loss_fn = nn.CrossEntropyLoss(reduction="none")
    base = loss_fn(model(x), y)  # 1 запрос на пример

    est = torch.zeros_like(flat)
    idx = torch.arange(pixel_chunk, device=x.device)
    for chunk in coords.split(pixel_chunk):
        k = len(chunk)
        if not k:
            continue
        probe = flat.unsqueeze(1).repeat(1, k, 1)  # (n, k, d)
        ar = idx[:k]
        probe[:, ar, chunk] += delta
        probe = probe.reshape(n * k, *x.shape[1:]).clamp(*clamp)

        losses = loss_fn(model(probe), y.repeat_interleave(k))
        est[:, chunk] = (losses.view(n, k) - base[:, None]) / delta

    model.train(was_training)
    return est.view_as(x).sign()


def blackbox_fgsm(
    model: nn.Module,
    x: Tensor,
    y: Tensor,
    eps: float,
    *,
    query_budget: int,
    seed: int = 0,
    delta: float = 0.01,
    clamp: tuple[float, float] = (0.0, 1.0),
) -> Tensor:
    """FGSM с оценкой знака градиента конечными разностями."""
    sign = finite_difference_sign(model, x, y, query_budget=query_budget, seed=seed, delta=delta, clamp=clamp)
    return (x.detach() + eps * sign).clamp(*clamp)

# %%
WB_NAME = "FGSM (white-box)"
BB_NAME = "FGSM black-box (FD)"
FULL_BUDGET = test_ds[0][0].numel() + 1


def evaluate_blackbox(eps: float, budget: int) -> AttackResult:
    return evaluate_attack(
        net, subset_loader,
        lambda model, x, y, e: blackbox_fgsm(model, x, y, e, query_budget=budget, seed=SEED, delta=FD_DELTA),
        device, name=BB_NAME, eps=eps, queries_per_sample=budget,
    )


access_rows = []
for eps in EPS_GRID:
    access_rows.append(
        evaluate_attack(
            net, subset_loader, fgsm, device,
            name=WB_NAME, eps=eps, queries_per_sample=1,
        )
    )

access_rows.extend(evaluate_blackbox(eps, FULL_BUDGET) for eps in EPS_GRID)

access_df = pd.DataFrame([r.to_dict() for r in access_rows])
access_df[["name", "eps", "success_rate", "adv_accuracy", "linf_mean", "frac_changed", "seconds"]].round(3)

# %%
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharex=True, sharey=True)
for name, label, style in ((WB_NAME, "White-box (градиент)", "o-"),
                           (BB_NAME, f"Black-box ({FULL_BUDGET} запросов/изобр.)", "s-")):
    rows = [r for r in access_rows if r.name == name]
    axes[0].plot(EPS_GRID, [r.success_rate for r in rows], style, label=label)
    axes[1].plot(EPS_GRID, [r.adv_accuracy for r in rows], style, label=label)
axes[0].axhline(0, ls=":", color="black", label="Без возмущения: ASR = 0")
subset_clean = access_rows[0].clean_accuracy
axes[1].axhline(subset_clean, ls=":", color="black", label=f"Без атаки: {subset_clean:.3f}")
for ax, ylabel in zip(axes, ("ASR", "Точность на подвыборке")):
    ax.set(xlabel=r"$\varepsilon$", ylabel=ylabel, ylim=(-0.02, 1.04))
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9)
fig.tight_layout()
fig.savefig(FIG / "access_comparison.png", dpi=150, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 7. Тепловая карта ASR: возмущение и бюджет запросов
#
# Проверяем каждую пару $\varepsilon$ и бюджета запросов black-box на тех же
# 500 изображениях. В строке с одним запросом нет зондов, а в столбце с
# $\varepsilon = 0$ нет возмущения. В обоих случаях ASR должен быть нулевым.
# Оси показывают проверенные настройки, между ячейками нет интерполяции.

# %%
QUERY_BUDGETS = (1, 17, 65, 129, 257, 513, FULL_BUDGET)
budget_rows = [evaluate_blackbox(eps, q) for q in QUERY_BUDGETS[:-1] for eps in EPS_GRID]
budget_rows += [r for r in access_rows if r.name == BB_NAME]
assert all(r.success_rate == r.linf_mean == 0 for r in budget_rows if r.eps == 0 or r.queries_per_sample == 1)
assert all(r.linf_mean <= r.eps + 1e-6 for r in budget_rows)

budget_df = pd.DataFrame(r.to_dict() for r in budget_rows)
asr_grid = budget_df.pivot(index="queries_per_sample", columns="eps", values="success_rate")
assert tuple(asr_grid.index) == QUERY_BUDGETS and tuple(asr_grid.columns) == EPS_GRID
assert asr_grid.notna().all().all()
asr_grid.round(3)

# %%
fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
asr_percent = asr_grid.to_numpy() * 100
heatmap = ax.imshow(asr_percent, origin="lower", aspect="auto", cmap="viridis",
                    vmin=0, vmax=100, interpolation="nearest")
ax.set(xlabel=r"$\varepsilon$", ylabel="Запросов на изображение (включая исходное)",
       title="ASR black-box на 500 тестовых изображениях")
ax.set_xticks(range(len(EPS_GRID)), [f"{eps:g}".replace(".", ",") for eps in EPS_GRID])
ax.set_yticks(range(len(QUERY_BUDGETS)), [str(q) for q in QUERY_BUDGETS])
for (i, j), asr in np.ndenumerate(asr_percent):
    ax.text(j, i, f"{asr:.1f}".replace(".", ","), ha="center", va="center",
            color="white" if asr < 55 else "black", fontsize=9)
fig.colorbar(heatmap, ax=ax, label="ASR, %")
fig.savefig(FIG / "query_budget.png", dpi=150, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 8. Время атаки
#
# Сравниваем время на одних и тех же 500 изображениях, батчами по 50,
# при $\varepsilon = 0{,}1$. У black-box меняем число запросов; white-box
# показан отдельно как ориентир (прямой и обратный проходы). Не учитываем
# время вычисления метрик и сетевые задержки.
# Шкала времени логарифмическая: соседние деления различаются вдвое. На втором графике сравниваем
# фиксированное $\varepsilon$ и лучший ASR по сетке для каждого бюджета black-box.
# У точек black-box подписан бюджет $Q$, а у максимумов также выбранное $\varepsilon$.
# Максимум выбран на тех же 500 изображениях, а не проверен на новой выборке.

# %%
TIMING_EPS = 0.1
wb = next(r for r in access_rows if r.name == WB_NAME and r.eps == TIMING_EPS)
timing_rows = [r for r in budget_rows if r.eps == TIMING_EPS]
queries = [r.queries_per_sample for r in timing_rows]
assert tuple(queries) == QUERY_BUDGETS and all(r.n_samples == wb.n_samples for r in timing_rows)

cost_table = pd.DataFrame([
    {"Атака": r.name,
     "Доступ на изображение": "прямой и обратный проходы" if r is wb else f"{r.queries_per_sample} запросов",
     "Время на выборку, с": r.seconds,
     "Время на изображение, мс": 1000 * r.seconds / r.n_samples}
    for r in [wb, *timing_rows]
])

fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
ms = cost_table["Время на изображение, мс"]
ax.plot(queries, ms.iloc[1:], "o-", label="Black-box")
ax.axhline(ms.iloc[0], color="tab:red", ls="--", label="White-box: прямой и обратный проходы")
ax.set(xlabel="Запросов на изображение (включая исходное)", ylabel="Время на изображение, мс",
       title=rf"Время атаки при $\varepsilon = {TIMING_EPS}$", xlim=(0, 810))
ax.set_yscale("log", base=2)
ax.yaxis.set_major_formatter("{x:g}")
ax.grid(alpha=0.3)
ax.legend()
plt.show()

# %%
fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
blackbox_asr = [100 * r.success_rate for r in timing_rows]
best_rows = [max((r for r in budget_rows if r.queries_per_sample == q),
                 key=lambda r: (r.success_rate, -r.eps)) for q in queries]
best_ms = [1000 * r.seconds / r.n_samples for r in best_rows]
best_asr = [100 * r.success_rate for r in best_rows]
ax.plot(ms.iloc[1:], blackbox_asr, "o-", label=rf"Black-box, $\varepsilon = {TIMING_EPS}$")
ax.plot(best_ms, best_asr, "s-", label="Black-box: максимум ASR по сетке")
ax.plot(ms.iloc[0], 100 * wb.success_rate, "D", color="tab:red",
        label=rf"White-box, $\varepsilon = {TIMING_EPS}$")
for q, time_ms, asr in zip(queries, ms.iloc[1:], blackbox_asr):
    ax.annotate(rf"$Q={q}$", (time_ms, asr), xytext=(0, -7), textcoords="offset points",
                ha="center", va="top", fontsize=8, color="C0")
for r, time_ms, asr in zip(best_rows, best_ms, best_asr):
    ax.annotate(rf"$Q={r.queries_per_sample},\ \varepsilon={r.eps:g}$", (time_ms, asr),
                xytext=(0, 15 if r is best_rows[-1] else 7),
                textcoords="offset points", ha="center", fontsize=8)
ax.margins(x=0.09)
ax.set(xlabel="Время на изображение, мс", ylabel="ASR, %", ylim=(-10, 100),
       title="ASR и время атаки на одной подвыборке")
ax.set_xscale("log", base=2)
ax.xaxis.set_major_formatter("{x:g}")
ax.grid(alpha=0.3)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, fontsize=8,
          title=r"$Q$ = запросов на изображение, включая исходное", title_fontsize=8)
plt.show()

# %%
cost_table.round(3)

# %% [markdown]
# ## 9. Сохранение результатов

# %%
results = {
    "dataset": DATASET,
    "seed": SEED,
    "device": str(device),
    "torch": torch.__version__,
    "model": {
        "name": "SmallCNN",
        "params": num_parameters(net),
        "test_accuracy": clean["accuracy"],
        "test_loss": clean["loss"],
        "train_seconds": train_seconds,
        "epochs": EPOCHS,
    },
    "eps_grid": list(EPS_GRID),
    "fgsm": [r.to_dict() for r in fgsm_results],
    "access_comparison": [r.to_dict() for r in access_rows],
    "query_budget_sweep": [r.to_dict() for r in budget_rows],
    "subset": {"n": len(subset), "n_per_class": 50},
    "fd_delta": FD_DELTA,
    "train_history": history,
}

out = RUNS / "results.json"
out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"результаты: {out}")
print(f"рисунки: {sorted(p.name for p in FIG.glob('*.png'))}")

# %% [markdown]
# ## 10. Выводы
#
# 1. Целевая модель обучена на Fashion-MNIST. Базовая точность на тесте = 0,9225.
# 2. ASR для FGSM: 14,5% при $\varepsilon = 0{,}01$, 63,5% при $0{,}05$, 91,9% при $0{,}1$;
#    к $\varepsilon = 0{,}3$ успешность выходит на плато 95,9%.
# 3. В среднем $L_{\infty} = \varepsilon$ и $L_2 \approx 23\varepsilon$;
#    меняется около 75% пикселей.
# 4. На общей подвыборке white-box даёт более высокий ASR при каждом ненулевом
#    $\varepsilon$ из сетки. Для black-box при 785 запросах максимум ASR = 87,6%
#    при $\varepsilon = 0{,}2$, а при $0{,}3$ ASR снижается до 84,7%.
# 5. Тепловая карта показывает совместное влияние бюджета и $\varepsilon$.
#    Это результат одной фиксированной перестановки пикселей, а не среднее
#    по разным seed.
# 6. Ограничения: только норма $L_{\infty}$, цифровая постановка, одна архитектура.
