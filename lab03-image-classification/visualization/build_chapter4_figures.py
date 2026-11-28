"""Build Chapter 4 panels from the formal CIFAR-10 runs."""

import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from visualization.build_report_pngs import history
from visualization.chapter4_samples import CAM_IDS, CORRECTED_IDS, ERROR_DIRECTIONS, PERSISTENT_IDS, STEM_IDS
from cifar10.config import ROOT, RUNS
from visualization.figure_style import CLASSES_ZH, configure, save_png
from visualization.report_figures import rows


OUTPUT = RUNS / "report_pngs" / "chapter4"
GROUPS = ("E", "R1", "S", "R2")
NAMES = {"E": "基础 CNN", "R1": "随机初始化 ResNet-18",
         "S": "CNN-SE", "R2": "预训练 ResNet-18"}
COLORS = {"E": "#4b5563", "R1": "#4b5563", "S": "#8d4b79", "R2": "#137b84"}
CLASSES = tuple(CLASSES_ZH.values())


@dataclass(frozen=True)
class Prediction:
    label: int
    prediction: int
    confidence: float


def clean_predictions(group):
    path = RUNS / group / "seed_42" / "evaluation" / "test" / "predictions.csv"
    predictions = {
        int(record["sample_index"]): Prediction(
            int(record["label"]), int(record["prediction"]), float(record["confidence"])
        )
        for record in rows(path) if record["condition"] == "clean"
    }
    if predictions.keys() != set(range(10000)):
        raise ValueError(f"Incomplete official test predictions for {group}")
    return predictions


def training_panel(horizontal=False):
    titles = ("通道注意力对照", "ResNet-18 初始化对照")
    if horizontal:
        fig = plt.figure(figsize=(13, 3.55), layout="constrained")
        sections = fig.subfigures(1, 2, wspace=.045)
        pairs = [section.subplots(1, 2, sharex=True) for section in sections]
        for section, title in zip(sections, titles):
            section.suptitle(title, fontsize=12)
        for first, second in zip(*pairs):
            second.sharey(first)
    else:
        fig, axes = plt.subplots(2, 2, figsize=(9, 5.6), sharex=True, sharey="row",
                                 layout="constrained")
        pairs = list(axes.T)
        for pair_axes, title in zip(pairs, titles):
            pair_axes[0].set_title(title, fontsize=11)
    logs = {group: history(group) for group in GROUPS}
    expected_epochs = list(range(1, 81))
    for group, log in logs.items():
        if [int(record["epoch"]) for record in log] != expected_epochs:
            raise ValueError(f"Incomplete 80-epoch history for {group}")

    fig.get_layout_engine().set(w_pad=.09, h_pad=.08)
    for pair_axes, pair in zip(pairs, (("E", "S"), ("R1", "R2"))):
        for ax, (metric, scale) in zip(pair_axes, (("accuracy", 100), ("loss", 1))):
            for group in pair:
                for split, style, width in (("train", (0, (4, 2.7)), 1.05), ("val", "-", 1.65)):
                    values = [float(record[f"{split}_{metric}"]) * scale for record in logs[group]]
                    ax.plot(expected_epochs, values, color=COLORS[group], linestyle=style,
                            linewidth=width, alpha=.78 if split == "train" else 1)
            ax.set(xlim=(1, 80), xticks=(1, 20, 40, 60, 80))
            ax.tick_params(labelleft=True)
            ax.grid(axis="y", color="#e5e9ed", linewidth=.7)
            ax.set_axisbelow(True)
        pair_axes[1].set_xlabel("训练轮次")
        names = {"R1": "随机初始化", "R2": "预训练微调"} if horizontal else {}
        models = [Line2D([], [], color=COLORS[g], linewidth=2, label=f"{g} {names.get(g, NAMES[g])}")
                  for g in pair]
        pair_axes[0].legend(handles=models, loc="lower right", frameon=False, fontsize=9)
    for accuracy_ax, loss_ax in pairs if horizontal else pairs[:1]:
        accuracy_ax.set_ylabel("准确率（%）")
        loss_ax.set_ylabel("交叉熵损失")
    if horizontal:
        for accuracy_ax, _ in pairs:
            accuracy_ax.set_xlabel("训练轮次")
    legend = [Line2D([], [], color="#384252", linestyle=style, label=label)
              for style, label in (((0, (4, 2.7)), "训练集"), ("-", "验证集"))]
    fig.legend(handles=legend, loc="outside lower center", ncols=2, frameon=False)
    filename = "图4-2_训练曲线组图_横排.png" if horizontal else "图4-2_训练曲线组图.png"
    save_png(plt, fig, OUTPUT / filename)


def confusion_panel(predictions, horizontal=False):
    shape = (1, 4) if horizontal else (2, 2)
    size = (12.5, 3.55) if horizontal else (8.4, 7.7)
    groups = ("E", "S", "R1", "R2") if horizontal else GROUPS
    fig, axes = plt.subplots(*shape, figsize=size, sharex=True, sharey=True,
                             layout="constrained")
    for index, (group, ax) in enumerate(zip(groups, axes.flat)):
        matrix = np.zeros((10, 10), dtype=int)
        for record in predictions[group].values():
            matrix[record.label, record.prediction] += 1
        denominators = matrix.sum(axis=1)
        if not np.all(denominators == 1000):
            raise ValueError(f"Unexpected per-class counts for {group}")
        percent = 100 * matrix / denominators[:, None]
        plot = ax.imshow(percent, cmap="Blues", vmin=0, vmax=100, interpolation="nearest")
        ax.set_title(f"{group} {NAMES[group]}", fontsize=11, pad=8)
        ax.set(xticks=range(10), yticks=range(10), xticklabels=CLASSES, yticklabels=CLASSES)
        ax.tick_params(axis="both", labelsize=8, length=0, pad=4,
                       labelbottom=True, labelleft=not horizontal or index == 0)
        ax.set_xticks(np.arange(-.5, 10, 1), minor=True)
        ax.set_yticks(np.arange(-.5, 10, 1), minor=True)
        ax.grid(which="minor", color="#dce4ed", linewidth=.45)
        ax.tick_params(which="minor", bottom=False, left=False)
        for i in range(10):
            ax.text(i, i, f"{percent[i, i]:.1f}", color="white",
                    ha="center", va="center", fontsize=7.8)
        for true, predicted in ERROR_DIRECTIONS:
            ax.add_patch(Rectangle((predicted - .47, true - .47), .94, .94,
                                   fill=False, edgecolor="#be6135", linewidth=1))
            ax.text(predicted, true, f"{percent[true, predicted]:.1f}", color="#794024",
                    ha="center", va="center", fontsize=7.8)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.supxlabel("预测类别", fontsize=10)
    fig.supylabel("真实类别", fontsize=10)
    fig.colorbar(plot, ax=axes, shrink=.82, pad=.025, label="按真实类别归一化（%）")
    filename = "图4-4_四模型混淆矩阵_横排.png" if horizontal else "图4-4_四模型混淆矩阵.png"
    save_png(plt, fig, OUTPUT / filename)


def score_label(group, record):
    percent = 100 * record.confidence
    value = f"{percent:.2f}" if percent < 99.995 else "≈100"
    return f"{group}  {CLASSES[record.prediction]}  {value}%"


def error_panel(samples, predictions):
    fig = plt.figure(figsize=(9, 3.58))
    groups = fig.add_gridspec(1, 3, left=.11, right=.985, top=.86, bottom=.13, wspace=.13)
    for col, (true, wrong) in enumerate(ERROR_DIRECTIONS):
        grid = groups[0, col].subgridspec(2, 2, wspace=.08, hspace=.25)
        box = groups[0, col].get_position(fig)
        fig.text((box.x0 + box.x1) / 2, .935, f"{CLASSES[true]} → {CLASSES[wrong]}",
                 ha="center", va="center", fontsize=11)
        for row, sample_ids in enumerate((PERSISTENT_IDS[col], CORRECTED_IDS[col])):
            for slot, sample_id in enumerate(sample_ids):
                raw, label = samples[f"image_{sample_id}"], samples["labels"][sample_id]
                first, second = (predictions[g][sample_id] for g in ("R1", "R2"))
                if label != true or (first.label, first.prediction) != (true, wrong) or (
                    second.label, second.prediction
                ) != (true, (wrong, true)[row]):
                    raise ValueError(f"Sample {sample_id} does not match the panel")
                ax = fig.add_subplot(grid[row, slot])
                ax.imshow(raw, interpolation="nearest")
                ax.axis("off")
                ax.text(.5, -.075, str(sample_id), ha="center", va="top",
                        transform=ax.transAxes, fontsize=9, color="#405061")
                if col == slot == 0:
                    bounds = ax.get_position()
                    fig.text(.067, (bounds.y0 + bounds.y1) / 2, ("共同误判", "R2 纠正")[row],
                             rotation=90, ha="center", va="center", fontsize=10)
    save_png(plt, fig, OUTPUT / "图4-5_典型误分类样本_两排.png")


def gradcam_panel(samples, predictions):
    cmap = plt.get_cmap("inferno")
    fig, axes = plt.subplots(3, 5, figsize=(9, 5.85))
    fig.subplots_adjust(left=.10, right=.9, top=.85, bottom=.08, wspace=.10, hspace=.25)
    for ax, title in zip(axes[0], ("原图", "响应图", "原图叠加", "响应图", "原图叠加")):
        ax.set_title(title, pad=7, fontsize=9)
    for col, title in ((1, "E 基础 CNN"), (3, "S CNN-SE")):
        left, right = axes[0, col].get_position(), axes[0, col + 1].get_position()
        fig.text((left.x0 + right.x1) / 2, .95, title, ha="center", fontsize=11)
    for row, (sample_id, case) in enumerate(zip(CAM_IDS, ("纠正", "持续误判", "新增误判"))):
        target = samples["labels"][sample_id]
        original = samples[f"image_{sample_id}"]
        axes[row, 0].imshow(original, interpolation="nearest")
        axes[row, 0].text(.5, -.07, f"{sample_id} · {CLASSES[target]}",
                          ha="center", va="top", transform=axes[row, 0].transAxes, fontsize=9)
        box = axes[row, 0].get_position()
        fig.text(.044, (box.y0 + box.y1) / 2, case, rotation=90, ha="center", va="center")
        for col, group in ((1, "E"), (3, "S")):
            predicted = samples[f"prediction_{group}_{sample_id}"].item()
            record = predictions[group][sample_id]
            if record.label != target or record.prediction != predicted:
                raise ValueError(f"Grad-CAM differs from the recorded prediction for {group}/{sample_id}")
            values = samples[f"cam_{group}_{sample_id}"]
            axes[row, col].imshow(values, cmap=cmap, vmin=0, vmax=1, interpolation="bilinear")
            ax = axes[row, col + 1]
            ax.imshow(original, interpolation="nearest")
            ax.imshow(values, cmap=cmap, vmin=0, vmax=1, alpha=.72 * values, interpolation="bilinear")
            ax.text(.5, -.07, score_label(group, record), ha="center", va="top",
                    transform=ax.transAxes, fontsize=9)
        for ax in axes[row]:
            ax.axis("off")
    scale = fig.add_axes((.914, .23, .014, .48))
    fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(0, 1), cmap=cmap), cax=scale,
                 ticks=(0, .5, 1), label="图内相对响应")
    save_png(plt, fig, OUTPUT / "图4-6_Grad-CAM响应与叠加.png")


def stem_features_panel(samples, predictions):
    channels = samples["stem_channels"]
    output_labels = samples["stem_predictions"]
    fig, axes = plt.subplots(2, 5, figsize=(8.9, 3.45))
    fig.subplots_adjust(left=.08, right=.90, top=.85, bottom=.12, wspace=.11, hspace=.23)
    cmap = plt.get_cmap("magma")
    axes[0, 0].set_title("原图", pad=9)
    selected = samples["stem_features"]
    maxima = selected.max(axis=(0, 2, 3), keepdims=True)
    relative = selected / np.maximum(maxima, 1e-12)
    for col, channel in enumerate(channels, start=1):
        axes[0, col].set_title(f"通道 {channel + 1}", pad=9)
    for row, (sample_id, predicted) in enumerate(zip(STEM_IDS, output_labels)):
        raw, truth = samples[f"image_{sample_id}"], samples["labels"][sample_id]
        record = predictions["R2"][sample_id]
        if (truth, predicted) != (record.label, record.prediction):
            raise ValueError(f"R2 prediction does not match the recorded result for {sample_id}")
        axes[row, 0].imshow(raw, interpolation="nearest")
        axes[row, 0].text(.5, -.075, f"{sample_id} · 判为{CLASSES[predicted]}",
                          ha="center", va="top", transform=axes[row, 0].transAxes, fontsize=9)
        for col, image in enumerate(relative[row], start=1):
            axes[row, col].imshow(image, cmap=cmap, vmin=0, vmax=1, interpolation="nearest")
        for ax in axes[row]:
            ax.axis("off")
    scale = fig.add_axes((.915, .25, .014, .46))
    fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(0, 1), cmap=cmap), cax=scale,
                 ticks=(0, .5, 1), label="同通道相对激活")
    save_png(plt, fig, OUTPUT / "图4-7_R2浅层特征图.png")


def main():
    configure(plt)
    predictions = {group: clean_predictions(group) for group in GROUPS}
    training_panel()
    training_panel(horizontal=True)
    confusion_panel(predictions)
    confusion_panel(predictions, horizontal=True)
    # Keep Torch inference separate from Matplotlib's numerical runtime.
    with TemporaryDirectory(dir=OUTPUT) as folder:
        path = Path(folder) / "samples.npz"
        subprocess.run([sys.executable, "-m", "visualization.chapter4_samples", str(path)],
                       cwd=ROOT, check=True)
        with np.load(path) as archive:
            samples = dict(archive)
    error_panel(samples, predictions)
    gradcam_panel(samples, predictions)
    stem_features_panel(samples, predictions)


if __name__ == "__main__":
    main()
