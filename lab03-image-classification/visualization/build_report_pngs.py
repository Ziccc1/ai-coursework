"""Generate the Chinese report figures from saved CIFAR-10 runs."""

import subprocess
import sys
from shutil import copyfile

from cifar10.config import ROOT, RUNS, read_json, write_json
from visualization.figure_style import CLASSES_ZH, OUTPUT_ZH, configure, save_png
from visualization.report_figures import rows


OUTPUT = RUNS / "report_pngs"
LOSS = RUNS / "supplementary" / "loss_ablation"
GROUPS = ("cross_entropy", "label_smoothing", "focal")
NAMES = ("标准交叉熵", "标签平滑", "Focal Loss")
STYLES = (("#4d5665", "--"), ("#14747d", "-"), ("#a84805", "-."))


def history(group, root=RUNS):
    return rows(root / group / "seed_42" / "history.csv")


def curve(axis, data, field, label, style):
    color, line = style
    scale = 100 if field.endswith("accuracy") else 1
    axis.plot([int(row["epoch"]) for row in data], [scale * float(row[field]) for row in data],
              label=label, color=color, linestyle=line)
    axis.grid(axis="y", alpha=.2)


def legend(figure, axis):
    handles, labels = axis.get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncols=len(labels), frameon=False)


def training(plt, side_by_side=False):
    if side_by_side:
        fig, panels = plt.subplots(1, 4, figsize=(15, 3.0), sharex=True, layout="constrained")
        axes = panels.reshape(2, 2)
        for left, right in zip(axes[0], axes[1]):
            right.sharey(left)
    else:
        fig, axes = plt.subplots(2, 2, figsize=(8.5, 5.5), sharex=True,
                                 sharey="col", layout="constrained")
    for row, group, name in zip(axes, ("E", "R2"), ("基础 CNN", "R2 预训练 ResNet-18")):
        data = history(group)
        row[0].set_title(name, loc="left")
        for ax, metric, ylabel in zip(row, ("accuracy", "loss"), ("准确率（%）", "交叉熵损失")):
            for split, label, style in zip(("train", "val"), ("训练集", "验证集"), STYLES):
                curve(ax, data, f"{split}_{metric}", label, style)
            ax.set_ylabel(ylabel)
    x_label_axes = axes.flat if side_by_side else axes[-1]
    for ax in x_label_axes:
        ax.set_xlabel("训练轮次")
    if not side_by_side:
        fig.align_ylabels()
    legend(fig, axes[0, 0])
    filename = "02_training_side_by_side.png" if side_by_side else "02_training.png"
    save_png(plt, fig, OUTPUT / filename)


def pretraining(plt):
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.65), layout="constrained")
    for ax, start in zip(axes, (1, 61)):
        for group, name, style in zip(("R1", "R2"), ("随机初始化", "预训练微调"), STYLES):
            data = history(group)
            curve(ax, data[start - 1:], "val_accuracy", name, style)
            best = read_json(RUNS / group / "seed_42" / "validation.json")["best_epoch"]
            if best >= start:
                ax.scatter(best, 100 * float(data[best - 1]["val_accuracy"]), color=style[0], s=21)
        ax.set(xlim=(start, 80), xlabel="训练轮次", ylabel="验证准确率（%）")
    axes[0].set_title("完整训练")
    axes[1].set_title("后 20 轮")
    legend(fig, axes[0])
    save_png(plt, fig, OUTPUT / "09_pretraining.png")


def loss_comparison(plt, np):
    scores = read_json(LOSS / "comparison.json")["validation"]
    base = scores["cross_entropy/42"]
    fig, (ax, heat) = plt.subplots(2, 1, figsize=(8.5, 5.6), height_ratios=(3, 1), layout="constrained")
    for group, name, style in zip(GROUPS, NAMES, STYLES):
        data = history("R2") if group == GROUPS[0] else history(group, LOSS)
        curve(ax, data, "val_accuracy", name, style)
    ax.set(xlabel="训练轮次", ylabel="验证准确率（%）", xlim=(1, 80))
    ax.legend(frameon=False, loc="lower right")
    changes = 100 * (np.array([scores[f"{group}/42"]["per_class_accuracy"] for group in GROUPS[1:]])
                     - np.array(base["per_class_accuracy"]))
    limit = max(0.1, abs(changes).max())
    image = heat.imshow(changes, cmap="RdBu", vmin=-limit, vmax=limit, aspect="auto")
    heat.set(xticks=range(10), xticklabels=[CLASSES_ZH[name] for name in base["classes"]],
             yticks=range(2), yticklabels=NAMES[1:], title="相对标准交叉熵的逐类变化")
    for (row, col), value in np.ndenumerate(changes):
        heat.text(col, row, f"{value:+.1f}", ha="center", va="center", fontsize=8,
                  color="white" if abs(value) > .65 * limit else "#202938")
    fig.colorbar(image, ax=heat, label="百分点")
    save_png(plt, fig, OUTPUT / "10_loss_comparison.png")


def calibration_data(path):
    import torch
    from torch.utils.data import DataLoader
    from cifar10.data import evaluation_view
    from cifar10.evaluate import load_trained_model

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    runs = [RUNS / "R2" / "seed_42"] + [LOSS / group / "seed_42" for group in GROUPS[1:]]
    results = []
    with torch.inference_mode():
        for run in runs:
            config, model, _ = load_trained_model(run, device, "validation")
            samples = evaluation_view(config, "validation", "clean")
            counts, confidences, correct = (torch.zeros(15) for _ in range(3))
            for images, labels, _ in DataLoader(samples, batch_size=128):
                with torch.autocast(device.type, enabled=device.type == "cuda"):
                    logits = model(images.to(device))
                probability, prediction = logits.float().cpu().softmax(1).max(1)
                bins = (probability * 15).long().clamp(max=14)
                counts += bins.bincount(minlength=15)
                confidences += bins.bincount(weights=probability, minlength=15)
                correct += bins.bincount(weights=prediction.eq(labels).float(), minlength=15)
            assert counts.sum().item() == 5000
            results.append(dict(count=counts.tolist(), confidence_sum=confidences.tolist(), correct=correct.tolist()))
    write_json(path, results)


def calibration(plt, np, python, side_by_side=False):
    from tempfile import TemporaryDirectory
    from pathlib import Path

    with TemporaryDirectory(dir=OUTPUT) as folder:
        path = Path(folder) / "bins.json"
        subprocess.run([python, "-m", "visualization.build_report_pngs", "--calibration-data", str(path)],
                       cwd=ROOT, check=True)
        results = read_json(path)
    if side_by_side:
        fig = plt.figure(figsize=(14, 3.7), layout="constrained")
        groups = fig.subfigures(1, 3, wspace=.035)
        pairs = [subfig.subplots(1, 2, gridspec_kw={"width_ratios": (2.3, 1)}) for subfig in groups]
    else:
        fig, axes = plt.subplots(2, 3, figsize=(10, 5.8), sharex=True, sharey="row",
                                 height_ratios=(2, 1), layout="constrained")
        pairs = list(zip(*axes))
    for (main_axis, counts_axis), data, name, (color, _) in zip(pairs, results, NAMES, STYLES):
        count, confidence, correct = (np.asarray(data[key]) for key in ("count", "confidence_sum", "correct"))
        keep = count > 0
        main_axis.plot([0, 100], [0, 100], "--", color="#848b96", linewidth=1)
        main_axis.scatter(100 * confidence[keep]/count[keep], 100 * correct[keep]/count[keep],
                          s=24, color=color)
        main_axis.set(title=name, ylim=(-2, 102), xlim=(-2, 102), yticks=range(0, 101, 20))
        centers = (np.arange(15) + .5) * 100 / 15
        if side_by_side:
            main_axis.set(xlabel="平均置信度（%）", xticks=[0, 25, 50, 75, 100])
            counts_axis.barh(centers[keep], count[keep], height=5.5, color=color)
            counts_axis.set(title="置信度分布", xscale="log", xlim=(.7, 6000), ylim=(-2, 102),
                            xlabel="样本数（对数）", yticks=[0, 25, 50, 75, 100],
                            xticks=[1, 100, 1000])
            counts_axis.yaxis.tick_right()
            counts_axis.yaxis.set_label_position("right")
            counts_axis.spines["left"].set_visible(False)
            counts_axis.spines["right"].set_visible(True)
        else:
            counts_axis.bar(centers[keep], count[keep], width=5.5, color=color)
            counts_axis.set(yscale="log", xlabel="置信度（%）", xticks=[0, 25, 50, 75, 100])
        for ax, direction in ((main_axis, "y"), (counts_axis, "x" if side_by_side else "y")):
            ax.grid(axis=direction, alpha=.2)
            ax.set_axisbelow(True)
    pairs[0][0].set_ylabel("验证准确率（%）")
    if side_by_side:
        # The side plots show confidence bins, independent of the main panels' accuracy axis.
        for _, counts_axis in pairs:
            counts_axis.set_ylabel("分箱置信度（%）")
        filename = "11_calibration_side_by_side.png"
    else:
        pairs[0][1].set_ylabel("样本数（对数）")
        filename = "11_calibration.png"
    save_png(plt, fig, OUTPUT / filename)


def architecture(plt):
    from matplotlib.patches import Ellipse, FancyArrowPatch, Rectangle

    ink = "#30363b"
    panel = "#f1f2f3"
    layer = "#e0e3e6"
    accent = "#d4d9de"

    def canvas(height):
        fig, ax = plt.subplots(figsize=(9.7, height), layout="constrained")
        ax.set(xlim=(0, 10), ylim=(0, height))
        ax.axis("off")
        return fig, ax

    def box(ax, x, y, w, h, label="", fill=panel, size=9, rotate=0):
        ax.add_patch(Rectangle((x, y), w, h, facecolor=fill, edgecolor=ink, linewidth=.8))
        if label:
            ax.text(x+w/2, y+h/2, label, ha="center", va="center", fontsize=size,
                    rotation=rotate, color=ink)

    def operator(ax, x, y, symbol, diameter=.32):
        ax.add_patch(Ellipse((x, y), diameter, diameter, facecolor=accent,
                             edgecolor=ink, linewidth=.85))
        ax.text(x, y, symbol, ha="center", va="center", fontsize=13, color=ink)

    def arrow(ax, start, end, dashed=False):
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=9,
                     linewidth=.85, color=ink, shrinkA=0, shrinkB=0,
                     linestyle="--" if dashed else "-"))

    def bar_group(ax, x, y, w, h, title, labels, shape):
        box(ax, x, y, w, h)
        ax.text(x+w/2, y+h-.22, title, ha="center", va="center", fontsize=9, weight="bold")
        gap = .055
        width = (w-.20-gap*(len(labels)-1))/len(labels)
        for i, label in enumerate(labels):
            box(ax, x+.10+i*(width+gap), y+.30, width, h-.68, label,
                fill=accent if label == "SE" else layer, size=8, rotate=90)
        ax.text(x+w/2, y+.14, shape, ha="center", va="center", fontsize=8)

    conv = "Conv 3×3 + BN + ReLU"
    shapes = ("64×16×16", "128×8×8", "256×4×4")
    for use_se, filename in ((False, "A_cnn"), (True, "B_cnn_se")):
        fig, ax = canvas(4.40 if use_se else 2.68)
        y = 1.94 if use_se else .22
        stages = (.92, 2.80, 4.68)
        box(ax, .08, y+.69, .62, .88, "Input\n3×32×32", size=8)
        arrow(ax, (.70, y+1.13), (.92, y+1.13))
        for i, (x, shape) in enumerate(zip(stages, shapes), start=1):
            labels = (conv, conv, "SE", "MaxPool 2×2") if use_se else (conv, conv, "MaxPool 2×2")
            bar_group(ax, x, y, 1.59, 2.24, f"Stage {i}", labels, shape)
            arrow(ax, (x+1.59, y+1.13), (x+1.88, y+1.13))
        bar_group(ax, 6.56, y, 2.20, 2.24, "分类头",
                  ("GAP", "Flatten", "FC 256 → 10"), "256 维 → 10 维")
        arrow(ax, (8.76, y+1.13), (9.03, y+1.13))
        box(ax, 9.03, y+.69, .84, .88, "Logits\n10 类", size=8)
        if use_se:
            box(ax, .92, .11, 8.95, 1.49)
            ax.text(1.10, 1.42, "SE 模块内部", fontsize=9, weight="bold")
            ax.plot([1.89, 1.89, 2.39], [y+.30, y+.24, y+.24], "--", color=ink, linewidth=.85)
            arrow(ax, (2.39, y+.24), (2.39, 1.60), dashed=True)
            xs = (1.10, 2.24, 3.68, 5.07, 6.52, 7.78, 8.93)
            ws = (.91, 1.21, 1.16, 1.22, 1.03, .92, .76)
            labels = ("输入特征", "GAP", "Conv 1×1 + ReLU\nC → C/16",
                      "Conv 1×1 + Sigmoid\nC/16 → C", "通道权重", "×", "加权特征")
            edges = [(x, x+w) for x, w in zip(xs, ws)]
            end = xs[5]+ws[5]/2
            edges[5] = (end-.16, end+.16)
            for i, (x, w, label) in enumerate(zip(xs, ws, labels)):
                if i == 5:
                    operator(ax, end, .86, label)
                else:
                    box(ax, x, .61, w, .50, label, fill=layer, size=8)
                if i:
                    arrow(ax, (edges[i-1][1], .86), (edges[i][0], .86))
            start = xs[0]+ws[0]/2
            ax.plot([start, start, end], [.61, .31, .31], color=ink, linewidth=.85)
            arrow(ax, (end, .31), (end, .70))
        save_png(plt, fig, OUTPUT / f"{filename}.png")

    fig, ax = canvas(3.72)
    y = 1.29
    box(ax, .08, y+.62, .59, .83, "Input\n3×32×32", size=8)
    arrow(ax, (.67, y+1.03), (.87, y+1.03))
    box(ax, .87, y, 1.10, 2.02)
    ax.text(1.42, y+1.77, "输入层", ha="center", fontsize=9, weight="bold")
    box(ax, .98, y+.32, .88, 1.20, "Conv 7×7\nStride 1\nBN + ReLU", fill=layer, size=8)
    ax.text(1.42, y+.14, "64×32×32", ha="center", va="center", fontsize=8)
    arrow(ax, (1.97, y+1.03), (2.15, y+1.03))
    for i, (x, shape) in enumerate(zip((2.15, 3.48, 4.81, 6.14),
                                      ("64×32×32", "128×16×16", "256×8×8", "512×4×4")), start=1):
        first = "Block 1" if i == 1 else "Block 1 · Downsample"
        bar_group(ax, x, y, 1.17, 2.02, f"Stage {i}", (first, "Block 2"), shape)
        arrow(ax, (x+1.17, y+1.03), (x+1.33, y+1.03))
    bar_group(ax, 7.47, y, 1.49, 2.02, "分类头",
              ("GAP", "Flatten", "FC"), "512 维 → 10 维")
    arrow(ax, (8.96, y+1.03), (9.11, y+1.03))
    box(ax, 9.11, y+.62, .75, .83, "Logits\n10 类", size=8)
    ax.text(2.15, 1.03, "残差块内部", fontsize=9, weight="bold")
    labels = ("Input", "Conv 3×3 + BN + ReLU", "Conv 3×3 + BN", "+", "ReLU")
    xs = (2.15, 3.18, 5.15, 7.00, 7.96)
    ws = (.76, 1.69, 1.57, .68, .90)
    edges = [(x, x+w) for x, w in zip(xs, ws)]
    end = xs[3]+ws[3]/2
    edges[3] = (end-.16, end+.16)
    for i, (x, w, label) in enumerate(zip(xs, ws, labels)):
        if i == 3:
            operator(ax, end, .705, label)
        else:
            box(ax, x, .53, w, .35, label, fill=layer, size=8)
        if i:
            arrow(ax, (edges[i-1][1], .705), (edges[i][0], .705))
    start = xs[0]+ws[0]/2
    ax.plot([start, start, end], [.53, .30, .30], color=ink, linewidth=.85)
    arrow(ax, (end, .30), (end, .545))
    ax.text((start+end)/2, .11, "Shortcut · Identity 或 Conv 1×1 + BN", ha="center", fontsize=8)
    save_png(plt, fig, OUTPUT / "C_resnet18.png")


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    python = sys.argv[1] if len(sys.argv) > 1 else sys.executable
    OUTPUT.mkdir(parents=True, exist_ok=True)
    configure(plt)
    originals = {
        "01_perturbations": "report_candidates/fig07_perturbations",
        "03_model_deltas": "report_candidates/fig03_model_deltas",
        "04_robustness": "report_candidates/fig02_robustness",
        "05_confusion": "R2_seed_42_confusion",
        "06_se_changes": "report_candidates/fig10_prediction_changes",
        "08_features": "feature_distribution",
    }
    if (OUTPUT_ZH / "R1_epoch_budget.png").is_file():
        originals["12_epoch_budget"] = "R1_epoch_budget"
    for name, source in originals.items():
        copyfile(OUTPUT_ZH / f"{source}.png", OUTPUT / f"{name}.png")
    training(plt)
    training(plt, side_by_side=True)
    pretraining(plt)
    loss_comparison(plt, np)
    architecture(plt)
    samples = read_json(RUNS / "figures_test" / "gradcam_samples.json")
    ids = [str(bucket[0]) for bucket in samples.values() if bucket]
    if ids:
        policy = read_json(RUNS / "phase1_selection.json")["policy"]
        subprocess.run([python, "-m", "visualization.gradcam", "--baseline", str(RUNS / policy / "seed_42"),
                        "--attention", str(RUNS / "S" / "seed_42"), "--split", "test",
                        "--ids", *ids, "--output", str(OUTPUT / "07_gradcam.png"), "--chinese"],
                       cwd=ROOT, check=True)
    calibration(plt, np, python)


if __name__ == "__main__":
    if sys.argv[1:2] and sys.argv[1] in (
        "--architecture-only", "--training-side-by-side", "--calibration-side-by-side"
    ):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        configure(plt)
        if sys.argv[1] == "--architecture-only":
            architecture(plt)
        elif sys.argv[1] == "--training-side-by-side":
            training(plt, side_by_side=True)
        else:
            import numpy as np
            python = sys.argv[2] if len(sys.argv) > 2 else sys.executable
            calibration(plt, np, python, side_by_side=True)
    elif len(sys.argv) == 3 and sys.argv[1] == "--calibration-data":
        from pathlib import Path
        calibration_data(Path(sys.argv[2]))
    else:
        main()
