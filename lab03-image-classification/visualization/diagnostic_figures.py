"""Draw calibration, model features, and epoch-budget comparisons from saved runs."""

import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from cifar10.config import ROOT, RUNS, read_json
from visualization.figure_style import CLASSES_ZH, OUTPUT_ZH, configure, save_png
from visualization.report_figures import rows, run, test_file


BUDGET_RUN = RUNS / "supplementary" / "R1_120_epochs" / "seed_42"


def extract_features(path):
    import numpy as np
    import torch
    from torch.utils.data import DataLoader, Subset

    from cifar10.data import evaluation_view
    from cifar10.evaluate import load_trained_model

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config, model, _ = load_trained_model(run("R2"), device, "test")
    view = evaluation_view(config, "test", "clean")
    targets = np.asarray(view.source.targets)[view.indices]
    rng = np.random.default_rng(42)
    positions = np.concatenate([
        rng.choice(np.flatnonzero(targets == label), 100, replace=False)
        for label in range(len(view.source.classes))
    ])
    rng.shuffle(positions)
    features, labels = [], []
    hook = model.fc.register_forward_pre_hook(lambda _, inputs: features.append(inputs[0].cpu()))
    try:
        with torch.inference_mode():
            for images, classes, _ in DataLoader(Subset(view, positions.tolist()), batch_size=128):
                model(images.to(device))
                labels.append(classes)
    finally:
        hook.remove()
    np.savez(path, features=torch.cat(features).numpy(), labels=torch.cat(labels).numpy(),
             classes=view.source.classes)


def calibration(plt, np):
    samples = [r for r in rows(test_file("R2", "predictions.csv")) if r["condition"] == "clean"]
    confidence = np.asarray([float(r["confidence"]) for r in samples])
    correct = np.asarray([r["label"] == r["prediction"] for r in samples])
    if (len({int(r["sample_index"]) for r in samples}) != 10000 or len(samples) != 10000
            or not np.all((confidence >= 0) & (confidence <= 1))):
        raise ValueError("Expected one valid prediction per clean test image.")
    edges = np.linspace(0, 1, 11)
    bins = np.searchsorted(edges[1:-1], confidence, side="right")
    counts = np.bincount(bins, minlength=10)
    populated = counts > 0
    centers = 100 * (edges[1:] + edges[:-1]) / 2
    differences = 100 * np.bincount(bins, weights=correct - confidence, minlength=10)
    residuals = differences[populated] / counts[populated]
    colors = np.where(residuals >= 0, "#14747d", "#a84805")

    figure, (top, bottom) = plt.subplots(2, 1, figsize=(7.5, 5), sharex=True,
                                       height_ratios=(2, 1), layout="constrained")
    top.axhline(0, color="#5e6874", linewidth=1)
    top.bar(centers[populated], residuals, width=8, color=colors)
    top.set(title="R2 置信度校准残差", ylabel="残差（百分点）")
    bars = bottom.bar(centers[populated], counts[populated], width=8, color="#626f82")
    bottom.bar_label(bars, padding=2, fontsize=8)
    bottom.set(yscale="log", ylim=(1, 33000), ylabel="样本数（对数）", xlabel="预测置信度（%）",
               xlim=(0, 100), xticks=np.arange(0, 101, 10))
    for axis in (top, bottom):
        axis.grid(axis="y", alpha=.18)
        axis.set_axisbelow(True)
    figure.align_ylabels()
    save_png(plt, figure, OUTPUT_ZH / "calibration_residuals.png")


def feature_distribution(plt, np):
    from sklearn.manifold import TSNE
    from threadpoolctl import threadpool_limits

    with TemporaryDirectory(dir=OUTPUT_ZH) as folder:
        source = Path(folder) / "features.npz"
        subprocess.run([sys.executable, "-m", "visualization.diagnostic_figures", "--features", str(source)],
                       cwd=ROOT, check=True)
        with np.load(source) as archive:
            features, labels, classes = (archive[key] for key in ("features", "labels", "classes"))
    np.testing.assert_array_equal(np.bincount(labels), np.full(len(classes), 100))
    with threadpool_limits(limits=4):
        embedding = TSNE(n_components=2, perplexity=30, random_state=42, n_jobs=1).fit_transform(features)

    figure, axis = plt.subplots(figsize=(7.4, 5.8), layout="constrained")
    colors = plt.colormaps["tab10"].colors
    markers = ("o", "s", "^", "D", "v", "P", "X", "<", ">", "h")
    for index, (name, color, marker) in enumerate(zip(classes, colors, markers)):
        points = embedding[labels == index]
        axis.scatter(points[:, 0], points[:, 1], s=17, color=color, marker=marker,
                     alpha=.8, linewidths=0, label=CLASSES_ZH[name])
    axis.set(title="R2 测试集特征分布", xlabel="t-SNE 维度 1", ylabel="t-SNE 维度 2", aspect="equal")
    figure.legend(loc="outside lower center", ncols=5, title="真实类别", frameon=False)
    save_png(plt, figure, OUTPUT_ZH / "feature_distribution.png")


def epoch_budget(plt):
    from visualization.plot_results import curves

    supplemental = BUDGET_RUN
    curves(supplemental, "R1 · 120 轮 · 种子 42", OUTPUT_ZH / "R1_120_curves.png", chinese=True)
    figure, axes = plt.subplots(1, 2, figsize=(8.2, 3.45), sharex=True, layout="constrained")
    for directory, epochs, color, line in (
        (run("R1"), 80, "#555b68", "--"), (supplemental, 120, "#14747d", "-"),
    ):
        history = rows(directory / "history.csv")
        rounds = [int(record["epoch"]) for record in history]
        best = read_json(directory / "validation.json")["best_epoch"]
        for axis, metric, scale, label in zip(axes, ("val_accuracy", "val_loss"), (100, 1),
                                              ("验证准确率（%）", "验证交叉熵损失")):
            values = [scale * float(record[metric]) for record in history]
            axis.plot(rounds, values, color=color, linestyle=line, label=f"{epochs} 轮")
            if metric == "val_accuracy":
                axis.scatter(best, values[rounds.index(best)], s=22, color=color, zorder=3)
            axis.set(xlabel="训练轮次", ylabel=label, xlim=(1, 120))
            axis.grid(axis="y", alpha=.2)
    figure.suptitle("R1 训练轮数对比 · 种子 42")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncols=2, frameon=False)
    save_png(plt, figure, OUTPUT_ZH / "R1_epoch_budget.png")


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    configure(plt)
    OUTPUT_ZH.mkdir(parents=True, exist_ok=True)
    calibration(plt, np)
    summary = BUDGET_RUN / "validation.json"
    if summary.is_file() and read_json(summary)["epochs_completed"] == 120:
        epoch_budget(plt)
    feature_distribution(plt, np)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--features":
        extract_features(Path(sys.argv[2]))
    else:
        main()
