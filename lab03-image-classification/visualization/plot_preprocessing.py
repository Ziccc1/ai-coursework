"""Plot RGB pixel distributions before and after input normalization."""

import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from cifar10.config import DATA, RUNS, read_json
from visualization.figure_style import configure, save_png


def main():
    config = read_json(RUNS / "R2" / "seed_42" / "config.json")
    split = read_json(DATA / f"split_seed_{config['split_seed']}.json")
    train_mask = np.zeros(50000, dtype=bool)
    train_mask[split["train"]] = True
    counts = np.zeros((3, 256), dtype=np.int64)
    for i, mask in enumerate(train_mask.reshape(5, 10000), start=1):
        path = DATA / "cifar-10-batches-py" / f"data_batch_{i}"
        with path.open("rb") as file:
            pixels = pickle.load(file, encoding="bytes")[b"data"].reshape(10000, 3, 1024)
        for channel in range(3):
            counts[channel] += np.bincount(pixels[mask, channel].ravel(), minlength=256)
    np.testing.assert_array_equal(counts.sum(1), np.full(3, 45000 * 1024))
    frequency = counts.reshape(3, 32, 8).sum(2) * 100 / counts.sum(1, keepdims=True)
    edges = np.linspace(0, 1, 33)
    means = config["normalization"]["mean"]
    stds = config["normalization"]["std"]
    configure(plt)
    figure, axes = plt.subplots(1, 2, figsize=(8, 3.6), sharey=True, layout="constrained")
    for channel, (label, color, line) in enumerate(
        (("红", "#aa334b", "-"), ("绿", "#33764e", "--"), ("蓝", "#3266a8", "-."))
    ):
        for axis, boundaries in zip(axes, (edges, (edges - means[channel]) / stds[channel])):
            axis.stairs(frequency[channel], boundaries, baseline=None, label=label,
                        color=color, linestyle=line, linewidth=1.6)
    axes[0].set(title="通道归一化前", xlabel="缩放后的像素值", ylabel="像素占比（%）")
    axes[1].set(title="通道归一化后", xlabel="归一化后的像素值")
    axes[1].axvline(0, color="#8b929b", linewidth=.85, zorder=0)
    for axis in axes:
        axis.set_ylim(bottom=0)
        axis.set_axisbelow(True)
        axis.grid(axis="y", alpha=.18)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncols=3, frameon=False)
    save_png(plt, figure, RUNS / "report_pngs" / "00_normalization.png")


if __name__ == "__main__":
    main()
