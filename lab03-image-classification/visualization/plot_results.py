"""Build report tables and figures from saved runs without loading models."""

import argparse
import csv
from pathlib import Path
from statistics import mean, stdev

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from cifar10.config import CONDITIONS, POLICIES, RUNS, read_json
from visualization.figure_style import CLASSES_ZH, OUTPUT_ZH, configure, save_png


def write_rows(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def curves(run, title, path, chinese=False):
    with (run / "history.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    epochs = [int(row["epoch"]) for row in rows]
    if chinese:
        figure, axes = plt.subplots(1, 2, figsize=(8.2, 3.45), sharex=True, layout="constrained")
        best = read_json(run / "validation.json")["best_epoch"]
        for axis, (metric, scale, ylabel) in zip(axes, (
            ("accuracy", 100, "准确率（%）"), ("loss", 1, "交叉熵损失"),
        )):
            for split, label, color, style in (
                ("train", "训练集", "#555b68", "--"), ("val", "验证集", "#14747d", "-"),
            ):
                axis.plot(epochs, [scale * float(row[f"{split}_{metric}"]) for row in rows],
                          color=color, linestyle=style, label=label)
            axis.axvline(best, color="#a84805", linestyle=":", linewidth=1, label="最佳验证轮次")
            axis.set(xlabel="训练轮次", ylabel=ylabel, xlim=(1, epochs[-1]))
            axis.grid(axis="y", alpha=.2)
        figure.suptitle(title)
        handles, labels = axes[0].get_legend_handles_labels()
        figure.legend(handles, labels, loc="outside lower center", ncols=3, frameon=False)
        save_png(plt, figure, path)
        return
    figure, axes = plt.subplots(1, 2, figsize=(8, 3.1), layout="constrained")
    for axis, metric in zip(axes, ("loss", "accuracy")):
        for split in ("train", "val"):
            axis.plot(epochs, [float(row[f"{split}_{metric}"]) for row in rows], ".-", label=split)
        axis.set(xlabel="Epoch", ylabel=metric.capitalize())
        axis.legend()
    figure.suptitle(title)
    figure.savefig(path, dpi=160)
    plt.close(figure)


def confusion(metrics, title, path, chinese=False):
    classes = metrics["classes"]
    counts = np.asarray(metrics["conditions"]["clean"]["confusion_matrix"])
    total = counts.sum(axis=1, keepdims=True)
    values = np.divide(counts, total, out=np.zeros_like(counts, dtype=float), where=total > 0)
    figure, axis = plt.subplots(figsize=(7, 6.2), layout="constrained")
    image = axis.imshow(values, cmap="Blues", vmin=0, vmax=1)
    for (row, column), value in np.ndenumerate(values):
        if counts[row, column]:
            label = f"{value * 100:.1f}" if chinese else f"{value:.0%}"
            axis.text(column, row, label, ha="center", va="center",
                      color="white" if value > .55 else "black", fontsize=8)
    if chinese:
        classes = [CLASSES_ZH[name] for name in classes]
        axis.set(xticks=range(10), yticks=range(10), xticklabels=classes, yticklabels=classes,
                 xlabel="预测类别", ylabel="真实类别", title=title)
        figure.colorbar(image, ax=axis, label="行内占比（%）", format=lambda value, _: f"{100*value:g}")
        save_png(plt, figure, path)
        return
    axis.set(xticks=range(10), yticks=range(10), xticklabels=classes, yticklabels=classes,
             xlabel="Predicted class", ylabel="True class", title=title)
    axis.tick_params(axis="x", labelrotation=45)
    figure.colorbar(image, ax=axis, label="Fraction of true class")
    figure.savefig(path, dpi=170)
    plt.close(figure)


def ablation_rows(values):
    rows = []
    for condition in CONDITIONS:
        scores = {policy: values.get((policy, condition), {}) for policy in POLICIES}
        seeds = sorted(set.intersection(*(set(table) for table in scores.values())))
        for seed in seeds:
            b, c, d, e = (scores[policy][seed] * 100 for policy in POLICIES)
            rows.append(dict(condition=condition, seed=seed, B=b, C=c, D=d, E=e,
                             brightness_without_occlusion_pp=c-b, brightness_with_occlusion_pp=e-d,
                             occlusion_without_brightness_pp=d-b, occlusion_with_brightness_pp=e-c,
                             interaction_pp=e-d-c+b))
    return rows


def plot(args):
    output = args.output or (OUTPUT_ZH if args.chinese and args.runs == RUNS and args.split == "test"
                             else args.runs / f"figures_{args.split}{'_zh' if args.chinese else ''}")
    if args.chinese:
        configure(plt)
    output.mkdir(parents=True, exist_ok=True)
    summary, metrics_by_run, values = [], [], {}
    for path in sorted(args.runs.glob("*/seed_*/validation.json")):
        run = path.parent
        config = read_json(run / "config.json")
        result = read_json(path)
        group, seed = config["experiment"], config["seed"]
        label = f"{group}_seed_{seed}"
        title = f"{group} · 种子 {seed}" if args.chinese else f"{group} | seed {seed}"
        curves(run, title, output / f"{label}_curves.png", chinese=args.chinese)
        metrics_path = run / "evaluation" / args.split / "metrics.json"
        metrics = read_json(metrics_path) if metrics_path.is_file() else {"conditions": {}}
        conditions = metrics["conditions"]
        summary.append(dict(experiment=group, seed=seed, policy=config["policy"], model=config["model"],
                            val_accuracy=result["best_val_accuracy"], parameters=result["parameters"],
                            seconds=result["training_seconds"], peak_cuda_mib=result["peak_cuda_mib"],
                            clean_accuracy=conditions.get("clean", {}).get("accuracy")))
        for condition, item in conditions.items():
            metrics_by_run.append(dict(experiment=group, seed=seed, condition=condition,
                                       accuracy=item["accuracy"], drop_pp=item.get("drop_pp")))
            values.setdefault((group, condition), {})[seed] = item["accuracy"]
        if "clean" in conditions:
            matrix_title = title if args.chinese else f"{group} | {args.split} | seed {seed}"
            confusion(metrics, matrix_title, output / f"{label}_confusion.png", chinese=args.chinese)
    aggregate = [dict(experiment=group, condition=condition, seeds=" ".join(map(str, sorted(scores))),
                      mean_accuracy=mean(scores.values()),
                      sample_sd=stdev(scores.values()) if len(scores) > 1 else None)
                 for (group, condition), scores in sorted(values.items())]
    write_rows(output / "summary.csv", summary)
    write_rows(output / "condition_metrics.csv", metrics_by_run)
    write_rows(output / "condition_aggregate.csv", aggregate)
    write_rows(output / "augmentation_ablation.csv", ablation_rows(values))
    print(f"{len(summary)} runs plotted in {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=RUNS)
    parser.add_argument("--split", choices=("validation", "test"), required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--chinese", action="store_true", help="Export simplified Chinese PNG figures.")
    plot(parser.parse_args())
