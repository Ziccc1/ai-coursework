"""Generate the seven candidate figures from completed formal-run artifacts."""

import csv
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from cifar10.config import CONDITIONS, POLICIES, ROOT, RUNS, read_json, run_path
from visualization.figure_style import CLASSES_ZH, OUTPUT_ZH, configure, save_png


SOURCE = RUNS / "figures_test"
OUTPUT = OUTPUT_ZH / "report_candidates"
SEED = 42
NAMES = {"B": "B 基础增强", "C": "C 亮度", "D": "D 遮挡", "E": "E 亮度＋遮挡"}
STYLES = (("#555b68", "o", "--"), ("#a84805", "s", "-."),
          ("#6f519c", "^", ":"), ("#14747d", "D", "-"))
FIGURES = (
    ("fig02_robustness", "condition_aggregate.csv"),
    ("fig03_model_deltas", "summary.csv"),
    ("fig05_se_class_deltas", "CNN and CNN+SE clean test metrics"),
    ("fig07_perturbations", "CIFAR-10 test images and fixed perturbation settings"),
    ("fig08_pretraining_curves", "R1 and R2 history.csv"),
    ("fig09_accuracy_and_cost", "summary.csv"),
    ("fig10_prediction_changes", "CNN and CNN+SE predictions.csv"),
)


def rows(path):
    with path.open(newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def run(group):
    return run_path("formal", group, SEED)


def test_file(group, name):
    return run(group) / "evaluation" / "test" / name


def save(figure, path):
    save_png(plt, figure, path)


def robustness(path):
    aggregate = {(r["experiment"], r["condition"]): r for r in rows(SOURCE / "condition_aggregate.csv")}
    figure, axes = plt.subplots(1, 2, figsize=(8.8, 3.9), sharey=True, layout="constrained")
    for axis, title, conditions, labels in zip(
        axes, ("亮度扰动", "遮挡扰动"),
        (("clean", "dark_light", "dark_heavy"), ("clean", "occ_light", "occ_heavy")),
        (("原图", "0.75×", "0.50×"), ("原图", "8×8 像素", "12×12 像素")),
    ):
        for group, (color, marker, line) in zip(POLICIES, STYLES):
            points = [aggregate[group, condition] for condition in conditions]
            if any(point["seeds"] != "42 43 44" for point in points):
                raise ValueError("Robustness curves require the same three training seeds.")
            axis.errorbar(range(3), [100*float(p["mean_accuracy"]) for p in points],
                          yerr=[100*float(p["sample_sd"]) for p in points],
                          color=color, marker=marker, linestyle=line, capsize=3, label=NAMES[group])
        axis.set(xticks=range(3), xticklabels=labels, title=title, ylim=(77.5, 93))
        axis.grid(axis="y", alpha=.2)
    axes[0].set_ylabel("测试准确率（%）")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, ncols=4, loc="outside lower center", frameon=False)
    save(figure, path)


def model_deltas(path, summary, policy):
    pairs = ((policy, "R1"), ("R1", "R2"), (policy, "S"))
    labels = ("ResNet-18 − CNN", "预训练 − 随机初始化", "CNN＋SE − CNN")
    figure, axis = plt.subplots(figsize=(7.4, 3.25), layout="constrained")
    axis.axvline(0, color="#a5adba", linewidth=1)
    for i, ((before, after), marker) in enumerate(zip(pairs, ("o", "s", "D"))):
        a, b = (100*float(summary[g]["clean_accuracy"]) for g in (before, after))
        axis.scatter(b-a, i, color="#14747d", marker=marker, s=55, zorder=3)
        axis.annotate(f"{b-a:+.2f}", (b-a, i),
                      xytext=(9, 0), textcoords="offset points", va="center", fontsize=9)
    axis.set(yticks=range(3), yticklabels=labels, ylim=(2.55, -.55), xlim=(-.35, 4.2),
             xlabel="原图测试准确率差（百分点）")
    save(figure, path)


def class_changes(delta_path, counts_path, policy):
    baseline, attention = [read_json(test_file(g, "metrics.json")) for g in (policy, "S")]
    classes = baseline["classes"]
    if attention["classes"] != classes:
        raise ValueError("Class order differs between paired models.")
    changes = 100*(np.array(attention["conditions"]["clean"]["per_class_accuracy"]) -
                   np.array(baseline["conditions"]["clean"]["per_class_accuracy"]))
    before, after = [clean_predictions(g) for g in (policy, "S")]
    if before.keys() != after.keys() or len(before) != 10000:
        raise ValueError("Expected paired predictions on all 10,000 clean test images.")
    corrected, new_errors = np.zeros(len(classes), dtype=int), np.zeros(len(classes), dtype=int)
    for index, (label, prediction) in before.items():
        new_label, new_prediction = after[index]
        if label != new_label:
            raise ValueError(f"Label mismatch on test sample {index}.")
        if prediction != label and new_prediction == label:
            corrected[label] += 1
        elif prediction == label and new_prediction != label:
            new_errors[label] += 1
    np.testing.assert_allclose(changes, (corrected-new_errors)/10, atol=1e-8)
    order = np.argsort(changes)
    for path, series, xlabel in (
        (delta_path, [(changes, "净变化")], "类别准确率差（百分点）"),
        (counts_path, [(-new_errors, "新增错误"), (corrected, "纠正错误")],
         "测试样本数"),
    ):
        figure, axis = plt.subplots(figsize=(7.4, 4.35), layout="constrained")
        axis.axvline(0, color="#a5adba", linewidth=1)
        for values, label in series:
            values = values[order]
            bars = axis.barh(range(len(classes)), values, height=.65,
                             color=["#14747d" if value >= 0 else "#a84805" for value in values], label=label)
            for bar, value in zip(bars, values):
                if value < 0:
                    bar.set_hatch("//")
            labels = ([f"{value:+.1f}" for value in values] if len(series) == 1
                      else [str(abs(value)) for value in values])
            axis.bar_label(bars, labels=labels, padding=4, fontsize=8)
        axis.set(yticks=range(len(classes)), yticklabels=[CLASSES_ZH[classes[i]] for i in order], xlabel=xlabel)
        axis.margins(x=.19)
        if len(series) > 1:
            axis.xaxis.set_major_formatter(lambda value, _: f"{abs(value):g}")
            axis.legend(loc="upper center", bbox_to_anchor=(0.5, 1.13), ncols=2, frameon=False)
        save(figure, path)
    return int(corrected.sum()), int(new_errors.sum())


def clean_predictions(group):
    return {int(r["sample_index"]): (int(r["label"]), int(r["prediction"]))
            for r in rows(test_file(group, "predictions.csv")) if r["condition"] == "clean"}


def perturbation_arrays(path):
    # Torchvision and Matplotlib run separately on this Windows environment.
    from cifar10.data import CIFAR10, DATA, F, perturb
    import numpy as np

    config = read_json(run("B") / "config.json")
    source = CIFAR10(DATA, train=False)
    indices = (0, 1, 3)
    images, labels = [], []
    for index in indices:
        image, label = source[index]
        original = F.to_tensor(image)
        images.append([perturb(original, index, condition, config["evaluation"],
                               config["normalization"]["mean"]).permute(1, 2, 0).numpy()
                       for condition in CONDITIONS])
        labels.append(source.classes[label])
    np.savez(path, images=np.array(images), indices=indices, labels=labels)


def perturbation_examples(path):
    with TemporaryDirectory(dir=OUTPUT) as folder:
        source = Path(folder) / "samples.npz"
        subprocess.run([sys.executable, "-m", "visualization.report_figures", "--sample-arrays", str(source)],
                       cwd=ROOT, check=True)
        with np.load(source) as archive:
            images, labels = (archive[key] for key in ("images", "labels"))
    figure, axes = plt.subplots(3, 5, figsize=(7.3, 4.3), layout="constrained")
    for column, title in enumerate(("原图", "亮度 0.75×", "亮度 0.50×", "遮挡 8×8", "遮挡 12×12")):
        axes[0, column].set_title(title, fontsize=8.5)
    for row, label in enumerate(labels):
        for column, axis in enumerate(axes[row]):
            axis.imshow(images[row, column].clip(0, 1), interpolation="nearest")
            axis.set(xticks=[], yticks=[])
            for spine in axis.spines.values():
                spine.set_visible(False)
        axes[row, 0].set_ylabel(CLASSES_ZH[label], rotation=0, ha="right", va="center", fontsize=8)
    save(figure, path)


def pretraining(path):
    figure, axis = plt.subplots(figsize=(7.4, 3.65), layout="constrained")
    for group, name, color, line in (("R1", "随机初始化", "#555b68", "--"),
                                     ("R2", "ImageNet 预训练微调", "#14747d", "-")):
        history = rows(run(group)/"history.csv")
        epochs = [int(r["epoch"]) for r in history]
        accuracy = [100*float(r["val_accuracy"]) for r in history]
        best = int(read_json(run(group)/"validation.json")["best_epoch"])
        axis.plot(epochs, accuracy, linestyle=line, color=color, label=name)
        axis.scatter(best, accuracy[best-1], color=color, zorder=3)
        axis.annotate(f"{accuracy[best-1]:.2f}%", (best, accuracy[best-1]),
                      xytext=(-5, 10 if group == "R2" else -15), textcoords="offset points",
                      ha="right", fontsize=8, color=color)
    axis.set(xlabel="训练轮次", ylabel="验证准确率（%）", xlim=(1, 80), ylim=(45, 100))
    axis.legend(loc="lower right")
    save(figure, path)


def accuracy_and_cost(path, summary, policy):
    figure, axis = plt.subplots(figsize=(7.4, 3.65), layout="constrained")
    for group, label, color, marker, offset in zip(
        (policy, "S", "R1", "R2"), ("CNN", "CNN + SE", "ResNet-18", "ResNet-18 预训练"),
        ("#555b68", "#a84805", "#6f519c", "#14747d"), ("o", "s", "^", "D"),
        ((8, 8), (8, -13), (-8, -14), (-8, 9)),
    ):
        r = summary[group]
        minutes, accuracy = float(r["seconds"])/60, 100*float(r["clean_accuracy"])
        axis.scatter(minutes, accuracy, marker=marker, color=color, s=62)
        axis.annotate(f"{label} · {int(r['parameters'])/1e6:.2f} 百万", (minutes, accuracy),
                      xytext=offset, textcoords="offset points", fontsize=8,
                      ha="right" if offset[0] < 0 else "left")
    axis.set(xlabel="训练与验证累计耗时（分钟）", ylabel="原图测试准确率（%）",
             xlim=(15, 165), ylim=(90.4, 96.6))
    save(figure, path)


def training_curve_atlas():
    output = OUTPUT_ZH / "training_curves"
    output.mkdir(parents=True, exist_ok=True)
    pages = [(f"augmentation_seed_{seed}", f"数据增强消融 · 种子 {seed}",
              seed, POLICIES) for seed in (42, 43, 44)]
    pages.append(("model_comparisons_seed_42", "模型对比 · 种子 42", 42, ("R1", "R2", "S")))
    model_names = {"R1": "R1 ResNet-18 随机初始化",
                   "R2": "R2 ResNet-18 预训练微调", "S": "S CNN＋SE"}
    for filename, title, seed, groups in pages:
        figure, axes = plt.subplots(len(groups), 2, figsize=(9.2, 2.05*len(groups)+.65),
                                    sharex=True, sharey="col", layout="constrained")
        figure.suptitle(title, fontsize=15, fontweight="semibold")
        for group, row in zip(groups, axes):
            directory = run_path("formal", group, seed)
            history = rows(directory / "history.csv")
            result = read_json(directory / "validation.json")
            epochs = [int(record["epoch"]) for record in history]
            if epochs != list(range(1, 81)) or result["epochs_completed"] != 80:
                raise ValueError(f"Expected 80 completed epochs in {directory}")
            best = int(result["best_epoch"])
            name = NAMES[group] if group in POLICIES else model_names[group]
            row[0].set_title(name, loc="left", fontsize=10)
            for axis, metric, scale, label, limits in zip(
                row, ("accuracy", "loss"), (100, 1), ("准确率（%）", "交叉熵损失"),
                ((35, 101), (0, 1.7)),
            ):
                for split, color, line, legend in (
                    ("train", "#555b68", "--", "训练集"), ("val", "#14747d", "-", "验证集"),
                ):
                    axis.plot(epochs, [scale*float(record[f"{split}_{metric}"]) for record in history],
                              color=color, linestyle=line, linewidth=1.2, label=legend)
                axis.axvline(best, color="#a84805", linewidth=.8, linestyle=":", label="最佳验证轮次")
                axis.set(xlim=(1, 80), ylim=limits, ylabel=label)
                axis.grid(axis="y", alpha=.18)
        for axis in axes[-1]:
            axis.set_xlabel("训练轮次")
        handles, labels = axes[0, 0].get_legend_handles_labels()
        figure.legend(handles, labels, loc="outside lower center", ncols=3, frameon=False)
        save(figure, output / filename)
    with (output / "figure_manifest.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(("figure", "seed", "groups", "source", "formats"))
        writer.writerows((filename, seed, " ".join(groups), "history.csv and validation.json", "PNG")
                         for filename, _, seed, groups in pages)
    print(f"Wrote {len(pages)} training curve sheets in {output}")


def main():
    global plt, np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    configure(plt)
    if sys.argv[1:] == ["--training-curves"]:
        training_curve_atlas()
        return
    OUTPUT.mkdir(parents=True, exist_ok=True)
    summary = {r["experiment"]: r for r in rows(SOURCE/"summary.csv") if int(r["seed"]) == SEED}
    policy = read_json(RUNS/"phase1_selection.json")["policy"]
    destinations = [OUTPUT/name for name, _ in FIGURES]
    robustness(destinations[0])
    model_deltas(destinations[1], summary, policy)
    corrected, new_errors = class_changes(destinations[2], destinations[6], policy)
    perturbation_examples(destinations[3])
    pretraining(destinations[4])
    accuracy_and_cost(destinations[5], summary, policy)
    with (OUTPUT/"figure_manifest.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(("figure", "source", "formats", "script"))
        writer.writerows((name, source, "PNG", Path(__file__).name) for name, source in FIGURES)
    print(f"Wrote {len(FIGURES)} figures. SE corrected {corrected} and introduced {new_errors} errors.")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--sample-arrays":
        perturbation_arrays(Path(sys.argv[2]))
    else:
        main()
