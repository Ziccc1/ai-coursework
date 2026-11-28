"""Run matched loss comparisons and summarize validation and test metrics."""

import json
import subprocess
import sys
from statistics import mean, stdev

from cifar10.config import ROOT, RUNS, read_json, write_json


OUTPUT = RUNS / "supplementary" / "loss_ablation"
BASELINE = RUNS / "R2" / "seed_42"
LOSSES = ("cross_entropy", "label_smoothing", "focal")


def train(loss, seed):
    if (loss, seed) == ("cross_entropy", 42):
        return BASELINE
    run = OUTPUT / loss / f"seed_{seed}"
    run.mkdir(parents=True, exist_ok=True)
    config = dict(read_json(BASELINE / "config.json"), loss=loss, seed=seed)
    path = run / "config.json"
    if path.exists() and read_json(path) != config:
        raise ValueError(f"Unexpected config: {path}")
    if not path.exists():
        write_json(path, config)
    result = run / "validation.json"
    if not result.exists() or read_json(result)["epochs_completed"] != config["training"]["epochs"]:
        with (run / "train.log").open("ab") as log:
            subprocess.run([sys.executable, "-u", "-m", "cifar10.train", "--resume", str(run)], cwd=ROOT,
                           stdout=log, stderr=subprocess.STDOUT, check=True)
    return run


def score(run, split):
    from cifar10.evaluate import load_trained_model
    from cifar10.data import evaluation_view
    import torch
    from torch.utils.data import DataLoader

    device = torch.device("cuda")
    config, model, epoch = load_trained_model(run, device, split)
    dataset = evaluation_view(config, split, "clean")
    logits, targets = [], []
    with torch.inference_mode():
        for images, labels, _ in DataLoader(dataset, batch_size=128):
            with torch.autocast("cuda"):
                logits.append(model(images.to(device)).float().cpu())
            targets.append(labels)
    logits, targets = torch.cat(logits), torch.cat(targets)
    confidence, predicted = logits.softmax(1).max(1)
    correct = predicted.eq(targets)
    bins = (confidence * 15).long().clamp(max=14)
    residual = torch.bincount(bins, weights=correct.float()-confidence, minlength=15)
    matrix = torch.bincount(targets*10+predicted, minlength=100).reshape(10, 10)
    return dict(epoch=epoch, accuracy=correct.sum().item()/len(targets),
                nll=torch.nn.functional.cross_entropy(logits, targets).item(),
                ece=residual.abs().sum().item()/len(targets), classes=dataset.source.classes,
                per_class_accuracy=(matrix.diag()/matrix.sum(1)).tolist())


def main():
    import msvcrt

    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / "run.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        path = OUTPUT / "comparison.json"
        results = read_json(path) if path.exists() else {"validation": {}, "test": {}}

        def run_and_score(loss, seed, split):
            key = f"{loss}/{seed}"
            if key not in results[split]:
                print(f"{split}: {key}", flush=True)
                results[split][key] = score(train(loss, seed), split)
                write_json(path, results)

        for loss in LOSSES:
            run_and_score(loss, 42, "validation")
        val = results["validation"]
        candidate = max(LOSSES[1:], key=lambda loss: val[f"{loss}/42"]["accuracy"])
        delta = val[f"{candidate}/42"]["accuracy"] - val["cross_entropy/42"]["accuracy"]
        # Screening only: 0.30 percentage points corresponds to 15 validation images.
        if delta >= 0.003 - 1e-12:
            for seed in (43, 44):
                for loss in (LOSSES[0], candidate):
                    run_and_score(loss, seed, "validation")
            paired = [100*(val[f"{candidate}/{seed}"]["accuracy"] - val[f"cross_entropy/{seed}"]["accuracy"])
                      for seed in (42, 43, 44)]
            results["replication"] = dict(candidate=candidate, paired_gain_pp=paired,
                                          mean_gain_pp=mean(paired), sample_sd_pp=stdev(paired))
            if min(paired[1:]) > 0 and mean(paired) >= 0.30 - 1e-10:
                for seed in (42, 43, 44):
                    for loss in (LOSSES[0], candidate):
                        run_and_score(loss, seed, "test")
        results["complete"] = True
        write_json(path, results)
        subprocess.run([sys.executable, "-m", "workflows.summarize_loss_ablation"], cwd=ROOT, check=True)
        print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
