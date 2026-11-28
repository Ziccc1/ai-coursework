"""Evaluate a saved model on clean and paired perturbed CIFAR-10 images."""

import argparse
import csv
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from cifar10.data import ImageView, evaluation_view
from cifar10.config import CONDITIONS, read_json, write_json
from cifar10.models import build_model


def load_trained_model(run, device, split):
    config = read_json(run / "config.json")
    result = read_json(run / "validation.json")
    if split == "test" and (config["profile"] != "formal" or
                            result["epochs_completed"] != config["training"]["epochs"]):
        raise ValueError("Official test evaluation requires a completed formal run.")
    model = build_model(config, initialize=False)
    checkpoint = torch.load(run / "best.pt", map_location="cpu", weights_only=True)
    if checkpoint["epoch"] != result["best_epoch"]:
        raise ValueError("Checkpoint and validation summary differ. Resume the run to repair its outputs.")
    model.load_state_dict(checkpoint["model"])
    return config, model.to(device).eval(), checkpoint["epoch"]


@torch.inference_mode()
def predict(model, view, batch_size, device, writer):
    loader = DataLoader(view, batch_size=batch_size, pin_memory=device.type == "cuda")
    matrix = torch.zeros((10, 10), dtype=torch.long)
    for images, labels, indices in loader:
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            logits = model(images.to(device, non_blocking=True))
        confidence, predictions = logits.float().softmax(1).max(1)
        predictions = predictions.cpu()
        matrix += torch.bincount(labels * 10 + predictions, minlength=100).reshape(10, 10)
        writer.writerows(zip([view.condition] * len(indices), indices.tolist(), labels.tolist(),
                             predictions.tolist(), confidence.cpu().tolist()))
    correct, support = matrix.diag(), matrix.sum(1)
    return {
        "count": len(view),
        "accuracy": correct.sum().item() / len(view),
        "per_class_accuracy": [(hit / count if count else None) for hit, count in zip(correct.tolist(), support.tolist())],
        "confusion_matrix": matrix.tolist(),
    }


def evaluate(args):
    device = torch.device(args.device)
    config, model, epoch = load_trained_model(args.run, device, args.split)
    source = evaluation_view(config, args.split, "clean")
    output = args.run / "evaluation" / args.split
    output.mkdir(parents=True, exist_ok=True)
    metrics = {}
    temporary = output / "predictions.tmp"
    with temporary.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("condition", "sample_index", "label", "prediction", "confidence"))
        for condition in dict.fromkeys(args.conditions):
            view = ImageView(source.source, source.indices, config, condition=condition)
            metrics[condition] = predict(model, view, config["training"]["batch_size"], device, writer)
            print(f"{condition}: {metrics[condition]['accuracy']:.2%}")
    temporary.replace(output / "predictions.csv")
    if "clean" in metrics:
        for result in metrics.values():
            result["drop_pp"] = 100 * (metrics["clean"]["accuracy"] - result["accuracy"])
    write_json(output / "metrics.json", {
        "split": args.split, "epoch": epoch, "classes": source.source.classes, "conditions": metrics,
    })
    print(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--split", choices=("validation", "test"), required=True)
    parser.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=["clean"])
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    evaluate(parser.parse_args())
