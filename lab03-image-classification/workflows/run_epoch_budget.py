"""Run the isolated R1 120-epoch supplement and compare validation results."""

import csv
import subprocess
import sys
from statistics import mean

from cifar10.config import ROOT, RUNS, read_json, write_json


BASELINE = RUNS / "R1" / "seed_42"
SUPPLEMENT = RUNS / "supplementary" / "R1_120_epochs" / "seed_42"


def validation_metrics(run, expected_epochs):
    result = read_json(run / "validation.json")
    with (run / "history.csv").open(newline="", encoding="utf-8") as file:
        history = list(csv.DictReader(file))
    if result["epochs_completed"] != expected_epochs or len(history) != expected_epochs:
        raise ValueError(f"Expected {expected_epochs} complete epochs in {run}")
    return {
        "epochs": expected_epochs,
        "best_epoch": result["best_epoch"],
        "best_accuracy": result["best_val_accuracy"],
        "last_accuracy": float(history[-1]["val_accuracy"]),
        "last_ten_mean_accuracy": mean(float(row["val_accuracy"]) for row in history[-10:]),
        "last_ten_mean_loss": mean(float(row["val_loss"]) for row in history[-10:]),
        "training_seconds": result["training_seconds"],
    }


def main():
    import msvcrt

    baseline = validation_metrics(BASELINE, 80)
    config = read_json(BASELINE / "config.json")
    if config["model"] != "resnet18" or config["pretrained"] or config["seed"] != 42:
        raise ValueError("The supplement requires the random-initialization R1 baseline.")
    config["training"]["epochs"] = 120
    SUPPLEMENT.mkdir(parents=True, exist_ok=True)
    with (SUPPLEMENT / "run.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        config_file = SUPPLEMENT / "config.json"
        if not config_file.exists():
            write_json(config_file, config)
        elif read_json(config_file) != config:
            raise ValueError("The existing supplement has a different configuration.")
        with (SUPPLEMENT / "training.log").open("ab") as log:
            subprocess.run([sys.executable, "-u", "-m", "cifar10.train", "--resume", str(SUPPLEMENT)],
                           cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
        extended = validation_metrics(SUPPLEMENT, 120)
        comparison = {
            "seed": config["seed"], "augmentation": config["policy"],
            "baseline_80": baseline, "supplement_120": extended,
            "best_accuracy_difference_pp": 100*(extended["best_accuracy"]-baseline["best_accuracy"]),
        }
        write_json(SUPPLEMENT / "comparison.json", comparison)
        print(f"Validation comparison saved to {SUPPLEMENT / 'comparison.json'}", flush=True)


if __name__ == "__main__":
    main()
