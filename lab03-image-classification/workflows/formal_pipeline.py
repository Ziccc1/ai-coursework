"""Run the agreed formal experiment suite and resume any interrupted stage."""

import csv
import os
import subprocess
import sys
from collections import Counter
from datetime import datetime

from cifar10.config import CONDITIONS, POLICIES, ROOT, RUNS, configuration, read_json, run_path, select_policy, write_json


SEEDS = (42, 43, 44)
MODEL_SEED = 42
PHASE_ONE = [(group, seed) for seed in SEEDS for group in POLICIES]
PHASE_TWO = [(group, MODEL_SEED) for group in ("R1", "R2", "S")]
SELECTION = RUNS / "phase1_selection.json"
STATUS = RUNS / "formal_status.json"


def status(phase, step, **details):
    write_json(STATUS, {
        "phase": phase, "step": step, "pid": os.getpid(),
        "updated": datetime.now().astimezone().isoformat(timespec="seconds"), **details,
    })
    print(f"{phase}: {step}", flush=True)


def run_module(module, *args):
    subprocess.run([sys.executable, "-u", "-m", module, *map(str, args)], cwd=ROOT, check=True)


def train(group, seed, selection=None):
    run = run_path("formal", group, seed)
    expected = configuration(group, seed, "formal", selection)
    if run.exists():
        if read_json(run / "config.json") != expected:
            raise ValueError(f"Existing configuration differs: {run}")
        summary = run / "validation.json"
        if summary.exists() and read_json(summary)["epochs_completed"] == expected["training"]["epochs"]:
            print(f"Already complete: {group}, seed {seed}", flush=True)
            return
        run_module("cifar10.train", "--resume", run)
    else:
        options = ["--selection", selection] if selection else []
        run_module("cifar10.train", "--experiment", group, "--seed", seed, *options)


def predictions(run):
    path = run / "evaluation" / "test" / "predictions.csv"
    with path.open(newline="", encoding="utf-8") as file:
        return {int(row["sample_index"]): (int(row["label"]), int(row["prediction"]))
                for row in csv.DictReader(file) if row["condition"] == "clean"}


def gradcam(policy, output):
    baseline, attention = [run_path("formal", group, MODEL_SEED) for group in (policy, "S")]
    before, after = predictions(baseline), predictions(attention)
    if before.keys() != after.keys():
        raise ValueError("Grad-CAM comparisons require identical sample IDs.")
    errors = Counter((label, pred) for label, pred in before.values() if label != pred)
    cases = {"corrected": [], "persistent": [], "new_error": []}
    for index, (label, pred) in before.items():
        new_label, new_pred = after[index]
        if label != new_label:
            raise ValueError("Different labels for the same test sample.")
        if pred != label:
            cases["corrected" if new_pred == label else "persistent"].append(index)
        elif new_pred != label:
            cases["new_error"].append(index)
    selected = {key: sorted(ids, key=lambda index: (-errors[before[index]], index))[:2]
                for key, ids in cases.items()}
    ids = [index for bucket in selected.values() for index in bucket]
    if ids:
        write_json(output / "gradcam_samples.json", selected)
        run_module("visualization.gradcam", "--baseline", baseline, "--attention", attention,
                   "--split", "test", "--ids", *ids, "--output", output / "gradcam.png")


def main():
    RUNS.mkdir(parents=True, exist_ok=True)
    for index, (group, seed) in enumerate(PHASE_ONE, 1):
        status("training", f"{group} seed {seed}", run=index, total=15)
        train(group, seed)
    status("selection", "Selecting P* from validation only")
    select_policy(RUNS, "formal", list(SEEDS))
    policy = read_json(SELECTION)["policy"]
    for index, (group, seed) in enumerate(PHASE_TWO, 13):
        status("training", f"{group} seed {seed}", run=index, total=15, policy=policy)
        train(group, seed, SELECTION)
    for index, (group, seed) in enumerate(PHASE_ONE + PHASE_TWO, 1):
        status("evaluation", f"{group} seed {seed}", run=index, total=15, policy=policy)
        run = run_path("formal", group, seed)
        conditions = CONDITIONS if group in POLICIES else ("clean",)
        run_module("cifar10.evaluate", "--run", run, "--split", "test", "--conditions", *conditions)
    output = RUNS / "figures_test"
    status("figures", "Building tables, curves, confusion matrices and Grad-CAM", policy=policy)
    run_module("visualization.plot_results", "--split", "test")
    gradcam(policy, output)
    status("complete", "Formal training, evaluation and figure generation finished", policy=policy)


if __name__ == "__main__":
    # A lock held for the process lifetime prevents two suites sharing the same run directories.
    import msvcrt

    RUNS.mkdir(parents=True, exist_ok=True)
    with (RUNS / "formal.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        try:
            main()
        except BaseException as error:
            previous = read_json(STATUS) if STATUS.exists() else {}
            status("failed", previous.get("step", "startup"), error=str(error))
            raise
