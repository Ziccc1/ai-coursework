"""Configuration, run locations and validation-only policy selection."""

import argparse
import json
import os
from pathlib import Path
from statistics import mean


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "config" / "experiments.json"
DATA = Path(os.environ.get("CIFAR10_DATA_DIR", ROOT / "data")).expanduser().resolve()
RUNS = Path(os.environ.get("CIFAR10_RUNS_DIR", ROOT / "runs")).expanduser().resolve()
CONDITIONS = ("clean", "dark_light", "dark_heavy", "occ_light", "occ_heavy")
POLICIES = ("B", "C", "D", "E")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def run_path(profile, experiment, seed, root=RUNS):
    base = root if profile == "formal" else root / profile
    return base / experiment / f"seed_{seed}"


def shared_protocol(config):
    protocol = {key: config[key] for key in ("split_seed", "training", "normalization", "evaluation")}
    protocol["augmentation"] = {key: value for key, value in config["augmentation"].items()
                                if key not in ("brightness", "occlusion")}
    return protocol


def configuration(experiment, seed, profile, selection=None, batch_size=None):
    config = read_json(CONFIG_PATH)
    spec = config.pop("experiments")[experiment]
    policies = config.pop("policies")
    policy = spec["policy"]
    chosen = None
    if profile == "benchmark":
        if experiment not in ("B", "R1"):
            raise ValueError("Benchmark is limited to B and R1 with policy B.")
        policy = "B"
    if policy == "selected":
        if selection is None:
            raise ValueError("Pass --selection from the four completed phase-one runs.")
        chosen = read_json(selection)
        if chosen["profile"] != profile or seed not in chosen["seeds"]:
            raise ValueError("The policy selection must match the run profile and seed.")
        policy = chosen["policy"]
    config.update(spec, policy=policy, experiment=experiment, seed=seed, profile=profile)
    config["augmentation"].update(policies[policy])
    training = config["training"]
    if profile == "smoke":
        training.update(epochs=2, warmup_epochs=0, batch_size=32, train_per_class=32, val_per_class=16)
    if batch_size is not None:
        training["batch_size"] = batch_size
    if chosen is not None:
        if shared_protocol(config) != chosen["protocol"] or config["augmentation"] != chosen["augmentation"]:
            raise ValueError("Second-stage settings must match the policy selection protocol.")
    if training["batch_size"] < 2 or seed < 0:
        raise ValueError("Use a nonnegative seed and a batch size of at least 2.")
    return config


def select_policy(root, profile, seeds):
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Provide distinct seeds shared by all four policies.")
    scores = {}
    protocols = []
    augmentations = {}
    for policy in POLICIES:
        scores[policy] = []
        for seed in seeds:
            run = run_path(profile, policy, seed, root)
            config = read_json(run / "config.json")
            result = read_json(run / "validation.json")
            if result["epochs_completed"] != config["training"]["epochs"]:
                raise ValueError(f"Incomplete run: {run}")
            protocols.append(shared_protocol(config))
            if policy in augmentations and config["augmentation"] != augmentations[policy]:
                raise ValueError(f"Policy {policy} changed across seeds.")
            augmentations[policy] = config["augmentation"]
            scores[policy].append(result["best_val_accuracy"])
    if any(protocol != protocols[0] for protocol in protocols[1:]):
        raise ValueError("All four policies must use the same data split and training protocol.")
    averages = {policy: mean(values) for policy, values in scores.items()}
    policy = max(POLICIES, key=averages.__getitem__)
    result = {
        "profile": profile,
        "policy": policy,
        "seeds": seeds,
        "best_val_accuracy_by_seed": scores,
        "mean_best_val_accuracy": averages,
        "protocol": protocols[0],
        "augmentation": augmentations[policy],
    }
    base = root if profile == "formal" else root / profile
    destination = base / "phase1_selection.json"
    write_json(destination, result)
    print(f"Selected {policy}: {destination}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("select-policy",))
    parser.add_argument("--runs", type=Path, default=RUNS)
    parser.add_argument("--profile", choices=("formal", "smoke"), default="formal")
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    args = parser.parse_args()
    select_policy(args.runs, args.profile, args.seeds)
