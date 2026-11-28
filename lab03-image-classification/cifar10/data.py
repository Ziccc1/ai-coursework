"""CIFAR-10 loading, fixed stratified splits and paired image perturbations."""

import argparse
from collections import Counter

import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import transforms as T
from torchvision.datasets import CIFAR10
from torchvision.transforms import functional as F

from cifar10.config import CONDITIONS, CONFIG_PATH, DATA, read_json, write_json


def split_indices(targets, seed):
    labels = np.asarray(targets)
    rng = np.random.default_rng(seed)
    train, validation = [], []
    for label in range(10):
        indices = rng.permutation(np.flatnonzero(labels == label))
        if len(indices) != 5000:
            raise ValueError(f"Expected 5,000 training images for class {label}.")
        validation.extend(indices[:500].tolist())
        train.extend(indices[500:].tolist())
    return {"seed": seed, "train": train, "validation": validation}


def checked_split(dataset, seed):
    path = DATA / f"split_seed_{seed}.json"
    if path.exists():
        split = read_json(path)
    else:
        split = split_indices(dataset.targets, seed)
        write_json(path, split)
    train, validation = split["train"], split["validation"]
    if split["seed"] != seed or sorted(train + validation) != list(range(len(dataset))):
        raise ValueError("Split must contain every index exactly once with the configured seed.")
    for indices, expected in ((train, 4500), (validation, 500)):
        if Counter(dataset.targets[index] for index in indices) != dict.fromkeys(range(10), expected):
            raise ValueError("The saved split does not match the required per-class counts.")
    return split


def training_transform(config):
    aug = config["augmentation"]
    operations = [T.RandomCrop(32, padding=aug["padding"]), T.RandomHorizontalFlip(aug["flip_probability"])]
    if aug["brightness"]:
        operations.append(T.RandomApply([T.ColorJitter(brightness=tuple(aug["brightness_factors"]))],
                                        p=aug["brightness_probability"]))
    operations.extend([T.ToTensor(), T.Normalize(**config["normalization"])])
    if aug["occlusion"]:
        # Zero after normalization corresponds to the configured RGB means.
        operations.append(T.RandomErasing(p=aug["erase_probability"], scale=tuple(aug["erase_area"]),
                                          ratio=tuple(aug["erase_ratio"]), value=0))
    return T.Compose(operations)


def perturb(image, index, condition, settings, mean):
    if condition in settings["dark_factors"]:
        return F.adjust_brightness(image, settings["dark_factors"][condition])
    if condition in settings["occlusion_sizes"]:
        size = settings["occlusion_sizes"][condition]
        rng = np.random.default_rng([settings["occlusion_seed"], index])
        center_y, center_x = rng.integers(0, 32, size=2)
        y = int(np.clip(center_y - size // 2, 0, 32 - size))
        x = int(np.clip(center_x - size // 2, 0, 32 - size))
        return F.erase(image, y, x, size, size, torch.tensor(mean).view(3, 1, 1))
    return image


class ImageView(Dataset):
    def __init__(self, source, indices, config, training=False, condition="clean"):
        self.source = source
        self.indices = indices
        self.config = config
        self.training = training
        self.condition = condition
        self.transform = training_transform(config) if training else T.Normalize(**config["normalization"])

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, position):
        index = self.indices[position]
        image, label = self.source[index]
        if self.training:
            tensor = self.transform(image)
        else:
            image = F.to_tensor(image)
            image = perturb(image, index, self.condition, self.config["evaluation"],
                            self.config["normalization"]["mean"])
            tensor = self.transform(image)
        return tensor, label, index


def limited_indices(indices, targets, per_class):
    if per_class is None:
        return indices
    seen = Counter()
    chosen = []
    for index in indices:
        label = targets[index]
        if seen[label] < per_class:
            seen[label] += 1
            chosen.append(index)
    return chosen


def train_views(config):
    source = CIFAR10(DATA, train=True)
    split = checked_split(source, config["split_seed"])
    options = config["training"]
    train = limited_indices(split["train"], source.targets, options.get("train_per_class"))
    val = limited_indices(split["validation"], source.targets, options.get("val_per_class"))
    return ImageView(source, train, config, training=True), ImageView(source, val, config)


def evaluation_view(config, split, condition):
    if condition not in CONDITIONS:
        raise ValueError(f"Unknown condition: {condition}")
    source = CIFAR10(DATA, train=split == "validation")
    if split == "validation":
        indices = checked_split(source, config["split_seed"])["validation"]
        indices = limited_indices(indices, source.targets, config["training"].get("val_per_class"))
    else:
        indices = list(range(len(source)))
    return ImageView(source, indices, config, condition=condition)


def prepare():
    training = CIFAR10(DATA, train=True, download=True)
    testing = CIFAR10(DATA, train=False)
    seed = read_json(CONFIG_PATH)["split_seed"]
    split = checked_split(training, seed)
    if len(testing) != 10000 or Counter(testing.targets) != dict.fromkeys(range(10), 1000):
        raise ValueError("Unexpected official test dataset size or distribution.")
    print(f"train={len(split['train'])} validation={len(split['validation'])} test={len(testing)}")
    print(f"Verified split: {DATA / f'split_seed_{seed}.json'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare",))
    parser.parse_args()
    prepare()
