"""Export report images and model responses for the chapter-four plotter."""

import sys
from pathlib import Path

from cifar10.config import RUNS


ERROR_DIRECTIONS = ((3, 5), (5, 3), (9, 1))
PERSISTENT_IDS = ((7099, 3354), (3574, 3202), (3450, 3789))
CORRECTED_IDS = ((7367, 3231), (7265, 2988), (3501, 2355))
CAM_IDS = (478, 158, 52)
STEM_IDS = (3574, 7265)


def export_samples(path):
    import numpy as np
    import torch

    from cifar10.data import evaluation_view
    from cifar10.evaluate import load_trained_model
    from visualization.gradcam import explain

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    configurations_and_models = {
        group: load_trained_model(RUNS / group / "seed_42", device, "test")
        for group in ("E", "S", "R2")
    }
    if any(config["policy"] != "E" for config, _, _ in configurations_and_models.values()):
        raise ValueError("The report's fixed samples require the E-policy reference runs.")
    view = evaluation_view(configurations_and_models["E"][0], "test", "clean")
    error_ids = [i for direction in PERSISTENT_IDS + CORRECTED_IDS for i in direction]
    ids = sorted(set(error_ids + list(CAM_IDS) + list(STEM_IDS)))
    arrays = {f"image_{i}": np.asarray(view.source[i][0]) for i in ids}
    arrays["labels"] = np.asarray(view.source.targets)
    for sample_id in CAM_IDS:
        image, label, _ = view[sample_id]
        tensor = image.unsqueeze(0).to(device)
        for group in ("E", "S"):
            _, model, _ = configurations_and_models[group]
            prediction, cam = explain(model, tensor, label)
            arrays[f"cam_{group}_{sample_id}"] = cam.numpy()
            arrays[f"prediction_{group}_{sample_id}"] = prediction

    _, model, _ = configurations_and_models["R2"]
    batch = torch.stack([view[i][0] for i in STEM_IDS]).to(device)
    with torch.inference_mode():
        features = model.relu(model.bn1(model.conv1(batch)))
        scores = features.flatten(2).var(dim=2, unbiased=False).mean(dim=0)
        channels = scores.topk(4).indices
        arrays["stem_predictions"] = model(batch).argmax(dim=1).cpu().numpy()
    arrays["stem_channels"] = channels.cpu().numpy()
    arrays["stem_features"] = features[:, channels].cpu().numpy()
    np.savez_compressed(path, **arrays)


if __name__ == "__main__":
    export_samples(Path(sys.argv[1]))
