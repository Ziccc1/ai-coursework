"""Draw Grad-CAM comparisons for identical samples and target classes."""

import argparse
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont
from torch.nn import functional as F

from cifar10.data import evaluation_view
from cifar10.evaluate import load_trained_model
from cifar10.config import CONDITIONS
from visualization.figure_style import CLASSES_ZH, chinese_font


def explain(model, image, target):
    activations = []
    layer = model.stages[-1]
    handle = layer.register_forward_hook(lambda _module, _inputs, output: activations.append(output))
    try:
        logits = model(image)
        feature = activations[0]
        gradient, = torch.autograd.grad(logits[0, target], feature)
        weights = gradient.mean(dim=(2, 3), keepdim=True)
        heatmap = (weights * feature).sum(dim=1, keepdim=True).relu()
        heatmap = F.interpolate(heatmap, size=image.shape[-2:], mode="bilinear", align_corners=False)
        heatmap = heatmap / heatmap.max().clamp_min(1e-12)
        return logits.argmax(1).item(), heatmap[0, 0].detach().cpu()
    finally:
        handle.remove()


def compare(args):
    device = torch.device(args.device)
    runs = [load_trained_model(run, device, args.split) for run in (args.baseline, args.attention)]
    baseline, attention = (run[0] for run in runs)
    if (baseline["model"], attention["model"]) != ("cnn", "cnn_se"):
        raise ValueError("Use a basic CNN and a CNN+SE.")
    matched = ("seed", "split_seed", "profile", "training", "normalization", "policy", "evaluation", "augmentation")
    if any(baseline[key] != attention[key] for key in matched):
        raise ValueError("Both runs must use the same seed, split, preprocessing and training settings.")
    view = evaluation_view(baseline, args.split, args.condition)
    positions = {index: position for position, index in enumerate(view.indices)}
    if any(index not in positions for index in args.ids):
        raise ValueError("At least one sample ID is outside this evaluation split.")
    classes = view.source.classes
    mean = torch.tensor(baseline["normalization"]["mean"]).view(3, 1, 1)
    std = torch.tensor(baseline["normalization"]["std"]).view(3, 1, 1)
    chinese = getattr(args, "chinese", False)
    size, gap, header, labels = 176, 18, 50, 50
    width = 3 * size + 4 * gap
    height = header + len(args.ids) * (size + gap + labels)
    figure = Image.new("RGB", (width, height), "#f8fafc")
    draw = ImageDraw.Draw(figure)
    title_font = ImageFont.load_default(size=19)
    label_font = ImageFont.load_default(size=15)
    if chinese:
        classes = [CLASSES_ZH[name] for name in classes]
        title_font = ImageFont.truetype(str(chinese_font()), 22)
        label_font = ImageFont.truetype(str(chinese_font()), 19)
        for column, heading in enumerate(("原图", "基础 CNN", "CNN＋SE")):
            x = gap + column * (size + gap) + size / 2
            draw.text((x, header / 2), heading, anchor="mm", fill="#182636", font=title_font)
    else:
        draw.text((gap, 14), f"Grad-CAM | {args.split} | {args.condition}",
                  fill="#182636", font=title_font)
    for row, sample_id in enumerate(args.ids):
        tensor, label, _ = view[positions[sample_id]]
        rgb = ((tensor * std + mean).clamp(0, 1) * 255).round().byte().permute(1, 2, 0)
        image = Image.fromarray(rgb.numpy()).resize((size, size), Image.Resampling.NEAREST)
        target = label if args.target is None else args.target
        y = header + row * (size + gap + labels)
        figure.paste(image, (gap, y))
        if chinese:
            caption = f"真实类别：{classes[label]}"
            if target != label:
                caption += f"\n目标类别：{classes[target]}"
        else:
            caption = f"ID {sample_id} | True: {classes[label]}\nTarget: {classes[target]}"
        draw.multiline_text((gap, y + size + 6), caption, fill="#182636", font=label_font, spacing=3)
        for column, (name, (_, model, _)) in enumerate(zip(("CNN", "CNN + SE"), runs), start=1):
            prediction, cam = explain(model, tensor.unsqueeze(0).to(device), target)
            shade = (255 * cam).round().byte()
            color = torch.stack((torch.full_like(shade, 255), shade, torch.zeros_like(shade)), dim=-1)
            heat = Image.fromarray(color.numpy()).resize((size, size), Image.Resampling.BILINEAR)
            mask = Image.fromarray((0.65 * shade).byte().numpy()).resize((size, size), Image.Resampling.BILINEAR)
            x = gap + column * (size + gap)
            figure.paste(Image.composite(heat, image, mask), (x, y))
            caption = (f"预测类别：{classes[prediction]}" if chinese
                       else f"{name}\nPred: {classes[prediction]}")
            draw.multiline_text((x, y + size + 6), caption,
                                fill="#182636", font=label_font, spacing=3)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.save(args.output, **({"dpi": (300, 300)} if chinese else {}))
    print(args.output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--attention", type=Path, required=True)
    parser.add_argument("--split", choices=("validation", "test"), required=True)
    parser.add_argument("--condition", choices=CONDITIONS, default="clean")
    parser.add_argument("--ids", type=int, nargs="+", required=True)
    parser.add_argument("--target", type=int, choices=range(10), help="Defaults to each image's true class.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--chinese", action="store_true")
    compare(parser.parse_args())
