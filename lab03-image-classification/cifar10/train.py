"""Train and validate one experiment; resume from the last completed epoch."""

import argparse
import csv
import math
import os
from datetime import datetime
from pathlib import Path
from time import perf_counter, sleep

import torch
from torch import nn
from torch.utils.data import DataLoader

from cifar10.data import train_views
from cifar10.config import DATA, RUNS, configuration, read_json, run_path, write_json
from cifar10.models import build_model


def atomic_save(value, path):
    temporary = path.with_suffix(".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def focal_loss(logits, labels):
    ce = nn.functional.cross_entropy(logits.float(), labels, reduction="none")
    return ((-torch.expm1(-ce)).square() * ce).mean()


def run_epoch(model, loader, device, loss_function, optimizer=None, scaler=None):
    training = optimizer is not None
    model.train(training)
    count = 0
    correct, total_loss = torch.zeros(2, device=device)
    with torch.set_grad_enabled(training):
        for images, labels, _ in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                logits = model(images)
                loss = loss_function(logits, labels)
            if training:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            count += labels.numel()
            correct += (logits.detach().argmax(1) == labels).sum()
            total_loss += loss.detach() * labels.numel()
    return total_loss.item() / count, correct.item() / count


def learning_rate(options, epoch):
    warmup = options["warmup_epochs"]
    peak = options["learning_rate"]
    if epoch <= warmup:
        return peak * epoch / warmup
    progress = (epoch - warmup - 1) / max(1, options["epochs"] - warmup - 1)
    return peak * (0.01 + 0.99 * (1 + math.cos(math.pi * progress)) / 2)


def export_state(run, state):
    history = state["history"]
    temporary = run / "history.tmp"
    with temporary.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    temporary.replace(run / "history.csv")
    write_json(run / "validation.json", {
        "epochs_completed": len(history),
        "best_epoch": state["best_epoch"],
        "best_val_accuracy": state["best_val_accuracy"],
        "parameters": state["parameters"],
        "training_seconds": sum(row["seconds"] for row in history),
        "peak_cuda_mib": max(row["peak_cuda_mib"] for row in history),
    })


def repair_best(run, state):
    # When a run stops after committing last.pt, the latest best can be reconstructed.
    if state["epoch"] == state["best_epoch"]:
        atomic_save({"model": state["model"], "epoch": state["epoch"]}, run / "best.pt")
    elif not (run / "best.pt").is_file():
        raise FileNotFoundError("The earlier best.pt checkpoint is missing.")


def wait_for_formal_resume(args):
    marker = args.runs / "formal_pause.json"
    if args.profile != "formal" or not marker.is_file():
        return
    step = f"{args.experiment} seed {args.seed}"
    if read_json(marker)["before"] != step:
        return
    status_path = args.runs / "formal_status.json"
    if not status_path.is_file():
        return
    status = read_json(status_path)
    if status["pid"] != os.getppid() or status["step"] != step:
        return
    for phase in ("paused", "training"):
        status.update(phase=phase, updated=datetime.now().astimezone().isoformat(timespec="seconds"))
        write_json(status_path, status)
        if phase == "paused":
            print(f"Paused before training {step}.", flush=True)
            while marker.is_file():
                sleep(2)


def train(args):
    wait_for_formal_resume(args)
    if args.resume:
        run = args.resume
        config = read_json(run / "config.json")
    else:
        config = configuration(args.experiment, args.seed, args.profile, args.selection, args.batch_size)
        run = run_path(args.profile, args.experiment, args.seed, args.runs)
        run.mkdir(parents=True, exist_ok=False)
        write_json(run / "config.json", config)

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Verify the environment or use --device cpu.")
    torch.hub.set_dir(str(DATA / "torch" / "hub"))
    torch.backends.cudnn.deterministic = True
    torch.manual_seed(config["seed"])
    options = config["training"]
    train_set, val_set = train_views(config)
    loader_options = dict(batch_size=options["batch_size"], num_workers=options["workers"],
                          pin_memory=device.type == "cuda")
    generator = torch.Generator()
    train_loader = DataLoader(train_set, shuffle=True, generator=generator, **loader_options)
    val_loader = DataLoader(val_set, **loader_options)
    checkpoint_exists = (run / "last.pt").exists()
    model = build_model(config, initialize=not checkpoint_exists).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=options["learning_rate"],
                                  weight_decay=options["weight_decay"])
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")
    loss_function = nn.CrossEntropyLoss()
    # Validation uses standard cross-entropy for every training objective.
    training_loss = {
        "cross_entropy": loss_function,
        "label_smoothing": nn.CrossEntropyLoss(label_smoothing=0.1),
        "focal": focal_loss,
    }[config.get("loss", "cross_entropy")]
    start, history, best_accuracy, best_epoch = 1, [], -1.0, 0
    if checkpoint_exists:
        state = torch.load(run / "last.pt", map_location=device, weights_only=True)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        if state["scaler"]:
            scaler.load_state_dict(state["scaler"])
        start, history = state["epoch"] + 1, state["history"]
        best_accuracy, best_epoch = state["best_val_accuracy"], state["best_epoch"]
        repair_best(run, state)
        export_state(run, state)
    stop = min(options["epochs"], args.stop_after) if args.stop_after else options["epochs"]
    print(f"{run} | device={device} | train={len(train_set)} | validation={len(val_set)}", flush=True)
    for epoch in range(start, stop + 1):
        # Derive randomness from the absolute epoch so resume keeps the same schedule.
        torch.manual_seed(config["seed"] + epoch)
        generator.manual_seed(config["seed"] + epoch)
        lr = learning_rate(options, epoch)
        for group in optimizer.param_groups:
            group["lr"] = lr
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        tick = perf_counter()
        train_loss, train_acc = run_epoch(model, train_loader, device, training_loss, optimizer, scaler)
        val_loss, val_acc = run_epoch(model, val_loader, device, loss_function)
        seconds = perf_counter() - tick
        peak = torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else 0
        history.append(dict(epoch=epoch, train_loss=train_loss, train_accuracy=train_acc,
                            val_loss=val_loss, val_accuracy=val_acc, lr=lr, seconds=seconds, peak_cuda_mib=peak))
        if val_acc > best_accuracy:
            best_accuracy, best_epoch = val_acc, epoch
        state = dict(epoch=epoch, history=history, model=model.state_dict(), optimizer=optimizer.state_dict(),
                     scaler=scaler.state_dict(), best_epoch=best_epoch, best_val_accuracy=best_accuracy,
                     parameters=sum(parameter.numel() for parameter in model.parameters()))
        atomic_save(state, run / "last.pt")
        if best_epoch == epoch:
            repair_best(run, state)
        export_state(run, state)
        print(f"epoch={epoch} train={train_acc:.2%} val={val_acc:.2%} "
              f"time={seconds:.2f}s peak={peak:.0f}MiB", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--experiment", choices=("B", "C", "D", "E", "R1", "R2", "S"))
    source.add_argument("--resume", type=Path)
    parser.add_argument("--profile", choices=("formal", "smoke", "benchmark"), default="formal")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--runs", type=Path, default=RUNS)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--stop-after", type=int, help="Stop after this absolute epoch and keep a resumable run.")
    args = parser.parse_args()
    if args.stop_after is not None and args.stop_after < 1:
        parser.error("--stop-after must be positive")
    train(args)
