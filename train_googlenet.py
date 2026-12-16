
import argparse
import csv
import json
import random
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from data_module import create_dataloaders, load_classes
from googlenet_model import (
    build_googlenet,
    configure_stage1,
    configure_stage2,
    set_frozen_batchnorm_eval,
)


# ============================================================
# 1. GENERAL CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent

DATA_DIR = PROJECT_DIR / "Data"
CLASSES_FILE = PROJECT_DIR / "classes.json"
CSV_FILE = PROJECT_DIR / "split_full.csv"
OUTPUT_DIR = PROJECT_DIR / "googlenet_results_full_dataset"

CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"
PLOTS_DIR = OUTPUT_DIR / "plots"

NUM_CLASSES = 104
IMAGE_SIZE = 224
BATCH_SIZE = 16
EPOCHS = 20
SEED = 42
NUM_WORKERS = 0

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

WEIGHT_DECAY = 1e-4
SGD_MOMENTUM = 0.9


# ============================================================
# 2. EXPERIMENT CONFIGURATIONS
# ============================================================

STAGE1_EXPERIMENTS = [
    {"optimizer": "AdamW", "head_lr": 1e-3},
    {"optimizer": "AdamW", "head_lr": 3e-4},
    {"optimizer": "SGD", "head_lr": 1e-2},
    {"optimizer": "SGD", "head_lr": 1e-3},
]

STAGE2_EXPERIMENTS = [
    {"optimizer": "AdamW", "head_lr": 1e-4},
    {"optimizer": "AdamW", "head_lr": 3e-5},
    {"optimizer": "SGD", "head_lr": 1e-3},
    {"optimizer": "SGD", "head_lr": 3e-4},
]

# Stage 2 backbone LR = 0.1 * head LR


# ============================================================
# 3. REPRODUCIBILITY
# ============================================================

def set_seed(seed=SEED):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# 4. OPTIMIZER
# ============================================================

def create_optimizer(model, stage, config):

    optimizer_name = config["optimizer"]
    head_lr = config["head_lr"]

    if stage == 1:

        parameters = [
            p for p in model.parameters()
            if p.requires_grad
        ]

        parameter_groups = [
            {"params": parameters, "lr": head_lr}
        ]

    else:

        backbone_parameters = []
        head_parameters = []

        for name, parameter in model.named_parameters():

            if not parameter.requires_grad:
                continue

            if name.startswith("fc."):
                head_parameters.append(parameter)
            else:
                backbone_parameters.append(parameter)

        parameter_groups = [
            {
                "params": backbone_parameters,
                "lr": head_lr * 0.1
            },
            {
                "params": head_parameters,
                "lr": head_lr
            }
        ]

    if optimizer_name == "AdamW":

        return torch.optim.AdamW(
            parameter_groups,
            weight_decay=WEIGHT_DECAY
        )

    if optimizer_name == "SGD":

        return torch.optim.SGD(
            parameter_groups,
            momentum=SGD_MOMENTUM,
            weight_decay=WEIGHT_DECAY
        )

    raise ValueError(f"Unknown optimizer: {optimizer_name}")


# ============================================================
# 5. TRAINING AND VALIDATION
# ============================================================

def run_epoch(model, loader, criterion, training, optimizer=None):

    if training:
        model.train()

        # Keep frozen BatchNorm layers in evaluation mode.
        set_frozen_batchnorm_eval(model)

    else:
        model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    context = torch.enable_grad() if training else torch.no_grad()

    with context:

        for images, labels in loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            if training:
                if optimizer is None:
                    raise ValueError("Optimizer must be provided during training.")

                optimizer.zero_grad(set_to_none=True)

            outputs = model(images)
            loss = criterion(outputs, labels)

            if training:
                loss.backward()
                optimizer.step()

            batch_size = labels.size(0)

            total_loss += loss.item() * batch_size

            predictions = outputs.argmax(dim=1)

            correct += (predictions == labels).sum().item()
            total += batch_size

    average_loss = total_loss / total
    accuracy = correct / total

    return average_loss, accuracy


# ============================================================
# 6. CSV LOGGING
# ============================================================

CSV_LOG = OUTPUT_DIR / "experiments.csv"

CSV_COLUMNS = [
    "stage",
    "run",
    "optimizer",
    "head_lr",
    "backbone_lr",
    "epoch",
    "train_loss",
    "train_accuracy",
    "val_loss",
    "val_accuracy",
    "epoch_seconds",
    "total_seconds",
    "best_val_accuracy",
]


def log_epoch(row):

    file_exists = CSV_LOG.exists()

    with open(CSV_LOG, "a", newline="", encoding="utf-8") as file:

        writer = csv.DictWriter(file, fieldnames=CSV_COLUMNS)

        if not file_exists:
            writer.writeheader()

        writer.writerow(row)


# ============================================================
# 7. CHECKPOINTS
# ============================================================

def save_checkpoint(
    path,
    model,
    optimizer,
    stage,
    run_name,
    epoch,
    config,
    val_accuracy,
):

    torch.save(
        {
            "stage": stage,
            "run_name": run_name,
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "config": config,
            "val_accuracy": val_accuracy,
            "seed": SEED,
        },
        path
    )


# ============================================================
# 8. PLOT EXPERIMENT CURVES
# ============================================================

def save_curves(run_name, history):

    epochs = range(1, len(history["train_loss"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(
        epochs, history["train_loss"],
        label="Training Loss"
    )
    axes[0].plot(
        epochs, history["val_loss"],
        label="Validation Loss"
    )
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(True)

    axes[1].plot(
        epochs, history["train_accuracy"],
        label="Training Accuracy"
    )
    axes[1].plot(
        epochs, history["val_accuracy"],
        label="Validation Accuracy"
    )
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    axes[1].grid(True)

    fig.suptitle(run_name)
    fig.tight_layout()

    fig.savefig(
        PLOTS_DIR / f"{run_name}.png",
        dpi=150
    )

    plt.close(fig)


# ============================================================
# 9. RUN ONE EXPERIMENT
# ============================================================

def train_experiment(
    stage,
    config,
    train_loader,
    val_loader,
    initial_state=None,
):

    optimizer_name = config["optimizer"]
    head_lr = config["head_lr"]

    backbone_lr = head_lr * 0.1 if stage == 2 else 0.0

    run_name = (
        f"stage{stage}_{optimizer_name}_"
        f"headLR_{head_lr:g}"
    )

    print("\n" + "=" * 65)
    print(f"STARTING {run_name}")
    print("=" * 65)

    set_seed(SEED)

    model = build_googlenet(num_classes=NUM_CLASSES)

    if initial_state is not None:
        model.load_state_dict(initial_state)

    if stage == 1:
        configure_stage1(model)
    else:
        configure_stage2(model)

    model = model.to(DEVICE)

    optimizer = create_optimizer(model, stage, config)
    criterion = nn.CrossEntropyLoss()

    run_checkpoint_dir = CHECKPOINT_DIR / run_name
    run_checkpoint_dir.mkdir(parents=True, exist_ok=True)

    history = {
        "train_loss": [],
        "val_loss": [],
        "train_accuracy": [],
        "val_accuracy": [],
    }

    best_val_accuracy = -1.0
    best_val_loss = float("inf")

    experiment_start = time.perf_counter()

    for epoch in range(1, EPOCHS + 1):

        epoch_start = time.perf_counter()

        train_loss, train_accuracy = run_epoch(
    model,
    train_loader,
    criterion,
    training=True,
    optimizer=optimizer
)

        val_loss, val_accuracy = run_epoch(
            model, val_loader, criterion, training=False
        )

        epoch_seconds = time.perf_counter() - epoch_start
        total_seconds = time.perf_counter() - experiment_start

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_accuracy"].append(train_accuracy)
        history["val_accuracy"].append(val_accuracy)

        is_best = (
            val_accuracy > best_val_accuracy
            or (
                val_accuracy == best_val_accuracy
                and val_loss < best_val_loss
            )
        )

        if is_best:
            best_val_accuracy = val_accuracy
            best_val_loss = val_loss

        # Save every epoch.
        epoch_path = (
            run_checkpoint_dir / f"epoch_{epoch:02d}.pt"
        )

        save_checkpoint(
            epoch_path,
            model,
            optimizer,
            stage,
            run_name,
            epoch,
            config,
            val_accuracy,
        )

        # Save the best validation checkpoint.
        if is_best:

            save_checkpoint(
                run_checkpoint_dir / "model_best.pt",
                model,
                optimizer,
                stage,
                run_name,
                epoch,
                config,
                val_accuracy,
            )

        log_epoch({
            "stage": stage,
            "run": run_name,
            "optimizer": optimizer_name,
            "head_lr": head_lr,
            "backbone_lr": backbone_lr,
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "val_loss": val_loss,
            "val_accuracy": val_accuracy,
            "epoch_seconds": epoch_seconds,
            "total_seconds": total_seconds,
            "best_val_accuracy": best_val_accuracy,
        })

        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_accuracy:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_accuracy:.4f} | "
            f"Time: {epoch_seconds:.1f}s"
        )

    total_experiment_time = time.perf_counter() - experiment_start

    save_curves(run_name, history)

    print(f"\nFinished: {run_name}")
    print(f"Best validation accuracy: {best_val_accuracy:.4f}")
    print(f"Total time: {total_experiment_time / 60:.2f} minutes")

    del model
    del optimizer

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "run_name": run_name,
        "best_val_accuracy": best_val_accuracy,
        "best_val_loss": best_val_loss,
        "checkpoint": (
            run_checkpoint_dir / "model_best.pt"
        ),
        "total_seconds": total_experiment_time,
    }


# ============================================================
# 10. MAIN EXPERIMENT PIPELINE
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--max-runs",
        type=int,
        default=None,
        help="Optional limit on number of experiments per stage."
    )

    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    set_seed(SEED)

    print("=" * 65)
    print("GOOGLENET FLOWER CLASSIFICATION")
    print("=" * 65)

    print("Device:", DEVICE)
    print("Epochs per experiment:", EPOCHS)
    print("Batch size:", BATCH_SIZE)
    print("Seed:", SEED)

    classes = load_classes(CLASSES_FILE)

    if len(classes) != NUM_CLASSES:
        raise ValueError(
            f"Expected {NUM_CLASSES} classes, found {len(classes)}"
        )

    train_loader, val_loader, _test_loader = create_dataloaders(
        data_dir=DATA_DIR,
        csv_file=CSV_FILE,
        batch_size=BATCH_SIZE,
        image_size=IMAGE_SIZE,
        num_workers=NUM_WORKERS,
    )

    print("\nDataset loaded:")
    print("Training:", len(train_loader.dataset))
    print("Validation:", len(val_loader.dataset))

    # Test loader is intentionally not used in this script.

    stage1_configs = STAGE1_EXPERIMENTS
    stage2_configs = STAGE2_EXPERIMENTS

    if args.max_runs is not None:

        if args.max_runs < 1:
            raise ValueError("--max-runs must be at least 1")

        stage1_configs = stage1_configs[:args.max_runs]
        stage2_configs = stage2_configs[:args.max_runs]

    # --------------------------------------------------------
    # STAGE 1
    # --------------------------------------------------------

    print("\n\n========== STAGE 1 ==========")

    stage1_results = []

    for config in stage1_configs:

        result = train_experiment(
            stage=1,
            config=config,
            train_loader=train_loader,
            val_loader=val_loader,
        )

        stage1_results.append(result)

    best_stage1 = max(
        stage1_results,
        key=lambda item: (
            item["best_val_accuracy"],
            -item["best_val_loss"],
        )
    )

    print("\n========== BEST STAGE 1 MODEL ==========")
    print("Run:", best_stage1["run_name"])
    print("Validation accuracy:", best_stage1["best_val_accuracy"])

    best_stage1_checkpoint = torch.load(
        best_stage1["checkpoint"],
        map_location="cpu",
        weights_only=True,
    )

    stage1_initial_state = best_stage1_checkpoint[
        "model_state_dict"
    ]

    # Save a copy of the selected Stage 1 checkpoint.
    torch.save(
        best_stage1_checkpoint,
        OUTPUT_DIR / "best_stage1_model.pt"
    )

    del best_stage1_checkpoint

    # --------------------------------------------------------
    # STAGE 2
    # --------------------------------------------------------

    print("\n\n========== STAGE 2 ==========")

    stage2_results = []

    for config in stage2_configs:

        result = train_experiment(
            stage=2,
            config=config,
            train_loader=train_loader,
            val_loader=val_loader,
            initial_state=stage1_initial_state,
        )

        stage2_results.append(result)

    # --------------------------------------------------------
    # FINAL VALIDATION COMPARISON
    # --------------------------------------------------------

    all_results = stage1_results + stage2_results

    best_overall = max(
        all_results,
        key=lambda item: (
            item["best_val_accuracy"],
            -item["best_val_loss"],
        )
    )

    summary = {
        "device": str(DEVICE),
        "epochs_per_experiment": EPOCHS,
        "seed": SEED,
        "best_stage1_run": best_stage1["run_name"],
        "best_stage1_validation_accuracy":
            best_stage1["best_val_accuracy"],
        "best_overall_run": best_overall["run_name"],
        "best_overall_validation_accuracy":
            best_overall["best_val_accuracy"],
        "experiments": [
            {
                "run": item["run_name"],
                "best_val_accuracy": item["best_val_accuracy"],
                "best_val_loss": item["best_val_loss"],
                "total_seconds": item["total_seconds"],
            }
            for item in all_results
        ],
        "test_set_used": False,
    }

    with open(
        OUTPUT_DIR / "experiment_summary.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(summary, file, indent=4)

    print("\n\n========== EXPERIMENTS COMPLETED ==========")

    for result in all_results:

        print(
            f"{result['run_name']}: "
            f"{result['best_val_accuracy']:.4f}"
        )

    print("\nBest overall run:", best_overall["run_name"])
    print(
        "Best validation accuracy:",
        f"{best_overall['best_val_accuracy']:.4f}"
    )

    print("\nResults saved in:", OUTPUT_DIR)
    print("Test set was not used.")


if __name__ == "__main__":
    main()
