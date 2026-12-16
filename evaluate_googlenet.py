
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

from googlenet_model import build_googlenet, NUM_CLASSES
from data_module import FlowerDataset, get_transforms, load_classes


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent

DATA_DIR = PROJECT_DIR / "Data"
CSV_FILE = PROJECT_DIR / "split_full.csv"
CLASSES_FILE = PROJECT_DIR / "classes.json"

CHECKPOINT_FILE = (
    PROJECT_DIR
    / "googlenet_results_full_dataset"
    / "checkpoints"
    / "stage2_SGD_headLR_0.001"
    / "model_best.pt"
)

OUTPUT_DIR = PROJECT_DIR / "googlenet_final_evaluation"

BATCH_SIZE = 16
IMAGE_SIZE = 224
NUM_WORKERS = 0
SEED = 42


# ============================================================
# SETUP
# ============================================================

def main():

    torch.manual_seed(SEED)
    np.random.seed(SEED)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("=" * 65)
    print("GOOGLENET FINAL TEST EVALUATION")
    print("=" * 65)

    print(f"Device: {device}")
    print(f"Checkpoint: {CHECKPOINT_FILE}")

    if not CHECKPOINT_FILE.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {CHECKPOINT_FILE}"
        )

    if not CSV_FILE.exists():
        raise FileNotFoundError(
            f"Dataset split not found: {CSV_FILE}"
        )

    if not CLASSES_FILE.exists():
        raise FileNotFoundError(
            f"Classes file not found: {CLASSES_FILE}"
        )

    # ========================================================
    # LOAD CLASS NAMES
    # ========================================================

    classes_dict = load_classes(CLASSES_FILE)

    class_names = [
        classes_dict[str(i)]
        for i in range(NUM_CLASSES)
    ]

    print(f"\nNumber of classes: {len(class_names)}")

    # ========================================================
    # CREATE TEST DATASET
    # ========================================================

    _, eval_transform = get_transforms(IMAGE_SIZE)

    test_dataset = FlowerDataset(
        csv_file=CSV_FILE,
        data_dir=DATA_DIR,
        split="test",
        transform=eval_transform
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available()
    )

    image_ids = test_dataset.df["image_path"].astype(str).tolist()

    print(f"Test images: {len(test_dataset)}")
    print(f"Test batches: {len(test_loader)}")

    # ========================================================
    # LOAD MODEL AND CHECKPOINT
    # ========================================================

    print("\nLoading GoogLeNet model...")

    model = build_googlenet(num_classes=NUM_CLASSES)

    checkpoint = torch.load(
        CHECKPOINT_FILE,
        map_location=device,
        weights_only=False
    )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    model = model.to(device)
    model.eval()

    print("Checkpoint loaded successfully.")
    print(f"Experiment: {checkpoint['run_name']}")
    print(f"Best validation accuracy: {checkpoint['val_accuracy']:.4f}")
    print(f"Best checkpoint epoch: {checkpoint['epoch']}")

    # ========================================================
    # FINAL TEST INFERENCE
    # ========================================================

    all_labels = []
    all_predictions = []
    all_probabilities = []

    print("\nStarting final test evaluation...")

    if device.type == "cuda":
        torch.cuda.synchronize()

    start_time = time.perf_counter()

    with torch.inference_mode():

        for batch_index, (images, labels) in enumerate(test_loader):

            images = images.to(device, non_blocking=True)

            outputs = model(images)

            probabilities = torch.softmax(outputs, dim=1)

            predictions = torch.argmax(
                probabilities,
                dim=1
            )

            all_labels.extend(labels.numpy().tolist())

            all_predictions.extend(
                predictions.cpu().numpy().tolist()
            )

            all_probabilities.append(
                probabilities.cpu().numpy()
            )

            completed = min(
                (batch_index + 1) * BATCH_SIZE,
                len(test_dataset)
            )

            print(
                f"\rProcessed {completed}/{len(test_dataset)} images",
                end="",
                flush=True
            )

    if device.type == "cuda":
        torch.cuda.synchronize()

    total_inference_time = time.perf_counter() - start_time

    print("\n\nInference completed.")

    # ========================================================
    # CONVERT RESULTS
    # ========================================================

    y_true = np.array(all_labels, dtype=np.int64)
    y_pred = np.array(all_predictions, dtype=np.int64)

    probabilities = np.concatenate(
        all_probabilities,
        axis=0
    )

    if not (
        len(image_ids)
        == len(y_true)
        == len(y_pred)
        == len(probabilities)
    ):
        raise ValueError(
            "Mismatch between image IDs and prediction counts."
        )

    # ========================================================
    # CALCULATE METRICS
    # ========================================================

    accuracy = accuracy_score(y_true, y_pred)

    precision = precision_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0
    )

    f1 = f1_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0
    )

    top5_predictions = np.argsort(
        probabilities,
        axis=1
    )[:, -5:]

    top5_accuracy = np.mean(
        [
            y_true[i] in top5_predictions[i]
            for i in range(len(y_true))
        ]
    )

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=list(range(NUM_CLASSES))
    )

    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(NUM_CLASSES)),
        target_names=class_names,
        output_dict=True,
        zero_division=0
    )

    report_text = classification_report(
        y_true,
        y_pred,
        labels=list(range(NUM_CLASSES)),
        target_names=class_names,
        zero_division=0
    )

    # ========================================================
    # PRINT RESULTS
    # ========================================================

    print("\n" + "=" * 65)
    print("FINAL TEST RESULTS")
    print("=" * 65)

    print(f"Test images:       {len(y_true)}")
    print(f"Accuracy:          {accuracy:.4f} ({accuracy * 100:.2f}%)")
    print(f"Top-5 Accuracy:    {top5_accuracy:.4f} ({top5_accuracy * 100:.2f}%)")
    print(f"Macro Precision:   {precision:.4f}")
    print(f"Macro Recall:      {recall:.4f}")
    print(f"Macro F1-score:    {f1:.4f}")

    print(f"\nTotal inference time: {total_inference_time:.2f} seconds")
    print(
        f"Average per image:   "
        f"{total_inference_time / len(y_true):.6f} seconds"
    )

    # ========================================================
    # SAVE METRICS
    # ========================================================

    metrics = {
        "model": "GoogLeNet",
        "checkpoint": str(CHECKPOINT_FILE),
        "experiment": checkpoint["run_name"],
        "best_checkpoint_epoch": int(checkpoint["epoch"]),
        "best_validation_accuracy": float(checkpoint["val_accuracy"]),
        "test_images": len(y_true),
        "number_of_classes": NUM_CLASSES,
        "test_accuracy": float(accuracy),
        "top5_accuracy": float(top5_accuracy),
        "macro_precision": float(precision),
        "macro_recall": float(recall),
        "macro_f1_score": float(f1),
        "total_inference_time_seconds": float(total_inference_time),
        "average_inference_time_per_image_seconds": float(
            total_inference_time / len(y_true)
        ),
        "test_set_used_for_model_selection": False,
    }

    with open(
        OUTPUT_DIR / "test_metrics.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(metrics, f, indent=4)

    # ========================================================
    # SAVE CLASSIFICATION REPORT
    # ========================================================

    with open(
        OUTPUT_DIR / "classification_report.txt",
        "w",
        encoding="utf-8"
    ) as f:
        f.write(report_text)

    with open(
        OUTPUT_DIR / "classification_report.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(report, f, indent=4)

    # ========================================================
    # SAVE CONFUSION MATRIX
    # ========================================================

    pd.DataFrame(
        cm,
        index=class_names,
        columns=class_names
    ).to_csv(
        OUTPUT_DIR / "confusion_matrix.csv",
        encoding="utf-8-sig"
    )

    # ========================================================
    # SAVE IMAGE-LEVEL PREDICTIONS
    # ========================================================

    confidences = np.max(probabilities, axis=1)

    predictions_df = pd.DataFrame({
        "image_path": image_ids,
        "true_label": y_true,
        "true_class": [
            class_names[i] for i in y_true
        ],
        "predicted_label": y_pred,
        "predicted_class": [
            class_names[i] for i in y_pred
        ],
        "confidence": confidences,
        "correct": y_true == y_pred,
    })

    predictions_df.to_csv(
        OUTPUT_DIR / "test_predictions.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # ========================================================
    # SAVE TEAM COMPARISON FILE
    # ========================================================

    np.savez_compressed(
        OUTPUT_DIR / "preds_googlenet.npz",
        ids=np.array(image_ids),
        labels=y_true,
        predictions=y_pred,
        probabilities=probabilities,
        inference_time=np.array(total_inference_time),
        inference_time_per_image=np.array(
            total_inference_time / len(y_true)
        )
    )

    # ========================================================
    # FINISH
    # ========================================================

    print("\n" + "=" * 65)
    print("EVALUATION COMPLETED SUCCESSFULLY")
    print("=" * 65)

    print(f"\nResults saved in:\n{OUTPUT_DIR}")

    print("\nGenerated files:")
    print("1. test_metrics.json")
    print("2. classification_report.txt")
    print("3. classification_report.json")
    print("4. confusion_matrix.csv")
    print("5. test_predictions.csv")
    print("6. preds_googlenet.npz")

    print("\nTest set was used ONLY for final evaluation.")


if __name__ == "__main__":
    main()
