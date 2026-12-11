"""Train the specified TinyCNN on scikit-learn Digits."""
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from cnn_model import TinyCNN, count_parameters

SEED = 42
TEST_SIZE = 0.20
BATCH_SIZE = 64
EPOCHS = 40
LEARNING_RATE = 0.01
OUTPUT_DIR = Path(__file__).resolve().parent / "artifacts"


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_data():
    digits = load_digits()
    # Original pixel values are 0..16; normalize to floating point 0..1.
    x = digits.images.astype(np.float32) / 16.0
    y = digits.target.astype(np.int64)
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=TEST_SIZE, random_state=SEED, stratify=y
    )
    train_ds = TensorDataset(
        torch.from_numpy(x_train[:, None, :, :]), torch.from_numpy(y_train)
    )
    test_ds = TensorDataset(
        torch.from_numpy(x_test[:, None, :, :]), torch.from_numpy(y_test)
    )
    return (
        DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True),
        DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False),
        len(y_train), len(y_test),
    )


def evaluate(model, loader, criterion):
    model.eval()
    loss_sum = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in loader:
            logits = model(images)
            loss_sum += criterion(logits, labels).item() * labels.size(0)
            correct += (logits.argmax(1) == labels).sum().item()
            total += labels.size(0)
    return loss_sum / total, correct / total


def main():
    set_seed(SEED)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    train_loader, test_loader, n_train, n_test = load_data()

    model = TinyCNN()
    if count_parameters(model) != 210:
        raise RuntimeError(f"Expected 210 parameters, got {count_parameters(model)}")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    history = []

    print("Dataset: scikit-learn Digits (8x8, 10 classes)")
    print(f"Train: {n_train} | Test: {n_test} | Parameters: {count_parameters(model)}")

    for epoch in range(1, EPOCHS + 1):
        model.train()
        loss_sum = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:
            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * labels.size(0)
            correct += (logits.argmax(1) == labels).sum().item()
            total += labels.size(0)

        train_loss = loss_sum / total
        train_acc = correct / total
        test_loss, test_acc = evaluate(model, test_loader, criterion)
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_acc,
            "test_loss": test_loss,
            "test_accuracy": test_acc,
        }
        history.append(row)
        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"train loss {train_loss:.4f} acc {train_acc:.2%} | "
            f"test loss {test_loss:.4f} acc {test_acc:.2%}"
        )

    checkpoint = OUTPUT_DIR / "tiny_cnn_float.pth"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "architecture": "Conv(1->2,3x3)-ReLU-MaxPool(2x2)-Flatten-FC(18->10)",
            "seed": SEED,
            "input_normalization": "pixel / 16.0",
            "parameter_count": count_parameters(model),
        },
        checkpoint,
    )

    with (OUTPUT_DIR / "training_history.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=history[0].keys())
        writer.writeheader()
        writer.writerows(history)

    metrics = {
        "dataset": "scikit-learn Digits",
        "train_samples": n_train,
        "test_samples": n_test,
        "split": "80/20 (not stratified)", 
        "random_state": SEED,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "parameter_count": count_parameters(model),
        "final_train_accuracy": history[-1]["train_accuracy"],
        "final_test_accuracy": history[-1]["test_accuracy"],
        "final_train_loss": history[-1]["train_loss"],
        "final_test_loss": history[-1]["test_loss"],
        "checkpoint": checkpoint.name,
    }
    # The actual split uses stratify=y; keep metadata precise.
    metrics["split"] = "80/20 stratified"
    (OUTPUT_DIR / "training_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    print("\nTraining complete. Artifacts saved to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
