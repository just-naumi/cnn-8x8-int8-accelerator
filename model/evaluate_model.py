"""Evaluate the trained checkpoint and export predictions/confusion matrix."""
import csv
from pathlib import Path

import numpy as np
import torch
from sklearn.datasets import load_digits
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

from cnn_model import TinyCNN

SEED = 42
TEST_SIZE = 0.20
ARTIFACT_DIR = Path(__file__).resolve().parent / "artifacts"
CHECKPOINT = ARTIFACT_DIR / "tiny_cnn_float.pth"


def main():
    if not CHECKPOINT.exists():
        raise FileNotFoundError("Run train_cnn.py first; checkpoint is missing.")

    digits = load_digits()
    x = digits.images.astype(np.float32) / 16.0
    y = digits.target.astype(np.int64)
    _, x_test, _, y_test = train_test_split(
        x, y, test_size=TEST_SIZE, random_state=SEED, stratify=y
    )

    model = TinyCNN()
    saved = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    model.load_state_dict(saved["model_state_dict"])
    model.eval()

    with torch.no_grad():
        logits = model(torch.from_numpy(x_test[:, None, :, :]))
        predictions = logits.argmax(dim=1).numpy()

    accuracy = accuracy_score(y_test, predictions)
    matrix = confusion_matrix(y_test, predictions, labels=list(range(10)))

    print(f"Test accuracy: {accuracy:.2%}")
    print("\nClassification report:")
    print(classification_report(y_test, predictions, labels=list(range(10)), zero_division=0))
    print("Confusion matrix (rows=true class, columns=predicted class):")
    print(matrix)

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    with (ARTIFACT_DIR / "test_predictions.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["sample_index", "true_label", "predicted_label", "correct"])
        for i, (truth, pred) in enumerate(zip(y_test, predictions)):
            writer.writerow([i, int(truth), int(pred), int(truth == pred)])

    np.savetxt(ARTIFACT_DIR / "confusion_matrix.csv", matrix, delimiter=",", fmt="%d")
    print(f"\nEvaluation files saved in: {ARTIFACT_DIR}")


if __name__ == "__main__":
    main()
