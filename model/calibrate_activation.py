"""Stage 2C.2: Calibrate Conv+ReLU activations for INT8 inference.

Calibration uses only the training partition from the deterministic,
stratified 80/20 split in train_cnn.py. The held-out test partition is never
used to select the activation scale.

Baseline policy:
- Inputs are normalized as pixel / 16.0 and mapped to signed INT8 [0, 127].
- Conv+ReLU activations use zero_point=0 and are stored in [0, 127].
- One activation scale is shared by both Conv output channels.
- The selected baseline scale uses the observed calibration maximum.
- Percentile-based scale candidates are reported for later comparison only.
"""

import json
from pathlib import Path

import numpy as np
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

from cnn_model import TinyCNN

SEED = 42
TEST_SIZE = 0.20
BATCH_SIZE = 128
QMIN = 0
QMAX = 127

BASE_DIR = Path(__file__).resolve().parent
CHECKPOINT_PATH = BASE_DIR / "artifacts" / "tiny_cnn_float.pth"
OUTPUT_DIR = BASE_DIR / "artifacts" / "quantized"
REPORT_PATH = OUTPUT_DIR / "calibration_report.json"


def load_calibration_loader():
    """Load only the training partition; do not expose test data to calibration."""
    digits = load_digits()
    images = digits.images.astype(np.float32) / 16.0
    labels = digits.target.astype(np.int64)

    x_train, _x_test, y_train, _y_test = train_test_split(
        images,
        labels,
        test_size=TEST_SIZE,
        random_state=SEED,
        stratify=labels,
    )

    dataset = TensorDataset(
        torch.from_numpy(x_train[:, None, :, :]),
        torch.from_numpy(y_train),
    )
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)
    return loader, len(x_train)


def load_trained_model():
    """Load the exact FP32 checkpoint created by train_cnn.py."""
    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {CHECKPOINT_PATH}. Run train_cnn.py first."
        )

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=True,
    )

    model = TinyCNN()
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint


def summarize(values: np.ndarray) -> dict:
    """Compute descriptive statistics from a non-empty activation array."""
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    if values.size == 0:
        raise ValueError("Cannot summarize an empty activation array.")
    if not np.isfinite(values).all():
        raise ValueError("Activation tensor contains NaN or Inf.")

    return {
        "count": int(values.size),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "percentile_50": float(np.percentile(values, 50)),
        "percentile_90": float(np.percentile(values, 90)),
        "percentile_99": float(np.percentile(values, 99)),
        "percentile_99_9": float(np.percentile(values, 99.9)),
        "percentile_99_99": float(np.percentile(values, 99.99)),
        "zero_count": int(np.count_nonzero(values == 0.0)),
        "zero_fraction": float(np.mean(values == 0.0)),
    }


def quantize_relu(values: np.ndarray, scale: float) -> tuple[np.ndarray, int]:
    """Quantize nonnegative ReLU values to [0, 127], returning saturation count."""
    if scale <= 0.0 or not np.isfinite(scale):
        raise ValueError(f"Invalid activation scale: {scale}")

    # np.rint uses round-to-nearest, ties-to-even. Mirror this rule in the
    # integer reference model and implement an equivalent deterministic rule in RTL.
    unbounded = np.rint(np.asarray(values, dtype=np.float64) / scale)
    saturation_count = int(np.count_nonzero((unbounded < QMIN) | (unbounded > QMAX)))
    quantized = np.clip(unbounded, QMIN, QMAX).astype(np.int16)
    return quantized, saturation_count


def main():
    loader, calibration_samples = load_calibration_loader()
    model, checkpoint = load_trained_model()

    relu_chunks = []
    pool_chunks = []

    with torch.inference_mode():
        for images, _labels in loader:
            conv_output = model.conv(images)
            relu_output = model.relu(conv_output)
            pool_output = model.pool(relu_output)

            if tuple(relu_output.shape[1:]) != (2, 6, 6):
                raise RuntimeError(
                    f"Unexpected Conv+ReLU shape: {tuple(relu_output.shape)}"
                )
            if tuple(pool_output.shape[1:]) != (2, 3, 3):
                raise RuntimeError(
                    f"Unexpected MaxPool shape: {tuple(pool_output.shape)}"
                )

            relu_chunks.append(relu_output.cpu().numpy())
            pool_chunks.append(pool_output.cpu().numpy())

    relu_values = np.concatenate(relu_chunks, axis=0)
    pool_values = np.concatenate(pool_chunks, axis=0)

    relu_flat = relu_values.reshape(-1).astype(np.float64)
    pool_flat = pool_values.reshape(-1).astype(np.float64)

    if not np.isfinite(relu_flat).all() or np.min(relu_flat) < 0.0:
        raise RuntimeError("Conv+ReLU output must be finite and nonnegative.")

    relu_stats = summarize(relu_flat)
    pool_stats = summarize(pool_flat)
    observed_max = float(np.max(relu_flat))

    if observed_max <= 0.0:
        raise RuntimeError(
            "Observed Conv+ReLU maximum is zero; cannot derive an INT8 scale."
        )

    # Shared per-layer scale across both Conv channels. Zero maps exactly to 0.
    selected_scale = observed_max / QMAX
    quantized, saturation_count = quantize_relu(relu_flat, selected_scale)

    per_channel = {}
    for channel in range(2):
        per_channel[f"channel_{channel}"] = summarize(
            relu_values[:, channel, :, :]
        )

    report = {
        "stage": "2C.2",
        "description": "Conv+ReLU activation calibration for INT8 inference",
        "checkpoint": CHECKPOINT_PATH.name,
        "architecture": checkpoint.get("architecture"),
        "seed": SEED,
        "dataset": "scikit-learn Digits",
        "dataset_split": {
            "method": "80/20 stratified train_test_split",
            "random_state": SEED,
            "calibration_partition": "training partition only",
            "test_partition_used_for_calibration": False,
            "calibration_samples": int(calibration_samples),
        },
        "input_quantization": {
            "preprocessing": "pixel / 16.0",
            "qmin": QMIN,
            "qmax": QMAX,
            "zero_point": 0,
            "scale": 1.0 / QMAX,
            "formula": "round(normalized_input / scale)",
        },
        "observed_tensors": {
            "conv_relu": {
                "shape": list(relu_values.shape),
                "statistics": relu_stats,
                "per_channel_statistics": per_channel,
            },
            "maxpool": {
                "shape": list(pool_values.shape),
                "statistics": pool_stats,
                "note": "MaxPool selects existing Conv+ReLU values and preserves the activation scale.",
            },
        },
        "activation_quantization": {
            "method": "zero_point=0; nonnegative signed-INT8 subset",
            "granularity": "per-layer shared across both Conv channels",
            "qmin": QMIN,
            "qmax": QMAX,
            "zero_point": 0,
            "selected_scale_method": "observed_max",
            "observed_max": observed_max,
            "selected_scale": selected_scale,
            "formula": "q = clip(round(real_value / selected_scale), 0, 127)",
            "rounding": "round-to-nearest, ties-to-even",
            "saturation": "clip to [0, 127]",
            "calibration_saturation_count": saturation_count,
            "calibration_saturation_fraction": float(
                saturation_count / relu_flat.size
            ),
            "quantized_min": int(np.min(quantized)),
            "quantized_max": int(np.max(quantized)),
        },
        "reference_scale_candidates": {
            "p99_scale": float(relu_stats["percentile_99"] / QMAX),
            "p99_9_scale": float(relu_stats["percentile_99_9"] / QMAX),
            "p99_99_scale": float(relu_stats["percentile_99_99"] / QMAX),
            "note": "Percentile scales are candidates for comparison. The initial baseline selects observed_max to avoid clipping calibration activations.",
        },
        "hardware_notes": [
            "Input scale is 1/127 because normalized input is mapped to [0, 127].",
            "Conv accumulator real scale is input_scale * conv_weight_scale.",
            "Conv+ReLU output is requantized to the selected activation scale.",
            "MaxPool preserves the same activation scale because it selects one of its inputs.",
            "The fixed-point multiplier and shift are derived in Stage 2C.3.",
        ],
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("=" * 72)
    print("Stage 2C.2 — Activation Calibration")
    print("=" * 72)
    print(f"Checkpoint              : {CHECKPOINT_PATH.name}")
    print(f"Calibration samples     : {calibration_samples}")
    print(f"Conv+ReLU tensor shape  : {tuple(relu_values.shape)}")
    print(f"Activation value count  : {relu_flat.size}")
    print(f"Observed activation max : {observed_max:.8f}")
    print(f"Selected INT8 scale     : {selected_scale:.12f}")
    print(f"Quantized range         : [{int(np.min(quantized))}, {int(np.max(quantized))}]")
    print(f"Calibration saturation  : {saturation_count}")
    print("-" * 72)
    print("Per-channel Conv+ReLU ranges:")
    for name, stats in per_channel.items():
        print(
            f"{name}: min={stats['min']:.8f}, "
            f"max={stats['max']:.8f}, "
            f"p99.9={stats['percentile_99_9']:.8f}"
        )
    print("-" * 72)
    print(f"Calibration report saved to: {REPORT_PATH}")
    print("Calibration PASS: activation statistics and INT8 scale generated.")


if __name__ == "__main__":
    main()
