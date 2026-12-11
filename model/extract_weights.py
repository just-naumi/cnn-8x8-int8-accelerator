"""Stage 2C.1: Extract and verify FP32 weights and biases from tiny_cnn_float.pth."""
import json
from pathlib import Path

import numpy as np
import torch

from cnn_model import TinyCNN, count_parameters

BASE_DIR = Path(__file__).resolve().parent
CHECKPOINT_PATH = BASE_DIR / "artifacts" / "tiny_cnn_float.pth"
QUANT_DIR = BASE_DIR / "artifacts" / "quantized"

EXPECTED_SHAPES = {
    "conv.weight": (2, 1, 3, 3),
    "conv.bias": (2,),
    "fc.weight": (10, 18),
    "fc.bias": (10,),
}


def tensor_stats(arr: np.ndarray) -> dict:
    """Compute summary statistics for a parameter tensor."""
    return {
        "shape": list(arr.shape),
        "numel": int(arr.size),
        "dtype": str(arr.dtype),
        "min": float(arr.min()),
        "max": float(arr.max()),
        "abs_max": float(np.max(np.abs(arr))),
        "mean": float(arr.mean()),
        "std": float(arr.std()),
    }


def main():
    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(f"Checkpoint not found: {CHECKPOINT_PATH}")

    ckpt = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=True)
    state_dict = ckpt["model_state_dict"]

    model = TinyCNN()
    model.load_state_dict(state_dict)
    total_params = count_parameters(model)
    if total_params != 210:
        raise RuntimeError(f"Expected 210 parameters, got {total_params}")

    QUANT_DIR.mkdir(parents=True, exist_ok=True)

    report = {
        "checkpoint": str(CHECKPOINT_PATH.name),
        "architecture": ckpt.get("architecture"),
        "seed": ckpt.get("seed"),
        "input_normalization": ckpt.get("input_normalization"),
        "total_parameters": total_params,
        "layers": {},
    }

    print("=" * 68)
    print("Stage 2C.1 — FP32 Weight Extraction Report")
    print("=" * 68)
    print(f"Checkpoint   : {CHECKPOINT_PATH}")
    print(f"Architecture : {report['architecture']}")
    print(f"Total Params : {total_params}")
    print("-" * 68)

    extracted_total = 0
    for name, expected_shape in EXPECTED_SHAPES.items():
        if name not in state_dict:
            raise KeyError(f"Missing parameter '{name}' in checkpoint")
        arr = state_dict[name].detach().cpu().numpy().astype(np.float32)
        if tuple(arr.shape) != expected_shape:
            raise ValueError(
                f"Shape mismatch for {name}: expected {expected_shape}, got {arr.shape}"
            )
        stats = tensor_stats(arr)
        report["layers"][name] = stats
        extracted_total += stats["numel"]
        print(
            f"{name:12s} | shape={str(tuple(arr.shape)):12s} | numel={stats['numel']:3d} | "
            f"min={stats['min']:+.5f} | max={stats['max']:+.5f} | abs_max={stats['abs_max']:.5f}"
        )

    if extracted_total != 210:
        raise RuntimeError(f"Extracted parameter count mismatch: {extracted_total} != 210")

    print("-" * 68)
    print("Conv Filter 0 (3x3):")
    print(np.array2string(state_dict["conv.weight"][0, 0].numpy(), precision=5, suppress_small=True))
    print("Conv Filter 1 (3x3):")
    print(np.array2string(state_dict["conv.weight"][1, 0].numpy(), precision=5, suppress_small=True))
    print("Conv Biases:", np.array2string(state_dict["conv.bias"].numpy(), precision=5))
    print("FC Biases  :", np.array2string(state_dict["fc.bias"].numpy(), precision=5))

    report_path = QUANT_DIR / "weight_extraction_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("-" * 68)
    print(f"Verification PASS: {extracted_total}/210 parameters extracted cleanly.")
    print(f"Report saved to: {report_path}")


if __name__ == "__main__":
    main()
