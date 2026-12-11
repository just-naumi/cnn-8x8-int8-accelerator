"""Stage 2C.3: Quantize TinyCNN weights and biases for integer inference.

The script uses per-layer symmetric INT8 weights, INT32 biases, and a fixed-
point multiplier/shift for Conv requantization. It exports NumPy arrays for
the Integer Golden Model. Hexadecimal .mem files are reserved for Stage 2C.6.
"""
import json
from pathlib import Path

import numpy as np
import torch

from cnn_model import TinyCNN, count_parameters

BASE_DIR = Path(__file__).resolve().parent
ARTIFACT_DIR = BASE_DIR / "artifacts"
QUANT_DIR = ARTIFACT_DIR / "quantized"

CHECKPOINT_PATH = ARTIFACT_DIR / "tiny_cnn_float.pth"
WEIGHT_REPORT_PATH = QUANT_DIR / "weight_extraction_report.json"
CALIBRATION_REPORT_PATH = QUANT_DIR / "calibration_report.json"

WEIGHT_QMIN, WEIGHT_QMAX = -127, 127
ACTIVATION_QMIN, ACTIVATION_QMAX = 0, 127
INT32_MIN, INT32_MAX = -(2**31), 2**31 - 1


def read_json(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Required report not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def quantize_symmetric(values: np.ndarray, name: str):
    """Per-layer symmetric quantization with zero-point 0 and range [-127,127]."""
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0 or not np.isfinite(values).all():
        raise ValueError(f"{name}: empty tensor or NaN/Inf detected.")

    abs_max = float(np.max(np.abs(values)))
    if abs_max <= 0.0:
        raise ValueError(f"{name}: all-zero tensor; scale is undefined.")

    scale = abs_max / WEIGHT_QMAX
    q = np.clip(np.rint(values / scale), WEIGHT_QMIN, WEIGHT_QMAX).astype(np.int8)
    restored = q.astype(np.float64) * scale
    error = restored - values

    stats = {
        "shape": list(values.shape),
        "count": int(values.size),
        "source_dtype": "float32",
        "quantized_dtype": "int8",
        "qmin": WEIGHT_QMIN,
        "qmax": WEIGHT_QMAX,
        "zero_point": 0,
        "scale": scale,
        "source_min": float(np.min(values)),
        "source_max": float(np.max(values)),
        "source_abs_max": abs_max,
        "quantized_min": int(np.min(q)),
        "quantized_max": int(np.max(q)),
        "max_abs_error": float(np.max(np.abs(error))),
        "mean_abs_error": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(error**2))),
    }
    return q, scale, stats


def quantize_bias(bias: np.ndarray, scale: float, name: str):
    """Quantize bias to INT32 using the input_scale * weight_scale of its layer."""
    bias = np.asarray(bias, dtype=np.float64)
    if scale <= 0.0 or not np.isfinite(scale):
        raise ValueError(f"{name}: invalid bias scale {scale}.")
    if bias.size == 0 or not np.isfinite(bias).all():
        raise ValueError(f"{name}: empty bias or NaN/Inf detected.")

    rounded = np.rint(bias / scale)
    if np.any(rounded < INT32_MIN) or np.any(rounded > INT32_MAX):
        raise OverflowError(f"{name}: quantized bias exceeds signed INT32.")

    q = rounded.astype(np.int32)
    restored = q.astype(np.float64) * scale
    error = restored - bias
    stats = {
        "shape": list(bias.shape),
        "count": int(bias.size),
        "source_dtype": "float32",
        "quantized_dtype": "int32",
        "scale": float(scale),
        "quantized_min": int(np.min(q)),
        "quantized_max": int(np.max(q)),
        "max_abs_error": float(np.max(np.abs(error))),
        "mean_abs_error": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(error**2))),
    }
    return q, stats


def encode_positive_multiplier(real_ratio: float) -> dict:
    """Encode ratio as M / 2**shift with signed-INT32 M, maximizing precision."""
    if real_ratio <= 0.0 or not np.isfinite(real_ratio):
        raise ValueError(f"Invalid requantization ratio: {real_ratio}")

    # Largest possible shift gives the best precision while M remains positive
    # signed INT32. For this model the expected Conv ratio is well below 1.
    for shift in range(31, -1, -1):
        multiplier = int(np.rint(real_ratio * (1 << shift)))
        if 0 < multiplier <= INT32_MAX:
            represented = multiplier / float(1 << shift)
            return {
                "multiplier": multiplier,
                "right_shift": shift,
                "real_ratio": float(real_ratio),
                "represented_ratio": float(represented),
                "absolute_ratio_error": float(abs(represented - real_ratio)),
                "relative_ratio_error": float(abs(represented - real_ratio) / real_ratio),
                "formula": (
                    "round_to_nearest_ties_even("
                    "(relu_accumulator * multiplier) / 2**right_shift)"
                ),
                "intermediate_product_dtype": "signed int64",
            }

    raise OverflowError("Requantization ratio cannot be represented with INT32 multiplier.")


def main():
    for required in (CHECKPOINT_PATH, WEIGHT_REPORT_PATH, CALIBRATION_REPORT_PATH):
        if not required.exists():
            raise FileNotFoundError(f"Required input missing: {required}")

    weight_report = read_json(WEIGHT_REPORT_PATH)
    calibration = read_json(CALIBRATION_REPORT_PATH)

    if int(weight_report.get("total_parameters", -1)) != 210:
        raise RuntimeError("Stage 2C.1 report does not verify exactly 210 parameters.")
    if calibration.get("dataset_split", {}).get("test_partition_used_for_calibration") is not False:
        raise RuntimeError("Calibration report must confirm that the test set was not used.")

    input_scale = float(calibration["input_quantization"]["scale"])
    activation_scale = float(calibration["activation_quantization"]["selected_scale"])
    if not np.isclose(input_scale, 1.0 / 127.0, rtol=0.0, atol=1e-15):
        raise ValueError(f"Unexpected input scale {input_scale}; expected 1/127.")
    if activation_scale <= 0.0 or not np.isfinite(activation_scale):
        raise ValueError(f"Invalid activation scale {activation_scale}.")

    checkpoint = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=True)
    model = TinyCNN()
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    if count_parameters(model) != 210:
        raise RuntimeError("Loaded model does not contain exactly 210 parameters.")

    state = model.state_dict()
    conv_weight = state["conv.weight"].detach().cpu().numpy().astype(np.float32)
    conv_bias = state["conv.bias"].detach().cpu().numpy().astype(np.float32)
    fc_weight = state["fc.weight"].detach().cpu().numpy().astype(np.float32)
    fc_bias = state["fc.bias"].detach().cpu().numpy().astype(np.float32)

    expected = {
        "conv.weight": ((2, 1, 3, 3), conv_weight),
        "conv.bias": ((2,), conv_bias),
        "fc.weight": ((10, 18), fc_weight),
        "fc.bias": ((10,), fc_bias),
    }
    for name, (shape, value) in expected.items():
        if value.shape != shape:
            raise ValueError(f"{name}: expected shape {shape}, got {value.shape}.")

    conv_w_q, conv_w_scale, conv_w_stats = quantize_symmetric(conv_weight, "conv.weight")
    fc_w_q, fc_w_scale, fc_w_stats = quantize_symmetric(fc_weight, "fc.weight")

    conv_acc_scale = input_scale * conv_w_scale
    fc_acc_scale = activation_scale * fc_w_scale

    conv_b_q, conv_b_stats = quantize_bias(conv_bias, conv_acc_scale, "conv.bias")
    fc_b_q, fc_b_stats = quantize_bias(fc_bias, fc_acc_scale, "fc.bias")

    conv_ratio = conv_acc_scale / activation_scale
    conv_requant = encode_positive_multiplier(conv_ratio)

    # Conservative absolute bounds for the full supported INT8 operand ranges.
    max_product = 127 * 127
    conv_mac_bound = 9 * max_product
    fc_mac_bound = 18 * max_product
    conv_bias_bound = int(np.max(np.abs(conv_b_q.astype(np.int64))))
    fc_bias_bound = int(np.max(np.abs(fc_b_q.astype(np.int64))))
    conv_acc_bound = conv_mac_bound + conv_bias_bound
    fc_acc_bound = fc_mac_bound + fc_bias_bound
    if conv_acc_bound > INT32_MAX or fc_acc_bound > INT32_MAX:
        raise OverflowError("Conservative accumulator bound exceeds signed INT32.")

    QUANT_DIR.mkdir(parents=True, exist_ok=True)
    arrays = {
        "conv_weights_int8.npy": conv_w_q,
        "conv_bias_int32.npy": conv_b_q,
        "fc_weights_int8.npy": fc_w_q,
        "fc_bias_int32.npy": fc_b_q,
    }
    for filename, array in arrays.items():
        np.save(QUANT_DIR / filename, array)

    params = {
        "stage": "2C.3",
        "checkpoint": CHECKPOINT_PATH.name,
        "architecture": checkpoint.get("architecture"),
        "parameter_count": count_parameters(model),
        "rounding": "round-to-nearest, ties-to-even (NumPy rint)",
        "weight_quantization": {
            "method": "symmetric per-layer",
            "zero_point": 0,
            "qmin": WEIGHT_QMIN,
            "qmax": WEIGHT_QMAX,
            "conv_scale": conv_w_scale,
            "fc_scale": fc_w_scale,
        },
        "input_quantization": {
            "dtype": "signed int8",
            "qmin": ACTIVATION_QMIN,
            "qmax": ACTIVATION_QMAX,
            "zero_point": 0,
            "scale": input_scale,
            "preprocessing": "pixel / 16.0, then round(normalized_pixel / input_scale)",
        },
        "conv": {
            "input_scale": input_scale,
            "weight_scale": conv_w_scale,
            "accumulator_scale": conv_acc_scale,
            "bias_scale": conv_acc_scale,
            "activation_output_scale": activation_scale,
            "activation_qmin": ACTIVATION_QMIN,
            "activation_qmax": ACTIVATION_QMAX,
            "bias_dtype": "int32",
            "accumulator_dtype": "int32",
            "requantization": conv_requant,
            "operation_order": (
                "INT32 MAC + INT32 bias -> ReLU in accumulator domain -> "
                "fixed-point requantize -> saturate to [0,127]"
            ),
        },
        "maxpool": {
            "input_scale": activation_scale,
            "output_scale": activation_scale,
            "dtype": "int8",
            "note": "MaxPool selects one of its inputs; no rescaling is required.",
        },
        "fc": {
            "input_scale": activation_scale,
            "weight_scale": fc_w_scale,
            "accumulator_scale": fc_acc_scale,
            "bias_scale": fc_acc_scale,
            "bias_dtype": "int32",
            "accumulator_dtype": "int32",
            "output_dtype": "int32",
            "output_scale": fc_acc_scale,
            "note": (
                "A single FC weight scale is shared by all 10 classes, "
                "so raw INT32 scores can be compared directly by Argmax."
            ),
        },
        "formats": {
            "input": "signed int8, values 0..127",
            "weights": "signed int8, values -127..127",
            "product": "signed int16",
            "bias": "signed int32",
            "accumulator": "signed int32",
            "conv_activation": "signed int8, values 0..127",
            "fc_scores": "signed int32",
        },
        "array_files": list(arrays.keys()),
    }

    report = {
        "stage": "2C.3",
        "description": "Per-layer symmetric INT8 weights and INT32 bias quantization",
        "parameter_count": count_parameters(model),
        "tensors": {
            "conv.weight": conv_w_stats,
            "conv.bias": conv_b_stats,
            "fc.weight": fc_w_stats,
            "fc.bias": fc_b_stats,
        },
        "scales": {
            "input_scale": input_scale,
            "conv_weight_scale": conv_w_scale,
            "conv_accumulator_scale": conv_acc_scale,
            "conv_activation_scale": activation_scale,
            "fc_weight_scale": fc_w_scale,
            "fc_accumulator_scale": fc_acc_scale,
        },
        "conv_requantization": conv_requant,
        "accumulator_safety": {
            "max_int8_product_magnitude": max_product,
            "conv_mac_bound_before_bias": conv_mac_bound,
            "conv_max_abs_quantized_bias": conv_bias_bound,
            "conv_conservative_accumulator_bound": conv_acc_bound,
            "fc_mac_bound_before_bias": fc_mac_bound,
            "fc_max_abs_quantized_bias": fc_bias_bound,
            "fc_conservative_accumulator_bound": fc_acc_bound,
            "signed_int32_max": INT32_MAX,
            "conv_int32_safe": conv_acc_bound <= INT32_MAX,
            "fc_int32_safe": fc_acc_bound <= INT32_MAX,
        },
        "exported_arrays": {
            filename: {
                "shape": list(array.shape),
                "dtype": str(array.dtype),
                "count": int(array.size),
            }
            for filename, array in arrays.items()
        },
        "notes": [
            "This stage quantizes parameters; it does not yet claim INT8 inference accuracy.",
            "Integer inference and FP32-vs-INT8 evaluation are Stages 2C.4 and 2C.5.",
            "Conv requantization multiplies a nonnegative post-ReLU accumulator by an INT32 multiplier using an INT64 intermediate.",
            "The Integer Golden Model and RTL must implement the recorded ties-to-even right-shift rule identically.",
            "Hexadecimal .mem export is reserved for Stage 2C.6.",
        ],
    }

    (QUANT_DIR / "quantization_params.json").write_text(
        json.dumps(params, indent=2), encoding="utf-8"
    )
    (QUANT_DIR / "quantization_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )

    print("=" * 72)
    print("Stage 2C.3 — INT8 Weight & INT32 Bias Quantization")
    print("=" * 72)
    print(f"Parameters               : {count_parameters(model)}/210")
    print(f"Input scale (Sx)         : {input_scale:.12f}")
    print(f"Conv weight scale        : {conv_w_scale:.12f}")
    print(f"Conv activation scale    : {activation_scale:.12f}")
    print(f"FC weight scale          : {fc_w_scale:.12f}")
    print(f"Conv requant multiplier  : {conv_requant['multiplier']}")
    print(f"Conv requant right shift : {conv_requant['right_shift']}")
    print(f"Conv accumulator bound   : {conv_acc_bound} (INT32 safe)")
    print(f"FC accumulator bound     : {fc_acc_bound} (INT32 safe)")
    print("-" * 72)
    for name, stats in (
        ("conv.weight", conv_w_stats),
        ("conv.bias", conv_b_stats),
        ("fc.weight", fc_w_stats),
        ("fc.bias", fc_b_stats),
    ):
        print(
            f"{name:12s} | shape={str(tuple(stats['shape'])):12s} | "
            f"{stats['quantized_dtype']:4s} | "
            f"range=[{stats['quantized_min']}, {stats['quantized_max']}] | "
            f"max_abs_error={stats['max_abs_error']:.8f}"
        )
    print("-" * 72)
    print(f"Quantization parameters : {QUANT_DIR / 'quantization_params.json'}")
    print(f"Quantization report     : {QUANT_DIR / 'quantization_report.json'}")
    print("Quantization PASS: 210 parameters quantized and INT32 bounds verified.")
    print("Note: INT8 inference accuracy has not yet been evaluated.")


if __name__ == "__main__":
    main()
