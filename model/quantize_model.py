"""Tahap 2C.3: Mengkuantisasi bobot (INT8) dan bias (INT32) TinyCNN untuk inference integer.

Script ini memakai kuantisasi simetris per-layer untuk bobot (INT8), bias INT32,
dan multiplier/right-shift fixed-point untuk requantization Conv.
Hasilnya diekspor menjadi array NumPy (.npy) untuk Integer Golden Model (Tahap 2C.4).
Ekspor file hexadecimal (.mem) untuk RTL baru dilakukan di Tahap 2C.6.
"""

import json  # Mengimpor modul json untuk membaca laporan sebelumnya & menyimpan parameter kuantisasi
from pathlib import Path  # Mengimpor Path agar alamat file & folder mudah dikelola lintas OS

import numpy as np  # Mengimpor NumPy untuk perhitungan skala, pembulatan (rint), dan penyimpanan .npy
import torch  # Mengimpor PyTorch untuk memuat file checkpoint tiny_cnn_float.pth

from cnn_model import TinyCNN, count_parameters  # Mengambil kelas model & penghitung parameter

BASE_DIR = Path(__file__).resolve().parent  # Folder tempat script berada (model/)
ARTIFACT_DIR = BASE_DIR / "artifacts"  # Folder model/artifacts/
QUANT_DIR = ARTIFACT_DIR / "quantized"  # Folder model/artifacts/quantized/

CHECKPOINT_PATH = ARTIFACT_DIR / "tiny_cnn_float.pth"  # Model FP32 hasil training
WEIGHT_REPORT_PATH = QUANT_DIR / "weight_extraction_report.json"  # Laporan Tahap 2C.1
CALIBRATION_REPORT_PATH = QUANT_DIR / "calibration_report.json"  # Laporan Tahap 2C.2

WEIGHT_QMIN, WEIGHT_QMAX = -127, 127  # Batas bobot signed INT8 simetris (-127 s.d. +127)
ACTIVATION_QMIN, ACTIVATION_QMAX = 0, 127  # Batas aktivasi ReLU (nonnegatif: 0 s.d. 127)
INT32_MIN, INT32_MAX = -(2**31), 2**31 - 1  # Batas bilangan signed INT32 (-2.147.483.648 s.d. +2.147.483.647)


def read_json(path: Path) -> dict:  # Fungsi pembantu untuk membaca file JSON menjadi dictionary Python
    if not path.exists():  # Jika file tidak ditemukan, hentikan program dengan pesan error jelas
        raise FileNotFoundError(f"Required report not found: {path}")
    with path.open("r", encoding="utf-8") as handle:  # Buka file dengan encoding UTF-8
        return json.load(handle)  # Ubah isi teks JSON menjadi dictionary Python


def quantize_symmetric(values: np.ndarray, name: str):  # Mengubah bobot FP32 menjadi signed INT8 [-127, 127]
    """Kuantisasi simetris per-layer dengan zero_point=0 dan rentang [-127, 127]."""
    values = np.asarray(values, dtype=np.float64)  # Konversi ke float64 agar perhitungan skala sangat presisi
    if values.size == 0 or not np.isfinite(values).all():  # Pastikan array tidak kosong & tidak ada NaN/Inf
        raise ValueError(f"{name}: empty tensor or NaN/Inf detected.")

    abs_max = float(np.max(np.abs(values)))  # Cari nilai absolut terbesar. Contoh: Conv abs_max = 2.62397
    if abs_max <= 0.0:  # Jika semua bobot bernilai 0, skala tidak bisa dihitung
        raise ValueError(f"{name}: all-zero tensor; scale is undefined.")

    scale = abs_max / WEIGHT_QMAX  # Hitung skala bobot: S_w = abs_max / 127. Contoh: 2.62397 / 127 = 0.020661
    # Bagi bobot dengan skala, bulatkan ke integer terdekat (ties-to-even), batasi [-127, 127], ubah ke int8
    # Contoh: bobot 0.77815 / 0.020661 = 37.66 -> dibulatkan jadi 38 (int8)
    q = np.clip(np.rint(values / scale), WEIGHT_QMIN, WEIGHT_QMAX).astype(np.int8)
    restored = q.astype(np.float64) * scale  # Ubah kembali ke float untuk mengukur seberapa besar selisihnya
    error = restored - values  # Hitung selisih (error kuantisasi) antara bobot asli dan bobot INT8

    stats = {  # Kumpulkan statistik hasil kuantisasi untuk laporan JSON
        "shape": list(values.shape),                   # Bentuk tensor, misal [2, 1, 3, 3]
        "count": int(values.size),                     # Jumlah elemen, misal 18
        "source_dtype": "float32",                     # Tipe data asal
        "quantized_dtype": "int8",                     # Tipe data hasil kuantisasi
        "qmin": WEIGHT_QMIN,                           # -127
        "qmax": WEIGHT_QMAX,                           # 127
        "zero_point": 0,                               # Simetris selalu memiliki zero_point = 0
        "scale": scale,                                # Skala S_w yang dipakai
        "source_min": float(np.min(values)),           # Nilai FP32 terkecil
        "source_max": float(np.max(values)),           # Nilai FP32 terbesar
        "source_abs_max": abs_max,                     # Nilai mutlak FP32 terbesar
        "quantized_min": int(np.min(q)),               # Nilai INT8 terkecil setelah dikuantisasi
        "quantized_max": int(np.max(q)),               # Nilai INT8 terbesar setelah dikuantisasi
        "max_abs_error": float(np.max(np.abs(error))), # Kesalahan pembulatan terbesar
        "mean_abs_error": float(np.mean(np.abs(error))), # Rata-rata kesalahan pembulatan
        "rmse": float(np.sqrt(np.mean(error**2))),     # Root Mean Square Error
    }
    return q, scale, stats  # Kembalikan array INT8, nilai skala, dan statistiknya


def quantize_bias(bias: np.ndarray, scale: float, name: str):  # Mengubah bias FP32 menjadi signed INT32
    """Mengkuantisasi bias ke INT32 memakai skala accumulator (input_scale * weight_scale)."""
    bias = np.asarray(bias, dtype=np.float64)  # Konversi bias ke float64
    if scale <= 0.0 or not np.isfinite(scale):  # Pastikan skala bias > 0
        raise ValueError(f"{name}: invalid bias scale {scale}.")
    if bias.size == 0 or not np.isfinite(bias).all():  # Pastikan bias valid
        raise ValueError(f"{name}: empty bias or NaN/Inf detected.")

    # Bagi bias dengan skala accumulator lalu bulatkan ke integer terdekat
    # Contoh: bias -0.99191 / 0.000162686 = -6097.07 -> dibulatkan jadi -6097
    rounded = np.rint(bias / scale)
    if np.any(rounded < INT32_MIN) or np.any(rounded > INT32_MAX):  # Pastikan muat di signed INT32
        raise OverflowError(f"{name}: quantized bias exceeds signed INT32.")

    q = rounded.astype(np.int32)  # Simpan sebagai signed INT32
    restored = q.astype(np.float64) * scale  # Kembalikan ke float untuk cek error pembulatan
    error = restored - bias  # Hitung error pembulatan bias
    stats = {  # Statistik kuantisasi bias untuk laporan JSON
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
    return q, stats  # Kembalikan array bias INT32 dan statistiknya


def encode_positive_multiplier(real_ratio: float) -> dict:  # Mengubah rasio desimal R menjadi M / 2^shift
    """Mengubah rasio real_ratio menjadi M / 2**shift dengan M bertipe signed-INT32 agar akurat di RTL."""
    if real_ratio <= 0.0 or not np.isfinite(real_ratio):  # Pastikan rasio > 0
        raise ValueError(f"Invalid requantization ratio: {real_ratio}")

    # Coba dari shift terbesar (31) turun ke 0 untuk mencari presisi paling tinggi yang masih muat di INT32
    # Contoh: R = 0.0021204744, shift=31 -> M = round(R * 2^31) = 4553684 (aman di bawah 2.147.483.647)
    for shift in range(31, -1, -1):
        multiplier = int(np.rint(real_ratio * (1 << shift)))  # 1 << shift sama dengan 2**shift
        if 0 < multiplier <= INT32_MAX:  # Jika M positif dan muat di signed INT32, langsung pakai
            represented = multiplier / float(1 << shift)  # Nilai rasio hasil aproksimasi fixed-point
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
                "intermediate_product_dtype": "signed int64",  # Perkalian 32-bit x 32-bit butuh penampung 64-bit
            }

    raise OverflowError("Requantization ratio cannot be represented with INT32 multiplier.")


def main():  # Fungsi utama Tahap 2C.3
    """Menjalankan seluruh proses kuantisasi bobot, bias, dan parameter requantization."""
    # Pastikan ketiga file prasyarat (checkpoint, laporan 2C.1, laporan 2C.2) sudah ada
    for required in (CHECKPOINT_PATH, WEIGHT_REPORT_PATH, CALIBRATION_REPORT_PATH):
        if not required.exists():
            raise FileNotFoundError(f"Required input missing: {required}")

    weight_report = read_json(WEIGHT_REPORT_PATH)  # Baca laporan ekstraksi bobot 2C.1
    calibration = read_json(CALIBRATION_REPORT_PATH)  # Baca laporan kalibrasi aktivasi 2C.2

    if int(weight_report.get("total_parameters", -1)) != 210:  # Pastikan laporan 2C.1 memverifikasi 210 parameter
        raise RuntimeError("Stage 2C.1 report does not verify exactly 210 parameters.")
    if calibration.get("dataset_split", {}).get("test_partition_used_for_calibration") is not False:
        raise RuntimeError("Calibration report must confirm that the test set was not used.")

    input_scale = float(calibration["input_quantization"]["scale"])  # Ambil S_x = 1/127 ≈ 0.007874
    activation_scale = float(calibration["activation_quantization"]["selected_scale"])  # Ambil S_a ≈ 0.076722
    if not np.isclose(input_scale, 1.0 / 127.0, rtol=0.0, atol=1e-15):  # Verifikasi S_x benar 1/127
        raise ValueError(f"Unexpected input scale {input_scale}; expected 1/127.")
    if activation_scale <= 0.0 or not np.isfinite(activation_scale):  # Verifikasi S_a valid
        raise ValueError(f"Invalid activation scale {activation_scale}.")

    checkpoint = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=True)  # Muat checkpoint FP32
    model = TinyCNN()  # Buat model TinyCNN
    model.load_state_dict(checkpoint["model_state_dict"])  # Isi bobotnya
    model.eval()  # Mode evaluasi

    if count_parameters(model) != 210:  # Pastikan tepat 210 parameter
        raise RuntimeError("Loaded model does not contain exactly 210 parameters.")

    state = model.state_dict()  # Ambil kamus seluruh tensor bobot & bias
    conv_weight = state["conv.weight"].detach().cpu().numpy().astype(np.float32)  # 18 bobot Conv
    conv_bias = state["conv.bias"].detach().cpu().numpy().astype(np.float32)      # 2 bias Conv
    fc_weight = state["fc.weight"].detach().cpu().numpy().astype(np.float32)      # 180 bobot FC
    fc_bias = state["fc.bias"].detach().cpu().numpy().astype(np.float32)          # 10 bias FC

    # Verifikasi bentuk (shape) tiap tensor sebelum dikuantisasi
    expected = {
        "conv.weight": ((2, 1, 3, 3), conv_weight),
        "conv.bias": ((2,), conv_bias),
        "fc.weight": ((10, 18), fc_weight),
        "fc.bias": ((10,), fc_bias),
    }
    for name, (shape, value) in expected.items():
        if value.shape != shape:
            raise ValueError(f"{name}: expected shape {shape}, got {value.shape}.")

    # Kuantisasi bobot Conv & FC ke signed INT8 [-127, 127]
    conv_w_q, conv_w_scale, conv_w_stats = quantize_symmetric(conv_weight, "conv.weight")
    fc_w_q, fc_w_scale, fc_w_stats = quantize_symmetric(fc_weight, "fc.weight")

    # Skala accumulator = skala input layer tersebut dikali skala bobot layer tersebut
    conv_acc_scale = input_scale * conv_w_scale      # S_acc,conv = S_x * S_w,conv
    fc_acc_scale = activation_scale * fc_w_scale     # S_acc,fc = S_a * S_w,fc

    # Kuantisasi bias Conv & FC ke signed INT32 memakai skala accumulator masing-masing
    conv_b_q, conv_b_stats = quantize_bias(conv_bias, conv_acc_scale, "conv.bias")
    fc_b_q, fc_b_stats = quantize_bias(fc_bias, fc_acc_scale, "fc.bias")

    # Hitung rasio requantization Conv (S_acc,conv / S_a) lalu ubah jadi multiplier & right-shift integer
    conv_ratio = conv_acc_scale / activation_scale
    conv_requant = encode_positive_multiplier(conv_ratio)

    # Hitung batas terburuk (worst-case) nilai accumulator untuk memastikan tidak pernah overflow INT32
    max_product = 127 * 127  # Perkalian INT8 terbesar = 127 * 127 = 16.129
    conv_mac_bound = 9 * max_product  # Conv 3x3 menjumlahkan 9 perkalian = maks 145.161
    fc_mac_bound = 18 * max_product   # FC menjumlahkan 18 perkalian = maks 290.322
    conv_bias_bound = int(np.max(np.abs(conv_b_q.astype(np.int64))))  # Bias Conv terbesar (6.097)
    fc_bias_bound = int(np.max(np.abs(fc_b_q.astype(np.int64))))      # Bias FC terbesar (726)
    conv_acc_bound = conv_mac_bound + conv_bias_bound  # Total batas Conv = 151.258
    fc_acc_bound = fc_mac_bound + fc_bias_bound        # Total batas FC = 291.048
    if conv_acc_bound > INT32_MAX or fc_acc_bound > INT32_MAX:  # Pastikan jauh di bawah 2.147.483.647
        raise OverflowError("Conservative accumulator bound exceeds signed INT32.")

    QUANT_DIR.mkdir(parents=True, exist_ok=True)  # Pastikan folder output ada
    arrays = {  # Kamus nama file dan array integer yang akan disimpan sebagai .npy
        "conv_weights_int8.npy": conv_w_q,
        "conv_bias_int32.npy": conv_b_q,
        "fc_weights_int8.npy": fc_w_q,
        "fc_bias_int32.npy": fc_b_q,
    }
    for filename, array in arrays.items():  # Simpan masing-masing array ke file .npy
        np.save(QUANT_DIR / filename, array)

    # Susun seluruh parameter kuantisasi untuk dipakai Integer Golden Model & RTL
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

    # Susun laporan evaluasi error kuantisasi & keamanan INT32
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

    # Simpan kedua file JSON ke folder model/artifacts/quantized/
    (QUANT_DIR / "quantization_params.json").write_text(
        json.dumps(params, indent=2), encoding="utf-8"
    )
    (QUANT_DIR / "quantization_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )

    # Cetak ringkasan hasil kuantisasi ke terminal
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


if __name__ == "__main__":  # Jalankan main() hanya jika file ini dieksekusi langsung
    main()
