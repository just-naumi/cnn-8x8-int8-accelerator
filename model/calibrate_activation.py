"""Tahap 2C.2: Mengkalibrasi rentang aktivasi Conv+ReLU untuk inference INT8.

Proses kalibrasi hanya memakai data training (1.437 gambar) dari pembagian 80/20
yang sama seperti train_cnn.py. Data test tidak boleh dipakai untuk menentukan skala.

Kebijakan baseline:
- Input dinormalisasi (pixel / 16.0) dan dipetakan ke signed INT8 [0, 127].
- Aktivasi Conv+ReLU memakai zero_point=0 dan disimpan pada rentang [0, 127].
- Satu skala aktivasi dipakai bersama oleh kedua channel output Conv.
- Skala baseline dipilih dari nilai maksimum aktivasi yang teramati saat kalibrasi.
- Kandidat skala berbasis percentile ikut dicatat untuk bahan perbandingan nanti.
"""

import json  # Mengimpor modul json untuk menyimpan laporan kalibrasi ke calibration_report.json
from pathlib import Path  # Mengimpor Path untuk mengelola alamat folder & file

import numpy as np  # Mengimpor NumPy untuk statistik, pembulatan (rint), dan pembatasan nilai (clip)
import torch  # Mengimpor PyTorch untuk menjalankan model FP32
from sklearn.datasets import load_digits  # Mengimpor fungsi pemuat dataset Digits 8x8
from sklearn.model_selection import train_test_split  # Mengimpor fungsi pembagi data train/test
from torch.utils.data import DataLoader, TensorDataset  # Pembungkus data agar bisa diproses per batch

from cnn_model import TinyCNN  # Mengimpor arsitektur TinyCNN dari model/cnn_model.py

SEED = 42  # Kunci acak agar pembagian data sama persis dengan train_cnn.py
TEST_SIZE = 0.20  # 20% test (tidak dipakai di sini), 80% train (1.437 gambar dipakai kalibrasi)
BATCH_SIZE = 128  # Proses 128 gambar sekaligus per batch saat kalibrasi
QMIN = 0  # Batas bawah bilangan bulat hasil aktivasi ReLU (karena ReLU tidak pernah negatif)
QMAX = 127  # Batas atas bilangan bulat signed INT8 (rentang positif maksimal INT8 = 127)

BASE_DIR = Path(__file__).resolve().parent  # Folder model/
CHECKPOINT_PATH = BASE_DIR / "artifacts" / "tiny_cnn_float.pth"  # File model FP32 terlatih
OUTPUT_DIR = BASE_DIR / "artifacts" / "quantized"  # Folder output kuantisasi
REPORT_PATH = OUTPUT_DIR / "calibration_report.json"  # Path file laporan kalibrasi


def load_calibration_loader():  # Fungsi untuk memuat khusus data training (1.437 gambar) untuk kalibrasi
    """Memuat hanya bagian training (80%); data test diabaikan agar kalibrasi tidak bocor."""
    digits = load_digits()  # Ambil dataset Digits (1.797 gambar 8x8)
    images = digits.images.astype(np.float32) / 16.0  # Normalisasi piksel 0..16 ke 0.0..1.0
    labels = digits.target.astype(np.int64)  # Ambil label angka 0..9

    # Bagi data 80/20; _x_test dan _y_test diberi '_' karena sengaja diabaikan (tidak dipakai kalibrasi)
    x_train, _x_test, y_train, _y_test = train_test_split(
        images,
        labels,
        test_size=TEST_SIZE,
        random_state=SEED,
        stratify=labels,
    )

    dataset = TensorDataset(  # Bungkus array NumPy menjadi dataset PyTorch
        torch.from_numpy(x_train[:, None, :, :]),  # Bentuk diubah jadi [1437, 1, 8, 8]
        torch.from_numpy(y_train),                 # Label [1437]
    )
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)  # Buat DataLoader tanpa acak
    return loader, len(x_train)  # Kembalikan loader dan jumlah sampel kalibrasi (1437)


def load_trained_model():  # Fungsi untuk memuat model TinyCNN beserta bobot terlatihnya
    """Memuat model TinyCNN dengan bobot FP32 dari checkpoint hasil train_cnn.py."""
    if not CHECKPOINT_PATH.exists():  # Pastikan file checkpoint tersedia
        raise FileNotFoundError(
            f"Checkpoint not found: {CHECKPOINT_PATH}. Run train_cnn.py first."
        )

    checkpoint = torch.load(  # Baca file .pth ke memori CPU
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=True,
    )

    model = TinyCNN()  # Buat kerangka model kosong
    model.load_state_dict(checkpoint["model_state_dict"])  # Isi bobotnya dari checkpoint
    model.eval()  # Masuk mode evaluasi
    return model, checkpoint  # Kembalikan objek model & isi metadata checkpoint


def summarize(values: np.ndarray) -> dict:  # Fungsi untuk menghitung statistik lengkap dari array aktivasi
    """Menghitung statistik deskriptif (min, max, mean, std, percentile, jumlah nol) dari array."""
    values = np.asarray(values, dtype=np.float64).reshape(-1)  # Ratakan array jadi 1D float64 agar presisi
    if values.size == 0:  # Tolak jika array kosong
        raise ValueError("Cannot summarize an empty activation array.")
    if not np.isfinite(values).all():  # Tolak jika ada nilai rusak (NaN atau Tak Hingga/Inf)
        raise ValueError("Activation tensor contains NaN or Inf.")

    return {  # Kembalikan kamus berisi berbagai metrik statistik
        "count": int(values.size),                             # Total jumlah angka yang dianalisis (misal 103464)
        "min": float(np.min(values)),                          # Nilai minimum (setelah ReLU harus 0.0)
        "max": float(np.max(values)),                          # Nilai maksimum (misal 9.7436)
        "mean": float(np.mean(values)),                        # Rata-rata
        "std": float(np.std(values)),                          # Standar deviasi
        "percentile_50": float(np.percentile(values, 50)),     # Nilai tengah (50% data di bawah angka ini)
        "percentile_90": float(np.percentile(values, 90)),     # 90% data berada di bawah angka ini
        "percentile_99": float(np.percentile(values, 99)),     # 99% data berada di bawah angka ini
        "percentile_99_9": float(np.percentile(values, 99.9)), # 99.9% data berada di bawah angka ini
        "percentile_99_99": float(np.percentile(values, 99.99)), # 99.99% data berada di bawah angka ini
        "zero_count": int(np.count_nonzero(values == 0.0)),    # Jumlah elemen yang bernilai tepat 0.0
        "zero_fraction": float(np.mean(values == 0.0)),        # Proporsi elemen bernilai 0.0 (misal 0.10 = 10%)
    }


def quantize_relu(values: np.ndarray, scale: float) -> tuple[np.ndarray, int]:  # Simulasi ubah float ReLU ke INT8 [0, 127]
    """Mengubah nilai float ReLU menjadi integer [0, 127] dan menghitung jumlah nilai yang terpotong (saturasi)."""
    if scale <= 0.0 or not np.isfinite(scale):  # Pastikan skala valid (lebih besar dari 0)
        raise ValueError(f"Invalid activation scale: {scale}")

    # Bagi nilai float dengan skala lalu bulatkan ke integer terdekat (ties-to-even).
    # Contoh: jika values=3.0 dan scale=0.0767 -> 3.0 / 0.0767 = 39.11 -> np.rint() = 39.0
    unbounded = np.rint(np.asarray(values, dtype=np.float64) / scale)
    # Hitung ada berapa angka yang melewati batas [0, 127] sebelum dipotong (saturasi)
    saturation_count = int(np.count_nonzero((unbounded < QMIN) | (unbounded > QMAX)))
    # Potong (clip) agar semua nilai berada di [0, 127], misal 130 -> 127, lalu ubah tipe jadi int16
    quantized = np.clip(unbounded, QMIN, QMAX).astype(np.int16)
    return quantized, saturation_count  # Kembalikan hasil integer & jumlah yang terpotong


def main():  # Fungsi utama Tahap 2C.2
    """Menjalankan seluruh gambar kalibrasi melewati Conv+ReLU+MaxPool dan menghitung skala INT8."""
    loader, calibration_samples = load_calibration_loader()  # Muat 1.437 gambar training
    model, checkpoint = load_trained_model()  # Muat model FP32 terlatih

    relu_chunks = []  # List penampung hasil output Conv+ReLU dari setiap batch
    pool_chunks = []  # List penampung hasil output MaxPool dari setiap batch

    with torch.inference_mode():  # Mode inference paling cepat (tidak menyimpan gradien sama sekali)
        for images, _labels in loader:  # Proses batch demi batch (abaikan label karena kalibrasi tidak butuh label)
            conv_output = model.conv(images)      # Jalankan layer Conv 3x3 -> bentuk [batch, 2, 6, 6]
            relu_output = model.relu(conv_output) # Jalankan ReLU (negatif -> 0) -> bentuk [batch, 2, 6, 6]
            pool_output = model.pool(relu_output) # Jalankan MaxPool 2x2 -> bentuk [batch, 2, 3, 3]

            # Validasi bentuk tensor Conv+ReLU agar sesuai spesifikasi (2 channel, 6x6)
            if tuple(relu_output.shape[1:]) != (2, 6, 6):
                raise RuntimeError(
                    f"Unexpected Conv+ReLU shape: {tuple(relu_output.shape)}"
                )
            # Validasi bentuk tensor MaxPool agar sesuai spesifikasi (2 channel, 3x3)
            if tuple(pool_output.shape[1:]) != (2, 3, 3):
                raise RuntimeError(
                    f"Unexpected MaxPool shape: {tuple(pool_output.shape)}"
                )

            relu_chunks.append(relu_output.cpu().numpy())  # Simpan hasil ReLU batch ini sebagai array NumPy
            pool_chunks.append(pool_output.cpu().numpy())  # Simpan hasil MaxPool batch ini sebagai array NumPy

    relu_values = np.concatenate(relu_chunks, axis=0)  # Gabung semua batch ReLU jadi [1437, 2, 6, 6]
    pool_values = np.concatenate(pool_chunks, axis=0)  # Gabung semua batch MaxPool jadi [1437, 2, 3, 3]

    relu_flat = relu_values.reshape(-1).astype(np.float64)  # Ratakan [1437, 2, 6, 6] jadi 103.464 angka
    pool_flat = pool_values.reshape(-1).astype(np.float64)  # Ratakan [1437, 2, 3, 3] jadi 25.866 angka

    # Pastikan hasil ReLU tidak ada NaN/Inf dan tidak ada angka negatif
    if not np.isfinite(relu_flat).all() or np.min(relu_flat) < 0.0:
        raise RuntimeError("Conv+ReLU output must be finite and nonnegative.")

    relu_stats = summarize(relu_flat)  # Hitung statistik seluruh 103.464 nilai aktivasi Conv+ReLU
    pool_stats = summarize(pool_flat)  # Hitung statistik seluruh 25.866 nilai aktivasi MaxPool
    observed_max = float(np.max(relu_flat))  # Ambil nilai terbesar yang pernah muncul (misal 9.743658)

    if observed_max <= 0.0:  # Jika semua aktivasi 0, skala tidak bisa dihitung (pembagian nol)
        raise RuntimeError(
            "Observed Conv+ReLU maximum is zero; cannot derive an INT8 scale."
        )

    # Hitung skala aktivasi bersama: S_a = A_max / 127. Contoh: 9.743658 / 127 = 0.0767217
    selected_scale = observed_max / QMAX
    # Uji kuantisasi pada seluruh 103.464 aktivasi untuk memastikan rentang [0, 127] dan cek saturasinya
    quantized, saturation_count = quantize_relu(relu_flat, selected_scale)

    per_channel = {}  # Kamus untuk menyimpan statistik Channel 0 dan Channel 1 secara terpisah
    for channel in range(2):  # Loop channel=0 dan channel=1
        per_channel[f"channel_{channel}"] = summarize(
            relu_values[:, channel, :, :]  # Ambil seluruh data khusus untuk channel tersebut
        )

    # Susun seluruh informasi kalibrasi ke dalam dictionary report untuk disimpan ke JSON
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
            "scale": 1.0 / QMAX,  # Skala input S_x = 1/127 ≈ 0.007874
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
        "reference_scale_candidates": {  # Alternatif skala jika ingin dibandingkan di Tahap 2C.5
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

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)  # Buat folder model/artifacts/quantized/ jika belum ada
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")  # Tulis dictionary report ke file JSON

    print("=" * 72)  # Cetak header ringkasan di terminal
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
    print("Per-channel Conv+ReLU ranges:")  # Cetak statistik ringkas tiap channel
    for name, stats in per_channel.items():
        print(
            f"{name}: min={stats['min']:.8f}, "
            f"max={stats['max']:.8f}, "
            f"p99.9={stats['percentile_99_9']:.8f}"
        )
    print("-" * 72)
    print(f"Calibration report saved to: {REPORT_PATH}")
    print("Calibration PASS: activation statistics and INT8 scale generated.")


if __name__ == "__main__":  # Jalankan main() hanya saat file dieksekusi langsung
    main()
