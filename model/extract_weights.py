"""Tahap 2C.1: Mengambil dan memverifikasi seluruh bobot serta bias FP32 dari tiny_cnn_float.pth."""

import json  # Mengimpor modul json untuk menyimpan laporan ekstraksi bobot
from pathlib import Path  # Mengimpor Path untuk mengelola alamat file/folder

import numpy as np  # Mengimpor NumPy untuk menghitung statistik (min, max, rata-rata) dan mencetak array
import torch  # Mengimpor PyTorch untuk membaca file checkpoint .pth

from cnn_model import TinyCNN, count_parameters  # Mengambil kelas model & penghitung parameter

BASE_DIR = Path(__file__).resolve().parent  # Folder tempat script ini berada (model/)
CHECKPOINT_PATH = BASE_DIR / "artifacts" / "tiny_cnn_float.pth"  # File model hasil training Tahap 2B
QUANT_DIR = BASE_DIR / "artifacts" / "quantized"  # Folder tujuan untuk laporan & hasil kuantisasi

# Daftar ukuran (shape) wajib untuk setiap parameter agar cocok dengan arsitektur hardware
EXPECTED_SHAPES = {
    "conv.weight": (2, 1, 3, 3),  # 2 filter Conv, 1 channel input, ukuran 3x3 -> 2*1*3*3 = 18 bobot
    "conv.bias": (2,),            # 2 nilai bias (1 untuk Filter 0, 1 untuk Filter 1)
    "fc.weight": (10, 18),        # 10 kelas angka (0..9), masing-masing punya 18 bobot -> 10*18 = 180 bobot
    "fc.bias": (10,),             # 10 nilai bias untuk masing-masing kelas angka (0..9)
}


def tensor_stats(arr: np.ndarray) -> dict:  # Fungsi untuk menghitung statistik dasar dari sebuah array bobot/bias
    """Menghitung ringkasan statistik (min, max, abs_max, rata-rata, std) dari sebuah array."""
    return {
        "shape": list(arr.shape),              # Ubah tuple ukuran jadi list agar bisa disimpan ke JSON, misal [2, 1, 3, 3]
        "numel": int(arr.size),                # Jumlah total angka di dalam array, misal 18
        "dtype": str(arr.dtype),               # Nama tipe data, misal "float32"
        "min": float(arr.min()),               # Nilai terkecil di dalam array
        "max": float(arr.max()),               # Nilai terbesar di dalam array
        "abs_max": float(np.max(np.abs(arr))), # Nilai mutlak terbesar, contoh: dari [-2.1, 1.3] -> abs_max = 2.1
        "mean": float(arr.mean()),             # Nilai rata-rata
        "std": float(arr.std()),               # Standar deviasi (sebaran nilai)
    }


def main():  # Fungsi utama Tahap 2C.1
    """Memuat checkpoint, memeriksa bentuk & jumlah 210 parameter, lalu menyimpan laporan JSON."""
    if not CHECKPOINT_PATH.exists():  # Pastikan file tiny_cnn_float.pth sudah ada
        raise FileNotFoundError(f"Checkpoint not found: {CHECKPOINT_PATH}")

    ckpt = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=True)  # Baca isi checkpoint ke CPU
    state_dict = ckpt["model_state_dict"]  # Ambil kamus bobot & bias dari dalam checkpoint

    model = TinyCNN()  # Buat kerangka model TinyCNN
    model.load_state_dict(state_dict)  # Coba pasang bobot ke model untuk memastikan cocok
    total_params = count_parameters(model)  # Hitung total parameter
    if total_params != 210:  # Wajib tepat 210 parameter sesuai spesifikasi
        raise RuntimeError(f"Expected 210 parameters, got {total_params}")

    QUANT_DIR.mkdir(parents=True, exist_ok=True)  # Buat folder model/artifacts/quantized/ jika belum ada

    report = {  # Siapkan dictionary laporan yang akan disimpan ke JSON
        "checkpoint": str(CHECKPOINT_PATH.name),
        "architecture": ckpt.get("architecture"),
        "seed": ckpt.get("seed"),
        "input_normalization": ckpt.get("input_normalization"),
        "total_parameters": total_params,
        "layers": {},  # Diisi statistik tiap layer di dalam loop di bawah
    }

    print("=" * 68)  # Cetak garis pembatas judul sepanjang 68 karakter '='
    print("Stage 2C.1 — FP32 Weight Extraction Report")  # Judul laporan di terminal
    print("=" * 68)
    print(f"Checkpoint   : {CHECKPOINT_PATH}")  # Tampilkan lokasi file checkpoint
    print(f"Architecture : {report['architecture']}")  # Tampilkan ringkasan arsitektur
    print(f"Total Params : {total_params}")  # Tampilkan total parameter (210)
    print("-" * 68)

    extracted_total = 0  # Penghitung jumlah parameter yang berhasil dicek
    for name, expected_shape in EXPECTED_SHAPES.items():  # Loop 4 kelompok parameter (conv.weight, conv.bias, fc.weight, fc.bias)
        if name not in state_dict:  # Jika ada kunci parameter yang hilang, hentikan program dengan error
            raise KeyError(f"Missing parameter '{name}' in checkpoint")

        # Lepas dari grafik PyTorch (.detach()), pindahkan ke CPU, ubah jadi NumPy array float32
        arr = state_dict[name].detach().cpu().numpy().astype(np.float32)
        if tuple(arr.shape) != expected_shape:  # Cek apakah dimensinya cocok dengan EXPECTED_SHAPES
            raise ValueError(
                f"Shape mismatch for {name}: expected {expected_shape}, got {arr.shape}"
            )

        stats = tensor_stats(arr)  # Hitung statistik min, max, abs_max, dll.
        report["layers"][name] = stats  # Simpan statistik layer ini ke dalam dictionary laporan
        extracted_total += stats["numel"]  # Tambahkan jumlah elemen layer ini ke penghitung total
        print(  # Cetak 1 baris ringkasan untuk layer ini
            f"{name:12s} | shape={str(tuple(arr.shape)):12s} | numel={stats['numel']:3d} | "
            f"min={stats['min']:+.5f} | max={stats['max']:+.5f} | abs_max={stats['abs_max']:.5f}"
        )

    if extracted_total != 210:  # Pastikan hasil penjumlahan seluruh layer tepat 210
        raise RuntimeError(f"Extracted parameter count mismatch: {extracted_total} != 210")

    print("-" * 68)
    print("Conv Filter 0 (3x3):")  # Cetak isi matriks bobot 3x3 milik Filter 0
    print(np.array2string(state_dict["conv.weight"][0, 0].numpy(), precision=5, suppress_small=True))
    print("Conv Filter 1 (3x3):")  # Cetak isi matriks bobot 3x3 milik Filter 1
    print(np.array2string(state_dict["conv.weight"][1, 0].numpy(), precision=5, suppress_small=True))
    print("Conv Biases:", np.array2string(state_dict["conv.bias"].numpy(), precision=5))  # Cetak 2 bias Conv
    print("FC Biases  :", np.array2string(state_dict["fc.bias"].numpy(), precision=5))  # Cetak 10 bias FC

    report_path = QUANT_DIR / "weight_extraction_report.json"  # Tentukan path output JSON
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")  # Simpan laporan ke file JSON
    print("-" * 68)
    print(f"Verification PASS: {extracted_total}/210 parameters extracted cleanly.")  # Konfirmasi semua sukses
    print(f"Report saved to: {report_path}")  # Tampilkan lokasi file JSON yang tersimpan


if __name__ == "__main__":  # Jalankan main() jika file dieksekusi langsung
    main()
