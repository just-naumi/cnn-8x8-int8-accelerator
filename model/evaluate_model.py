"""Mengevaluasi checkpoint model yang sudah dilatih dan mengekspor prediksi serta confusion matrix."""

import csv  # Mengimpor modul csv untuk menyimpan daftar hasil tebakan per gambar
from pathlib import Path  # Mengimpor Path untuk mengelola alamat file/folder

import numpy as np  # Mengimpor NumPy untuk mengolah array dan menyimpan confusion matrix
import torch  # Mengimpor PyTorch untuk memuat model dan menjalankan prediksi
from sklearn.datasets import load_digits  # Memuat dataset Digits 8x8
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix  # Fungsi penghitung metrik uji
from sklearn.model_selection import train_test_split  # Memisahkan data uji yang sama persis dengan saat training

from cnn_model import TinyCNN  # Mengambil kerangka arsitektur TinyCNN

SEED = 42  # Harus sama dengan train_cnn.py agar data test yang diambil tidak tertukar dengan data train
TEST_SIZE = 0.20  # Proporsi data test = 20% (360 gambar)
ARTIFACT_DIR = Path(__file__).resolve().parent / "artifacts"  # Folder model/artifacts/
CHECKPOINT = ARTIFACT_DIR / "tiny_cnn_float.pth"  # Lokasi file bobot hasil training


def main():  # Fungsi utama untuk mengevaluasi model pada data test
    """Memuat model terlatih, menguji pada data test, lalu menyimpan laporan CSV."""
    if not CHECKPOINT.exists():  # Cek apakah file tiny_cnn_float.pth sudah ada
        raise FileNotFoundError("Run train_cnn.py first; checkpoint is missing.")  # Hentikan program jika belum ada

    digits = load_digits()  # Muat seluruh 1.797 gambar Digits
    x = digits.images.astype(np.float32) / 16.0  # Normalisasi piksel 0..16 menjadi 0.0..1.0
    y = digits.target.astype(np.int64)  # Ambil label asli (0..9)
    # Tanda '_' mengabaikan x_train & y_train karena di sini kita hanya butuh x_test & y_test
    _, x_test, _, y_test = train_test_split(
        x, y, test_size=TEST_SIZE, random_state=SEED, stratify=y
    )

    model = TinyCNN()  # Buat kerangka model TinyCNN (bobot masih acak)
    saved = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)  # Baca file checkpoint dari disk ke CPU
    model.load_state_dict(saved["model_state_dict"])  # Masukkan bobot terlatih dari checkpoint ke dalam model
    model.eval()  # Aktifkan mode evaluasi (bukan training)

    with torch.no_grad():  # Matikan perhitungan gradien karena kita hanya menebak, bukan melatih
        # Tambah dimensi channel=1 ([360, 1, 8, 8]) lalu masukkan ke model -> keluar 10 skor per gambar ([360, 10])
        logits = model(torch.from_numpy(x_test[:, None, :, :]))
        # Ambil indeks skor tertinggi tiap gambar (dim=1) sebagai angka tebakan. Contoh: [0.1, ..., 9.2, ...] -> 7
        predictions = logits.argmax(dim=1).numpy()

    accuracy = accuracy_score(y_test, predictions)  # Hitung persentase tebakan benar (contoh: 0.9333 = 93.33%)
    # Buat tabel 10x10 yang membandingkan label asli (baris) vs tebakan model (kolom)
    matrix = confusion_matrix(y_test, predictions, labels=list(range(10)))

    print(f"Test accuracy: {accuracy:.2%}")  # Cetak akurasi dalam format persen (2 angka di belakang koma)
    print("\nClassification report:")  # Cetak judul laporan presisi/recall per angka 0..9
    print(classification_report(y_test, predictions, labels=list(range(10)), zero_division=0))  # Cetak rincian metrik
    print("Confusion matrix (rows=true class, columns=predicted class):")  # Penjelasan baris=asli, kolom=prediksi
    print(matrix)  # Cetak matriks 10x10 ke terminal

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)  # Pastikan folder artifacts ada
    # Buka file test_predictions.csv untuk mencatat tebakan setiap gambar uji
    with (ARTIFACT_DIR / "test_predictions.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)  # Buat objek penulis CSV
        writer.writerow(["sample_index", "true_label", "predicted_label", "correct"])  # Tulis nama kolom
        # Loop berpasangan antara jawaban asli (truth) dan tebakan (pred) untuk 360 gambar
        for i, (truth, pred) in enumerate(zip(y_test, predictions)):
            # Tulis 1 baris, contoh: 0,7,7,1 (gambar ke-0, asli 7, ditebak 7, benar=1)
            writer.writerow([i, int(truth), int(pred), int(truth == pred)])

    # Simpan matriks 10x10 ke confusion_matrix.csv dengan pemisah koma dan format bilangan bulat (%d)
    np.savetxt(ARTIFACT_DIR / "confusion_matrix.csv", matrix, delimiter=",", fmt="%d")
    print(f"\nEvaluation files saved in: {ARTIFACT_DIR}")  # Tampilkan lokasi folder hasil evaluasi


if __name__ == "__main__":  # Jalankan main() hanya jika file dieksekusi langsung
    main()
