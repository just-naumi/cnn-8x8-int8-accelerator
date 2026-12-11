"""Melatih model TinyCNN menggunakan dataset Scikit-learn Digits (8x8)."""

import csv  # Mengimpor modul csv untuk menulis file tabel .csv (contoh: training_history.csv)
import json  # Mengimpor modul json untuk menulis file konfigurasi/metrik .json
import random  # Mengimpor modul random bawaan Python untuk mengatur angka acak
from pathlib import Path  # Mengimpor Path agar penulisan alamat folder/file rapi di Windows maupun Linux

import numpy as np  # Mengimpor NumPy (disingkat np) untuk mengolah array angka
import torch  # Mengimpor PyTorch untuk membuat dan melatih neural network
from sklearn.datasets import load_digits  # Mengambil fungsi pemuat dataset angka tulisan tangan 8x8
from sklearn.model_selection import train_test_split  # Fungsi untuk membagi dataset menjadi data latih & uji
from torch import nn  # Mengimpor modul layer & loss function dari PyTorch
from torch.utils.data import DataLoader, TensorDataset  # Pembungkus data agar mudah dibaca per batch

from cnn_model import TinyCNN, count_parameters  # Mengambil kelas TinyCNN & fungsi hitung parameter dari file sebelah

SEED = 42  # Angka kunci acak tetap. Contoh: dengan seed=42, hasil acak hari ini sama persis dengan besok
TEST_SIZE = 0.20  # Proporsi data uji = 20% (360 gambar), sisanya 80% (1.437 gambar) untuk training
BATCH_SIZE = 64  # Sekali langkah training memproses 64 gambar sekaligus
EPOCHS = 40  # Seluruh data training diulang sebanyak 40 putaran (epoch)
LEARNING_RATE = 0.01  # Ukuran langkah update bobot; terlalu besar bisa meleset, terlalu kecil lambat
OUTPUT_DIR = Path(__file__).resolve().parent / "artifacts"  # Path ke folder model/artifacts/


def set_seed(seed):  # Fungsi untuk mengunci semua generator angka acak
    """Mengunci random seed untuk Python, NumPy, dan PyTorch agar eksperimen deterministik."""
    random.seed(seed)  # Mengunci acak bawaan Python
    np.random.seed(seed)  # Mengunci acak milik NumPy
    torch.manual_seed(seed)  # Mengunci acak milik PyTorch (misal inisialisasi bobot awal)


def load_data():  # Fungsi untuk menyiapkan data training dan testing siap pakai
    """Memuat dataset Digits, menormalisasi piksel, membagi 80/20, dan membuat DataLoader."""
    digits = load_digits()  # Memuat 1.797 gambar angka 8x8 dari scikit-learn
    # Mengubah piksel 0..16 menjadi float32 rentang 0.0..1.0. Contoh: piksel 8 / 16.0 = 0.5
    x = digits.images.astype(np.float32) / 16.0
    y = digits.target.astype(np.int64)  # Mengambil label jawaban asli (0..9) bertipe integer 64-bit

    # Membagi data jadi 80% latih & 20% uji; stratify=y menjaga jumlah angka 0..9 seimbang di keduanya
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=TEST_SIZE, random_state=SEED, stratify=y
    )

    # x_train[:, None, :, :] menyisipkan dimensi channel=1: dari [1437, 8, 8] menjadi [1437, 1, 8, 8]
    train_ds = TensorDataset(
        torch.from_numpy(x_train[:, None, :, :]),  # Ubah array NumPy gambar latih jadi Tensor PyTorch
        torch.from_numpy(y_train),                 # Ubah array NumPy label latih jadi Tensor PyTorch
    )
    test_ds = TensorDataset(
        torch.from_numpy(x_test[:, None, :, :]),   # Ubah array NumPy gambar uji jadi Tensor PyTorch
        torch.from_numpy(y_test),                  # Ubah array NumPy label uji jadi Tensor PyTorch
    )

    # Mengembalikan DataLoader train (diacak tiap epoch), DataLoader test (tidak diacak), dan jumlah sampelnya
    return (
        DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True),   # Contoh: tiap batch berisi 64 gambar acak
        DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False),   # Data test berurutan agar konsisten
        len(y_train),  # Jumlah data latih (1437)
        len(y_test),   # Jumlah data uji (360)
    )


def evaluate(model, loader, criterion):  # Fungsi untuk mengukur loss & akurasi model pada satu DataLoader
    """Menguji akurasi dan loss model tanpa mengubah bobot (mode evaluasi)."""
    model.eval()  # Memindahkan model ke mode evaluasi (tidak melakukan update bobot)
    loss_sum = 0.0  # Penampung total nilai error (loss) dari seluruh batch
    correct = 0  # Penampung jumlah tebakan yang benar
    total = 0  # Penampung total gambar yang sudah diuji

    with torch.no_grad():  # Mematikan pencatatan gradien agar komputasi lebih cepat & hemat RAM
        for images, labels in loader:  # Mengambil gambar & label batch demi batch dari loader
            logits = model(images)  # Menjalankan forward pass -> keluar skor 10 kelas, contoh shape [64, 10]
            loss_sum += criterion(logits, labels).item() * labels.size(0)  # Akumulasi loss dikali jumlah gambar batch
            # logits.argmax(1) mencari indeks skor tertinggi per gambar; == labels cek apakah cocok dengan jawaban asli
            correct += (logits.argmax(1) == labels).sum().item()  # Tambahkan jumlah tebakan benar di batch ini
            total += labels.size(0)  # Tambahkan jumlah gambar di batch ini ke total

    return loss_sum / total, correct / total  # Mengembalikan rata-rata loss dan akurasi (misal 0.9333 = 93.33%)


def main():  # Fungsi utama yang dijalankan saat script dieksekusi
    """Fungsi utama untuk menjalankan proses training dari awal sampai menyimpan artefak."""
    set_seed(SEED)  # Kunci seed agar hasil training selalu konsisten
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)  # Buat folder model/artifacts jika belum ada
    train_loader, test_loader, n_train, n_test = load_data()  # Siapkan data latih & uji

    model = TinyCNN()  # Buat objek model TinyCNN dengan bobot awal acak
    if count_parameters(model) != 210:  # Pastikan jumlah parameter tepat 210 sesuai spesifikasi hardware
        raise RuntimeError(f"Expected 210 parameters, got {count_parameters(model)}")

    criterion = nn.CrossEntropyLoss()  # Fungsi loss standar untuk klasifikasi banyak kelas (angka 0..9)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)  # Algoritma Adam untuk memperbarui bobot
    history = []  # List kosong untuk mencatat loss & akurasi tiap epoch

    print("Dataset: scikit-learn Digits (8x8, 10 classes)")  # Cetak info dataset ke layar
    print(f"Train: {n_train} | Test: {n_test} | Parameters: {count_parameters(model)}")  # Cetak jumlah data & parameter

    for epoch in range(1, EPOCHS + 1):  # Ulangi proses belajar dari epoch 1 sampai 40
        model.train()  # Aktifkan mode training
        loss_sum = 0.0  # Reset penampung total loss untuk epoch ini
        correct = 0  # Reset jumlah tebakan benar untuk epoch ini
        total = 0  # Reset jumlah gambar terproses untuk epoch ini

        for images, labels in train_loader:  # Ambil 1 batch (64 gambar) dari data training
            optimizer.zero_grad()  # Hapus sisa gradien dari batch sebelumnya agar tidak menumpuk
            logits = model(images)  # Hitung prediksi model untuk batch ini
            loss = criterion(logits, labels)  # Hitung seberapa jauh prediksi meleset dari label asli
            loss.backward()  # Hitung gradien (arah perbaikan tiap bobot) secara otomatis
            optimizer.step()  # Ubah nilai bobot model sedikit demi sedikit agar loss mengecil
            loss_sum += loss.item() * labels.size(0)  # Catat total loss batch ini
            correct += (logits.argmax(1) == labels).sum().item()  # Hitung berapa tebakan yang benar
            total += labels.size(0)  # Tambah jumlah sampel yang sudah diproses

        train_loss = loss_sum / total  # Hitung rata-rata loss training pada epoch ini
        train_acc = correct / total  # Hitung akurasi training pada epoch ini
        test_loss, test_acc = evaluate(model, test_loader, criterion)  # Ukur performa pada data uji (360 gambar)
        row = {  # Simpan metrik epoch ini ke dalam dictionary
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_acc,
            "test_loss": test_loss,
            "test_accuracy": test_acc,
        }
        history.append(row)  # Masukkan dictionary epoch ini ke list history
        print(  # Cetak progres epoch ke terminal, contoh: Epoch 40/40 | train loss 0.1884 acc 94.02% | ...
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"train loss {train_loss:.4f} acc {train_acc:.2%} | "
            f"test loss {test_loss:.4f} acc {test_acc:.2%}"
        )

    checkpoint = OUTPUT_DIR / "tiny_cnn_float.pth"  # Tentukan path file checkpoint model
    torch.save(  # Simpan bobot model dan info penting ke file .pth
        {
            "model_state_dict": model.state_dict(),  # Kamus berisi seluruh 210 nilai bobot & bias hasil training
            "architecture": "Conv(1->2,3x3)-ReLU-MaxPool(2x2)-Flatten-FC(18->10)",  # Catatan arsitektur
            "seed": SEED,  # Catatan seed yang dipakai
            "input_normalization": "pixel / 16.0",  # Catatan cara normalisasi input
            "parameter_count": count_parameters(model),  # Catatan jumlah parameter (210)
        },
        checkpoint,
    )

    # Buka file training_history.csv untuk menulis riwayat loss & akurasi semua epoch
    with (OUTPUT_DIR / "training_history.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=history[0].keys())  # Buat penulis CSV berdasarkan nama kolom
        writer.writeheader()  # Tulis baris judul kolom (epoch, train_loss, ...)
        writer.writerows(history)  # Tulis seluruh 40 baris riwayat training

    metrics = {  # Susun ringkasan metrik akhir dalam bentuk dictionary
        "dataset": "scikit-learn Digits",
        "train_samples": n_train,
        "test_samples": n_test,
        "split": "80/20 (not stratified)",
        "random_state": SEED,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "parameter_count": count_parameters(model),
        "final_train_accuracy": history[-1]["train_accuracy"],  # history[-1] artinya ambil epoch paling akhir
        "final_test_accuracy": history[-1]["test_accuracy"],
        "final_train_loss": history[-1]["train_loss"],
        "final_test_loss": history[-1]["test_loss"],
        "checkpoint": checkpoint.name,
    }
    metrics["split"] = "80/20 stratified"  # Perbarui teks split agar sesuai kondisi asli (stratify=y)
    # Ubah dictionary metrics menjadi teks JSON rapi (indent=2) lalu tulis ke training_metrics.json
    (OUTPUT_DIR / "training_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    print("\nTraining complete. Artifacts saved to:", OUTPUT_DIR)  # Kabari user training selesai


if __name__ == "__main__":  # Cek apakah file ini dijalankan langsung (bukan di-import oleh file lain)
    main()  # Jalankan fungsi main()
