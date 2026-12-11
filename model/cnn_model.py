"""Arsitektur Tiny CNN yang sesuai dengan spesifikasi proyek yang telah dikunci."""

import torch  # Mengimpor library utama PyTorch untuk komputasi tensor (mirip array multidimensi)
from torch import nn  # Mengimpor modul neural network (nn) yang berisi layer seperti Conv2d, ReLU, Linear


class TinyCNN(nn.Module):  # Membuat kelas model bernama TinyCNN yang mewarisi fitur dasar nn.Module dari PyTorch
    """Kelas model CNN kecil untuk mengenali angka tulisan tangan berukuran 8x8."""

    def __init__(self):  # Fungsi konstruktor: otomatis dijalankan saat kita memanggil TinyCNN()
        super().__init__()  # Menjalankan __init__ milik nn.Module agar PyTorch bisa melacak semua layer & bobot

        # Membuat layer Konvolusi 2D dengan 2 filter berukuran 3x3 tanpa padding
        # Contoh: input 1 gambar 8x8 masuk ke 2 filter 3x3 -> keluar 2 gambar fitur berukuran 6x6
        self.conv = nn.Conv2d(
            1,              # in_channels=1: jumlah channel gambar masuk (1 = grayscale/hitam-putih)
            2,              # out_channels=2: jumlah filter/pola yang dicari (menghasilkan 2 peta fitur)
            kernel_size=3,  # ukuran kotak filter 3x3 piksel
            stride=1,       # langkah geser filter: 1 piksel ke kanan / ke bawah
            padding=0,      # tidak menambah bingkai 0 di tepi gambar (8 - 3 + 1 = 6)
            bias=True,      # setiap filter punya 1 angka bias (total 2 bias)
        )

        self.relu = nn.ReLU()  # Layer aktivasi ReLU: angka negatif diubah jadi 0. Contoh: ReLU(-1.5)=0, ReLU(2.3)=2.3

        # Layer Max Pooling 2x2: mengambil angka terbesar dari tiap kotak 2x2
        # Contoh: [[1, 4], [2, 3]] -> diambil 4; ukuran 6x6 menyusut setengahnya menjadi 3x3
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # Layer Flatten: meluruskan tensor 2x3x3 menjadi 1 baris berisi 18 angka
        # Contoh: shape [1, 2, 3, 3] -> berubah menjadi [1, 18]
        self.flatten = nn.Flatten()

        # Layer Fully Connected (Linear): mengalikan 18 fitur dengan bobot lalu ditambah bias untuk 10 kelas (0..9)
        # Contoh: 18 angka masuk -> keluar 10 skor, misal skor tertinggi di indeks 7 berarti tebakannya angka 7
        self.fc = nn.Linear(18, 10, bias=True)

    def forward(self, x):  # Fungsi alur maju: menentukan urutan data x melewati layer dari awal sampai akhir
        """Alur maju (forward pass): menentukan urutan data mengalir dari input ke output."""
        x = self.conv(x)     # Langkah 1 (Conv): x dari [N, 1, 8, 8] berubah jadi [N, 2, 6, 6]
        x = self.relu(x)     # Langkah 2 (ReLU): semua angka < 0 di [N, 2, 6, 6] jadi 0
        x = self.pool(x)     # Langkah 3 (MaxPool): [N, 2, 6, 6] diperkecil jadi [N, 2, 3, 3]
        x = self.flatten(x)  # Langkah 4 (Flatten): [N, 2, 3, 3] diratakan jadi [N, 18]
        return self.fc(x)    # Langkah 5 (FC): [N, 18] dihitung menjadi 10 skor [N, 10] lalu dikembalikan


def count_parameters(model):  # Fungsi pembantu untuk menghitung total bobot + bias di dalam model
    """Menghitung total seluruh parameter (bobot + bias) di dalam model."""
    # Loop setiap tensor parameter p di model, hitung jumlah angkanya (p.numel()), lalu jumlahkan semua
    # Contoh: 18 (conv.weight) + 2 (conv.bias) + 180 (fc.weight) + 10 (fc.bias) = 210
    return sum(p.numel() for p in model.parameters())
