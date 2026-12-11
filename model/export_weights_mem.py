"""Tahap 2C.6: Mengekspor bobot INT8 dan bias INT32 dari .npy menjadi file HEX (.mem) untuk RTL.

Keempat file .mem yang dihasilkan memakai format hexadecimal two's complement
(2 digit HEX untuk INT8, 8 digit HEX untuk INT32) agar bisa langsung dimuat
oleh modul weight_rom.sv menggunakan perintah $readmemh di SystemVerilog.
"""

import json  # Mengimpor modul json untuk menyimpan laporan ekspor weight_export_report.json
from pathlib import Path  # Mengimpor Path untuk mengelola alamat file/folder lintas OS

import numpy as np  # Mengimpor NumPy untuk memuat file .npy hasil Tahap 2C.3

# ============================================================
# 1. KONFIGURASI PATH
# ============================================================
BASE_DIR = Path(__file__).resolve().parent  # Folder tempat script berada (model/)
QUANT_DIR = BASE_DIR / "artifacts" / "quantized"  # Folder model/artifacts/quantized/
REPORT_PATH = QUANT_DIR / "weight_export_report.json"  # Lokasi file laporan JSON Tahap 2C.6

# ============================================================
# 2. SPESIFIKASI EKSPOR MEMORI (.npy -> .mem)
# ============================================================
# Daftar 4 tensor yang wajib diekspor beserta bentuk, tipe data, lebar bit, dan rumus alamatnya
EXPORT_SPECS = [
    {
        "input": "conv_weights_int8.npy",   # File sumber 18 bobot Conv
        "output": "conv_weights_int8.mem",  # File tujuan HEX 8-bit
        "shape": (2, 1, 3, 3),              # Bentuk wajib: 2 filter, 1 channel, kernel 3x3
        "dtype": np.dtype(np.int8),         # Tipe sumber wajib signed INT8
        "bits": 8,                          # Lebar 1 word memori = 8 bit (2 digit HEX)
        "mapping": "C-order: output_channel, input_channel, kernel_y, kernel_x",
        "address_formula": "oc*9 + ky*3 + kx",  # Alamat 0..8 = Filter 0, alamat 9..17 = Filter 1
    },
    {
        "input": "conv_bias_int32.npy",     # File sumber 2 bias Conv
        "output": "conv_bias_int32.mem",    # File tujuan HEX 32-bit
        "shape": (2,),                      # Bentuk wajib: 2 bias
        "dtype": np.dtype(np.int32),        # Tipe sumber wajib signed INT32
        "bits": 32,                         # Lebar 1 word memori = 32 bit (8 digit HEX)
        "mapping": "C-order: output_channel",
        "address_formula": "oc",            # Alamat 0 = Filter 0, alamat 1 = Filter 1
    },
    {
        "input": "fc_weights_int8.npy",     # File sumber 180 bobot FC
        "output": "fc_weights_int8.mem",    # File tujuan HEX 8-bit
        "shape": (10, 18),                  # Bentuk wajib: 10 kelas, 18 fitur per kelas
        "dtype": np.dtype(np.int8),         # Tipe sumber wajib signed INT8
        "bits": 8,                          # Lebar 1 word memori = 8 bit (2 digit HEX)
        "mapping": "C-order: class, feature",
        "address_formula": "class*18 + feature",  # Alamat 0..17 = kelas 0, ..., 162..179 = kelas 9
    },
    {
        "input": "fc_bias_int32.npy",       # File sumber 10 bias FC
        "output": "fc_bias_int32.mem",      # File tujuan HEX 32-bit
        "shape": (10,),                     # Bentuk wajib: 10 bias
        "dtype": np.dtype(np.int32),        # Tipe sumber wajib signed INT32
        "bits": 32,                         # Lebar 1 word memori = 32 bit (8 digit HEX)
        "mapping": "C-order: class",
        "address_formula": "class",         # Alamat 0..9 = kelas 0..9
    },
]


# ============================================================
# 3. KONVERSI SIGNED INTEGER <-> TWO'S COMPLEMENT HEX
# ============================================================
def signed_to_hex(value: int, bits: int) -> str:  # Mengubah integer bertanda menjadi string HEX two's complement
    """Mengonversi integer bertanda (bits-bit) menjadi string HEX huruf besar tanpa awalan 0x.

    Contoh INT8 (bits=8):
    - signed_to_hex(10, 8)  -> '0A'
    - signed_to_hex(-1, 8)  -> 'FF' (karena -1 & 0xFF = 255 = 0xFF)
    Contoh INT32 (bits=32):
    - signed_to_hex(-1, 32) -> 'FFFFFFFF'
    """
    min_val = -(1 << (bits - 1))     # Batas bawah signed (INT8: -128, INT32: -2147483648)
    max_val = (1 << (bits - 1)) - 1  # Batas atas signed (INT8: +127, INT32: +2147483647)
    value = int(value)               # Pastikan bertipe Python int
    if value < min_val or value > max_val:  # Tolak jika nilai di luar rentang bit yang ditentukan
        raise ValueError(f"Value {value} out of range for signed {bits}-bit [{min_val}, {max_val}]")

    mask = (1 << bits) - 1           # Bitmask semua bit=1 (INT8: 0xFF, INT32: 0xFFFFFFFF)
    hex_digits = bits // 4           # 1 digit HEX mewakili 4 bit (8 bit = 2 digit, 32 bit = 8 digit)
    # value & mask mengubah bilangan negatif menjadi pola bit two's complement, lalu format jadi HEX
    return f"{value & mask:0{hex_digits}X}"


def hex_to_signed(hex_str: str, bits: int) -> int:  # Kebalikan dari signed_to_hex untuk verifikasi round-trip
    """Mengubah kembali string HEX two's complement menjadi integer bertanda untuk validasi.

    Contoh: hex_to_signed('FF', 8) -> 255 >= 128 -> 255 - 256 = -1.
    """
    raw = int(hex_str.strip(), 16)   # Ubah string HEX menjadi integer unsigned
    sign_bit = 1 << (bits - 1)       # Bit paling kiri (MSB), contoh INT8: 128 (0x80)
    if raw & sign_bit:               # Jika bit tanda menyala (1), nilainya negatif
        return raw - (1 << bits)     # Kurangi 2^bits untuk mendapat nilai negatif aslinya
    return raw                       # Jika bit tanda 0, nilainya positif


def main():  # Fungsi utama Tahap 2C.6
    """Membaca 4 file .npy, mengekspor ke 4 file .mem, memvalidasi round-trip, dan menulis laporan JSON."""
    QUANT_DIR.mkdir(parents=True, exist_ok=True)  # Pastikan folder output quantized/ ada

    report_entries = {}  # Kamus penampung rincian ekspor untuk setiap file
    total_exported = 0   # Penghitung total parameter yang diekspor (wajib 210)

    print("=" * 72)
    print("Stage 2C.6 — Weight Export (.mem for SystemVerilog $readmemh)")
    print("=" * 72)

    for spec in EXPORT_SPECS:  # Proses keempat file satu per satu
        in_path = QUANT_DIR / spec["input"]    # Path file .npy sumber
        out_path = QUANT_DIR / spec["output"]  # Path file .mem tujuan

        if not in_path.exists():  # Pastikan file .npy hasil Tahap 2C.3 sudah tersedia
            raise FileNotFoundError(f"Missing quantized array: {in_path}")

        arr = np.load(in_path, allow_pickle=False)  # Muat array dari file .npy
        if arr.shape != spec["shape"]:  # Verifikasi ukuran tensor sesuai spesifikasi
            raise ValueError(f"{spec['input']}: expected shape {spec['shape']}, got {arr.shape}")
        if arr.dtype != spec["dtype"]:  # Verifikasi tipe data (int8 atau int32)
            raise TypeError(f"{spec['input']}: expected dtype {spec['dtype']}, got {arr.dtype}")

        # Ratakan array dalam urutan C-order (baris demi baris) agar sesuai rumus alamat RTL
        flat_values = [int(v) for v in arr.reshape(-1, order="C")]
        # Konversi setiap angka menjadi string HEX two's complement
        hex_lines = [signed_to_hex(v, spec["bits"]) for v in flat_values]

        # Tulis semua baris HEX ke file .mem (1 word per baris, diakhiri newline)
        out_path.write_text("\n".join(hex_lines) + "\n", encoding="utf-8")

        # --- Validasi Round-Trip: baca kembali file .mem dan bandingkan dengan nilai .npy asli ---
        written_lines = out_path.read_text(encoding="utf-8").splitlines()
        expected_digits = spec["bits"] // 4
        if len(written_lines) != len(flat_values):  # Jumlah baris wajib sama persis dengan jumlah parameter
            raise AssertionError(f"Line count mismatch in {out_path.name}")
        if any(len(line) != expected_digits for line in written_lines):  # Panjang digit HEX wajib seragam
            raise AssertionError(f"HEX width mismatch in {out_path.name}")

        # Ubah kembali setiap baris HEX menjadi signed integer lalu bandingkan dengan flat_values
        decoded = [hex_to_signed(line, spec["bits"]) for line in written_lines]
        if decoded != flat_values:
            raise AssertionError(f"Round-trip verification failed for {out_path.name}")

        total_exported += len(flat_values)  # Tambahkan ke total parameter terekspor
        report_entries[spec["output"]] = {
            "source_file": spec["input"],
            "shape": list(spec["shape"]),
            "count": len(flat_values),
            "bits": spec["bits"],
            "hex_digits": expected_digits,
            "mapping": spec["mapping"],
            "address_formula": spec["address_formula"],
            "min_value": min(flat_values),
            "max_value": max(flat_values),
            "sample_hex_first_3": hex_lines[:3],  # Contoh 3 baris pertama untuk inspeksi cepat
            "round_trip_verified": True,
        }

        print(
            f"{spec['output']:24s} | words={len(flat_values):3d} | {spec['bits']:2d}-bit "
            f"({expected_digits} hex) | range=[{min(flat_values)}, {max(flat_values)}] | round-trip PASS"
        )

    if total_exported != 210:  # Pastikan total seluruh file tepat 210 parameter
        raise RuntimeError(f"Expected 210 total exported parameters, got {total_exported}")

    report = {  # Susun laporan JSON lengkap Tahap 2C.6
        "stage": "2C.6",
        "description": "Export quantized INT8 weights and INT32 biases to SystemVerilog .mem files",
        "total_parameters_exported": total_exported,
        "format": "two's complement hexadecimal (1 word per line, $readmemh compatible)",
        "files": report_entries,
        "all_round_trip_verified": True,
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")  # Simpan laporan JSON

    print("-" * 72)
    print(f"Total parameters exported : {total_exported}/210")
    print(f"Export report JSON        : {REPORT_PATH}")
    print("Weight Export PASS: all .mem files generated and round-trip verified.")


if __name__ == "__main__":  # Jalankan main() hanya jika file ini dieksekusi langsung
    main()
