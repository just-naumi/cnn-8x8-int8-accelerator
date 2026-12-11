"""Tahap 2C.5: Membandingkan akurasi & prediksi model INT8 (Golden Model) terhadap model FP32.

Script ini membaca hasil prediksi FP32 (test_predictions.csv) dan INT8
(integer_golden_predictions.csv), memverifikasi kecocokan 360 sampel uji,
menghitung agreement, delta akurasi, precision/recall/F1, confusion matrix,
serta mencatat sampel mana saja yang prediksinya berubah setelah kuantisasi.
"""

import csv  # Mengimpor csv untuk membaca file prediksi & menulis changed_predictions.csv
import json  # Mengimpor json untuk menyimpan laporan evaluasi akhir quantized_evaluation_report.json
from pathlib import Path  # Mengimpor Path untuk mengelola alamat file/folder lintas OS

import numpy as np  # Mengimpor NumPy untuk array label & menyimpan confusion matrix CSV
from sklearn.metrics import (  # Mengimpor fungsi metrik evaluasi dari scikit-learn
    accuracy_score,
    classification_report,
    confusion_matrix,
)

BASE = Path(__file__).resolve().parent  # Folder tempat script berada (model/)
ART = BASE / "artifacts"  # Folder model/artifacts/
QUANT = ART / "quantized"  # Folder model/artifacts/quantized/

FP32_FILE = ART / "test_predictions.csv"  # File prediksi model FP32 (Tahap 2B)
INT8_FILE = QUANT / "integer_golden_predictions.csv"  # File prediksi model INT8 (Tahap 2C.4)

REPORT_OUT = QUANT / "quantized_evaluation_report.json"  # Output laporan evaluasi lengkap JSON
FP32_CM_OUT = QUANT / "fp32_confusion_matrix.csv"  # Output confusion matrix 10x10 FP32
INT8_CM_OUT = QUANT / "int8_confusion_matrix.csv"  # Output confusion matrix 10x10 INT8
CHANGED_OUT = QUANT / "changed_predictions.csv"  # Output daftar sampel yang prediksinya berubah

CLASSES = 10  # Jumlah kelas angka (0 sampai 9)
EXPECTED = 360  # Jumlah sampel test yang wajib ada (20% dari 1.797 gambar Digits)


def read_predictions(path: Path, check_scores: bool = False) -> dict[int, dict]:  # Membaca & memvalidasi CSV prediksi
    """Membaca file prediksi CSV dan memvalidasi indeks, label, serta konsistensi argmax skor."""
    if not path.exists():  # Pastikan file CSV input tersedia
        raise FileNotFoundError(f"Missing file: {path}")

    result = {}  # Kamus penampung hasil per sample_index (0..359)
    with path.open("r", newline="", encoding="utf-8-sig") as f:  # utf-8-sig otomatis menangani BOM jika ada
        for row in csv.DictReader(f):  # Baca baris demi baris sebagai dictionary {nama_kolom: nilai}
            idx = int(row["sample_index"])  # Nomor urut sampel uji (0..359)
            truth = int(row["true_label"])  # Label jawaban asli (0..9)
            pred = int(row["predicted_label"])  # Label tebakan model (0..9)
            correct = int(row["correct"])  # Penanda benar=1 atau salah=0

            if idx in result:  # Tolak jika ada sample_index ganda
                raise ValueError(f"Duplicate sample: {idx}")
            if not (0 <= truth < CLASSES and 0 <= pred < CLASSES):  # Label wajib di rentang 0..9
                raise ValueError(f"Invalid label at sample {idx}")
            if correct != int(truth == pred):  # Pastikan kolom correct konsisten dengan truth == pred
                raise ValueError(f"Inconsistent 'correct' flag at sample {idx}")

            entry = {"truth": truth, "pred": pred, "correct": correct}  # Simpan data inti sampel ini
            if check_scores:  # Khusus file INT8: cek 10 skor FC dan verifikasi argmax-nya cocok dengan pred
                scores = [int(row[f"score_{c}"]) for c in range(CLASSES)]  # Ambil score_0..score_9 bertipe int
                # Cari indeks skor tertinggi (seri pilih indeks terkecil, sama seperti argmax_first)
                best_idx = max(range(CLASSES), key=lambda c: (scores[c], -c))
                if best_idx != pred:  # Pastikan predicted_label benar-benar hasil argmax dari 10 skor
                    raise ValueError(
                        f"Score argmax mismatch at sample {idx}: argmax={best_idx}, pred={pred}"
                    )
                entry["scores"] = scores  # Simpan daftar 10 skor INT32

            result[idx] = entry  # Masukkan sampel ke kamus berdasarkan sample_index

    if len(result) != EXPECTED:  # Wajib tepat 360 sampel
        raise ValueError(f"Expected {EXPECTED} samples in {path}, got {len(result)}")
    if set(result.keys()) != set(range(EXPECTED)):  # Indeks wajib lengkap 0..359 tanpa lompat
        raise ValueError(f"Sample indices in {path} are not contiguous 0..{EXPECTED - 1}")
    return result  # Kembalikan kamus 360 sampel tervalidasi


def main():  # Fungsi utama Tahap 2C.5
    """Membandingkan hasil FP32 vs INT8, mencetak ringkasan, dan menyimpan seluruh artefak evaluasi."""
    fp32 = read_predictions(FP32_FILE, check_scores=False)  # Baca 360 prediksi FP32
    int8 = read_predictions(INT8_FILE, check_scores=True)   # Baca 360 prediksi INT8 + validasi skor

    y_true = []       # Daftar 360 label asli
    y_fp32 = []       # Daftar 360 prediksi FP32
    y_int8 = []       # Daftar 360 prediksi INT8
    changed_rows = [] # Daftar sampel yang prediksi INT8-nya berbeda dengan FP32
    improved = 0      # Jumlah sampel yang tadinya salah di FP32 menjadi benar di INT8
    worsened = 0      # Jumlah sampel yang tadinya benar di FP32 menjadi salah di INT8
    neutral = 0       # Jumlah sampel yang berubah kelas tetapi keduanya salah (sama-sama salah)

    for idx in range(EXPECTED):  # Loop berurutan dari sampel 0 sampai 359
        t_fp32 = fp32[idx]["truth"]
        t_int8 = int8[idx]["truth"]
        if t_fp32 != t_int8:  # Pastikan kedua file memakai gambar & label asli yang sama persis
            raise ValueError(f"True label mismatch at sample {idx}: {t_fp32} vs {t_int8}")

        p_fp32 = fp32[idx]["pred"]  # Prediksi model FP32 untuk sampel ini
        p_int8 = int8[idx]["pred"]  # Prediksi model INT8 untuk sampel ini
        y_true.append(t_fp32)
        y_fp32.append(p_fp32)
        y_int8.append(p_int8)

        if p_fp32 != p_int8:  # Jika prediksi berubah setelah kuantisasi, catat detailnya!
            fp32_ok = int(p_fp32 == t_fp32)
            int8_ok = int(p_int8 == t_fp32)
            if not fp32_ok and int8_ok:      # Salah -> Benar = Membaik (improved)
                status = "improved"
                improved += 1
            elif fp32_ok and not int8_ok:    # Benar -> Salah = Memburuk (worsened)
                status = "worsened"
                worsened += 1
            else:                            # Salah -> Salah (tebakan berbeda) = Netral
                status = "neutral"
                neutral += 1

            changed_rows.append(
                {
                    "sample_index": idx,
                    "true_label": t_fp32,
                    "fp32_pred": p_fp32,
                    "int8_pred": p_int8,
                    "fp32_correct": fp32_ok,
                    "int8_correct": int8_ok,
                    "outcome": status,
                }
            )

    y_true_arr = np.array(y_true, dtype=np.int64)  # Ubah list label asli ke array NumPy
    y_fp32_arr = np.array(y_fp32, dtype=np.int64)  # Ubah list prediksi FP32 ke array NumPy
    y_int8_arr = np.array(y_int8, dtype=np.int64)  # Ubah list prediksi INT8 ke array NumPy

    fp32_correct = int(np.sum(y_fp32_arr == y_true_arr))  # Jumlah tebakan benar FP32 (336)
    int8_correct = int(np.sum(y_int8_arr == y_true_arr))  # Jumlah tebakan benar INT8 (335)
    fp32_acc = float(accuracy_score(y_true_arr, y_fp32_arr))  # Akurasi FP32 (0.9333...)
    int8_acc = float(accuracy_score(y_true_arr, y_int8_arr))  # Akurasi INT8 (0.93055...)
    delta_pp = (int8_acc - fp32_acc) * 100.0  # Selisih akurasi dalam percentage points (-0.28 pp)

    agree_count = int(np.sum(y_fp32_arr == y_int8_arr))  # Jumlah prediksi FP32 & INT8 yang sama persis (357)
    agree_rate = agree_count / EXPECTED  # Rasio kesepakatan (357/360 = 99.17%)

    labels_list = list(range(CLASSES))  # Daftar kelas [0, 1, ..., 9]
    fp32_cm = confusion_matrix(y_true_arr, y_fp32_arr, labels=labels_list)  # Matriks 10x10 FP32
    int8_cm = confusion_matrix(y_true_arr, y_int8_arr, labels=labels_list)  # Matriks 10x10 INT8

    # Hitung precision, recall, dan f1-score tiap kelas dalam bentuk dictionary untuk disimpan ke JSON
    fp32_cls = classification_report(
        y_true_arr, y_fp32_arr, labels=labels_list, output_dict=True, zero_division=0
    )
    int8_cls = classification_report(
        y_true_arr, y_int8_arr, labels=labels_list, output_dict=True, zero_division=0
    )

    QUANT.mkdir(parents=True, exist_ok=True)  # Pastikan folder quantized/ ada
    # Simpan kedua confusion matrix 10x10 ke CSV dalam format integer (%d)
    np.savetxt(FP32_CM_OUT, fp32_cm, delimiter=",", fmt="%d")
    np.savetxt(INT8_CM_OUT, int8_cm, delimiter=",", fmt="%d")

    # Simpan daftar prediksi yang berubah ke changed_predictions.csv
    with CHANGED_OUT.open("w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "sample_index",
            "true_label",
            "fp32_pred",
            "int8_pred",
            "fp32_correct",
            "int8_correct",
            "outcome",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(changed_rows)

    # Susun seluruh hasil evaluasi ke dalam laporan JSON resmi Tahap 2C.5
    report = {
        "stage": "2C.5",
        "description": "INT8 Integer Golden Model evaluation and FP32 comparison",
        "samples": EXPECTED,
        "fp32": {
            "correct": fp32_correct,
            "incorrect": EXPECTED - fp32_correct,
            "accuracy": fp32_acc,
            "accuracy_percent": round(fp32_acc * 100.0, 2),
            "classification_report": fp32_cls,
        },
        "int8": {
            "correct": int8_correct,
            "incorrect": EXPECTED - int8_correct,
            "accuracy": int8_acc,
            "accuracy_percent": round(int8_acc * 100.0, 2),
            "classification_report": int8_cls,
        },
        "comparison": {
            "accuracy_delta_pp": round(delta_pp, 2),
            "agreement_count": agree_count,
            "agreement_rate": agree_rate,
            "agreement_percent": round(agree_rate * 100.0, 2),
            "changed_count": len(changed_rows),
            "improved_count": improved,
            "worsened_count": worsened,
            "neutral_count": neutral,
            "changed_samples": changed_rows,
        },
        "outputs": {
            "fp32_confusion_matrix": FP32_CM_OUT.name,
            "int8_confusion_matrix": INT8_CM_OUT.name,
            "changed_predictions": CHANGED_OUT.name,
        },
    }
    REPORT_OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")  # Tulis laporan JSON

    # Cetak ringkasan hasil evaluasi ke terminal
    print("=" * 72)
    print("Stage 2C.5 — INT8 Evaluation & FP32 Comparison")
    print("=" * 72)
    print(f"FP32 accuracy       : {fp32_acc:.2%} ({fp32_correct}/{EXPECTED})")
    print(f"INT8 accuracy       : {int8_acc:.2%} ({int8_correct}/{EXPECTED})")
    print(f"Accuracy delta      : {delta_pp:+.2f} percentage points")
    print(f"Prediction agreement: {agree_count}/{EXPECTED} ({agree_rate:.2%})")
    print(f"Changed predictions : {len(changed_rows)}")
    print(f"Improved            : {improved}")
    print(f"Worsened            : {worsened}")
    print("-" * 72)
    print(f"Report JSON         : {REPORT_OUT}")
    print(f"FP32 CM CSV         : {FP32_CM_OUT}")
    print(f"INT8 CM CSV         : {INT8_CM_OUT}")
    print(f"Changed samples CSV : {CHANGED_OUT}")
    print("Evaluation PASS")


if __name__ == "__main__":  # Jalankan main() hanya jika file ini dieksekusi langsung
    main()
