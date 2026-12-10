# Machine learning
Machine learning project to predict patient no-shows for medical appointments, covering data cleaning, classification modeling, and evaluation.
# Triage Keluhan Pasien ke Poli (Machine Learning)

Proyek machine learning untuk mengklasifikasikan **keluhan pasien berbahasa Indonesia** ke **poli yang tepat**: Gigi, THT, Kulit, Mata, Penyakit Dalam, Anak, dan Saraf. Proyek ini dikerjakan secara berkelompok sebagai tugas pembuatan proyek machine learning di GitHub (bidang health care).

> **Penting:** proyek ini hanya alat latihan dan **bukan alat diagnosis medis**. Jika keluhan berat atau memburuk (misalnya nyeri dada, sesak napas, batuk atau muntah darah, kejang, pingsan), segera ke IGD atau dokter.

## Latar Belakang

Banyak pasien bingung harus mendaftar ke poli yang mana. Salah memilih poli membuat pasien harus mengulang pendaftaran dan antrean menjadi lebih panjang. Proyek ini mencoba membantu langkah awal tersebut: pengguna mengetik keluhan dengan bahasa sehari-hari (misalnya "gigi ngilu dan pipi bengkak"), lalu model menyarankan poli yang paling sesuai.

Secara teknis, ini adalah masalah **klasifikasi teks multikelas** dengan 7 kelas.

## Struktur Repositori

| File | Keterangan |
|---|---|
| `keluhan_1000.csv` | Data mentah keluhan dan label poli (kolom `keluhan`, `poli`) |
| `data_bersih.csv` | Data setelah dibersihkan (kolom `keluhan`, `keluhan_bersih`, `poli`) |
| `data_uji_sulit.csv` | Set uji tambahan berisi kalimat sulit, **tidak dipakai untuk melatih** (jika ada di repo) |
| `01_data_preprocessing.ipynb` | Pemeriksaan dan pembersihan data |
| `02_model_training.ipynb` | Pelatihan, evaluasi, dan penyimpanan model |
| `model_poli.joblib` | Model hasil latih (pipeline TF-IDF dan classifier) |
| `demo.py` | Demo interaktif untuk mencoba model |

## Dataset

- Jumlah data: sekitar **1.090 keluhan** untuk **7 poli**.
- Data awal (sekitar 1.000 baris) ditulis secara manual oleh kelompok dengan bantuan AI, kemudian ditambah sekitar 90 baris setelah analisis kesalahan model (batuk berdarah, keluhan lansia, bahasa gaul dan salah ketik, keluhan pendek, dan tanda bahaya).
- **Data bersifat sintetis**, bukan rekam medis atau keluhan pasien asli. Karena itu hasil model tidak bisa langsung dianggap berlaku di klinik sebenarnya.
- Label poli ditentukan oleh penulis data berdasarkan gambaran umum pembagian poli, dan beberapa keluhan memang bisa masuk ke lebih dari satu poli (contoh: pusing berputar bisa ke THT atau Saraf).

## Alur Kerja

1. **Pemeriksaan data** (`01_data_preprocessing.ipynb`): mengecek data kosong, duplikat, dan nama label, lalu membuang duplikat dan data kosong.
2. **Pembersihan teks:** huruf kecil, penghapusan tanda baca dan angka, serta normalisasi singkatan umum (misalnya `yg` menjadi `yang`, `gk` menjadi `tidak`).
3. **Representasi teks:** TF-IDF dengan unigram dan bigram.
4. **Pelatihan** (`02_model_training.ipynb`): data dibagi 80% latih dan 20% uji (`random_state=42`, stratifikasi per poli). Dua model dibandingkan: **Multinomial Naive Bayes** dan **Logistic Regression**.
5. **Evaluasi:** akurasi, precision, recall, F1, dan confusion matrix pada data uji.
6. **Penyimpanan model** terbaik ke `model_poli.joblib`.

## Hasil Evaluasi

Data uji berisi 218 keluhan (20% dari data).

| Model | Akurasi |
|---|---|
| Multinomial Naive Bayes | 0,977 |
| **Logistic Regression** | **0,982** |

Model yang disimpan adalah Logistic Regression karena akurasinya paling tinggi. Selisih kedua model sangat kecil (sekitar satu keluhan dari 218), jadi keduanya dapat dianggap setara pada data ini.

**Detail per poli, Logistic Regression:**

| Poli | Precision | Recall | F1 | Jumlah uji |
|---|---|---|---|---|
| Anak | 1,00 | 0,93 | 0,97 | 30 |
| Gigi | 1,00 | 1,00 | 1,00 | 30 |
| Kulit | 1,00 | 1,00 | 1,00 | 30 |
| Mata | 1,00 | 1,00 | 1,00 | 30 |
| Penyakit Dalam | 0,95 | 1,00 | 0,97 | 36 |
| Saraf | 0,97 | 0,97 | 0,97 | 31 |
| THT | 0,97 | 0,97 | 0,97 | 31 |
| **Rata-rata (macro)** | **0,98** | **0,98** | **0,98** | **218** |

**Detail per poli, Naive Bayes:**

| Poli | Precision | Recall | F1 | Jumlah uji |
|---|---|---|---|---|
| Anak | 0,97 | 0,97 | 0,97 | 30 |
| Gigi | 1,00 | 1,00 | 1,00 | 30 |
| Kulit | 1,00 | 1,00 | 1,00 | 30 |
| Mata | 1,00 | 0,97 | 0,98 | 30 |
| Penyakit Dalam | 0,92 | 0,97 | 0,95 | 36 |
| Saraf | 0,97 | 0,97 | 0,97 | 31 |
| THT | 1,00 | 0,97 | 0,98 | 31 |
| **Rata-rata (macro)** | **0,98** | **0,98** | **0,98** | **218** |

### Uji tambahan: set kalimat sulit

Selain data uji biasa, kelompok membuat `data_uji_sulit.csv` berisi 21 kalimat (3 per poli) dengan kata yang berbeda dari data latih. Kalimat ini **tidak ikut melatih model**.

- Akurasi pada set uji sulit: **[ISI angka dari notebook]**
- Poli yang paling sering salah: **[ISI]**

## Analisis Kesalahan dan Perbaikan

Akurasi 98% pada data uji biasa terlihat sangat tinggi, tetapi angka ini **tidak boleh dibaca berlebihan**. Data dibuat oleh penulis yang sama sehingga polanya mirip, dan data uji diambil dari kumpulan data yang sama dengan data latih. Pengujian dengan kalimat baru menunjukkan kelemahan model:

- **"Batuk berdarah" awalnya diprediksi poli Anak.** Penyebabnya, kata "batuk" di data latih paling sering muncul pada keluhan anak, dan frasa "batuk berdarah" tidak ada di data. Perbaikan: menambah data batuk berdarah (termasuk pada lansia) ke poli Penyakit Dalam, menambah contoh batuk dewasa dan batuk anak sebagai pembanding, lalu melatih ulang. Demo juga menampilkan peringatan untuk kata tanda bahaya.
- **Pada set uji sulit,** kalimat "pandangan saya buram sebelah sejak tadi pagi" (seharusnya Mata) ditebak Saraf, dan "lutut bengkak merah dan nyeri sekali setelah makan jeroan" (seharusnya Penyakit Dalam) ditebak Kulit. Model mengandalkan kata yang sering muncul bersama poli tertentu, bukan memahami maknanya.

## Cara Menjalankan

### Opsi 1: Google Colab (disarankan)

1. Buka `02_model_training.ipynb` di Colab (**File → Open notebook → GitHub**, lalu pilih repositori ini).
2. Klik **Runtime → Run all**. Notebook membaca data langsung dari GitHub.
3. Untuk mencoba model, jalankan kode berikut di sel baru:

```python
import re, joblib

!wget -q -O model_poli.joblib https://raw.githubusercontent.com/009-batman/chatbot-app-in-Health-Care/main/model_poli.joblib

slang = {"yg":"yang","gk":"tidak","ga":"tidak","gak":"tidak","nggak":"tidak",
         "tdk":"tidak","sy":"saya","bgt":"banget","dr":"dari","krn":"karena",
         "utk":"untuk","sdh":"sudah","udh":"sudah","blm":"belum","aja":"saja"}

def bersihkan(teks):
    teks = str(teks).lower()
    teks = re.sub(r"[^a-z\s]", " ", teks)
    return " ".join(slang.get(k, k) for k in teks.split())

model = joblib.load("model_poli.joblib")
keluhan = input("Ketik keluhan: ")
print("Poli yang disarankan:", model.predict([bersihkan(keluhan)])[0])
```

### Opsi 2: Di komputer sendiri

1. Pasang Python 3.13 atau yang lebih baru.
2. Unduh repositori ini, buka folder-nya di terminal, lalu:

```bash
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Mac atau Linux
python -m pip install -r requirements.txt
python demo.py
```

3. Ketik keluhan, misalnya `gigi ngilu dan pipi bengkak`. Tekan Enter tanpa mengetik apa pun untuk keluar.

Catatan: model disimpan dengan **scikit-learn versi [ISI versi dari notebook]**. Menjalankannya dengan versi yang berbeda dapat memunculkan `InconsistentVersionWarning`. Peringatan ini biasanya tidak menghalangi, tetapi hasilnya bisa sedikit berbeda.

## Keterbatasan

- Data sintetis, ditulis oleh kelompok, dan hanya 7 poli. Keluhan di luar cakupan (misalnya paru, jantung, kandungan, atau jiwa) akan dipaksa masuk ke salah satu dari 7 poli tersebut.
- Model hanya mengenali **kata**, bukan makna medis, sehingga mudah keliru pada kalimat yang kata-katanya jarang muncul di data latih.
- Jumlah data per poli relatif sedikit, dan data uji (218) serta set uji sulit (21) kecil, sehingga angka akurasi hanya gambaran kasar.
- Tidak mempertimbangkan usia, riwayat penyakit, atau tingkat keparahan secara terstruktur.
- Tidak boleh dipakai untuk diagnosis atau keputusan medis sungguhan.

## Pengembangan Selanjutnya

- Menambah data yang lebih beragam dan memvalidasi label bersama tenaga kesehatan.
- Menambah poli (misalnya Paru, Jantung, Umum) dan kelas "tidak yakin".
- Mencoba representasi teks yang memahami konteks (misalnya model bahasa Indonesia berbasis transformer).
- Membuat antarmuka web sederhana.

## Anggota Kelompok dan Pembagian Tugas

| Nama | Tugas |
|---|---|
| [ISI nama 1] | Data dan preprocessing |
| [ISI nama 2] | Pelatihan dan evaluasi model |
| [ISI nama 3] | Demo, dokumentasi, dan pengecekan akhir |

## Lisensi

Lihat berkas [LICENSE](LICENSE) (MIT).
