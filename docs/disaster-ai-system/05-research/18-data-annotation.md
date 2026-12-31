# Data Annotation

**Data annotation** adalah proses memberi label pada data. Dalam penelitian ini, manusia membaca tweet dan menentukan apakah termasuk `Emergency` atau `Non-Emergency`. Model belajar dari label tersebut, sehingga label yang tidak konsisten akan menghasilkan model yang tidak konsisten pula.

## Tujuan Pembelajaran

Setelah mempelajari materi ini, Anda diharapkan mampu:

1. Menyusun pedoman anotasi yang jelas.
2. Merancang alur kerja anotasi.
3. Menghitung percent agreement dan Cohen's Kappa.
4. Menghitung Fleiss' Kappa untuk lebih dari dua annotator.
5. Menemukan dan menyelesaikan perbedaan label.
6. Menjaga kesejahteraan annotator dan privasi data.

## Prasyarat

- Materi **Dataset Penelitian**.

```bash
pip install pandas numpy scikit-learn
```

## 1. Mengapa Anotasi Itu Sulit?

Perhatikan contoh berikut:

| Tweet | Label? |
|---|---|
| “Tolong, kami terjebak di atap.” | Jelas `Emergency` |
| “Cuaca hari ini cerah.” | Jelas `Non-Emergency` |
| “Ada yang tahu kabar warga di seberang sungai?” | Ambigu |
| “Desa sebelah katanya kehabisan makanan.” | Ambigu |

Dua orang dapat memberi label berbeda pada kasus ambigu. Pedoman anotasi membantu mereka mengambil keputusan yang sama.

### Istilah penting

| Istilah | Penjelasan |
|---|---|
| Annotator | Orang yang memberi label. |
| Pedoman anotasi | Aturan tertulis tentang cara memberi label. |
| Inter-annotator agreement | Tingkat kesepakatan antar-annotator. |
| Adjudikasi | Proses menentukan label akhir saat terjadi perbedaan. |
| Gold label | Label akhir yang dipakai sebagai acuan. |

## 2. Menyusun Pedoman Anotasi

Pedoman yang baik memuat definisi, aturan, contoh positif, contoh negatif, dan kasus batas.

### 2.1 Definisi label

**Emergency** — teks menunjukkan bahwa seseorang atau sekelompok orang **membutuhkan bantuan segera** akibat bencana, dan kebutuhan itu **masih berlangsung**.

**Non-Emergency** — teks tidak menunjukkan kebutuhan bantuan yang masih berlangsung, misalnya berita umum, doa, edukasi, opini, atau kabar bahwa keadaan sudah aman.

### 2.2 Pohon keputusan

```text
Apakah teks berkaitan dengan bencana atau keadaan darurat?
├── Tidak → Non-Emergency
└── Ya
    └── Apakah ada orang yang membutuhkan bantuan?
        ├── Tidak → Non-Emergency
        └── Ya
            └── Apakah kebutuhan itu masih berlangsung?
                ├── Tidak → Non-Emergency
                ├── Ya → Emergency
                └── Tidak jelas → tandai "Ragu" untuk ditinjau
```

### 2.3 Kasus batas

| Tweet | Label | Alasan |
|---|---|---|
| “Tolong jangan buang sampah ke sungai.” | Non-Emergency | *Tolong* adalah imbauan. |
| “Tetangga kami terkurung, air makin tinggi.” | Emergency | Pelapor boleh orang lain. |
| “Kemarin kami terjebak, sekarang sudah aman.” | Non-Emergency | Sudah selesai. |
| “Banjir merendam 200 rumah.” | Non-Emergency | Informasi umum tanpa kebutuhan yang disebutkan. |
| “200 pengungsi belum mendapat air minum.” | Emergency | Ada kebutuhan yang masih berlangsung. |

Aturan tersebut adalah pilihan penelitian, bukan kebenaran mutlak. Yang penting, aturannya tertulis dan diterapkan secara konsisten.

> Annotator menilai **isi teks**, bukan menentukan apakah laporan itu benar. Verifikasi laporan adalah tugas yang berbeda.

## 3. Alur Kerja Anotasi

```text
Buat pedoman versi 1
      ↓
Latih annotator
      ↓
Uji coba 50–100 data (semua annotator memberi label yang sama)
      ↓
Hitung kesepakatan
      ↓
Diskusikan perbedaan dan perbaiki pedoman ──┐
      ↓                                    │ ulangi bila perlu
Kesepakatan memadai? ── belum ─────────────┘
      ↓ ya
Anotasi seluruh data
      ↓
Adjudikasi → gold label
```

Hal yang perlu diperhatikan:

- Gunakan minimal dua annotator yang bekerja **secara mandiri**.
- Jangan perlihatkan label annotator lain sebelum selesai.
- Acak urutan data.
- Berikan pilihan “Ragu” atau kolom catatan.
- Catat versi pedoman pada setiap data.

## 4. Menyiapkan Data Uji Coba

Tiga annotator memberi label pada 12 tweet berikut. Labelnya dibuat sebagai contoh. `E` berarti `Emergency` dan `N` berarti `Non-Emergency`.

```python
import pandas as pd

anotasi = pd.DataFrame([
    ("Kami terjebak di atap, kirim perahu",           "E", "E", "E"),
    ("Hujan turun sejak pagi",                        "N", "N", "N"),
    ("Butuh obat untuk lansia di posko",              "E", "E", "E"),
    ("Semoga korban diberi kekuatan",                 "N", "N", "N"),
    ("Desa sebelah katanya kehabisan makanan",        "E", "N", "E"),
    ("Tolong jangan buang sampah ke sungai",          "N", "N", "N"),
    ("Jalan tertutup longsor",                        "N", "E", "N"),
    ("Anak kami demam, belum ada dokter",             "E", "E", "E"),
    ("Kemarin terjebak, sekarang sudah aman",         "N", "N", "N"),
    ("Ada yang tahu kabar warga seberang sungai?",    "E", "N", "N"),
    ("Pemerintah meninjau lokasi banjir",             "N", "N", "N"),
    ("Air minum untuk pengungsi belum datang",        "E", "E", "E"),
], columns=["text", "A", "B", "C"])

for kolom in "ABC":
    print(f"Annotator {kolom}:", anotasi[kolom].value_counts().to_dict())
```

Output:

```text
Annotator A: {'E': 6, 'N': 6}
Annotator B: {'N': 7, 'E': 5}
Annotator C: {'N': 7, 'E': 5}
```

## 5. Percent Agreement

Cara paling sederhana adalah menghitung persentase label yang sama:

```python
sepakat = (anotasi["A"] == anotasi["B"]).mean()
print(f"Kesepakatan A dan B: {sepakat:.1%}")
```

Output:

```text
Kesepakatan A dan B: 75.0%
```

Kelemahannya, kesepakatan dapat terjadi karena kebetulan. Bayangkan 95% data adalah `Non-Emergency`, dan dua annotator selalu menjawab `N` tanpa membaca. Kesepakatannya tinggi, tetapi labelnya tidak berguna.

## 6. Cohen's Kappa

Cohen's Kappa mengurangi pengaruh kesepakatan yang terjadi karena kebetulan:

\[
\kappa = \frac{p_o - p_e}{1 - p_e}
\]

- \(p_o\): kesepakatan yang teramati.
- \(p_e\): kesepakatan yang diharapkan terjadi secara kebetulan.

### 6.1 Menghitung langkah demi langkah

```python
from sklearn.metrics import cohen_kappa_score

a, b = anotasi["A"], anotasi["B"]

p_o = (a == b).mean()
p_e = sum((a == k).mean() * (b == k).mean() for k in ["E", "N"])
kappa = (p_o - p_e) / (1 - p_e)

print(f"p_o   = {p_o:.3f}")
print(f"p_e   = {p_e:.3f}")
print(f"kappa = {kappa:.3f}")
print(f"kappa dari scikit-learn = {cohen_kappa_score(a, b):.3f}")
```

Output:

```text
p_o   = 0.750
p_e   = 0.500
kappa = 0.500
kappa dari scikit-learn = 0.500
```

Hasil hitungan manual sama dengan scikit-learn.

### 6.2 Menafsirkan kappa

Pedoman yang sering dikutip berasal dari Landis dan Koch (1977):

| Kappa | Tafsiran |
|---|---|
| < 0,00 | Buruk |
| 0,00–0,20 | Sedikit |
| 0,21–0,40 | Cukup |
| 0,41–0,60 | Sedang |
| 0,61–0,80 | Kuat |
| 0,81–1,00 | Hampir sempurna |

Batas ini hanyalah kebiasaan, bukan aturan mutlak. Laporkan nilai kappa beserta jumlah data dan distribusi kelasnya.

### 6.3 Persentase tinggi, kappa rendah

```python
x = ["N"] * 95 + ["E"] * 5
y = ["N"] * 100          # annotator ini selalu menjawab N

sama = sum(i == j for i, j in zip(x, y)) / 100
print(f"Percent agreement: {sama:.0%}")
print(f"Cohen's Kappa    : {cohen_kappa_score(x, y):.3f}")
```

Output:

```text
Percent agreement: 95%
Cohen's Kappa    : 0.000
```

Kesepakatan 95% terlihat hebat, tetapi kappa menunjukkan bahwa kesepakatan itu tidak lebih baik daripada kebetulan.

## 7. Fleiss' Kappa untuk Tiga Annotator

Cohen's Kappa hanya untuk dua annotator. Untuk tiga atau lebih, salah satu pilihannya adalah Fleiss' Kappa.

```python
import numpy as np

def fleiss_kappa(tabel):
    """tabel: baris = data, kolom = jumlah suara untuk setiap label."""
    tabel = np.asarray(tabel, dtype=float)
    n = tabel.sum(axis=1)[0]                              # jumlah annotator
    p_label = tabel.sum(axis=0) / tabel.sum()
    p_data = ((tabel ** 2).sum(axis=1) - n) / (n * (n - 1))
    p_o, p_e = p_data.mean(), (p_label ** 2).sum()
    return (p_o - p_e) / (1 - p_e)

suara = np.array([[(baris == k).sum() for k in ["E", "N"]]
                  for baris in anotasi[["A", "B", "C"]].to_numpy()])

print("Suara tiga data pertama [E, N]:", suara[:3].tolist())
print(f"Fleiss' Kappa: {fleiss_kappa(suara):.3f}")
```

Output:

```text
Suara tiga data pertama [E, N]: [[3, 0], [0, 3], [3, 0]]
Fleiss' Kappa: 0.663
```

Lihat juga kesepakatan setiap pasangan. Cara ini membantu menemukan annotator yang memahami pedoman secara berbeda:

```python
from itertools import combinations

for p, q in combinations("ABC", 2):
    print(f"{p}–{q}: kappa = {cohen_kappa_score(anotasi[p], anotasi[q]):.3f}")
```

Output:

```text
A–B: kappa = 0.500
A–C: kappa = 0.833
B–C: kappa = 0.657
```

Pasangan A–C paling sejalan, sedangkan A–B paling sering berbeda. Dengan hanya 12 data, nilai ini masih kasar. Uji coba sesungguhnya sebaiknya memakai lebih banyak data.

## 8. Menemukan Perbedaan Label

```python
beda = anotasi[anotasi[["A", "B", "C"]].nunique(axis=1) > 1]
print(f"Perlu didiskusikan: {len(beda)} dari {len(anotasi)} data\n")
print(beda.to_string(index=False))
```

Output:

```text
Perlu didiskusikan: 3 dari 12 data

                                      text A B C
    Desa sebelah katanya kehabisan makanan E N E
                    Jalan tertutup longsor N E N
Ada yang tahu kabar warga seberang sungai? E N N
```

Untuk setiap perbedaan, tanyakan:

1. Apakah aturannya belum ada dalam pedoman?
2. Apakah annotator salah membaca?
3. Apakah teksnya memang tidak cukup jelas?

Contohnya, “Desa sebelah katanya kehabisan makanan” memunculkan pertanyaan: *apakah kabar dari orang lain dihitung?* Tulis keputusannya sebagai aturan baru.

## 9. Menentukan Gold Label

Beberapa cara yang umum:

| Cara | Kelebihan | Kekurangan |
|---|---|---|
| Suara terbanyak | Cepat | Suara minoritas dapat benar |
| Diskusi bersama | Memperbaiki pedoman | Lebih lama |
| Penilai ahli | Konsisten | Bergantung pada satu orang |

```python
anotasi["mayoritas"] = anotasi[["A", "B", "C"]].mode(axis=1)[0]
anotasi["perlu_tinjau"] = anotasi[["A", "B", "C"]].nunique(axis=1) > 1

print(anotasi.loc[anotasi["perlu_tinjau"],
                  ["text", "mayoritas", "perlu_tinjau"]].to_string(index=False))
print("\nDistribusi label:", anotasi["mayoritas"].value_counts().to_dict())
```

Output:

```text
                                      text mayoritas  perlu_tinjau
    Desa sebelah katanya kehabisan makanan         E          True
                    Jalan tertutup longsor         N          True
Ada yang tahu kabar warga seberang sungai?         N          True

Distribusi label: {'N': 7, 'E': 5}
```

Untuk konteks darurat, tinjau kembali data yang mendapat setidaknya satu suara `Emergency` meskipun kalah suara. Simpan juga label setiap annotator, bukan hanya label akhirnya.

> Hitung kappa dari label **sebelum** diskusi. Kappa setelah diskusi akan terlihat tinggi secara tidak wajar.

## 10. Alat Bantu Anotasi

| Alat | Cocok untuk |
|---|---|
| Spreadsheet | Data kecil dan uji coba |
| Label Studio | Berbagai jenis data dan beberapa annotator |
| doccano | Anotasi teks yang sederhana |

Contoh menyiapkan file terpisah untuk setiap annotator:

```python
import os

os.makedirs("data/anotasi", exist_ok=True)
kosong = anotasi[["text"]].copy()
kosong.insert(0, "id", range(1, len(kosong) + 1))
kosong["label"] = ""
kosong["catatan"] = ""

for i, nama in enumerate(["A", "B"]):
    acak = kosong.sample(frac=1, random_state=i)     # urutan berbeda
    acak.to_csv(f"data/anotasi/annotator_{nama}.csv", index=False)
    print(f"annotator_{nama}.csv, urutan ID awal:", acak["id"].head(5).tolist())
```

Output:

```text
annotator_A.csv, urutan ID awal: [7, 12, 5, 11, 3]
annotator_B.csv, urutan ID awal: [3, 4, 5, 11, 2]
```

Kolom `id` diperlukan untuk menggabungkan kembali hasilnya, karena urutan setiap file berbeda.

## 11. Bolehkah LLM Membantu Anotasi?

Model bahasa besar dapat memberi usulan label, tetapi:

- periksa hasilnya terhadap label manusia dan laporkan kesepakatannya;
- jangan memakai label LLM sebagai gold label data test tanpa pemeriksaan manusia;
- annotator dapat terpengaruh usulan mesin, sehingga proses mandiri tetap penting;
- pastikan data boleh dikirim ke layanan tersebut;
- catat nama model, versi, dan prompt.

## 12. Etika Anotasi

Tweet bencana dapat memuat cerita tentang korban luka dan kehilangan.

- Beri tahu annotator tentang jenis isi yang akan dibaca.
- Batasi durasi kerja dan izinkan mereka berhenti atau melewati data.
- Berikan kompensasi yang layak.
- Gunakan data yang sudah disamarkan.
- Jangan menghubungi atau mencari identitas pemilik unggahan.

## 13. Kesalahan Umum

1. Memulai anotasi besar tanpa uji coba.
2. Hanya memakai satu annotator tanpa menjelaskan keterbatasannya.
3. Hanya melaporkan percent agreement.
4. Mengubah pedoman di tengah jalan tanpa meninjau label lama.
5. Menganggap adanya kata *tolong* berarti `Emergency`.
6. Membuang data ambigu tanpa mencatatnya.

## 14. Latihan

### Latihan 1 — Menulis aturan

Buat aturan untuk tweet yang meneruskan permintaan orang lain, misalnya “Bantu sebarkan, keluarga di Desa X butuh evakuasi”.

### Latihan 2 — Menghitung kappa

Dua annotator sepakat pada 80% data dan \(p_e = 0{,}5\). Berapa nilai kappa?

??? success "Kunci jawaban"

    \(\kappa = (0{,}8 - 0{,}5) / (1 - 0{,}5) = 0{,}6\), atau kesepakatan sedang.

### Latihan 3 — Praktik bersama teman

Ambil 30 kalimat dari `data/tweet_demo.csv`, sembunyikan labelnya, lalu beri label bersama satu teman secara mandiri. Hitung kappa dan diskusikan perbedaannya.

### Latihan 4 — Memperbaiki pedoman

Dari tiga tweet yang diperdebatkan pada Bagian 8, tulis satu aturan baru untuk masing-masing.

## 15. Checklist Penguasaan

- [ ] Saya dapat menulis definisi label yang jelas.
- [ ] Pedoman saya memiliki contoh kasus batas.
- [ ] Saya melakukan uji coba sebelum anotasi penuh.
- [ ] Saya dapat menghitung dan membaca Cohen's Kappa.
- [ ] Saya mengetahui kapan memakai Fleiss' Kappa.
- [ ] Saya memiliki prosedur adjudikasi.
- [ ] Saya mempertimbangkan kesejahteraan annotator.

## 16. Ringkasan

- Kualitas label menentukan batas kualitas model.
- Pedoman anotasi perlu diuji dan diperbaiki berulang kali.
- Kappa lebih informatif daripada persentase kesepakatan saja.
- Perbedaan label adalah petunjuk untuk memperjelas aturan.
- Simpan label setiap annotator dan proses adjudikasinya.
- Langkah berikutnya adalah **Imbalanced Dataset**, karena tweet darurat biasanya jauh lebih sedikit daripada tweet biasa.

## Referensi

- Cohen, J. (1960). *A Coefficient of Agreement for Nominal Scales*. Educational and Psychological Measurement.
- Fleiss, J. L. (1971). *Measuring Nominal Scale Agreement Among Many Raters*. Psychological Bulletin.
- Landis, J. R., & Koch, G. G. (1977). *The Measurement of Observer Agreement for Categorical Data*. Biometrics.
- Artstein, R., & Poesio, M. (2008). *Inter-Coder Agreement for Computational Linguistics*. Computational Linguistics.
