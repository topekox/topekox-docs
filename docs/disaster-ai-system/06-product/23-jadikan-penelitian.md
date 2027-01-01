# Jadikan Penelitian

Anda sudah mempelajari data, model, evaluasi, API, dan dashboard. Materi terakhir ini membantu menyusun semuanya menjadi penelitian yang utuh, misalnya skripsi, tesis, atau artikel ilmiah.

## Tujuan Pembelajaran

Setelah mempelajari materi ini, Anda diharapkan mampu:

1. Membedakan proyek aplikasi dan penelitian.
2. Merumuskan celah penelitian, pertanyaan, dan kontribusi.
3. Menyusun setiap bagian karya ilmiah.
4. Membuat tabel hasil langsung dari file eksperimen.
5. Menulis pembahasan yang jujur dan tidak berlebihan.
6. Menyiapkan paket agar penelitian dapat diulang.
7. Mempersiapkan publikasi atau sidang.

## Prasyarat

- File `reports/prediksi_oof.csv` dan `reports/eksperimen.json` dari materi **Eksperimen Penelitian**.

```bash
pip install pandas scikit-learn
```

## 1. Proyek atau Penelitian?

| Aspek | Proyek aplikasi | Penelitian |
|---|---|---|
| Tujuan | Aplikasi berfungsi | Menjawab pertanyaan |
| Bukti | Demo berjalan | Eksperimen dan analisis |
| Hasil negatif | Dianggap gagal | Tetap merupakan temuan |
| Dokumentasi | Cara memakai | Cara mengulang dan memeriksa |

Kalimat “Kami membuat website dengan IndoBERT” menggambarkan proyek. “Kami menguji apakah IndoBERT meningkatkan recall permintaan bantuan dibanding TF-IDF pada kejadian bencana yang belum pernah dilihat” menggambarkan penelitian.

## 2. Menemukan Celah Penelitian

### 2.1 Tabel tinjauan pustaka

Kumpulkan penelitian terkait dalam satu tabel:

| Kolom | Pertanyaan |
|---|---|
| Sumber | Siapa penulisnya dan kapan terbit? |
| Tugas dan label | Apa yang diklasifikasikan? |
| Data | Bahasa, ukuran, dan kejadian apa? |
| Metode | Model apa yang dipakai? |
| Evaluasi | Metrik dan pembagian data apa? |
| Keterbatasan | Apa yang belum dijawab? |

Celah penelitian biasanya terlihat dari kolom terakhir.

### 2.2 Contoh celah

- Banyak penelitian mengelompokkan topik bencana, tetapi belum membedakan **permintaan bantuan yang masih berlangsung**.
- Pengujian memakai pembagian acak, bukan **kejadian baru**.
- Hanya accuracy yang dilaporkan, tanpa recall kelas darurat.
- Pedoman anotasi tidak tersedia.

Contoh di atas adalah kemungkinan celah. Anda harus membuktikannya melalui tinjauan pustaka. Hindari menulis “belum pernah ada penelitian” jika Anda belum mencarinya secara menyeluruh.

> Baca langsung setiap sumber yang dikutip. Jika memakai AI untuk mencari pustaka, periksa judul, penulis, dan DOI karena referensi yang dihasilkan bisa saja tidak pernah ada.

## 3. Pertanyaan, Hipotesis, dan Kontribusi

| Komponen | Contoh |
|---|---|
| RQ1 | Seberapa baik IndoBERT mendeteksi permintaan bantuan dibanding TF-IDF + LR dan TF-IDF + SVM? |
| RQ2 | Seberapa besar penurunan performa pada kejadian bencana yang tidak ada di data training? |
| RQ3 | Jenis kesalahan apa yang dominan? |
| H1 | IndoBERT memiliki macro-F1 lebih tinggi daripada baseline. |

Contoh kontribusi yang realistis:

1. Pedoman anotasi permintaan bantuan darurat berbahasa Indonesia.
2. Perbandingan IndoBERT dan baseline dengan pembagian per kejadian.
3. Analisis kesalahan pada bahasa informal dan negasi.
4. Prototipe API dan dashboard.

Satu pertanyaan yang dijawab dengan baik lebih bernilai daripada lima pertanyaan yang dijawab setengah-setengah.

## 4. Struktur Karya Ilmiah

| Bagian | Isi utama | Materi terkait |
|---|---|---|
| Judul dan abstrak | Masalah, metode, hasil, kesimpulan | Semua |
| Pendahuluan | Latar belakang, celah, RQ, kontribusi | Fundamental NLP |
| Tinjauan pustaka | Penelitian terkait dan teori | Attention sampai IndoBERT |
| Metode | Data, anotasi, model, evaluasi | Dataset, Annotation, Fine-Tuning |
| Hasil | Tabel dan grafik | Eksperimen Penelitian |
| Pembahasan | Arti hasil, kesalahan, keterbatasan | Explainable AI |
| Kesimpulan | Jawaban RQ dan saran | — |

### 4.1 Urutan menulis yang disarankan

```text
Metode → Hasil → Pembahasan → Pendahuluan → Kesimpulan → Abstrak
```

Metode paling mudah ditulis karena sudah Anda kerjakan. Abstrak ditulis terakhir karena merangkum semuanya.

### 4.2 Contoh judul

- “Deteksi Permintaan Bantuan Darurat pada Tweet Bencana Berbahasa Indonesia Menggunakan IndoBERT”
- “Perbandingan TF-IDF dan IndoBERT untuk Deteksi Permintaan Bantuan pada Kejadian Bencana Baru”

Judul kedua lebih spesifik karena menyebutkan pembanding dan kondisi pengujian.

### 4.3 Kerangka abstrak

```text
[Masalah]    Permintaan bantuan di media sosial bercampur dengan ...
[Celah]      Penelitian sebelumnya belum ...
[Tujuan]     Penelitian ini membandingkan ...
[Metode]     Sebanyak ... tweet dari ... kejadian dianotasi oleh ... annotator (kappa = ...).
[Hasil]      IndoBERT memperoleh macro-F1 ... (95% CI ...) dibanding ...
[Kesimpulan] Hasil menunjukkan ..., dengan keterbatasan ...
```

Isi titik-titik hanya dengan angka dari eksperimen Anda.

## 5. Menulis Bagian Metode

Ukuran keberhasilan bagian metode: **orang lain dapat mengulang penelitian Anda**.

```python
import json

with open("reports/eksperimen.json") as f:
    e = json.load(f)
h, v = e["hyperparameter"], e["versi"]

print(f"Eksperimen memakai {e['jumlah_data']} data dengan {e['validasi']}. "
      f"Model {e['model']} (revisi {e['revisi']}) dilatih selama {h['epochs']} epoch "
      f"dengan learning rate {h['lr']}, batch size {h['batch_size']}, dan panjang "
      f"maksimum {h['max_length']} token. Eksperimen dijalankan dengan PyTorch "
      f"{v['torch']} dan Transformers {v['transformers']}.")
```

Output:

```text
Eksperimen memakai 80 data dengan 5-fold stratified, seed 42. Model indobenchmark/indobert-base-p1 (revisi refs/pr/5) dilatih selama 4 epoch dengan learning rate 2e-05, batch size 8, dan panjang maksimum 32 token. Eksperimen dijalankan dengan PyTorch 2.16.0 dan Transformers 5.27.1.
```

Kalimat yang dibuat dari file konfigurasi mengurangi risiko salah ketik angka.

## 6. Membuat Tabel Hasil Otomatis

Jangan menyalin angka secara manual. Buat tabel dari file prediksi:

```python
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

df = pd.read_csv("reports/prediksi_oof.csv")
y = df["y"]
model = [c for c in df.columns if c not in ("text", "y")]

tabel = pd.DataFrame({
    m: {
        "Accuracy": accuracy_score(y, df[m]),
        "Precision Emergency": precision_score(y, df[m]),
        "Recall Emergency": recall_score(y, df[m]),
        "Macro-F1": f1_score(y, df[m], average="macro"),
    } for m in model
}).T

print(tabel.round(3).to_string())
```

Output:

```text
              Accuracy  Precision Emergency  Recall Emergency  Macro-F1
TF-IDF + LR      0.850                0.792             0.950     0.848
TF-IDF + SVM     0.850                0.792             0.950     0.848
IndoBERT         0.938                0.949             0.925     0.937
```

### 6.1 Format Markdown

```python
print("| Model | " + " | ".join(tabel.columns) + " |")
print("|---|" + "---:|" * len(tabel.columns))
for m, baris in tabel.iterrows():
    print(f"| {m} | " + " | ".join(f"{x:.3f}" for x in baris) + " |")
```

Output:

```text
| Model | Accuracy | Precision Emergency | Recall Emergency | Macro-F1 |
|---|---:|---:|---:|---:|
| TF-IDF + LR | 0.850 | 0.792 | 0.950 | 0.848 |
| TF-IDF + SVM | 0.850 | 0.792 | 0.950 | 0.848 |
| IndoBERT | 0.938 | 0.949 | 0.925 | 0.937 |
```

### 6.2 Format LaTeX

Banyak jurnal dan konferensi memakai LaTeX. Nilai tertinggi setiap kolom ditebalkan:

```python
maks = tabel.round(3).max()

print(r"\begin{tabular}{lrrrr}")
print(r"\hline")
print("Model & " + " & ".join(tabel.columns) + r" \\")
print(r"\hline")
for m, baris in tabel.round(3).iterrows():
    sel = [rf"\textbf{{{x:.3f}}}" if x == maks[k] else f"{x:.3f}"
           for k, x in baris.items()]
    print(f"{m} & " + " & ".join(sel) + r" \\")
print(r"\hline")
print(r"\end{tabular}")
```

Output:

```text
\begin{tabular}{lrrrr}
\hline
Model & Accuracy & Precision Emergency & Recall Emergency & Macro-F1 \\
\hline
TF-IDF + LR & 0.850 & 0.792 & \textbf{0.950} & 0.848 \\
TF-IDF + SVM & 0.850 & 0.792 & \textbf{0.950} & 0.848 \\
IndoBERT & \textbf{0.938} & \textbf{0.949} & 0.925 & \textbf{0.937} \\
\hline
\end{tabular}
```

> Tabel ini berasal dari 80 kalimat buatan untuk latihan. Jalankan ulang seluruh eksperimen dengan data penelitian sebelum memasukkan angka ke karya ilmiah.

## 7. Menulis Hasil dan Pembahasan

**Hasil** menyatakan apa yang ditemukan. **Pembahasan** menjelaskan artinya.

| Kurang tepat | Lebih tepat |
|---|---|
| “IndoBERT terbukti terbaik.” | “IndoBERT memperoleh macro-F1 lebih tinggi pada dataset ini.” |
| “Model sangat akurat.” | “Recall Emergency 0,925; 3 dari 40 kalimat terlewat.” |
| “Hasilnya signifikan.” | “Uji McNemar menghasilkan p = 0,092, sehingga perbedaan belum signifikan pada taraf 0,05.” |
| “Model memahami keadaan darurat.” | “Model mengenali pola teks yang berkaitan dengan label Emergency.” |

### 7.1 Pertanyaan untuk pembahasan

1. Apakah hasil mendukung hipotesis?
2. Apakah perbedaannya cukup besar untuk penggunaan nyata?
3. Apa pola kesalahan yang paling penting?
4. Apa penjelasan lain yang mungkin?
5. Bagaimana hasil ini dibandingkan dengan penelitian terdahulu?

Hati-hati membandingkan angka dengan makalah lain jika datasetnya berbeda.

### 7.2 Jika hipotesis tidak terbukti

Laporkan apa adanya. “Baseline sederhana setara dengan IndoBERT pada data kecil” dapat menjadi temuan yang berguna karena baseline lebih murah dijalankan. Mengubah hipotesis setelah melihat hasil, lalu menuliskannya seolah-olah sejak awal, disebut **HARKing** dan sebaiknya dihindari.

## 8. Ancaman terhadap Validitas

| Jenis | Pertanyaan | Contoh ancaman |
|---|---|---|
| Internal | Apakah perbedaan benar-benar berasal dari model? | Kebocoran data, tuning tidak seimbang |
| Eksternal | Apakah berlaku di luar dataset ini? | Hanya satu jenis bencana |
| Konstruk | Apakah label mengukur hal yang dimaksud? | Definisi Emergency kurang jelas |
| Kesimpulan | Apakah statistiknya cukup kuat? | Data uji terlalu sedikit |

Menuliskan keterbatasan tidak melemahkan penelitian. Pembaca justru lebih mudah menilai kapan hasilnya dapat dipakai.

## 9. Etika Penelitian

- Jelaskan cara pengumpulan data dan kesesuaiannya dengan ketentuan platform.
- Sebutkan status persetujuan etik atau alasan tidak diperlukan.
- Gunakan parafrase untuk contoh tweet agar pemiliknya sulit dicari.
- Jelaskan risiko false negative dan penyalahgunaan sistem.
- Tuliskan penggunaan alat AI sesuai aturan kampus atau penerbit.
- Jangan membuat data, hasil, atau kutipan palsu.

## 10. Paket Reproduksi

```text
disaster-emergency-nlp/
├── README.md            # cara menjalankan dari awal sampai akhir
├── LICENSE
├── requirements.txt     # versi paket
├── data/README.md       # cara memperoleh data, bukan data sensitif
├── docs/pedoman-anotasi.md
├── src/
├── tests/
└── reports/             # prediksi, konfigurasi, dan tabel
```

Periksa kelengkapannya secara otomatis:

```python
from pathlib import Path

wajib = {
    "data/tweet_demo.csv": "dataset",
    "artifacts/indobert-emergency/model.safetensors": "bobot model",
    "reports/prediksi_oof.csv": "prediksi",
    "reports/eksperimen.json": "konfigurasi",
    "docs/pedoman-anotasi.md": "pedoman anotasi",
}
for path, isi in wajib.items():
    print(f"[{'x' if Path(path).exists() else ' '}] {isi:16s} {path}")
```

Output:

```text
[x] dataset          data/tweet_demo.csv
[x] bobot model      artifacts/indobert-emergency/model.safetensors
[x] prediksi         reports/prediksi_oof.csv
[x] konfigurasi      reports/eksperimen.json
[ ] pedoman anotasi  docs/pedoman-anotasi.md
```

Pedoman anotasi belum ada pada contoh ini, sehingga menjadi pekerjaan berikutnya. Lakukan juga uji paling meyakinkan: minta teman menjalankan proyek hanya dengan membaca README.

### 10.1 Menandai versi

```bash
git tag -a v1.0-paper -m "Versi untuk pengajuan artikel"
git push origin v1.0-paper
```

Layanan seperti Zenodo dapat memberi DOI pada rilis kode sehingga mudah dikutip. Pastikan tidak ada data pribadi atau API key di dalam repository, termasuk pada riwayat commit.

## 11. Mengelola Sitasi

Gunakan Zotero atau Mendeley. Contoh entri BibTeX:

```bibtex
@inproceedings{devlin2019bert,
  title     = {{BERT}: Pre-training of Deep Bidirectional Transformers
               for Language Understanding},
  author    = {Devlin, Jacob and Chang, Ming-Wei and Lee, Kenton
               and Toutanova, Kristina},
  booktitle = {Proceedings of NAACL-HLT 2019},
  year      = {2019}
}
```

Sitasi minimal untuk penelitian ini:

- model IndoBERT yang benar-benar dipakai;
- BERT sebagai arsitektur dasar;
- dataset, jika memakai data orang lain;
- metode evaluasi dan uji statistik;
- library utama.

## 12. Memilih Tempat Publikasi

Periksa:

1. Apakah topiknya sesuai dengan ruang lingkup jurnal atau konferensi?
2. Bagaimana status indeksnya, misalnya SINTA atau Scopus? Periksa langsung di situs pengindeks.
3. Apakah proses peer review dijelaskan?
4. Berapa biayanya, dan apakah diumumkan secara terbuka?
5. Bagaimana format dan batas jumlah halamannya?

Waspadai penerbit yang menjanjikan artikel pasti diterima dalam hitungan hari.

## 13. Contoh Rencana Kerja 16 Minggu

| Minggu | Kegiatan | Hasil |
|---|---|---|
| 1–2 | Tinjauan pustaka | Tabel pustaka dan RQ |
| 3–4 | Protokol data dan pedoman | Pedoman versi 1 |
| 5–6 | Pengumpulan dan uji coba anotasi | Nilai kappa awal |
| 7–8 | Anotasi penuh dan audit | Dataset final |
| 9 | Baseline | Hasil TF-IDF |
| 10–11 | Fine-tuning IndoBERT | Hasil beberapa seed |
| 12 | Uji statistik dan analisis kesalahan | Tabel dan pembahasan |
| 13 | API dan dashboard | Prototipe |
| 14–15 | Penulisan | Draf lengkap |
| 16 | Revisi | Naskah siap diajukan |

Sesuaikan dengan kondisi Anda. Pengumpulan dan anotasi data sering memerlukan waktu lebih lama daripada dugaan awal.

## 14. Persiapan Sidang atau Presentasi

Pertanyaan yang sering muncul:

??? question "Mengapa memakai IndoBERT, bukan model lain?"

    Jelaskan alasan berbasis penelitian: model dilatih pada teks Indonesia dan sesuai dengan tugas klasifikasi. Tunjukkan perbandingan dengan baseline.

??? question "Mengapa accuracy bukan metrik utama?"

    Kelas Emergency biasanya sedikit. Accuracy dapat tinggi walaupun banyak permintaan bantuan terlewat.

??? question "Bagaimana memastikan label benar?"

    Jelaskan pedoman, jumlah annotator, nilai kappa, dan proses adjudikasi.

??? question "Apakah sistem dapat langsung dipakai petugas?"

    Jelaskan bahwa sistem ini prototipe penyaringan. Penggunaan nyata memerlukan verifikasi manusia, uji lapangan, dan kerja sama dengan lembaga resmi.

??? question "Apa kelemahan terbesar penelitian ini?"

    Jawab dengan jujur berdasarkan ancaman validitas, lalu jelaskan cara menguranginya.

## 15. Latihan

### Latihan 1 — Satu kalimat penelitian

Lengkapi: “Penelitian ini menguji apakah ___ meningkatkan ___ dibanding ___ pada data ___.”

### Latihan 2 — Tabel pustaka

Baca lima artikel terkait, lalu isi tabel pada Bagian 2.1.

### Latihan 3 — Memperbaiki klaim

Perbaiki kalimat berikut: “Sistem kami terbukti dapat menyelamatkan korban bencana dengan akurasi 94%.”

??? success "Contoh jawaban"

    “Pada 80 kalimat uji buatan, model memperoleh accuracy 0,938 dalam membedakan teks Emergency dan Non-Emergency. Penelitian ini belum mengukur dampaknya terhadap penanganan korban.”

### Latihan 4 — Ancaman validitas

Tuliskan satu contoh untuk setiap jenis ancaman validitas pada penelitian Anda beserta cara menguranginya.

## 16. Checklist Akhir Penelitian

- [ ] Pertanyaan penelitian jelas dan dapat diukur.
- [ ] Celah penelitian didukung pustaka yang saya baca sendiri.
- [ ] Data dikumpulkan sesuai izin dan etika.
- [ ] Pedoman anotasi serta nilai kappa dilaporkan.
- [ ] Tidak ada kebocoran data.
- [ ] Baseline dan IndoBERT dibandingkan secara adil.
- [ ] Ketidakpastian hasil dilaporkan.
- [ ] Analisis kesalahan dan keterbatasan ditulis.
- [ ] Kode dapat dijalankan orang lain.
- [ ] Semua angka dalam naskah cocok dengan file eksperimen.

## 17. Ringkasan

- Penelitian menjawab pertanyaan dengan bukti, bukan sekadar membuat aplikasi.
- Celah, metode, hasil, dan kesimpulan harus saling terhubung.
- Buat tabel langsung dari file hasil agar tidak terjadi salah salin.
- Tulis klaim sesuai kekuatan bukti.
- API dan dashboard menunjukkan penerapan, sedangkan eksperimen menjadi inti penelitian.

Selamat, Anda sudah menyelesaikan seluruh materi, mulai dari **Python untuk NLP** hingga **Jadikan Penelitian**. Langkah berikutnya adalah mengganti data latihan dengan data penelitian Anda, lalu mengulangi alurnya dengan teliti. Untuk pengembangan berikutnya, lihat [Jenis Bantuan dan Lokasi](../07-lanjutan/24-jenis-bantuan-dan-lokasi.md).

## Referensi

- Devlin, J., dkk. (2019). *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding*. NAACL.
- Wilie, B., dkk. (2020). *IndoNLU: Benchmark and Resources for Evaluating Indonesian Natural Language Understanding*. AACL-IJCNLP.
- Kerr, N. L. (1998). *HARKing: Hypothesizing After the Results are Known*. Personality and Social Psychology Review.
- Pineau, J., dkk. (2021). *Improving Reproducibility in Machine Learning Research*. JMLR.
