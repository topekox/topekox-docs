# Jenis Bantuan dan Lokasi

Model biner menjawab “apakah ini permintaan bantuan?”. Petugas biasanya masih perlu tahu **bantuan apa** dan **di mana**. Materi lanjutan ini menambahkan keduanya sebagai pengembangan setelah penelitian utama selesai.

## Tujuan Pembelajaran

Setelah mempelajari materi ini, Anda diharapkan mampu:

1. Membedakan klasifikasi multi-class dan multi-label.
2. Melatih dan mengevaluasi baseline multi-label.
3. Menyiapkan IndoBERT untuk multi-label.
4. Mengekstrak penyebutan lokasi dengan kamus dan regex.
5. Menjelaskan batas ekstraksi lokasi otomatis.

## Prasyarat

- Materi **Regex**, **Evaluasi NLP Klasifikasi Text**, dan **Fine-Tuning IndoBERT**.
- File `data/tweet_demo.csv` dari materi **Fine-Tuning IndoBERT**.

```bash
pip install pandas scikit-learn
```

## 1. Posisi dalam Sistem

```text
Tweet
  ↓
Klasifikasi biner ── Non-Emergency → selesai
  ↓ Emergency
  ├── Jenis bantuan (multi-label)
  └── Penyebutan lokasi
  ↓
Ditinjau petugas
```

Kesalahan tahap pertama ikut terbawa: permintaan bantuan yang terlewat tidak akan sampai ke tahap jenis bantuan.

## 2. Multi-Class atau Multi-Label?

| Jenis | Jumlah label per teks | Contoh |
|---|---|---|
| Biner | Satu dari dua | `Emergency` / `Non-Emergency` |
| Multi-class | Tepat satu dari banyak | Jenis bencana utama |
| Multi-label | Nol, satu, atau beberapa | `evakuasi` **dan** `medis` |

“Ayah saya tertimpa tembok, butuh ambulans” membutuhkan penyelamatan sekaligus bantuan medis. Karena itu, kita memakai multi-label.

## 3. Menyiapkan Label

Empat label contoh berikut dipilih agar sederhana. Sesuaikan dengan kebutuhan petugas dan tulis aturannya di pedoman anotasi.

| Kode | Label | Aturan singkat |
|---|---|---|
| `E` | evakuasi | Perlu dipindahkan atau dijemput |
| `P` | penyelamatan | Ada orang terjebak, tertimbun, hilang, atau tenggelam, atau perlu tim SAR/pemadam |
| `M` | medis | Ada orang sakit atau luka, atau perlu obat |
| `L` | logistik | Perlu makanan, air, tenda, atau barang lain |

Kode berikut memberi label pada 40 kalimat `Emergency` sesuai urutannya di file:

```python
import numpy as np
import pandas as pd

LABEL = ["evakuasi", "penyelamatan", "medis", "logistik"]
KODE = ("E EP E E P M L L L M "
        "P E P P E E L M M P "
        "M E E L L L EM P EP P "
        "M M P ML PM E L P E E").split()

df = pd.read_csv("data/tweet_demo.csv")
d = df[df["label"] == "Emergency"].reset_index(drop=True)
assert len(KODE) == len(d)

Y = np.array([[int(h in k) for h in "EPML"] for k in KODE])
print(pd.Series(Y.sum(axis=0), index=LABEL).to_string())
print("Teks dengan lebih dari satu label:", int((Y.sum(axis=1) > 1).sum()))
print(d["text"][26], "->", [n for n, v in zip(LABEL, Y[26]) if v])
```

Output:

```text
evakuasi        14
penyelamatan    12
medis           10
logistik         9
Teks dengan lebih dari satu label: 5
min tolong, air masuk rumah, ortu sy sakit ga bisa jalan -> ['evakuasi', 'medis']
```

Label ini dibuat oleh satu orang hanya untuk latihan. Pada penelitian nyata, gunakan beberapa annotator dan hitung kappa **untuk setiap label**.

## 4. Baseline Multi-Label

`OneVsRestClassifier` melatih satu model biner untuk setiap label.

```python
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, hamming_loss
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import make_pipeline

model = make_pipeline(
    TfidfVectorizer(sublinear_tf=True),
    OneVsRestClassifier(LogisticRegression(class_weight="balanced", max_iter=1000)))

cv = KFold(n_splits=5, shuffle=True, random_state=42)
pred = cross_val_predict(model, d["text"], Y, cv=cv)

print(classification_report(Y, pred, target_names=LABEL, zero_division=0))
print("Hamming loss :", round(hamming_loss(Y, pred), 3))
print("Semua tepat  :", round((Y == pred).all(axis=1).mean(), 3))
print("Tanpa label  :", int((pred.sum(axis=1) == 0).sum()), "teks")
```

Output:

```text
              precision    recall  f1-score   support

    evakuasi       0.55      0.43      0.48        14
penyelamatan       0.56      0.42      0.48        12
       medis       1.00      0.10      0.18        10
    logistik       0.00      0.00      0.00         9

   micro avg       0.50      0.27      0.35        45
   macro avg       0.53      0.24      0.28        45
weighted avg       0.54      0.27      0.32        45
 samples avg       0.28      0.28      0.27        45

Hamming loss : 0.281
Semua tepat  : 0.2
Tanpa label  : 18 teks
```

| Ukuran | Arti |
|---|---|
| Macro-F1 | Rata-rata F1 semua label dengan bobot sama |
| Hamming loss | Proporsi keputusan label yang salah; semakin kecil semakin baik |
| Semua tepat | Proporsi teks yang seluruh labelnya benar |

Hasilnya lemah. `logistik` tidak pernah ditebak dengan benar karena hanya ada 9 contoh dan kata-katanya sangat beragam: air, susu, tenda, beras. Angka ini menunjukkan dua hal: lihat metrik **setiap label**, dan kumpulkan lebih banyak contoh sebelum memakai model yang lebih besar.

Teks yang dinyatakan `Emergency` tetapi tidak memperoleh jenis bantuan harus tetap tampil sebagai “jenis belum diketahui”, bukan dibuang.

## 5. IndoBERT untuk Multi-Label

Training loop-nya sama seperti materi Fine-Tuning. Yang berbeda ada tiga: `problem_type`, tipe label, dan fungsi aktivasi.

```python title="contoh_indobert_multilabel.py"
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

NAMA_MODEL = "indobenchmark/indobert-base-p1"
tokenizer = AutoTokenizer.from_pretrained(NAMA_MODEL)
model_bert = AutoModelForSequenceClassification.from_pretrained(
    NAMA_MODEL,
    num_labels=len(LABEL),
    problem_type="multi_label_classification",      # memakai BCEWithLogitsLoss
    id2label=dict(enumerate(LABEL)),
    label2id={n: i for i, n in enumerate(LABEL)},
)

enc = tokenizer(d["text"].tolist()[:8], padding=True, truncation=True,
                max_length=64, return_tensors="pt")
target = torch.tensor(Y[:8], dtype=torch.float)      # float, bukan long

out = model_bert(**enc, labels=target)
out.loss.backward()                                  # lanjutkan dengan optimizer
prob = out.logits.sigmoid()                          # sigmoid, bukan softmax
```

Softmax memaksa semua label berebut total probabilitas 1. Sigmoid menilai setiap label secara terpisah, sehingga beberapa label dapat bernilai tinggi bersamaan. Model di atas belum dilatih, jadi probabilitasnya belum bermakna.

## 6. Mengekstrak Lokasi

Mulai dari cara yang mudah diperiksa: **gazetteer** (kamus nama tempat) dan regex untuk pola alamat.

```python
import re

GAZETTEER = {                       # koordinat perkiraan pusat kota
    "palu": ("Kota Palu", -0.90, 119.87),
    "makassar": ("Kota Makassar", -5.15, 119.43),
    "padang": ("Kota Padang", -0.95, 100.35),
}
POLA_TEMPAT = re.compile(
    r"\b(" + "|".join(map(re.escape, GAZETTEER)) + r")\b", re.IGNORECASE)
POLA_RT = re.compile(r"\bRT\s*\.?\s*(\d{1,3})(?:\s*/?\s*RW\s*\.?\s*(\d{1,3}))?",
                     re.IGNORECASE)
POLA_WILAYAH = re.compile(
    r"\b(?:[Dd]esa|[Dd]usun|[Kk]elurahan|[Kk]ecamatan|[Jj]alan|[Jj]l\.?)"
    r"\s+[A-Z]\w*(?:\s+[A-Z]\w*)*")

def ekstrak_lokasi(teks):
    return {
        "kota": [GAZETTEER[m.lower()][0] for m in POLA_TEMPAT.findall(teks)],
        "rt_rw": [m.group(0) for m in POLA_RT.finditer(teks)],
        "wilayah": POLA_WILAYAH.findall(teks),
    }

contoh = [
    "Tolong evakuasi warga RT 02/RW 05 Kelurahan Contoh Indah, Palu",
    "Longsor di Desa Sukamaju butuh alat berat",
    "Semoga warga Makassar yang sedang di Palu selamat",
    "Lagi makan nasi padang sambil nonton berita banjir",
    "air masuk rumah di desa sukamaju",
]
for t in contoh:
    print(t, "\n  ", ekstrak_lokasi(t))
```

Output:

```text
Tolong evakuasi warga RT 02/RW 05 Kelurahan Contoh Indah, Palu
   {'kota': ['Kota Palu'], 'rt_rw': ['RT 02/RW 05'], 'wilayah': ['Kelurahan Contoh Indah']}
Longsor di Desa Sukamaju butuh alat berat
   {'kota': [], 'rt_rw': [], 'wilayah': ['Desa Sukamaju']}
Semoga warga Makassar yang sedang di Palu selamat
   {'kota': ['Kota Makassar', 'Kota Palu'], 'rt_rw': [], 'wilayah': []}
Lagi makan nasi padang sambil nonton berita banjir
   {'kota': ['Kota Padang'], 'rt_rw': [], 'wilayah': []}
air masuk rumah di desa sukamaju
   {'kota': [], 'rt_rw': [], 'wilayah': []}
```

Dua contoh pertama berhasil. Tiga contoh terakhir menunjukkan batasnya:

- dua kota disebut, tetapi sistem tidak tahu mana lokasi kejadian;
- “nasi padang” dianggap Kota Padang;
- nama desa dengan huruf kecil tidak terdeteksi.

### 6.1 Kapan memakai NER?

**Named Entity Recognition** (NER) memberi label pada setiap token berdasarkan konteks, biasanya dengan skema BIO:

```text
Longsor  di  Desa   Sukamaju  butuh  alat  berat
O        O   B-LOC  I-LOC     O      O     O
```

NER dapat mengenali nama yang tidak ada di kamus dan berpeluang membedakan “nasi padang” dari Kota Padang. Gantinya, NER membutuhkan data berlabel per token. Modelnya dilatih dengan `AutoModelForTokenClassification`. Mulailah dari gazetteer, ukur kesalahannya, lalu putuskan apakah NER diperlukan.

### 6.2 Dari nama ke koordinat

Mengubah nama tempat menjadi koordinat disebut **geocoding**. Koordinat pada `GAZETTEER` hanya menunjukkan pusat kota, **bukan posisi korban**. Nama desa yang sama juga dapat ditemukan di banyak kabupaten. Tampilkan tingkat ketelitiannya, misalnya “perkiraan tingkat kota”, dan minta petugas memastikannya.

## 7. Mengevaluasi Ekstraksi Lokasi

Bandingkan hasil dengan lokasi yang ditandai manusia:

```python
acuan = [{"Kota Palu"}, set(), {"Kota Makassar", "Kota Palu"}, set(), set()]
hasil = [set(ekstrak_lokasi(t)["kota"]) for t in contoh]

tp = sum(len(a & h) for a, h in zip(acuan, hasil))
fp = sum(len(h - a) for a, h in zip(acuan, hasil))
fn = sum(len(a - h) for a, h in zip(acuan, hasil))
print(f"TP {tp} | FP {fp} | FN {fn}")
print(f"Precision {tp / (tp + fp):.2f} | Recall {tp / (tp + fn):.2f}")
```

Output:

```text
TP 3 | FP 1 | FN 0
Precision 0.75 | Recall 1.00
```

Lima kalimat hanya cukup untuk memperlihatkan cara menghitung, bukan untuk menilai sistem.

## 8. Privasi dan Keselamatan

- Alamat rinci dapat membahayakan pelapor. Batasi aksesnya untuk petugas yang berwenang.
- Pada dashboard publik, tampilkan lokasi tingkat kota atau kecamatan saja.
- Jangan menentukan urutan penanganan hanya dari keluaran model.
- Simpan teks tersamar agar petugas dapat memeriksa hasil ekstraksi.

## 9. Kesalahan Umum

1. Memakai softmax untuk multi-label.
2. Menyembunyikan teks yang tidak memperoleh jenis bantuan.
3. Hanya melaporkan rata-rata, padahal satu label gagal total.
4. Menganggap lokasi yang disebut selalu lokasi kejadian.
5. Menampilkan koordinat pusat kota seolah-olah posisi korban.

## 10. Latihan

### Latihan 1 — Aturan label

Apa label untuk “Ibu saya sesak napas dan kami terjebak di lantai dua”?

??? success "Kunci jawaban"

    `medis` dan `penyelamatan`. Jika pedoman Anda menyatakan orang terjebak banjir juga perlu dijemput, tambahkan `evakuasi`. Yang penting, aturannya tertulis dan konsisten.

### Latihan 2 — Mengurangi salah deteksi

Ubah `ekstrak_lokasi()` agar “nasi padang” tidak dianggap lokasi.

??? tip "Petunjuk"

    Tambahkan negative lookbehind `(?<!nasi )` sebelum nama kota. Perhatikan bahwa cara ini hanya menangani satu frasa.

### Latihan 3 — Ambang per label

Gunakan `method="predict_proba"` pada `cross_val_predict`, lalu coba ambang 0,4 untuk `medis`. Bagaimana recall dan precision-nya berubah?

### Latihan 4 — Menambah ke API

Rancang response `/predict` yang memuat `jenis_bantuan` dan `lokasi`. Apa isinya jika teks diprediksi `Non-Emergency`?

## 11. Checklist Penguasaan

- [ ] Saya dapat membedakan multi-class dan multi-label.
- [ ] Saya mengevaluasi setiap label secara terpisah.
- [ ] Saya tahu alasan memakai sigmoid untuk multi-label.
- [ ] Saya dapat mengekstrak lokasi dengan gazetteer dan regex.
- [ ] Saya memahami batas ketelitian lokasi.
- [ ] Saya melindungi alamat pelapor.

## 12. Ringkasan

- Jenis bantuan adalah masalah multi-label karena satu teks dapat memuat beberapa kebutuhan.
- Baseline TF-IDF tetap diperlukan sebelum memakai IndoBERT.
- Gazetteer dan regex mudah diperiksa, tetapi tidak memahami konteks.
- Lokasi yang disebut belum tentu lokasi kejadian.
- Semua keluaran tetap perlu ditinjau manusia.

## Referensi

- Dokumentasi scikit-learn: *Multiclass and multioutput algorithms*.
- Dokumentasi Hugging Face Transformers: *Token classification*.
- Imran, M., Castillo, C., Diaz, F., & Vieweg, S. (2015). *Processing Social Media Messages in Mass Emergency: A Survey*. ACM Computing Surveys.
