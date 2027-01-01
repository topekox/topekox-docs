# Eksperimen Penelitian: Membandingkan Model secara Adil

Melatih model saja belum cukup untuk sebuah penelitian. Anda perlu menunjukkan bahwa perbandingannya adil, dapat diulang, dan tidak terjadi karena kebetulan. Pada materi ini kita membandingkan **TF-IDF + Logistic Regression**, **TF-IDF + SVM**, dan **IndoBERT**.

## Tujuan Pembelajaran

Setelah mempelajari materi ini, Anda diharapkan mampu:

1. Menyusun pertanyaan penelitian dan hipotesis.
2. Merancang eksperimen yang adil.
3. Menjalankan baseline dan IndoBERT pada pembagian data yang sama.
4. Mengukur variasi hasil akibat seed.
5. Menghitung confidence interval dengan bootstrap.
6. Menguji perbedaan dua model dengan uji McNemar.
7. Melakukan analisis kesalahan.
8. Mencatat eksperimen agar dapat diulang.

## Prasyarat

- Materi **Fine-Tuning IndoBERT** dan file `data/tweet_demo.csv` dari materi tersebut.
- Materi **Evaluasi NLP Klasifikasi Text**.

```bash
pip install torch transformers scikit-learn pandas scipy
```

## 1. Dari Masalah ke Pertanyaan Penelitian

Eksperimen yang baik dimulai dari pertanyaan, bukan dari model.

| Komponen | Contoh |
|---|---|
| Masalah | Tweet permintaan bantuan bercampur dengan berita dan opini. |
| Pertanyaan (RQ1) | Bagaimana performa TF-IDF + LR, TF-IDF + SVM, dan IndoBERT? |
| Pertanyaan (RQ2) | Jenis kesalahan apa yang paling sering dibuat model? |
| Hipotesis | IndoBERT memiliki macro-F1 lebih tinggi daripada baseline. |
| Metrik utama | Macro-F1 dan recall kelas `Emergency`. |

Tentukan metrik utama **sebelum** melihat hasil. Memilih metrik setelah melihat hasil membuka peluang untuk hanya menampilkan angka yang menguntungkan.

### 1.1 Jenis variabel

| Variabel | Arti | Contoh |
|---|---|---|
| Bebas | Hal yang sengaja diubah | Jenis model |
| Terikat | Hal yang diukur | Macro-F1, recall |
| Kontrol | Hal yang dibuat sama | Data, pembagian data, metrik |

## 2. Prinsip Perbandingan yang Adil

1. Semua model memakai **data dan pembagian yang sama**.
2. Setiap model boleh memakai preprocessing yang sesuai, asalkan dicatat.
3. Anggaran tuning sebanding. Jangan hanya melakukan tuning pada model favorit.
4. Data test tidak dipakai untuk mengambil keputusan.
5. Hasil dilaporkan beserta ketidakpastiannya.

## 3. Desain Eksperimen

Data latihan kita hanya 80 kalimat. Jika test set-nya 12 kalimat, hasilnya sangat mudah berubah. Karena itu, kita memakai **5-fold cross-validation**:

```text
Fold 1: [ UJI ][train][train][train][train]
Fold 2: [train][ UJI ][train][train][train]
Fold 3: [train][train][ UJI ][train][train]
Fold 4: [train][train][train][ UJI ][train]
Fold 5: [train][train][train][train][ UJI ]
```

Setiap kalimat diuji tepat satu kali oleh model yang belum pernah melihatnya. Prediksi gabungan ini disebut **out-of-fold prediction**.

> Pada penelitian dengan data yang cukup besar, sediakan test set terpisah. Cross-validation dilakukan hanya di dalam data training untuk memilih konfigurasi.

```python
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

df = pd.read_csv("data/tweet_demo.csv")
teks = df["text"].to_numpy()
y = (df["label"] == "Emergency").astype(int).to_numpy()

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
folds = list(cv.split(teks, y))

for i, (tr, te) in enumerate(folds, 1):
    print(f"Fold {i}: train {len(tr)}, uji {len(te)}, Emergency pada uji {y[te].sum()}")
```

Output:

```text
Fold 1: train 64, uji 16, Emergency pada uji 8
Fold 2: train 64, uji 16, Emergency pada uji 8
Fold 3: train 64, uji 16, Emergency pada uji 8
Fold 4: train 64, uji 16, Emergency pada uji 8
Fold 5: train 64, uji 16, Emergency pada uji 8
```

Variabel `folds` dipakai oleh semua model. Itulah yang membuat perbandingan ini berpasangan dan adil.

## 4. Baseline TF-IDF

```python
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

def oof_sklearn(buat_model):
    pred = np.zeros(len(y), dtype=int)
    for tr, te in folds:
        m = buat_model()                 # model baru untuk setiap fold
        m.fit(teks[tr], y[tr])           # vocabulary hanya dari data train
        pred[te] = m.predict(teks[te])
    return pred

def tfidf():
    return TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)

pred = {
    "TF-IDF + LR": oof_sklearn(
        lambda: make_pipeline(tfidf(), LogisticRegression(max_iter=1000))),
    "TF-IDF + SVM": oof_sklearn(
        lambda: make_pipeline(tfidf(), LinearSVC(random_state=42))),
}

for nama, p in pred.items():
    print(f"{nama:13s} macro-F1 = {f1_score(y, p, average='macro'):.3f}")
```

Output:

```text
TF-IDF + LR   macro-F1 = 0.848
TF-IDF + SVM  macro-F1 = 0.848
```

`make_pipeline` memastikan TF-IDF hanya mempelajari data train pada setiap fold, sehingga tidak terjadi kebocoran data.

## 5. IndoBERT

Kode berikut merangkum training loop dari materi sebelumnya menjadi satu fungsi. Jumlah epoch ditetapkan 4 sejak awal. Kita **tidak** memilih epoch terbaik berdasarkan fold uji.

```python
import torch
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          get_linear_schedule_with_warmup, set_seed)

NAMA_MODEL = "indobenchmark/indobert-base-p1"
REVISI = "refs/pr/5"
device = "cuda" if torch.cuda.is_available() else "cpu"
tokenizer = AutoTokenizer.from_pretrained(NAMA_MODEL)

def latih_dan_prediksi(tr, te, seed=42, epochs=4, lr=2e-5, batch_size=8):
    set_seed(seed)
    model = AutoModelForSequenceClassification.from_pretrained(
        NAMA_MODEL, revision=REVISI, use_safetensors=True, num_labels=2).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    langkah = epochs * int(np.ceil(len(tr) / batch_size))
    sch = get_linear_schedule_with_warmup(opt, int(0.1 * langkah), langkah)
    acak = np.random.default_rng(seed)

    def enc(idx):
        return tokenizer(teks[idx].tolist(), padding=True, truncation=True,
                         max_length=32, return_tensors="pt").to(device)

    model.train()
    for _ in range(epochs):
        urutan = acak.permutation(tr)
        for i in range(0, len(urutan), batch_size):
            b = urutan[i:i + batch_size]
            opt.zero_grad()
            loss = model(**enc(b), labels=torch.tensor(y[b]).to(device)).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sch.step()

    model.eval()
    with torch.no_grad():
        return model(**enc(te)).logits.softmax(-1)[:, 1].cpu().numpy()

prob_bert = np.zeros(len(y))
for i, (tr, te) in enumerate(folds, 1):
    prob_bert[te] = latih_dan_prediksi(tr, te)
    f1 = f1_score(y[te], prob_bert[te] >= 0.5, average="macro")
    print(f"Fold {i}: macro-F1 = {f1:.3f}")

pred["IndoBERT"] = (prob_bert >= 0.5).astype(int)
```

Output:

```text
Fold 1: macro-F1 = 0.937
Fold 2: macro-F1 = 1.000
Fold 3: macro-F1 = 1.000
Fold 4: macro-F1 = 0.937
Fold 5: macro-F1 = 0.812
```

Skor setiap fold berbeda. Inilah alasan satu angka dari satu pembagian data tidak cukup.

## 6. Tabel Hasil

```python
hasil = pd.DataFrame([{
    "Model": nama,
    "Accuracy": (p == y).mean(),
    "Precision": precision_score(y, p),
    "Recall": recall_score(y, p),
    "Macro-F1": f1_score(y, p, average="macro"),
    "FN": int(((y == 1) & (p == 0)).sum()),
    "FP": int(((y == 0) & (p == 1)).sum()),
} for nama, p in pred.items()])

print(hasil.round(3).to_string(index=False))
```

Output:

```text
       Model  Accuracy  Precision  Recall  Macro-F1  FN  FP
 TF-IDF + LR     0.850      0.792   0.950     0.848   2  10
TF-IDF + SVM     0.850      0.792   0.950     0.848   2  10
    IndoBERT     0.938      0.949   0.925     0.937   3   2
```

`Precision` dan `Recall` pada tabel ini dihitung untuk kelas `Emergency`. **FN** adalah permintaan bantuan yang terlewat, sedangkan **FP** adalah alarm palsu.

Yang dapat dibaca dari tabel ini:

- Macro-F1 IndoBERT lebih tinggi daripada kedua baseline.
- Namun, **recall baseline sedikit lebih tinggi**: baseline melewatkan 2 permintaan bantuan, IndoBERT melewatkan 3.
- Baseline membayarnya dengan 10 alarm palsu, sedangkan IndoBERT hanya 2.

Jadi, jawaban atas “model mana yang terbaik?” bergantung pada metrik yang diutamakan. Laporkan hasil seperti ini apa adanya.

> Angka tersebut berasal dari 80 kalimat buatan. Jangan mengutipnya sebagai performa IndoBERT untuk deteksi tweet darurat.

## 7. Seberapa Besar Pengaruh Seed?

Seed memengaruhi bobot awal layer klasifikasi, urutan data, dan dropout. Kita ulangi fold pertama dengan tiga seed:

```python
tr, te = folds[0]
skor = []
for seed in [1, 2, 3]:
    p = latih_dan_prediksi(tr, te, seed=seed)
    skor.append(f1_score(y[te], p >= 0.5, average="macro"))
    print(f"Seed {seed}: macro-F1 = {skor[-1]:.3f}")

print(f"Rata-rata ± standar deviasi: {np.mean(skor):.3f} ± {np.std(skor, ddof=1):.3f}")
```

Output:

```text
Seed 1: macro-F1 = 0.875
Seed 2: macro-F1 = 0.937
Seed 3: macro-F1 = 0.875
Rata-rata ± standar deviasi: 0.896 ± 0.036
```

Hanya dengan mengganti seed, skornya bergeser walaupun data dan modelnya sama. Dalam laporan, tuliskan rata-rata dan standar deviasi dari beberapa seed, misalnya 3 atau 5. Jangan hanya melaporkan seed terbaik.

## 8. Confidence Interval dengan Bootstrap

**Bootstrap** memperkirakan ketidakpastian dengan mengambil ulang sampel data uji secara acak, berkali-kali, dengan pengembalian.

```python
def bootstrap_ci(y, p, n=2000, seed=42):
    rng = np.random.default_rng(seed)
    skor = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        skor.append(f1_score(y[i], p[i], average="macro"))
    return np.percentile(skor, [2.5, 97.5])

for nama, p in pred.items():
    bawah, atas = bootstrap_ci(y, p)
    print(f"{nama:13s} macro-F1 {f1_score(y, p, average='macro'):.3f} "
          f"(95% CI {bawah:.3f}–{atas:.3f})")
```

Output:

```text
TF-IDF + LR   macro-F1 0.848 (95% CI 0.760–0.925)
TF-IDF + SVM  macro-F1 0.848 (95% CI 0.760–0.925)
IndoBERT      macro-F1 0.937 (95% CI 0.875–0.987)
```

Rentang IndoBERT dan baseline masih saling tumpang tindih. Rentang yang lebar berarti hasilnya belum pasti. Menambah data uji biasanya mempersempit rentang tersebut.

## 9. Uji McNemar

Uji McNemar membandingkan dua model pada **data uji yang sama**. Uji ini hanya melihat contoh ketika salah satu model benar dan yang lain salah.

| | Model B benar | Model B salah |
|---|---|---|
| **Model A benar** | keduanya benar | \(b\) |
| **Model A salah** | \(c\) | keduanya salah |

Jika kedua model setara, nilai \(b\) dan \(c\) seharusnya hampir sama.

```python
from scipy.stats import binomtest

def mcnemar(y, p_a, p_b):
    b = int(((p_a == y) & (p_b != y)).sum())
    c = int(((p_a != y) & (p_b == y)).sum())
    nilai_p = binomtest(b, b + c, 0.5).pvalue if b + c else 1.0
    return b, c, nilai_p

for lawan in ["TF-IDF + LR", "TF-IDF + SVM"]:
    b, c, nilai_p = mcnemar(y, pred["IndoBERT"], pred[lawan])
    print(f"IndoBERT vs {lawan:13s}: hanya IndoBERT benar = {b}, "
          f"hanya lawan benar = {c}, p = {nilai_p:.4f}")
```

Output:

```text
IndoBERT vs TF-IDF + LR  : hanya IndoBERT benar = 10, hanya lawan benar = 3, p = 0.0923
IndoBERT vs TF-IDF + SVM : hanya IndoBERT benar = 10, hanya lawan benar = 3, p = 0.0923
```

Nilai p di atas 0,05. Walaupun macro-F1 IndoBERT lebih tinggi hampir 0,09, **data 80 kalimat ini belum cukup untuk menyimpulkan bahwa IndoBERT benar-benar lebih baik**.

### Cara membaca p-value

- p-value kecil, umumnya di bawah 0,05, berarti perbedaan sebesar ini jarang muncul jika kedua model sebenarnya setara.
- p-value besar **tidak membuktikan** kedua model sama. Bisa jadi datanya terlalu sedikit.
- Signifikan secara statistik belum tentu penting secara praktis. Lihat juga besar selisih recall dan F1.

> Jika membandingkan banyak pasangan model, peluang menemukan hasil “signifikan” karena kebetulan ikut naik. Gunakan koreksi seperti Holm atau Bonferroni.

> Pada cross-validation, model dari fold berbeda dilatih dengan data yang saling tumpang tindih. Karena itu, p-value di sini merupakan pendekatan. Pada penelitian utama, terapkan uji ini pada test set terpisah.

## 10. Analisis Kesalahan

Metrik memberi tahu **berapa banyak** kesalahan. Analisis kesalahan memberi tahu **mengapa**.

```python
p = pred["IndoBERT"]

print("Permintaan bantuan yang terlewat (FN):")
for t, s in zip(teks[(y == 1) & (p == 0)], prob_bert[(y == 1) & (p == 0)]):
    print(f"  {s:.2f}  {t}")

print("Alarm palsu (FP):")
for t, s in zip(teks[(y == 0) & (p == 1)], prob_bert[(y == 0) & (p == 1)]):
    print(f"  {s:.2f}  {t}")
```

Output:

```text
Permintaan bantuan yang terlewat (FN):
  0.36  Posko kami kehabisan air bersih sejak kemarin
  0.15  Korban luka parah belum mendapat pertolongan medis
  0.50  Ada puluhan orang terjebak di masjid karena banjir bandang
Alarm palsu (FP):
  0.60  Kemarin ikut pelatihan pertolongan pertama, seru sekali
  0.75  min, tolong info jam buka kantor BPBD ya
```

Nilai `0.50` pada kalimat terakhir sebenarnya sedikit di bawah 0,5 dan terlihat 0,50 karena pembulatan. Pada alarm palsu, kata seperti *tolong* dan *pertolongan* tampaknya ikut menyesatkan model.

Beri kategori pada setiap kesalahan, lalu hitung jumlahnya. Contoh kategori:

| Kategori | Contoh |
|---|---|
| Kata pemicu menyesatkan | “Tolong bagikan info donor darah” |
| Kebutuhan tersirat | “Air sudah sampai atap dan kami di atas” |
| Bahasa informal | “tlg jmpt kami” |
| Label meragukan | Dua annotator dapat berbeda pendapat |

Jika banyak kesalahan berasal dari label yang meragukan, perbaiki pedoman anotasi sebelum mengganti model.

## 11. Ablation Study

**Ablation study** menghapus atau mengubah satu komponen untuk mengetahui pengaruhnya. Contohnya, apakah bigram berguna pada baseline?

```python
for nama, ngram in [("unigram", (1, 1)), ("unigram + bigram", (1, 2))]:
    p = oof_sklearn(lambda: make_pipeline(
        TfidfVectorizer(ngram_range=ngram, sublinear_tf=True),
        LinearSVC(random_state=42)))
    print(f"{nama:17s} macro-F1 = {f1_score(y, p, average='macro'):.3f} | "
          f"recall Emergency = {recall_score(y, p):.3f}")
```

Output:

```text
unigram           macro-F1 = 0.861 | recall Emergency = 0.950
unigram + bigram  macro-F1 = 0.848 | recall Emergency = 0.950
```

Pada data ini, menambahkan bigram tidak membantu. Selisihnya kecil, jadi belum dapat dianggap pasti.

Ide ablation untuk IndoBERT: dengan dan tanpa normalisasi slang, `max_length` 64 dan 128, atau varian `p1` dan `p2`.

### 11.1 Uji robustness

Ablation mengubah **model**, sedangkan uji robustness mengubah **input**. Tujuannya memeriksa apakah prediksi tetap benar saat tweet ditulis dengan singkatan, salah ketik, atau huruf kapital. Model dilatih pada teks asli, lalu diuji pada teks yang diubah.

```python
import random

SLANG = {"tolong": "tlg", "tidak": "ga", "kami": "kmi", "bantuan": "bntuan",
         "yang": "yg", "sudah": "udh", "butuh": "bth", "rumah": "rmh",
         "segera": "sgera", "banjir": "bnjir", "belum": "blm"}

def ke_slang(t):
    return " ".join(SLANG.get(k.lower().strip(",."), k) for k in t.split())

def salah_ketik(t, seed=42):
    """Tukar dua huruf bersebelahan pada sebagian kata panjang."""
    acak, hasil = random.Random(seed), []
    for k in t.split():
        if len(k) > 4 and acak.random() < 0.5:
            i = acak.randrange(1, len(k) - 2)
            k = k[:i] + k[i + 1] + k[i] + k[i + 2:]
        hasil.append(k)
    return " ".join(hasil)

gangguan = {"asli": lambda t: t, "KAPITAL": str.upper,
            "slang": ke_slang, "salah ketik": salah_ketik}

model_uji = {
    "kata": lambda: make_pipeline(tfidf(), LinearSVC(random_state=42)),
    "karakter": lambda: make_pipeline(
        TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True),
        LinearSVC(random_state=42)),
}

print(f"{'gangguan':12s} {'fitur kata':>11s} {'fitur karakter':>15s}   (recall Emergency)")
for nama, ubah in gangguan.items():
    teks_uji = np.array([ubah(t) for t in teks], dtype=object)
    skor = []
    for buat in model_uji.values():
        p = np.zeros(len(y), dtype=int)
        for tr, te in folds:
            p[te] = buat().fit(teks[tr], y[tr]).predict(teks_uji[te])
        skor.append(recall_score(y, p))
    print(f"{nama:12s} {skor[0]:11.3f} {skor[1]:15.3f}")
```

Output:

```text
gangguan      fitur kata  fitur karakter   (recall Emergency)
asli               0.950           0.925
KAPITAL            0.950           0.925
slang              0.750           0.700
salah ketik        0.925           0.900
```

Huruf kapital tidak berpengaruh karena `TfidfVectorizer` mengubah teks menjadi huruf kecil. Singkatan paling merusak: recall fitur kata turun dari 0,950 menjadi 0,750. Fitur karakter sering dianggap lebih tahan salah ketik, tetapi pada data kecil ini tidak lebih baik. Itulah alasan dugaan perlu diuji.

Uji IndoBERT dengan cara yang sama: panggil model hasil training pada `teks_uji`. Laporkan selisih terhadap teks asli, bukan hanya skor akhirnya. Periksa juga beberapa teks hasil gangguan secara manual untuk memastikan labelnya tidak berubah.

## 12. Mencatat Eksperimen

Simpan prediksi dan konfigurasi, bukan hanya angka akhirnya:

```python
import json, os, platform
import sklearn, transformers

os.makedirs("reports", exist_ok=True)
pd.DataFrame({"text": teks, "y": y, **pred}).to_csv(
    "reports/prediksi_oof.csv", index=False)

catatan = {
    "dataset": "data/tweet_demo.csv",
    "jumlah_data": len(y),
    "validasi": "5-fold stratified, seed 42",
    "model": NAMA_MODEL,
    "revisi": REVISI,
    "hyperparameter": {"epochs": 4, "lr": 2e-5, "batch_size": 8, "max_length": 32},
    "versi": {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "scikit-learn": sklearn.__version__,
    },
}
with open("reports/eksperimen.json", "w") as f:
    json.dump(catatan, f, indent=2)

print(json.dumps(catatan, indent=2))
```

Output:

```text
{
  "dataset": "data/tweet_demo.csv",
  "jumlah_data": 80,
  "validasi": "5-fold stratified, seed 42",
  "model": "indobenchmark/indobert-base-p1",
  "revisi": "refs/pr/5",
  "hyperparameter": {
    "epochs": 4,
    "lr": 2e-05,
    "batch_size": 8,
    "max_length": 32
  },
  "versi": {
    "python": "3.14.7",
    "torch": "2.16.0",
    "transformers": "5.27.1",
    "scikit-learn": "1.10.0"
  }
}
```

Dengan file prediksi, Anda dapat menghitung metrik baru tanpa melatih ulang model.

> Seed membantu, tetapi tidak menjamin angka identik di semua perangkat. Perbedaan GPU dan versi library dapat menghasilkan selisih kecil.

## 13. Kesalahan Umum

1. Membandingkan model dengan pembagian data yang berbeda.
2. Memilih hyperparameter berdasarkan hasil test.
3. Hanya melaporkan seed atau fold terbaik.
4. Hanya melaporkan accuracy.
5. Menyimpulkan model lebih baik karena selisih yang sangat kecil.
6. Menghapus contoh sulit agar skor naik.
7. Tidak melaporkan hasil yang bertentangan dengan hipotesis.

## 14. Latihan

### Latihan 1 — Merancang eksperimen

Tulis satu pertanyaan penelitian lengkap dengan variabel bebas, variabel terikat, dan tiga variabel kontrol.

### Latihan 2 — Menambah model

Tambahkan `MultinomialNB` sebagai baseline dengan `folds` yang sama. Bandingkan hasilnya.

### Latihan 3 — Membaca statistik

Model A memiliki macro-F1 0,84 dan model B 0,82 dengan p-value 0,41. Bolehkah Anda menyimpulkan A lebih baik?

??? success "Kunci jawaban"

    Belum. Buktinya tidak cukup untuk menyatakan ada perbedaan. Anda juga tidak boleh menyimpulkan keduanya pasti sama.

### Latihan 4 — Kategori kesalahan

Kelompokkan semua kesalahan IndoBERT dari Bagian 10 ke dalam beberapa kategori. Kategori mana yang paling banyak?

## 15. Checklist Penguasaan

- [ ] Saya menentukan metrik utama sebelum eksperimen.
- [ ] Saya memakai pembagian data yang sama untuk semua model.
- [ ] Saya melaporkan variasi antar-seed.
- [ ] Saya dapat menghitung dan membaca confidence interval.
- [ ] Saya dapat menjelaskan hasil uji McNemar.
- [ ] Saya melakukan analisis kesalahan.
- [ ] Saya menyimpan konfigurasi dan prediksi.

## 16. Ringkasan

- Eksperimen dimulai dari pertanyaan, bukan dari model.
- Perbandingan adil memakai data, pembagian, dan metrik yang sama.
- Laporkan ketidakpastian melalui seed, confidence interval, dan uji statistik.
- Analisis kesalahan sering lebih berguna daripada kenaikan skor yang kecil.
- Langkah berikutnya adalah **Dataset Penelitian**, karena kualitas data menentukan kualitas kesimpulan.

## Referensi

- Dietterich, T. G. (1998). *Approximate Statistical Tests for Comparing Supervised Classification Learning Algorithms*. Neural Computation.
- Dror, R., dkk. (2018). *The Hitchhiker's Guide to Testing Statistical Significance in Natural Language Processing*. ACL.
