# Imbalanced Dataset

Dataset disebut **imbalanced** atau tidak seimbang jika jumlah data antarkelas berbeda jauh. Pada tweet bencana, permintaan bantuan biasanya jauh lebih sedikit daripada berita, doa, dan opini. Materi ini membahas cara mengenali, mengevaluasi, dan menanganinya.

## Tujuan Pembelajaran

Setelah mempelajari materi ini, Anda diharapkan mampu:

1. Mengenali dataset yang tidak seimbang.
2. Menjelaskan mengapa accuracy dapat menyesatkan.
3. Menggunakan class weight.
4. Melakukan oversampling dan undersampling dengan benar.
5. Menyesuaikan ambang keputusan.
6. Menerapkan weighted loss pada PyTorch dan IndoBERT.
7. Menghindari kebocoran data saat resampling.

## Prasyarat

- Materi **Evaluasi NLP Klasifikasi Text**.
- File `data/tweet_demo.csv` dari materi **Fine-Tuning IndoBERT**.

```bash
pip install pandas scikit-learn imbalanced-learn torch
```

## 1. Mengapa Ini Menjadi Masalah?

Misalkan ada 100 tweet: 95 `Non-Emergency` dan 5 `Emergency`. Model paling malas selalu menjawab `Non-Emergency`:

```python
from sklearn.metrics import accuracy_score, f1_score, recall_score

y_asli = [0] * 95 + [1] * 5       # 1 = Emergency
y_malas = [0] * 100

print("Accuracy        :", accuracy_score(y_asli, y_malas))
print("Recall Emergency:", recall_score(y_asli, y_malas))
print("Macro-F1        :", round(f1_score(y_asli, y_malas, average="macro"), 3))
```

Output:

```text
Accuracy        : 0.95
Recall Emergency: 0.0
Macro-F1        : 0.487
```

Accuracy mencapai 95%, tetapi **semua permintaan bantuan terlewat**. Karena itu, laporkan recall, precision, dan F1 setiap kelas.

### 1.1 Imbalance ratio

\[
IR = \frac{\text{jumlah kelas mayoritas}}{\text{jumlah kelas minoritas}}
\]

Pada contoh di atas, \(IR = 95 / 5 = 19\). Tidak ada batas pasti kapan data disebut “terlalu” tidak seimbang. Tingkat kesulitan tugas dan jumlah data minoritas juga berpengaruh.

## 2. Menyiapkan Data Tidak Seimbang

Dataset latihan kita seimbang, yaitu 40 banding 40. Untuk simulasi, kita ambil semua `Non-Emergency` dan hanya 10 `Emergency`.

```python
import numpy as np
import pandas as pd

df = pd.read_csv("data/tweet_demo.csv")
df["y"] = (df["label"] == "Emergency").astype(int)

data = pd.concat([
    df[df["y"] == 0],
    df[df["y"] == 1].sample(10, random_state=42),
]).sample(frac=1, random_state=42).reset_index(drop=True)

X, y = data["text"], data["y"]
jumlah = y.value_counts()
print(jumlah.rename({0: "Non-Emergency", 1: "Emergency"}).to_string())
print("Imbalance ratio:", jumlah[0] / jumlah[1])
```

Output:

```text
y
Non-Emergency    40
Emergency        10
Imbalance ratio: 4.0
```

## 3. Baseline tanpa Penanganan

Selalu mulai dari model tanpa penanganan khusus sebagai pembanding. Kita gunakan cross-validation berstratifikasi agar setiap fold memiliki contoh `Emergency`.

```python
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

def laporkan(nama, y, pred):
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    print(f"{nama:22s} acc {accuracy_score(y, pred):.2f} | "
          f"prec {precision_score(y, pred, zero_division=0):.2f} | "
          f"recall {recall_score(y, pred):.2f} | "
          f"macro-F1 {f1_score(y, pred, average='macro'):.2f} | FN {fn} FP {fp}")

biasa = make_pipeline(TfidfVectorizer(), LogisticRegression(max_iter=1000))
pred_biasa = cross_val_predict(biasa, X, y, cv=cv)
laporkan("Tanpa penanganan", y, pred_biasa)
```

Output:

```text
Tanpa penanganan       acc 0.80 | prec 0.00 | recall 0.00 | macro-F1 0.44 | FN 10 FP 0
```

Hasilnya persis seperti model malas tadi: accuracy 0,80 terlihat lumayan, tetapi recall 0,00. **Tidak satu pun** dari 10 permintaan bantuan ditemukan.

## 4. Class Weight

Class weight memberi “hukuman” lebih besar saat model salah pada kelas minoritas. Rumus mode `balanced`:

\[
w_c = \frac{N}{K \times n_c}
\]

- \(N\): jumlah seluruh data.
- \(K\): jumlah kelas.
- \(n_c\): jumlah data pada kelas \(c\).

```python
from sklearn.utils.class_weight import compute_class_weight

bobot = compute_class_weight("balanced", classes=np.array([0, 1]), y=y)
print("Bobot Non-Emergency:", bobot[0])
print("Bobot Emergency    :", bobot[1])

berbobot = make_pipeline(
    TfidfVectorizer(),
    LogisticRegression(max_iter=1000, class_weight="balanced"))
pred_bobot = cross_val_predict(berbobot, X, y, cv=cv)

laporkan("Tanpa penanganan", y, pred_biasa)
laporkan("Class weight", y, pred_bobot)
```

Output:

```text
Bobot Non-Emergency: 0.625
Bobot Emergency    : 2.5
Tanpa penanganan       acc 0.80 | prec 0.00 | recall 0.00 | macro-F1 0.44 | FN 10 FP 0
Class weight           acc 0.78 | prec 0.40 | recall 0.20 | macro-F1 0.57 | FN 8 FP 3
```

Recall naik, tetapi masih rendah. Class weight bukan obat untuk segala masalah, apalagi jika contoh `Emergency` hanya 10.

Kesalahan pada satu contoh `Emergency` kini bernilai empat kali kesalahan pada satu contoh `Non-Emergency`. Kelebihannya, tidak ada data yang ditambah atau dibuang.

## 5. Resampling

| Teknik | Cara | Risiko |
|---|---|---|
| Random oversampling | Menggandakan data minoritas | Overfitting pada data yang diulang |
| Random undersampling | Membuang data mayoritas | Kehilangan informasi |
| SMOTE | Membuat titik sintetis di antara data minoritas | Vektor hasil belum tentu mewakili kalimat nyata |
| Augmentasi teks | Membuat variasi kalimat | Label dapat berubah |

```python
from imblearn.over_sampling import RandomOverSampler
from imblearn.pipeline import make_pipeline as imb_pipeline
from imblearn.under_sampling import RandomUnderSampler

for nama, sampler in [
    ("Oversampling", RandomOverSampler(random_state=42)),
    ("Undersampling", RandomUnderSampler(random_state=42)),
]:
    m = imb_pipeline(TfidfVectorizer(), sampler, LogisticRegression(max_iter=1000))
    laporkan(nama, y, cross_val_predict(m, X, y, cv=cv))
```

Output:

```text
Oversampling           acc 0.76 | prec 0.25 | recall 0.10 | macro-F1 0.50 | FN 9 FP 3
Undersampling          acc 0.76 | prec 0.45 | recall 0.90 | macro-F1 0.71 | FN 1 FP 11
```

Pada data ini undersampling memberi recall tertinggi, dengan 11 alarm palsu sebagai gantinya. Hasil pada dataset lain dapat berbeda, jadi selalu bandingkan beberapa cara.

Gunakan `make_pipeline` dari **imbalanced-learn**, bukan dari scikit-learn. Pipeline tersebut hanya melakukan resampling pada data train, sedangkan data uji dibiarkan apa adanya.

### 5.1 Kesalahan fatal: oversampling sebelum pembagian data

```python
X_salah, y_salah = RandomOverSampler(random_state=42).fit_resample(
    X.to_frame(), y)
pred_salah = cross_val_predict(biasa, X_salah["text"], y_salah, cv=cv)

laporkan("SALAH (bocor)", y_salah, pred_salah)
print("Teks unik Emergency:", X_salah.loc[y_salah == 1, "text"].nunique(),
      "dari", int((y_salah == 1).sum()), "baris")
```

Output:

```text
SALAH (bocor)          acc 0.95 | prec 0.95 | recall 0.95 | macro-F1 0.95 | FN 2 FP 2
Teks unik Emergency: 10 dari 40 baris
```

Skornya tampak luar biasa, tetapi palsu. Salinan kalimat yang sama ada di data train dan data uji, sehingga model hanya perlu mengingat.

> **Aturan utama:** bagi data dahulu, lalu lakukan resampling **hanya pada data train**.

### 5.2 Augmentasi teks

Augmentasi membuat variasi kalimat baru, misalnya dengan mengganti kata menjadi bentuk informalnya. Berbeda dengan oversampling, kalimatnya tidak sama persis.

```python
GANTI = {"tolong": ["tlg", "mohon"], "tidak": ["ga", "nggak"],
         "kami": ["kmi"], "butuh": ["perlu", "bth"], "segera": ["secepatnya"],
         "bantuan": ["bantuannya"], "rumah": ["rmh"], "belum": ["blm"]}

def augmentasi(teks, rng, peluang=0.7):
    hasil = []
    for kata in teks.split():
        pilihan = GANTI.get(kata.lower().strip(",."))
        ganti = pilihan and rng.random() < peluang
        hasil.append(str(rng.choice(pilihan)) if ganti else kata)
    return " ".join(hasil)

rng = np.random.default_rng(42)
asli = "Tolong, rumah kami terendam dan kami butuh perahu segera"
for _ in range(3):
    print(augmentasi(asli, rng))
```

Output:

```text
Tolong, rmh kami terendam dan kmi bth perahu segera
Tolong, rmh kmi terendam dan kmi butuh perahu secepatnya
Tolong, rmh kmi terendam dan kmi bth perahu segera
```

Lakukan augmentasi **hanya pada data train**, di dalam setiap fold:

```python
rng = np.random.default_rng(42)
pred_aug = np.zeros(len(y), dtype=int)
for tr, te in cv.split(X, y):
    X_tr, y_tr = list(X.iloc[tr]), list(y.iloc[tr])
    darurat = [t for t, label in zip(X_tr, y_tr) if label == 1]
    for t in darurat:
        for _ in range(3):                    # tiga variasi per kalimat
            X_tr.append(augmentasi(t, rng))
            y_tr.append(1)
    m = make_pipeline(TfidfVectorizer(), LogisticRegression(max_iter=1000))
    pred_aug[te] = m.fit(X_tr, y_tr).predict(X.iloc[te])

laporkan("Augmentasi", y, pred_aug)
```

Output:

```text
Augmentasi             acc 0.80 | prec 0.50 | recall 0.20 | macro-F1 0.58 | FN 8 FP 2
```

Recall naik dari 0,00 menjadi 0,20, sama seperti class weight. Variasi kata tidak menambah **situasi** baru, sehingga manfaatnya terbatas. Mengumpulkan contoh `Emergency` asli tetap lebih berharga.

Baca sebagian hasil augmentasi sebelum dipakai. Jangan mengganti atau menghapus kata yang menentukan label, misalnya mengubah “belum dievakuasi” menjadi “sudah dievakuasi”.

## 6. Menyesuaikan Ambang Keputusan

Secara bawaan, probabilitas di atas 0,5 dianggap `Emergency`. Ambang ini boleh diubah. Menurunkannya biasanya menaikkan recall, tetapi menambah alarm palsu.

```python
prob = cross_val_predict(biasa, X, y, cv=cv, method="predict_proba")[:, 1]

print("Probabilitas Emergency tertinggi:", prob.max().round(3))
for ambang in [0.5, 0.3, 0.25, 0.2, 0.15]:
    laporkan(f"Ambang {ambang}", y, (prob >= ambang).astype(int))
```

Output:

```text
Probabilitas Emergency tertinggi: 0.275
Ambang 0.5             acc 0.80 | prec 0.00 | recall 0.00 | macro-F1 0.44 | FN 10 FP 0
Ambang 0.3             acc 0.80 | prec 0.00 | recall 0.00 | macro-F1 0.44 | FN 10 FP 0
Ambang 0.25            acc 0.80 | prec 0.50 | recall 0.20 | macro-F1 0.58 | FN 8 FP 2
Ambang 0.2             acc 0.78 | prec 0.48 | recall 1.00 | macro-F1 0.74 | FN 0 FP 11
Ambang 0.15            acc 0.20 | prec 0.20 | recall 1.00 | macro-F1 0.17 | FN 0 FP 40
```

Tidak ada probabilitas yang mencapai 0,5, sehingga ambang bawaan gagal total. Padahal model sebenarnya sudah memberi skor lebih tinggi pada banyak kalimat `Emergency`. Dengan ambang 0,2, semua permintaan bantuan ditemukan. Pada ambang 0,15, semua tweet dianggap darurat sehingga model tidak lagi berguna.

Perhatikan pertukaran antara **FN** dan **FP**. Ambang yang tepat bergantung pada biaya setiap kesalahan:

| Kesalahan | Akibat |
|---|---|
| False negative | Permintaan bantuan terlewat |
| False positive | Petugas memeriksa laporan yang tidak perlu |

Dalam penelitian ini, FN umumnya lebih berbahaya. Namun, terlalu banyak FP membuat petugas kewalahan dan akhirnya mengabaikan sistem.

> Pilih ambang memakai data **validation**, tetapkan nilainya, lalu evaluasi satu kali pada data test. Tabel di atas hanya untuk memperlihatkan pengaruh ambang.

### 6.1 Memilih ambang dari target recall

```python
def pilih_ambang(y, prob, target_recall=0.9):
    """Ambang tertinggi yang masih memenuhi target recall."""
    for t in sorted(set(prob), reverse=True):
        if recall_score(y, prob >= t) >= target_recall:
            return t

t = pilih_ambang(y, prob, target_recall=0.9)
print("Ambang terpilih:", round(t, 3))
laporkan("Target recall 0.9", y, (prob >= t).astype(int))
```

Output:

```text
Ambang terpilih: 0.204
Target recall 0.9      acc 0.78 | prec 0.47 | recall 0.90 | macro-F1 0.73 | FN 1 FP 10
```

### 6.2 Kalibrasi probabilitas

Probabilitas disebut **terkalibrasi** jika sesuai dengan kenyataan: dari semua tweet yang diberi skor 0,8, sekitar 80% memang `Emergency`. Ini penting jika angka tersebut ditampilkan kepada petugas.

Class weight menggeser probabilitas. Kita bandingkan rata-rata probabilitas dengan proporsi `Emergency` yang sebenarnya. **Brier score** adalah rata-rata kuadrat selisih antara probabilitas dan label; semakin kecil semakin baik.

```python
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import brier_score_loss

terkalibrasi = CalibratedClassifierCV(
    berbobot, method="sigmoid", cv=3, ensemble=False)

print(f"Proporsi Emergency sebenarnya: {y.mean():.2f}")
for nama, m in [("Tanpa penanganan", biasa), ("Class weight", berbobot),
                ("Class weight + kalibrasi", terkalibrasi)]:
    p = cross_val_predict(m, X, y, cv=cv, method="predict_proba")[:, 1]
    print(f"{nama:25s} rata-rata prob {p.mean():.2f} | "
          f"Brier {brier_score_loss(y, p):.3f}")
```

Output:

```text
Proporsi Emergency sebenarnya: 0.20
Tanpa penanganan          rata-rata prob 0.20 | Brier 0.151
Class weight              rata-rata prob 0.42 | Brier 0.192
Class weight + kalibrasi  rata-rata prob 0.22 | Brier 0.151
```

Dengan class weight, rata-rata probabilitas menjadi 0,42, padahal hanya 20% data yang `Emergency`. Setelah kalibrasi, rata-ratanya kembali mendekati kenyataan dan Brier score membaik. Dengan 10 contoh positif, angka ini hanya menggambarkan caranya.

Ambang harus dipilih ulang setelah kalibrasi karena skala probabilitasnya berubah. Untuk IndoBERT, cara yang umum adalah **temperature scaling**: logits dibagi satu angka \(T\) yang dipilih memakai data validation. Jika \(T > 1\), model menjadi tidak terlalu yakin, tetapi urutan dan label prediksinya pada ambang 0,5 tetap sama.

## 7. PR-AUC

Precision-recall curve menilai model pada semua ambang. Ringkasannya disebut **average precision** atau PR-AUC.

```python
from sklearn.metrics import average_precision_score, roc_auc_score

print("ROC-AUC            :", round(roc_auc_score(y, prob), 3))
print("PR-AUC             :", round(average_precision_score(y, prob), 3))
print("PR-AUC tebakan acak:", round(y.mean(), 3))
```

Output:

```text
ROC-AUC            : 0.848
PR-AUC             : 0.486
PR-AUC tebakan acak: 0.2
```

Nilai acuan PR-AUC adalah proporsi kelas positif, bukan 0,5. Pada data yang sangat tidak seimbang, PR-AUC sering lebih informatif daripada ROC-AUC karena berfokus pada kelas positif.

## 8. Weighted Loss pada PyTorch

Class weight juga dapat dipakai untuk IndoBERT melalui fungsi loss.

```python
import torch
import torch.nn as nn

# Dua contoh dengan prediksi yang sama-sama salah
logits = torch.tensor([[0.0, 1.0],     # aktual 0, diprediksi 1
                       [1.0, 0.0]])    # aktual 1, diprediksi 0
target = torch.tensor([0, 1])

tanpa = nn.CrossEntropyLoss(reduction="none")
dengan = nn.CrossEntropyLoss(
    weight=torch.tensor(bobot, dtype=torch.float32), reduction="none")

print("Loss tanpa bobot :", tanpa(logits, target).tolist())
print("Loss dengan bobot:", [round(v, 3) for v in dengan(logits, target).tolist()])
```

Output:

```text
Loss tanpa bobot : [1.31326162815094, 1.31326162815094]
Loss dengan bobot: [0.821, 3.283]
```

Kedua kesalahan awalnya bernilai sama. Setelah diberi bobot, melewatkan `Emergency` menghasilkan loss empat kali lebih besar.

### 8.1 Menerapkannya pada training loop IndoBERT

Ganti perhitungan loss pada materi **Fine-Tuning IndoBERT**. Potongan berikut merupakan bagian dari training loop, sehingga tidak dijalankan sendiri:

```python
loss_fn = nn.CrossEntropyLoss(
    weight=torch.tensor(bobot, dtype=torch.float32).to(device))

for batch in train_loader:
    batch = batch.to(device)
    labels = batch.pop("labels")
    optimizer.zero_grad()
    logits = model(**batch).logits
    loss = loss_fn(logits, labels)      # bukan model(...).loss
    loss.backward()
    optimizer.step()
    scheduler.step()
```

Hitung `bobot` hanya dari **label data train**.

### 8.2 Focal loss

Focal loss mengurangi pengaruh contoh yang sudah mudah sehingga training lebih fokus pada contoh sulit:

\[
FL(p_t) = -(1 - p_t)^\gamma \log(p_t)
\]

\(p_t\) adalah probabilitas untuk kelas yang benar.

```python
def focal(p_t, gamma=2.0):
    return -(1 - p_t) ** gamma * np.log(p_t)

for p_t in [0.95, 0.6, 0.1]:
    print(f"p kelas benar = {p_t:.2f} | cross-entropy {-np.log(p_t):.4f} "
          f"| focal {focal(p_t):.4f}")
```

Output:

```text
p kelas benar = 0.95 | cross-entropy 0.0513 | focal 0.0001
p kelas benar = 0.60 | cross-entropy 0.5108 | focal 0.0817
p kelas benar = 0.10 | cross-entropy 2.3026 | focal 1.8651
```

Contoh mudah (0,95) hampir tidak lagi berpengaruh, sedangkan contoh sulit (0,10) tetap menghasilkan loss besar. Focal loss menambah hyperparameter baru, jadi cobalah class weight terlebih dahulu.

## 9. Memilih Strategi

```text
1. Ukur baseline tanpa penanganan
        ↓
2. Tambah data minoritas asli bila memungkinkan
        ↓
3. Coba class weight
        ↓
4. Sesuaikan ambang pada validation
        ↓
5. Coba resampling bila masih perlu
        ↓
6. Bandingkan semuanya pada pembagian data yang sama
```

Pertahankan distribusi **asli** pada data test. Jika data test diseimbangkan, precision akan terlihat lebih baik daripada kondisi di lapangan.

### 9.1 Pengaruh distribusi terhadap precision

Misalkan model memiliki recall 0,90 dan false positive rate 0,05. Precision-nya berubah mengikuti proporsi `Emergency`:

```python
recall, fpr = 0.90, 0.05
for proporsi in [0.5, 0.1, 0.01]:
    precision = (recall * proporsi) / (recall * proporsi + fpr * (1 - proporsi))
    print(f"Proporsi Emergency {proporsi:4.0%} -> precision {precision:.2f}")
```

Output:

```text
Proporsi Emergency  50% -> precision 0.95
Proporsi Emergency  10% -> precision 0.67
Proporsi Emergency   1% -> precision 0.15
```

Model yang sama dapat memiliki precision 0,95 pada data seimbang, tetapi hanya sekitar 0,15 ketika permintaan bantuan hanya 1% dari seluruh tweet.

## 10. Kesalahan Umum

1. Hanya melaporkan accuracy.
2. Melakukan oversampling sebelum membagi data.
3. Menyeimbangkan data test.
4. Memilih ambang memakai data test.
5. Memakai class weight dan oversampling sekaligus tanpa menyadari efeknya berlipat.
6. Menganggap probabilitas masih terkalibrasi setelah class weight atau resampling.

## 11. Latihan

### Latihan 1 — Menghitung bobot

Dataset berisi 900 `Non-Emergency` dan 100 `Emergency`. Hitung bobot `balanced` untuk setiap kelas.

??? success "Kunci jawaban"

    `Non-Emergency`: \(1000 / (2 \times 900) \approx 0{,}556\). `Emergency`: \(1000 / (2 \times 100) = 5\).

### Latihan 2 — Mengubah rasio

Ubah jumlah `Emergency` dari 10 menjadi 20 dan 30. Bagaimana perubahan recall baseline?

### Latihan 3 — Biaya kesalahan

Jika satu FN dianggap setara dengan 10 FP, ambang mana pada Bagian 6 yang menghasilkan biaya terendah?

??? tip "Petunjuk"

    Hitung `biaya = 10 * FN + FP` untuk setiap ambang.

### Latihan 4 — Menemukan kebocoran

Seorang teman melakukan oversampling, lalu `train_test_split`, dan memperoleh F1 0,99. Jelaskan masalahnya dan cara memperbaikinya.

## 12. Checklist Penguasaan

- [ ] Saya dapat menghitung imbalance ratio.
- [ ] Saya tidak bergantung pada accuracy saja.
- [ ] Saya dapat memakai class weight.
- [ ] Saya hanya melakukan resampling pada data train.
- [ ] Saya hanya melakukan augmentasi pada data train.
- [ ] Saya memilih ambang memakai validation.
- [ ] Saya memeriksa kalibrasi sebelum menampilkan probabilitas.
- [ ] Saya mempertahankan distribusi asli data test.
- [ ] Saya dapat menerapkan weighted loss untuk IndoBERT.

## 13. Ringkasan

- Accuracy tinggi dapat menyembunyikan kegagalan pada kelas minoritas.
- Class weight adalah langkah awal yang sederhana.
- Ambang keputusan mengatur keseimbangan FN dan FP.
- Resampling sebelum pembagian data menyebabkan kebocoran.
- Precision sangat dipengaruhi oleh proporsi kelas di dunia nyata.
- Langkah berikutnya adalah **Explainable AI**, yaitu memahami alasan di balik prediksi.

## Referensi

- Chawla, N. V., dkk. (2002). *SMOTE: Synthetic Minority Over-sampling Technique*. JAIR.
- Lin, T.-Y., dkk. (2017). *Focal Loss for Dense Object Detection*. ICCV.
- Saito, T., & Rehmsmeier, M. (2015). *The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets*. PLOS ONE.
- Guo, C., dkk. (2017). *On Calibration of Modern Neural Networks*. ICML.
- Dokumentasi imbalanced-learn.
