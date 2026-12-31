# Explainable AI (XAI)

Model IndoBERT dapat memprediksi `Emergency`, tetapi mengapa? **Explainable AI** adalah kumpulan metode untuk membantu manusia memahami prediksi model. Dalam konteks bencana, penjelasan membantu petugas menilai apakah sebuah prediksi masuk akal dan membantu peneliti menemukan kesalahan model.

## Tujuan Pembelajaran

Setelah mempelajari materi ini, Anda diharapkan mampu:

1. Menjelaskan mengapa XAI dibutuhkan.
2. Membedakan penjelasan global dan lokal.
3. Membaca koefisien Logistic Regression.
4. Menjelaskan prediksi dengan LIME.
5. Melakukan analisis occlusion pada IndoBERT.
6. Memahami ide SHAP.
7. Menguji apakah penjelasan sesuai dengan perilaku model.
8. Mengenali keterbatasan XAI.

## Prasyarat

- Model `artifacts/indobert-emergency` dan `data/tweet_demo.csv` dari materi **Fine-Tuning IndoBERT**.

```bash
pip install scikit-learn pandas torch transformers lime
```

## 1. Mengapa Penjelasan Dibutuhkan?

Bayangkan model memiliki skor tinggi, tetapi ternyata hanya mencari kata *tolong*. Tanpa penjelasan, masalah ini sulit terlihat.

| Pihak | Pertanyaan |
|---|---|
| Peneliti | Apakah model belajar pola yang benar? |
| Petugas | Mengapa tweet ini ditandai darurat? |
| Penguji penelitian | Apakah hasilnya masuk akal? |

### 1.1 Jenis penjelasan

| Jenis | Arti | Contoh |
|---|---|---|
| Global | Perilaku model secara umum | Kata yang paling berpengaruh di seluruh data |
| Lokal | Alasan satu prediksi | Kata penting pada satu tweet |
| Bawaan model | Dapat dibaca langsung | Koefisien Logistic Regression |
| Post-hoc | Dibuat setelah model dilatih | LIME, SHAP, occlusion |

## 2. Penjelasan Global: Koefisien Logistic Regression

Kita mulai dari model yang mudah dibaca.

```python
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

df = pd.read_csv("data/tweet_demo.csv")
y = (df["label"] == "Emergency").astype(int)

lr = make_pipeline(TfidfVectorizer(), LogisticRegression(max_iter=1000))
lr.fit(df["text"], y)

kata = lr[0].get_feature_names_out()
koef = lr[1].coef_[0]
urut = np.argsort(koef)

print("Mendorong ke Emergency:")
for i in urut[::-1][:7]:
    print(f"  {kata[i]:12s} {koef[i]:+.2f}")
print("Mendorong ke Non-Emergency:")
for i in urut[:7]:
    print(f"  {kata[i]:12s} {koef[i]:+.2f}")
```

Output:

```text
Mendorong ke Emergency:
  kami         +1.32
  butuh        +0.94
  ada          +0.77
  rumah        +0.67
  orang        +0.56
  mohon        +0.49
  kirim        +0.46
Mendorong ke Non-Emergency:
  sudah        -0.56
  hujan        -0.49
  kembali      -0.41
  semua        -0.40
  tentang      -0.38
  kota         -0.37
  ini          -0.33
```

Tanda positif mendorong prediksi ke `Emergency`, sedangkan tanda negatif ke `Non-Emergency`.

Kata *butuh*, *mohon*, dan *kirim* masuk akal. Namun, kata terkuat adalah *kami*, padahal kata itu tidak berarti darurat. Penyebabnya, kalimat `Emergency` pada data latihan sering ditulis dari sudut pandang korban. Temuan seperti ini menunjukkan **bias pada dataset** yang perlu diperbaiki.

## 3. Penjelasan Lokal: Kontribusi Kata

Untuk satu kalimat, kontribusi setiap kata pada model linear adalah:

\[
\text{kontribusi} = \text{nilai TF-IDF} \times \text{koefisien}
\]

```python
def kontribusi(teks):
    x = lr[0].transform([teks]).toarray()[0]
    k = x * koef
    idx = sorted(np.nonzero(x)[0], key=lambda i: -abs(k[i]))
    print(f"{teks!r}  P(Emergency) = {lr.predict_proba([teks])[0, 1]:.2f}")
    for i in idx:
        print(f"  {kata[i]:12s} {k[i]:+.3f}")

kontribusi("Tolong jangan buang sampah ke sungai")
kontribusi("Kami butuh perahu untuk lansia")
```

Output:

```text
'Tolong jangan buang sampah ke sungai'  P(Emergency) = 0.40
  sungai       -0.108
  tolong       +0.096
  buang        -0.069
  jangan       -0.069
  sampah       -0.069
  ke           +0.014
'Kami butuh perahu untuk lansia'  P(Emergency) = 0.69
  kami         +0.348
  butuh        +0.346
  perahu       +0.211
  lansia       +0.083
  untuk        +0.039
```

Penjelasan ini **tepat** karena logit model linear memang merupakan jumlah kontribusi tersebut ditambah intercept. IndoBERT tidak sesederhana itu, sehingga membutuhkan metode lain.

## 4. Memuat IndoBERT

```python
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

FOLDER = "artifacts/indobert-emergency"
tokenizer = AutoTokenizer.from_pretrained(FOLDER)
model = AutoModelForSequenceClassification.from_pretrained(FOLDER).eval()

def prob_bert(daftar_teks, batch_size=32):
    """Mengembalikan array [P(Non-Emergency), P(Emergency)]."""
    hasil = []
    daftar_teks = list(daftar_teks)
    for i in range(0, len(daftar_teks), batch_size):
        enc = tokenizer(daftar_teks[i:i + batch_size], padding=True,
                        truncation=True, max_length=32, return_tensors="pt")
        with torch.no_grad():
            hasil.append(model(**enc).logits.softmax(-1))
    return torch.cat(hasil).numpy()

teks = "Kami terjebak di lantai dua, air terus naik"
print("P(Emergency):", prob_bert([teks])[0, 1].round(3))
```

Output:

```text
P(Emergency): 0.913
```

## 5. Occlusion: Hapus Kata, Lihat Perubahannya

Ide occlusion sederhana: hilangkan satu kata, lalu ukur perubahan probabilitas.

\[
\text{skor}(w) = P(\text{teks lengkap}) - P(\text{teks tanpa } w)
\]

Skor positif berarti kata tersebut mendukung `Emergency`.

```python
def occlusion(teks):
    kata = teks.split()
    varian = [" ".join(kata[:i] + kata[i + 1:]) for i in range(len(kata))]
    p = prob_bert([teks] + varian)[:, 1]
    return p[0], list(zip(kata, p[0] - p[1:]))

for contoh in [teks, "Terima kasih, bantuan sudah kami terima"]:
    p, skor = occlusion(contoh)
    print(f"{contoh}  P(Emergency) = {p:.3f}")
    for k, s in skor:
        print(f"  {k:10s} {s:+.3f} " + ("+" if s > 0 else "-") * int(abs(s) * 100))
```

Output:

```text
Kami terjebak di lantai dua, air terus naik  P(Emergency) = 0.913
  Kami       +0.057 +++++
  terjebak   +0.003
  di         +0.004
  lantai     +0.026 ++
  dua,       +0.145 ++++++++++++++
  air        +0.001
  terus      +0.028 ++
  naik       +0.018 +
Terima kasih, bantuan sudah kami terima  P(Emergency) = 0.490
  Terima     -0.152 ---------------
  kasih,     +0.238 +++++++++++++++++++++++
  bantuan    +0.033 +++
  sudah      -0.021 --
  kami       +0.061 ++++++
  terima     +0.044 ++++
```

Hasilnya tidak selalu sesuai dugaan manusia:

- Pada kalimat pertama, *dua,* lebih berpengaruh daripada *terjebak*. Menghapusnya juga menghapus tanda koma yang memisahkan dua bagian kalimat.
- Pada kalimat kedua, menghapus *kasih,* menyisakan “Terima bantuan sudah kami terima” yang janggal.

Jadi, jangan memaksakan cerita yang rapi untuk setiap angka.

Keterbatasan occlusion:

- kalimat tanpa satu kata dapat terdengar tidak wajar;
- dua kata yang bekerja sama sulit terlihat jika hanya satu yang dihapus;
- jika model sudah sangat yakin, perubahan probabilitasnya kecil.

## 6. LIME

**LIME** (*Local Interpretable Model-agnostic Explanations*) bekerja seperti berikut:

```text
Satu kalimat
    ↓
Buat ratusan variasi dengan menghapus kata secara acak
    ↓
Minta prediksi model untuk setiap variasi
    ↓
Latih model linear sederhana pada variasi tersebut
    ↓
Koefisien model linear = penjelasan
```

*Model-agnostic* berarti LIME dapat dipakai untuk model apa pun, asalkan tersedia fungsi probabilitas.

```python
from lime.lime_text import LimeTextExplainer

explainer = LimeTextExplainer(
    class_names=["Non-Emergency", "Emergency"], random_state=42)

exp = explainer.explain_instance(
    teks, prob_bert, num_features=6, num_samples=300)

print("Teks:", teks)
for k, bobot in exp.as_list():
    print(f"  {k:10s} {bobot:+.3f}")
```

Output:

```text
Teks: Kami terjebak di lantai dua, air terus naik
  Kami       +0.143
  lantai     +0.066
  terus      +0.054
  naik       +0.048
  terjebak   +0.047
  dua        +0.035
```

Di Jupyter Notebook, `exp.show_in_notebook()` menampilkan kata berwarna.

### 6.1 Apakah hasil LIME stabil?

LIME memakai pengacakan. Mari kita ubah seed-nya:

```python
for seed in [1, 2, 3]:
    e = LimeTextExplainer(class_names=["N", "E"], random_state=seed)
    hasil = e.explain_instance(teks, prob_bert, num_features=3, num_samples=300)
    print(f"Seed {seed}:", [(str(k), round(float(b), 2)) for k, b in hasil.as_list()])
```

Output:

```text
Seed 1: [('Kami', 0.13), ('naik', 0.08), ('lantai', 0.07)]
Seed 2: [('Kami', 0.14), ('naik', 0.06), ('lantai', 0.06)]
Seed 3: [('Kami', 0.14), ('lantai', 0.07), ('terus', 0.07)]
```

Kata *Kami* selalu berada di urutan pertama, tetapi urutan berikutnya berubah. Jika kata teratas sering berubah, naikkan `num_samples` dan jangan terlalu percaya pada satu hasil.

## 7. SHAP

**SHAP** memakai konsep *Shapley value* dari teori permainan. Bayangkan setiap kata sebagai pemain dalam satu tim. SHAP menghitung rata-rata sumbangan setiap kata pada semua kemungkinan gabungan kata.

Untuk kalimat pendek, kita dapat menghitungnya sendiri:

```python
from itertools import combinations
from math import factorial

def shapley(teks):
    kata = teks.split()
    n = len(kata)
    semua = [s for r in range(n + 1) for s in combinations(range(n), r)]
    nilai = dict(zip(semua, prob_bert(
        [" ".join(kata[i] for i in s) for s in semua])[:, 1]))
    phi = []
    for i in range(n):
        total = 0
        for s in semua:
            if i not in s:
                w = factorial(len(s)) * factorial(n - len(s) - 1) / factorial(n)
                total += w * (nilai[tuple(sorted(s + (i,)))] - nilai[s])
        phi.append(total)
    return kata, phi, nilai[()], nilai[tuple(range(n))]

kata_s, phi, dasar, akhir = shapley("kami butuh perahu sekarang")

print(f"Nilai dasar (teks kosong): {dasar:.3f}")
for k, v in zip(kata_s, phi):
    print(f"  {k:10s} {v:+.3f}")
print(f"Dasar + total sumbangan  : {dasar + sum(phi):.3f}")
print(f"P(Emergency) model       : {akhir:.3f}")
```

Output:

```text
Nilai dasar (teks kosong): 0.196
  kami       +0.186
  butuh      +0.165
  perahu     +0.100
  sekarang   +0.066
Dasar + total sumbangan  : 0.712
P(Emergency) model       : 0.712
```

Sifat penting SHAP adalah **nilai dasar ditambah semua sumbangan sama dengan prediksi model**.

Jumlah gabungan kata adalah \(2^n\). Kalimat 4 kata memerlukan 16 prediksi, tetapi 20 kata memerlukan lebih dari satu juta. Karena itu, library `shap` memakai pendekatan yang lebih efisien.

## 8. Apakah Attention Merupakan Penjelasan?

IndoBERT memiliki attention weights, sehingga banyak orang tergoda memakainya sebagai penjelasan.

```python
model_attn = AutoModelForSequenceClassification.from_pretrained(
    FOLDER, attn_implementation="eager").eval()

enc = tokenizer("tolong kirim perahu", return_tensors="pt")
with torch.no_grad():
    attn = model_attn(**enc, output_attentions=True).attentions

print("Jumlah layer:", len(attn), "| Shape per layer:", tuple(attn[0].shape))

token = tokenizer.convert_ids_to_tokens(enc["input_ids"][0])
rata = attn[-1][0].mean(0)[0]          # layer terakhir, rata-rata head, baris [CLS]
for t, a in zip(token, rata.tolist()):
    print(f"  {t:8s} {a:.3f}")
```

Output:

```text
Jumlah layer: 12 | Shape per layer: (1, 12, 5, 5)
  [CLS]    0.194
  tolong   0.221
  kirim    0.194
  perahu   0.133
  [SEP]    0.257
```

Token `[CLS]` dan `[SEP]` dapat menerima attention yang besar walaupun tidak memuat isi kalimat. Selain itu, ada 12 layer dan 12 head dengan pola berbeda. Penelitian masih memperdebatkan apakah attention layak disebut penjelasan. Gunakan sebagai bahan eksplorasi, bukan bukti utama.

## 9. Menguji Kesetiaan Penjelasan

Penjelasan yang terlihat masuk akal belum tentu sesuai dengan cara kerja model. Uji sederhananya adalah **deletion test**: hapus kata yang dianggap paling penting, lalu bandingkan dengan menghapus kata acak.

```python
rng = np.random.default_rng(42)
contoh = df[df["label"] == "Emergency"]["text"].head(20)

turun_penting, turun_acak = [], []
for t in contoh:
    p, skor = occlusion(t)
    kata_t = t.split()
    penting = sorted(range(len(kata_t)), key=lambda i: -skor[i][1])[:3]
    acak = rng.choice(len(kata_t), 3, replace=False)
    hapus = lambda idx: " ".join(k for i, k in enumerate(kata_t) if i not in idx)
    p_penting, p_acak = prob_bert([hapus(penting), hapus(acak)])[:, 1]
    turun_penting.append(p - p_penting)
    turun_acak.append(p - p_acak)

print(f"Penurunan rata-rata, 3 kata terpenting: {np.mean(turun_penting):.3f}")
print(f"Penurunan rata-rata, 3 kata acak      : {np.mean(turun_acak):.3f}")
```

Output:

```text
Penurunan rata-rata, 3 kata terpenting: 0.421
Penurunan rata-rata, 3 kata acak      : 0.210
```

> Kata terpenting di sini dipilih dengan occlusion, yang juga bekerja dengan menghapus kata, dan sebagian kalimat berasal dari data training. Untuk penelitian, ulangi uji ini pada data test dan bandingkan beberapa metode penjelasan.

Penurunan yang lebih besar pada kata terpenting menunjukkan bahwa penjelasan memang berhubungan dengan perilaku model.

## 10. Menemukan Jalan Pintas Model

XAI berguna untuk mencari *shortcut*, yaitu petunjuk dangkal yang dipakai model. Kita dapat mengujinya dengan pasangan kalimat:

```python
pasangan = [
    ("Rumah kami terendam, kirim perahu", "Tolong, rumah kami terendam, kirim perahu"),
    ("Mari jaga kebersihan sungai", "Tolong mari jaga kebersihan sungai"),
    ("Kami butuh evakuasi", "Kami tidak butuh evakuasi"),
]
for a, b in pasangan:
    pa, pb = prob_bert([a, b])[:, 1]
    print(f"{pa:.3f}  {a}")
    print(f"{pb:.3f}  {b}\n")
```

Output:

```text
0.912  Rumah kami terendam, kirim perahu
0.935  Tolong, rumah kami terendam, kirim perahu

0.137  Mari jaga kebersihan sungai
0.252  Tolong mari jaga kebersihan sungai

0.546  Kami butuh evakuasi
0.622  Kami tidak butuh evakuasi
```

Dari pasangan ini terlihat dua hal:

- **Kata *tolong*** menaikkan skor imbauan kebersihan sungai, tetapi tidak cukup untuk mengubah labelnya.
- **Negasi gagal dipahami.** “Kami tidak butuh evakuasi” mendapat skor di atas 0,5, bahkan lebih tinggi daripada “Kami butuh evakuasi”. Data latihan kita tidak memiliki contoh negasi seperti itu.

Perbaikannya bukan mengganti metode XAI, melainkan menambah contoh negasi ke data training dan mengujinya kembali. Kemampuan arsitektur untuk memahami konteks tidak menjamin model hasil fine-tuning kita memakainya dengan benar.

## 11. Memilih Metode

| Metode | Kelebihan | Keterbatasan |
|---|---|---|
| Koefisien linear | Tepat dan cepat | Hanya untuk model linear |
| Occlusion | Sangat mudah dipahami | Mengabaikan kerja sama antarkata |
| LIME | Dapat dipakai untuk model apa pun | Bergantung pada pengacakan |
| SHAP | Dasar teori kuat | Lambat untuk teks panjang |
| Attention | Tersedia langsung | Belum tentu mencerminkan alasan prediksi |

Untuk pemula: mulai dari koefisien baseline dan occlusion, lalu gunakan LIME atau SHAP untuk contoh terpilih.

## 12. Menampilkan Penjelasan kepada Pengguna

- Gunakan kalimat sederhana, misalnya “Kata yang paling memengaruhi: *terjebak*, *naik*”.
- Tampilkan sebagai petunjuk, bukan bukti bahwa laporan benar.
- Sediakan tombol untuk melaporkan prediksi yang keliru.
- Jangan memilih hanya contoh penjelasan yang terlihat bagus dalam laporan penelitian.

## 13. Kesalahan Umum

1. Menganggap penjelasan model sebagai hubungan sebab-akibat di dunia nyata.
2. Menyimpulkan perilaku global dari satu contoh.
3. Hanya memakai attention weights sebagai penjelasan.
4. Tidak menguji kestabilan dan kesetiaan penjelasan.
5. Merasa model pasti benar karena penjelasannya terdengar meyakinkan.

## 14. Latihan

### Latihan 1 — Koefisien

Tampilkan 15 kata teratas untuk setiap kelas. Kata mana yang menurut Anda seharusnya tidak berpengaruh?

### Latihan 2 — Analisis kesalahan

Pilih dua kalimat yang salah diprediksi IndoBERT, lalu jelaskan dengan occlusion.

### Latihan 3 — Membandingkan metode

Bandingkan tiga kata teratas dari occlusion dan LIME untuk lima kalimat. Seberapa sering hasilnya sama?

### Latihan 4 — Pasangan kalimat

Buat lima pasangan kalimat yang hanya berbeda satu kata untuk menguji negasi, waktu, dan pelaku.

??? tip "Petunjuk"

    Contoh pasangan waktu: “Kami **sedang** terjebak” dan “Kami **pernah** terjebak”.

## 15. Checklist Penguasaan

- [ ] Saya dapat membedakan penjelasan global dan lokal.
- [ ] Saya dapat membaca koefisien Logistic Regression.
- [ ] Saya dapat menjalankan occlusion dan LIME.
- [ ] Saya memahami ide Shapley value.
- [ ] Saya mengetahui batasan attention sebagai penjelasan.
- [ ] Saya dapat melakukan deletion test.
- [ ] Saya dapat mencari shortcut dengan pasangan kalimat.

## 16. Ringkasan

- XAI membantu memeriksa apakah model memakai petunjuk yang masuk akal.
- Model linear dapat dijelaskan langsung; IndoBERT membutuhkan metode post-hoc.
- Occlusion, LIME, dan SHAP menjawab pertanyaan serupa dengan cara berbeda.
- Penjelasan harus diuji, bukan langsung dipercaya.
- Langkah berikutnya adalah **REST API**, agar model dapat dipakai aplikasi lain.

## Referensi

- Ribeiro, M. T., Singh, S., & Guestrin, C. (2016). *"Why Should I Trust You?": Explaining the Predictions of Any Classifier*. KDD.
- Lundberg, S. M., & Lee, S.-I. (2017). *A Unified Approach to Interpreting Model Predictions*. NeurIPS.
- Jain, S., & Wallace, B. C. (2019). *Attention is not Explanation*. NAACL.
- Wiegreffe, S., & Pinter, Y. (2019). *Attention is not not Explanation*. EMNLP.
