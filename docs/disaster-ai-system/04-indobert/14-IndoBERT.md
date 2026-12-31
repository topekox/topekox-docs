# IndoBERT untuk NLP Bahasa Indonesia

**IndoBERT** adalah model BERT yang dilatih khusus pada teks bahasa Indonesia. Model ini menjadi model utama dalam penelitian deteksi tweet permintaan bantuan darurat. Pada materi ini Anda mengenal IndoBERT, memeriksa isinya, dan memakainya sebagai pengubah teks menjadi vektor. Fine-tuning dibahas pada materi berikutnya.

## Tujuan Pembelajaran

Setelah mempelajari materi ini, Anda diharapkan mampu:

1. Menjelaskan apa itu IndoBERT dan hubungannya dengan BERT.
2. Membedakan IndoBERT dari IndoNLU dan IndoLEM.
3. Memuat tokenizer dan model IndoBERT.
4. Memeriksa konfigurasi dan jumlah parameter model.
5. Mengamati cara IndoBERT menangani bahasa informal.
6. Membuat sentence embedding dan mencari kalimat yang mirip.
7. Memilih varian model yang sesuai dengan perangkat Anda.

## Prasyarat

- Materi **BERT**, terutama tokenisasi, `attention_mask`, dan output model.

```bash
pip install torch transformers scikit-learn
```

## 1. Apa Itu IndoBERT?

Arsitektur IndoBERT sama dengan BERT. Perbedaannya ada pada **data dan vocabulary**:

| Aspek | BERT asli (bahasa Inggris) | IndoBERT |
|---|---|---|
| Arsitektur | Transformer encoder | Transformer encoder |
| Data pre-training | Buku dan Wikipedia bahasa Inggris | Teks bahasa Indonesia |
| Vocabulary | Kata dan subword bahasa Inggris | Kata dan subword bahasa Indonesia |

Analoginya, dua orang memiliki kemampuan belajar yang sama, tetapi yang satu tumbuh membaca buku berbahasa Inggris dan yang lain membaca teks berbahasa Indonesia.

## 2. Ada Lebih dari Satu IndoBERT

Nama “IndoBERT” dipakai oleh dua kelompok peneliti berbeda. Keduanya terbit pada tahun 2020:

| Aspek | IndoBERT dari IndoNLU | IndoBERT dari IndoLEM |
|---|---|---|
| Nama di Hugging Face | `indobenchmark/indobert-base-p1` | `indolem/indobert-base-uncased` |
| Publikasi | Wilie dkk. (2020) | Koto dkk. (2020) |
| Data pre-training | Indo4B, sekitar 4 miliar kata | Wikipedia, berita, dan korpus web Indonesia, sekitar 220 juta kata |
| Dipakai dalam materi ini | Ya, model utama | Hanya untuk demo tebak kata |

> Dalam laporan penelitian, tulis nama lengkap seperti `indobenchmark/indobert-base-p1`. Menulis “IndoBERT” saja membuat pembaca tidak tahu model mana yang dipakai.

### 2.1 Varian IndoNLU

| Model | Perkiraan parameter | Catatan |
|---|---:|---|
| `indobert-base-p1` | 124,5 juta | Titik awal yang umum |
| `indobert-base-p2` | 124,5 juta | Hasil pre-training tahap kedua |
| `indobert-large-p1` / `p2` | 335,2 juta | Membutuhkan memori lebih besar |
| `indobert-lite-base-p1` / `p2` | 11,7 juta | Berbasis ALBERT, file lebih kecil |

Untuk pemula, mulailah dari `indobert-base-p1`. Varian lain dapat menjadi eksperimen tambahan.

## 3. Memuat IndoBERT

```python
import torch
from transformers import AutoTokenizer, AutoModel

NAMA_MODEL = "indobenchmark/indobert-base-p1"
REVISI = "refs/pr/5"        # versi dengan bobot safetensors

tokenizer = AutoTokenizer.from_pretrained(NAMA_MODEL)
model = AutoModel.from_pretrained(
    NAMA_MODEL, revision=REVISI, use_safetensors=True)
model.eval()

print("Model    :", type(model).__name__)
print("Tokenizer:", type(tokenizer).__name__)
print("Jumlah token dalam vocabulary:", len(tokenizer))
```

Output:

```text
Model    : BertModel
Tokenizer: BertTokenizer
Jumlah token dalam vocabulary: 30521
```

Saat pertama kali dijalankan, model diunduh dan disimpan di cache lokal. Pemanggilan berikutnya memakai cache tersebut.

!!! warning "Jika muncul error `weights_only`"

    Bobot utama `indobert-base-p1` disimpan dalam format pickle lama. PyTorch versi baru menolaknya karena file pickle dapat menjalankan kode saat dibuka. Parameter `revision="refs/pr/5"` memakai hasil konversi ke `safetensors`, sehingga pengaman PyTorch tidak perlu dimatikan. Jika suatu saat format ini tersedia di versi utama, parameter `revision` tidak lagi diperlukan.

### 3.1 Memeriksa konfigurasi

```python
c = model.config
print("Jumlah layer         :", c.num_hidden_layers)
print("Jumlah attention head:", c.num_attention_heads)
print("Dimensi vektor       :", c.hidden_size)
print("Dimensi feed-forward :", c.intermediate_size)
print("Panjang token maks.  :", c.max_position_embeddings)

total = sum(p.numel() for p in model.parameters())
print(f"Total parameter      : {total:,}")
print(f"Perkiraan memori     : {total * 4 / 1024**2:.0f} MB (float32)")
```

Output:

```text
Jumlah layer         : 12
Jumlah attention head: 12
Dimensi vektor       : 768
Dimensi feed-forward : 3072
Panjang token maks.  : 512
Total parameter      : 124,441,344
Perkiraan memori     : 475 MB (float32)
```

Angka layer, head, dan dimensi sama dengan BERT-base yang sudah Anda pelajari.

## 4. Tokenisasi Bahasa Indonesia

### 4.1 Dibandingkan BERT multilingual

`bert-base-multilingual-cased` dilatih untuk lebih dari 100 bahasa. Mari bandingkan hasil tokenisasinya:

```python
tok_multi = AutoTokenizer.from_pretrained("google-bert/bert-base-multilingual-cased")

for teks in [
    "Warga mengungsi karena rumah terendam banjir",
    "Pengungsi membutuhkan selimut dan makanan",
]:
    a, b = tokenizer.tokenize(teks), tok_multi.tokenize(teks)
    print("Teks        :", teks)
    print(f"IndoBERT    : {len(a):2d} token", a)
    print(f"Multilingual: {len(b):2d} token", b, "\n")
```

Output:

```text
Teks        : Warga mengungsi karena rumah terendam banjir
IndoBERT    :  6 token ['warga', 'mengungsi', 'karena', 'rumah', 'terendam', 'banjir']
Multilingual: 11 token ['War', '##ga', 'men', '##gung', '##si', 'karena', 'rumah', 'teren', '##dam', 'ban', '##jir']

Teks        : Pengungsi membutuhkan selimut dan makanan
IndoBERT    :  5 token ['pengungsi', 'membutuhkan', 'selimut', 'dan', 'makanan']
Multilingual: 11 token ['Peng', '##ung', '##si', 'me', '##mbut', '##uhkan', 'sel', '##imu', '##t', 'dan', 'makanan']
```

IndoBERT lebih banyak mengenali kata Indonesia sebagai satu token utuh. Potongan yang lebih sedikit membuat input lebih ringkas, meskipun jumlah token saja tidak menentukan kualitas model.

### 4.2 Bahasa informal

Tweet sering memuat singkatan, salah ketik, dan huruf yang diulang:

```python
pasangan = [
    ("tolong", "tolooong"),
    ("sudah", "udh"),
    ("tidak", "gk"),
    ("terendam", "kerendem"),
    ("evakuasi", "evakuasii"),
]

for baku, informal in pasangan:
    print(f"{baku:10s} -> {str(tokenizer.tokenize(baku)):18s} | "
          f"{informal:10s} -> {tokenizer.tokenize(informal)}")
```

Output:

```text
tolong     -> ['tolong']         | tolooong   -> ['tol', '##ooo', '##ng']
sudah      -> ['sudah']          | udh        -> ['udh']
tidak      -> ['tidak']          | gk         -> ['gk']
terendam   -> ['terendam']       | kerendem   -> ['keren', '##dem']
evakuasi   -> ['evakuasi']       | evakuasii  -> ['evakuasi', '##i']
```

Kata informal tetap memiliki token, tetapi dapat terpecah menjadi potongan yang kurang bermakna. Normalisasi ringan, misalnya *tolooong* menjadi *tolong*, **boleh diuji** sebagai eksperimen. Jangan langsung menganggapnya pasti meningkatkan hasil.

### 4.3 URL, mention, dan emoji

```python
tweet = "@BPBD_Demo tolong 🙏 https://t.co/abc123 #BanjirPalu"
print(tokenizer.tokenize(tweet))
```

Output:

```text
['@', 'bpbd', '_', 'demo', 'tolong', '[UNK]', 'https', ':', '/', '/', 't', '.', 'co', '/', 'abc', '##123', '#', 'banjir', '##pal', '##u']
```

URL menghabiskan banyak token tanpa memberi makna. Emoji yang tidak ada di vocabulary menjadi `[UNK]`. Pembersihan ringan untuk IndoBERT biasanya cukup seperti ini:

```python
import re

def bersihkan(teks):
    teks = re.sub(r"https?://\S+", " ", teks)     # hapus URL
    teks = re.sub(r"@\w+", " ", teks)             # hapus mention
    teks = teks.replace("#", " ")                 # simpan kata pada hashtag
    return re.sub(r"\s+", " ", teks).strip()

print(bersihkan(tweet))
print(tokenizer.tokenize(bersihkan(tweet)))
```

Output:

```text
tolong 🙏 BanjirPalu
['tolong', '[UNK]', 'banjir', '##pal', '##u']
```

Hashtag *BanjirPalu* masih terpecah kurang rapi. Anda dapat memisahkannya menjadi *Banjir Palu* sebelum tokenisasi, karena batas katanya ditandai huruf besar.

Stopword dan imbuhan **tidak** dihapus karena IndoBERT membutuhkan konteks kalimat yang utuh.

## 5. Sentence Embedding

IndoBERT menghasilkan satu vektor untuk setiap token. Untuk mendapatkan satu vektor per kalimat, kita dapat memakai mean pooling tanpa menghitung padding.

```python
import torch.nn.functional as F

def embed(teks):
    enc = tokenizer(teks, padding=True, truncation=True,
                    max_length=64, return_tensors="pt")
    with torch.no_grad():
        h = model(**enc).last_hidden_state          # (batch, token, 768)
    m = enc["attention_mask"].unsqueeze(-1)         # (batch, token, 1)
    v = (h * m).sum(1) / m.sum(1)
    return F.normalize(v, dim=-1)                   # panjang vektor = 1

v = embed(["tolong kirim perahu", "cuaca hari ini cerah"])
print("Shape:", v.shape)
```

Output:

```text
Shape: torch.Size([2, 768])
```

### 5.1 Mencari laporan yang mirip

```python
laporan = [
    "Rumah kami terendam, mohon dievakuasi",
    "Jalan utama macet karena perbaikan",
    "Butuh obat dan susu bayi di posko",
    "Harga cabai naik di pasar",
]
pertanyaan = "keluarga terjebak banjir perlu dijemput"

skor = embed([pertanyaan]) @ embed(laporan).T

print("Pertanyaan:", pertanyaan)
for s, teks in sorted(zip(skor[0].tolist(), laporan), reverse=True):
    print(f"{s:.3f}  {teks}")
```

Output:

```text
Pertanyaan: keluarga terjebak banjir perlu dijemput
0.647  Butuh obat dan susu bayi di posko
0.578  Jalan utama macet karena perbaikan
0.572  Rumah kami terendam, mohon dievakuasi
0.556  Harga cabai naik di pasar
```

Hasilnya belum memuaskan. Laporan yang paling sesuai menurut manusia adalah “Rumah kami terendam, mohon dievakuasi”, tetapi tidak berada di urutan pertama. Selisih skor antarkalimat juga kecil, bahkan untuk harga cabai yang tidak berhubungan.

Ini pelajaran penting: mengenal bahasa Indonesia tidak berarti langsung mahir untuk tugas tertentu. Untuk sistem pencarian sungguhan, gunakan model yang memang dilatih untuk kemiripan kalimat.

## 6. IndoBERT sebagai Feature Extractor

Cara paling ringan memakai IndoBERT untuk klasifikasi:

```text
Teks → IndoBERT (dibekukan) → vektor 768 → Logistic Regression → label
```

*Dibekukan* berarti bobot IndoBERT tidak diubah. Hanya Logistic Regression yang dilatih.

```python
from sklearn.linear_model import LogisticRegression

train = [
    ("tolong rumah kami terendam banjir", 1),
    ("kami terjebak di atap butuh perahu", 1),
    ("butuh obat untuk korban luka", 1),
    ("mohon evakuasi lansia di rumah kami", 1),
    ("hujan ringan turun sejak pagi", 0),
    ("pemerintah membahas anggaran banjir", 0),
    ("jalan sudah bisa dilewati lagi", 0),
    ("semoga semua korban diberi kesabaran", 0),
]
X = embed([t for t, _ in train]).numpy()
y = [l for _, l in train]

clf = LogisticRegression(max_iter=1000).fit(X, y)

baru = [
    "ibu saya butuh pertolongan medis",
    "listrik sudah menyala kembali",
    "air makin tinggi dan anak kami belum dijemput",
]
label = ["Non-Emergency", "Emergency"]
for teks, p in zip(baru, clf.predict_proba(embed(baru).numpy())):
    print(f"{teks:46s} -> {label[p.argmax()]} ({p.max():.2f})")
```

Output:

```text
ibu saya butuh pertolongan medis               -> Emergency (0.57)
listrik sudah menyala kembali                  -> Non-Emergency (0.56)
air makin tinggi dan anak kami belum dijemput  -> Emergency (0.51)
```

Contoh ini hanya memakai delapan data latih, sehingga prediksinya tidak dapat dijadikan ukuran performa.

### 6.1 Feature extraction atau fine-tuning?

| Aspek | Feature extraction | Fine-tuning |
|---|---|---|
| Bobot IndoBERT | Dibekukan | Ikut diperbarui |
| Kebutuhan GPU | Rendah | Sangat disarankan |
| Waktu training | Cepat | Lebih lama |
| Potensi performa | Sering terbatas | Sering lebih baik jika data memadai |
| Cocok untuk | Baseline tambahan, laptop biasa | Model utama penelitian |

## 7. Kelebihan dan Keterbatasan

**Kelebihan:**

- Dilatih pada teks bahasa Indonesia.
- Memahami konteks kata.
- Tersedia bebas dan mudah dipakai melalui Transformers.

**Keterbatasan:**

- Lebih berat daripada TF-IDF.
- Bahasa daerah, singkatan, dan campur kode dapat sulit dikenali.
- Dapat membawa bias dari data pre-training.
- Tidak mengetahui kebenaran suatu laporan; model hanya membaca teks.
- Panjang input dibatasi 512 token.

## 8. Kesalahan Umum

1. Hanya menulis “IndoBERT” tanpa nama lengkap model.
2. Memadukan tokenizer dari satu model dengan bobot model lain.
3. Melakukan stemming sebelum tokenisasi IndoBERT.
4. Mengira model sudah dapat mendeteksi keadaan darurat tanpa fine-tuning.
5. Tidak mencatat revisi model, sehingga eksperimen sulit diulang.

## 9. Latihan

### Latihan 1 — Kata tidak baku

Kumpulkan sepuluh kata informal yang sering Anda lihat di media sosial. Berapa yang menjadi satu token utuh?

### Latihan 2 — Pencarian kemiripan

Tambahkan lima kalimat ke daftar `laporan`, lalu uji tiga pertanyaan berbeda. Apakah urutannya masuk akal?

### Latihan 3 — Membandingkan pooling

Ganti mean pooling dengan vektor `[CLS]`, yaitu `h[:, 0]`. Apakah urutan kemiripan berubah?

### Latihan 4 — Panjang token

Hitung jumlah token dari sepuluh tweet. Apakah `max_length=64` sudah cukup?

??? tip "Petunjuk"

    Gunakan `len(tokenizer(teks)["input_ids"])`. Pilih batas yang mencakup hampir semua data, bukan hanya rata-ratanya.

## 10. Checklist Penguasaan

- [ ] Saya dapat menjelaskan perbedaan BERT dan IndoBERT.
- [ ] Saya dapat membedakan model IndoNLU dan IndoLEM.
- [ ] Saya dapat memuat tokenizer dan model.
- [ ] Saya memahami dampak bahasa informal pada tokenisasi.
- [ ] Saya dapat membuat sentence embedding.
- [ ] Saya memahami perbedaan feature extraction dan fine-tuning.

## 11. Ringkasan

- IndoBERT adalah BERT yang dilatih pada teks bahasa Indonesia.
- Ada dua model populer bernama IndoBERT; tuliskan nama lengkapnya.
- Preprocessing untuk IndoBERT sebaiknya ringan.
- IndoBERT dapat dipakai sebagai feature extractor tanpa mengubah bobotnya.
- Langkah berikutnya adalah **Fine-Tuning IndoBERT** agar model benar-benar belajar tugas kita.

## Referensi

- Wilie, B., dkk. (2020). *IndoNLU: Benchmark and Resources for Evaluating Indonesian Natural Language Understanding*. AACL-IJCNLP.
- Koto, F., Rahimi, A., Lau, J. H., & Baldwin, T. (2020). *IndoLEM and IndoBERT: A Benchmark Dataset and Pre-trained Language Model for Indonesian NLP*. COLING.
