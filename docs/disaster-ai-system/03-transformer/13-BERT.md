# BERT (Bidirectional Encoder Representations from Transformers)

**BERT** adalah model Transformer encoder yang sudah dilatih lebih dahulu pada teks dalam jumlah besar. Kita tinggal menyesuaikannya untuk tugas tertentu, misalnya mendeteksi tweet permintaan bantuan. Memahami BERT adalah langkah terakhir sebelum IndoBERT, karena IndoBERT memakai arsitektur yang sama.

## Tujuan Pembelajaran

Setelah mempelajari materi ini, Anda diharapkan mampu:

1. Menjelaskan apa itu BERT dan arti *bidirectional*.
2. Memahami pre-training dan fine-tuning.
3. Menjelaskan Masked Language Modeling dan Next Sentence Prediction.
4. Memahami WordPiece serta token khusus `[CLS]`, `[SEP]`, `[PAD]`, `[MASK]`, dan `[UNK]`.
5. Membaca `input_ids`, `attention_mask`, dan `token_type_ids`.
6. Mengambil contextual embedding dan membandingkannya.

## Prasyarat

- Materi **Attention Mechanism** dan **Transformer**.
- Koneksi internet untuk mengunduh model saat pertama kali dijalankan (sekitar 500 MB).

```bash
pip install torch transformers
```

## 1. Apa Itu BERT?

BERT diperkenalkan oleh peneliti Google (Devlin dkk., 2019). Arti namanya:

| Kata | Arti |
|---|---|
| Bidirectional | Melihat konteks dari kiri dan kanan. |
| Encoder | Memakai bagian encoder Transformer. |
| Representations | Menghasilkan vektor yang mewakili teks. |
| from Transformers | Berbasis arsitektur Transformer. |

### 1.1 Mengapa dua arah penting?

Perhatikan kata *bisa*:

- “Ular itu memiliki **bisa** yang mematikan.”
- “Tim medis **bisa** datang malam ini.”

Pada kalimat pertama, petunjuknya ada di kiri (*ular*) dan di kanan (*mematikan*). BERT melihat keduanya sekaligus.

### 1.2 Perbandingan dengan Word2Vec

| Aspek | Word2Vec | BERT |
|---|---|---|
| Vektor kata *bisa* | Selalu sama | Berubah sesuai kalimat |
| Jenis embedding | Statis | Kontekstual |
| Kata tidak dikenal | Tidak memiliki vektor | Dipecah menjadi subword |

### 1.3 Ukuran BERT

| Konfigurasi | BERT-base | BERT-large |
|---|---:|---:|
| Jumlah encoder layer | 12 | 24 |
| Dimensi vektor | 768 | 1024 |
| Jumlah attention head | 12 | 16 |
| Parameter (versi asli) | ± 110 juta | ± 340 juta |

## 2. Pre-training dan Fine-tuning

```text
TAHAP 1: PRE-TRAINING (sudah dilakukan oleh pembuat model)
Teks tanpa label dalam jumlah besar
        ↓
Model belajar pola bahasa

TAHAP 2: FINE-TUNING (dilakukan oleh kita)
Dataset kecil berlabel
        ↓
Model menyesuaikan diri untuk tugas khusus
```

Analoginya, pre-training seperti seseorang yang sudah lancar berbahasa Indonesia. Fine-tuning seperti melatih orang itu selama beberapa hari untuk menyortir laporan bencana. Anda tidak perlu mengajarinya membaca dari awal.

Pendekatan ini disebut **transfer learning**.

## 3. Bagaimana BERT Dilatih?

### 3.1 Masked Language Modeling (MLM)

Sebagian token ditutup, lalu model diminta menebaknya:

```text
Input : rumah warga terendam [MASK] sejak pagi
Target: banjir
```

Tidak ada manusia yang memberi label. Jawabannya berasal dari teks itu sendiri. Cara ini disebut **self-supervised learning**.

Pada BERT asli, sekitar 15% token dipilih, lalu:

- 80% diganti `[MASK]`;
- 10% diganti token acak;
- 10% dibiarkan.

### 3.2 Next Sentence Prediction (NSP)

Model menerima dua kalimat dan menebak apakah kalimat kedua memang lanjutan kalimat pertama:

| Kalimat A | Kalimat B | Target |
|---|---|---|
| Banjir merendam desa kami. | Warga mengungsi ke balai desa. | Lanjutan |
| Banjir merendam desa kami. | Harga tiket konser naik. | Bukan lanjutan |

### 3.3 Mencoba tebak kata

Kita gunakan `indolem/indobert-base-uncased`, salah satu model BERT berbahasa Indonesia.

```python
import torch
from transformers import AutoTokenizer, AutoModelForMaskedLM

nama_mlm = "indolem/indobert-base-uncased"
revisi_mlm = "refs/pr/2"          # versi dengan bobot safetensors

tok_mlm = AutoTokenizer.from_pretrained(nama_mlm)
model_mlm = AutoModelForMaskedLM.from_pretrained(
    nama_mlm, revision=revisi_mlm, use_safetensors=True)
model_mlm.eval()

def tebak(kalimat, k=5):
    enc = tok_mlm(kalimat, return_tensors="pt")
    posisi = (enc["input_ids"][0] == tok_mlm.mask_token_id).nonzero()[0, 0]
    with torch.no_grad():
        logits = model_mlm(**enc).logits[0, posisi]
    prob, ids = logits.softmax(-1).topk(k)
    print(kalimat)
    for p, i in zip(prob.tolist(), ids.tolist()):
        print(f"  {tok_mlm.convert_ids_to_tokens(i):15s} {p:.3f}")

tebak("rumah warga terendam [MASK] sejak pagi.")
tebak("korban gempa membutuhkan [MASK] segera.")
```

Output:

```text
rumah warga terendam [MASK] sejak pagi.
  banjir          0.849
  air             0.014
  lumpur          0.014
  genangan        0.011
  ##i             0.007
korban gempa membutuhkan [MASK] segera.
  bantuan         0.443
  pertolongan     0.301
  penanganan      0.018
  rekonstruksi    0.008
  korban          0.007
```

Model belum pernah kita latih untuk bencana, tetapi sudah mengenal hubungan *terendam* dengan *banjir*. Pengetahuan inilah yang kita manfaatkan saat fine-tuning.

Model juga dapat keliru. Coba pertanyaan fakta:

```python
tebak("ibu kota indonesia adalah [MASK].")
```

Output:

```text
ibu kota indonesia adalah [MASK].
  .               0.308
  indonesia       0.140
  a               0.033
  jakarta         0.024
  no              0.013
```

*Jakarta* bukan tebakan teratas. BERT mempelajari **pola kata**, bukan menyimpan fakta yang dijamin benar.

> **Mengapa ada `revision` dan `use_safetensors`?** Bobot utama model ini disimpan dalam format pickle lama yang ditolak PyTorch versi baru karena berisiko menjalankan kode asing. `safetensors` adalah format yang lebih aman. Parameter `revision` memilih versi repositori yang menyediakan format tersebut.

## 4. Tokenisasi WordPiece

BERT tidak memakai satu ID untuk setiap kata utuh. Kata yang jarang muncul dipecah menjadi **subword**. Tanda `##` berarti potongan itu menyambung ke potongan sebelumnya.

Mulai bagian ini kita memakai `indobenchmark/indobert-base-p1`, model utama pada materi IndoBERT.

```python
nama = "indobenchmark/indobert-base-p1"
tokenizer = AutoTokenizer.from_pretrained(nama)

for teks in [
    "Tolong bantu, rumah kami terendam banjir!",
    "butuh perahu karet di Biringkanaya",
    "tlg evakuasi, air udh sedada bgt",
]:
    print(teks)
    print("  ->", tokenizer.tokenize(teks))
```

Output:

```text
Tolong bantu, rumah kami terendam banjir!
  -> ['tolong', 'bantu', ',', 'rumah', 'kami', 'terendam', 'banjir', '!']
butuh perahu karet di Biringkanaya
  -> ['butuh', 'perahu', 'karet', 'di', 'bir', '##ingkan', '##aya']
tlg evakuasi, air udh sedada bgt
  -> ['tlg', 'evakuasi', ',', 'air', 'udh', 'sed', '##ada', 'bgt']
```

Perhatikan:

- Nama daerah *Biringkanaya* dipecah menjadi beberapa subword, bukan hilang menjadi `[UNK]`.
- Huruf besar menjadi huruf kecil karena model ini *uncased*.
- Tanda baca menjadi token tersendiri.

### 4.1 Token khusus

| Token | Fungsi |
|---|---|
| `[CLS]` | Diletakkan di awal; vektornya sering dipakai untuk klasifikasi. |
| `[SEP]` | Penanda akhir kalimat atau pemisah dua kalimat. |
| `[PAD]` | Pengisi agar panjang teks dalam satu batch sama. |
| `[MASK]` | Penutup token saat MLM. |
| `[UNK]` | Token yang tidak dikenal. |

```python
for t in ["[CLS]", "[SEP]", "[PAD]", "[MASK]", "[UNK]"]:
    print(f"{t:7s} ID = {tokenizer.convert_tokens_to_ids(t)}")
```

Output:

```text
[CLS]   ID = 2
[SEP]   ID = 3
[PAD]   ID = 0
[MASK]  ID = 4
[UNK]   ID = 1
```

Nomor ID berbeda untuk setiap model. Karena itu, **tokenizer dan model harus berasal dari nama yang sama**.

## 5. Input BERT

```python
teks = [
    "Tolong kirim perahu karet!",
    "Hujan reda",
]

enc = tokenizer(teks, padding=True, truncation=True, max_length=16,
                return_tensors="pt")

for nama_kolom in ["input_ids", "token_type_ids", "attention_mask"]:
    print(nama_kolom)
    print(enc[nama_kolom])

print("Token kalimat 2:", tokenizer.convert_ids_to_tokens(enc["input_ids"][1]))
```

Output:

```text
input_ids
tensor([[    2,  3854,  2785,  8039,  6145, 30457,     3],
        [    2,  3175, 27426,     3,     0,     0,     0]])
token_type_ids
tensor([[0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0]])
attention_mask
tensor([[1, 1, 1, 1, 1, 1, 1],
        [1, 1, 1, 1, 0, 0, 0]])
Token kalimat 2: ['[CLS]', 'hujan', 'reda', '[SEP]', '[PAD]', '[PAD]', '[PAD]']
```

| Input | Penjelasan |
|---|---|
| `input_ids` | Nomor setiap token dalam vocabulary. |
| `attention_mask` | 1 untuk token asli, 0 untuk padding. |
| `token_type_ids` | 0 untuk kalimat A, 1 untuk kalimat B. Untuk satu kalimat, semuanya 0. |

### 5.1 Tiga embedding dijumlahkan

```text
Token embedding + Segment embedding + Position embedding
                       ↓
                  Encoder BERT
```

### 5.2 Truncation

Teks yang melebihi `max_length` akan dipotong:

```python
panjang = "tolong " * 30
print("Tanpa batas :", len(tokenizer(panjang)["input_ids"]), "token")
print("max_length=16:", len(tokenizer(panjang, truncation=True, max_length=16)["input_ids"]), "token")
```

Output:

```text
Tanpa batas : 32 token
max_length=16: 16 token
```

Bagian akhir yang terpotong tidak dilihat model. Jika permintaan bantuan ditulis di akhir teks, informasinya bisa hilang. Periksa distribusi panjang token sebelum menentukan `max_length`.

## 6. Output BERT

```python
from transformers import AutoModel

model = AutoModel.from_pretrained(
    nama, revision="refs/pr/5", use_safetensors=True)
model.eval()

with torch.no_grad():
    out = model(**enc)

print("last_hidden_state:", out.last_hidden_state.shape)
print("pooler_output    :", out.pooler_output.shape)
```

Output:

```text
last_hidden_state: torch.Size([2, 7, 768])
pooler_output    : torch.Size([2, 768])
```

| Output | Shape | Kegunaan |
|---|---|---|
| `last_hidden_state` | `(batch, token, 768)` | Satu vektor untuk setiap token; cocok untuk NER. |
| `pooler_output` | `(batch, 768)` | Vektor `[CLS]` yang diolah lagi; dipakai untuk klasifikasi. |

## 7. Membuktikan Contextual Embedding

Kita ambil vektor kata *bisa* dari empat kalimat, lalu menghitung cosine similarity.

```python
import torch.nn.functional as F

kalimat = [
    "tim medis bisa datang malam ini",        # bisa = dapat
    "kami bisa membantu korban banjir",       # bisa = dapat
    "ular itu memiliki bisa yang mematikan",  # bisa = racun
    "bisa ular kobra sangat berbahaya",       # bisa = racun
]

def vektor_kata(teks, kata):
    e = tokenizer(teks, return_tensors="pt")
    token = tokenizer.convert_ids_to_tokens(e["input_ids"][0])
    with torch.no_grad():
        return model(**e).last_hidden_state[0, token.index(kata)]

V = torch.stack([vektor_kata(k, "bisa") for k in kalimat])
sim = F.cosine_similarity(V[:, None], V[None], dim=-1)

print("        K1     K2     K3     K4")
for i, baris in enumerate(sim.tolist(), 1):
    print(f"K{i}  " + "  ".join(f"{v:.3f}" for v in baris))
```

Output:

```text
        K1     K2     K3     K4
K1  1.000  0.587  0.276  0.403
K2  0.587  1.000  0.265  0.404
K3  0.276  0.265  1.000  0.584
K4  0.403  0.404  0.584  1.000
```

Kalimat dengan makna sama (K1–K2 dan K3–K4) lebih mirip daripada kalimat dengan makna berbeda. Pada Word2Vec, semua nilai akan sama dengan 1 karena kata *bisa* hanya memiliki satu vektor.

## 8. BERT untuk Klasifikasi

Untuk klasifikasi, sebuah layer linear ditambahkan di atas vektor `[CLS]`:

```text
[CLS] tolong kirim perahu [SEP]
  ↓
BERT (12 layer)
  ↓
Vektor [CLS] (768)
  ↓
Dropout + Linear (768 → 2)
  ↓
Logits: [Non-Emergency, Emergency]
```

Hugging Face menyediakannya sebagai `AutoModelForSequenceClassification`:

```python
from transformers import AutoModelForSequenceClassification

torch.manual_seed(42)
clf = AutoModelForSequenceClassification.from_pretrained(
    nama, revision="refs/pr/5", use_safetensors=True, num_labels=2)
clf.eval()

with torch.no_grad():
    logits = clf(**enc).logits

print("Logits shape:", logits.shape)
for t, p in zip(teks, logits.softmax(-1).tolist()):
    print(f"{t:28s} [{p[0]:.3f}, {p[1]:.3f}]")
print("Layer klasifikasi:", clf.classifier)
```

Output:

```text
Logits shape: torch.Size([2, 2])
Tolong kirim perahu karet!   [0.433, 0.567]
Hujan reda                   [0.440, 0.560]
Layer klasifikasi: Linear(in_features=768, out_features=2, bias=True)
```

Probabilitas ini **belum bermakna**. Layer klasifikasi masih acak, sehingga Transformers biasanya menampilkan peringatan bahwa `classifier.weight` dan `classifier.bias` baru diinisialisasi. Itu normal: layer tersebut baru akan belajar saat fine-tuning.

## 9. BERT Dibandingkan TF-IDF

| Aspek | TF-IDF + SVM | BERT |
|---|---|---|
| Memahami konteks | Terbatas | Ya |
| Urutan kata | Hanya lewat n-gram | Ya |
| Kebutuhan komputasi | Ringan | Berat; GPU sangat membantu |
| Kecepatan prediksi | Sangat cepat | Lebih lambat |
| Preprocessing | Sering memerlukan pembersihan | Umumnya minimal |
| Mudah dijelaskan | Relatif mudah | Lebih sulit |

BERT sering unggul, tetapi tidak otomatis lebih baik di setiap dataset. Penelitian yang baik tetap membandingkannya dengan baseline.

## 10. Kesalahan Umum

1. Memakai tokenizer dari model yang berbeda.
2. Melakukan stemming atau stopword removal secara agresif sebelum BERT, sehingga konteks seperti *tidak* hilang.
3. Lupa mengirim `attention_mask`.
4. Memakai prediksi sebelum fine-tuning.
5. Tidak menetapkan `max_length` sehingga teks panjang menyebabkan error atau memori penuh.
6. Lupa `torch.no_grad()` saat prediksi sehingga memori terbuang.

## 11. Latihan

### Latihan 1 — Tebak kata

Uji fungsi `tebak()` dengan “warga mengungsi karena [MASK].” Tulis lima tebakan teratas dan nilai apakah masuk akal.

### Latihan 2 — Tokenisasi nama daerah

Tokenisasi lima nama kecamatan di daerah Anda. Nama mana yang dipecah menjadi subword?

### Latihan 3 — Membaca mask

Sebuah kalimat memiliki `attention_mask = [1, 1, 1, 1, 0, 0]`. Berapa token asli termasuk token khusus? Berapa token kata?

??? success "Kunci jawaban"

    Ada 4 token asli, 2 di antaranya `[CLS]` dan `[SEP]`, sehingga tersisa 2 token kata atau subword.

### Latihan 4 — Kata bermakna ganda

Ulangi Bagian 7 dengan kata *bulan* (bulan di langit dan bulan kalender). Pastikan kata itu menjadi satu token utuh.

## 12. Checklist Penguasaan

- [ ] Saya dapat menjelaskan arti bidirectional.
- [ ] Saya dapat membedakan pre-training dan fine-tuning.
- [ ] Saya memahami MLM dan NSP.
- [ ] Saya memahami subword dan tanda `##`.
- [ ] Saya dapat membaca tiga input BERT.
- [ ] Saya memahami shape output BERT.
- [ ] Saya dapat menjelaskan contextual embedding.
- [ ] Saya siap mempelajari IndoBERT.

## 13. Ringkasan

- BERT adalah Transformer encoder yang memahami konteks dari dua arah.
- Pre-training mempelajari bahasa dari teks tanpa label; fine-tuning menyesuaikannya untuk tugas khusus.
- WordPiece memecah kata jarang menjadi subword.
- Vektor BERT bergantung pada konteks kalimat.
- Untuk klasifikasi, layer tambahan di atas `[CLS]` harus dilatih terlebih dahulu.
- Langkah berikutnya adalah **IndoBERT**, BERT yang dilatih pada teks bahasa Indonesia.
- Untuk memahami cara kerja BERT lebih dalam, baca bab [BERT Research](../../bert-research/index.md).

## Referensi

- Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding*. NAACL.
- Koto, F., Rahimi, A., Lau, J. H., & Baldwin, T. (2020). *IndoLEM and IndoBERT: A Benchmark Dataset and Pre-trained Language Model for Indonesian NLP*. COLING.
- Dokumentasi Hugging Face Transformers.
