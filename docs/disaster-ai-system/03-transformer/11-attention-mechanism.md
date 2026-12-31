# Attention Mechanism untuk NLP

Pada materi sebelumnya, RNN, LSTM, dan GRU membaca teks satu per satu dari kiri ke kanan. Materi ini membahas **attention**, yaitu cara agar model dapat melihat semua kata sekaligus dan menentukan kata mana yang penting. Attention adalah fondasi Transformer, BERT, dan IndoBERT.

## Tujuan Pembelajaran

Setelah mempelajari materi ini, Anda diharapkan mampu:

1. Menjelaskan mengapa attention dibutuhkan setelah RNN, LSTM, dan GRU.
2. Memahami peran Query, Key, dan Value dengan analogi sederhana.
3. Menghitung scaled dot-product attention langkah demi langkah.
4. Membaca attention weights.
5. Menggunakan padding mask agar token kosong diabaikan.
6. Membedakan self-attention, cross-attention, dan multi-head attention.
7. Menjelaskan mengapa attention memerlukan informasi posisi.

## Prasyarat

- Memahami vektor, embedding, dan dot product dari materi **Word Embedding**.
- Memahami softmax dan tensor PyTorch dari materi **Deep Learning untuk NLP**.
- Memahami hidden state dari materi **RNN - LSTM - GRU**.

Instal paket yang digunakan:

```bash
pip install numpy torch
```

## 1. Mengapa Attention Dibutuhkan?

### 1.1 Masalah pada RNN

Perhatikan kalimat berikut:

> “Rumah kami di dekat sungai sudah dua hari terendam banjir, tolong kirim perahu.”

RNN merangkum seluruh kalimat ke dalam satu hidden state terakhir:

```text
Rumah → kami → di → ... → kirim → perahu → [satu vektor]
```

Semakin panjang kalimat, semakin banyak informasi yang harus dijejalkan ke dalam vektor berukuran tetap itu. Masalah ini disebut **information bottleneck**. Informasi dari kata awal seperti *rumah* dapat memudar.

### 1.2 Ide attention

Manusia tidak memberi perhatian yang sama pada setiap kata. Untuk memutuskan apakah kalimat di atas merupakan permintaan bantuan, Anda mungkin lebih fokus pada *terendam*, *tolong*, dan *perahu* daripada kata *di*.

Attention meniru ide tersebut secara numerik:

1. Beri **skor** pada setiap kata.
2. Ubah skor menjadi **bobot** yang jumlahnya 1.
3. Hitung **rata-rata berbobot** dari vektor semua kata.

```text
Vektor semua kata
      ↓
Skor relevansi
      ↓
Softmax → bobot (total = 1)
      ↓
Rata-rata berbobot
      ↓
Vektor yang memuat konteks
```

### 1.3 Istilah penting

| Istilah | Penjelasan |
|---|---|
| Query (Q) | Vektor yang mewakili “apa yang sedang dicari”. |
| Key (K) | Vektor yang mewakili “label” setiap token untuk dicocokkan dengan query. |
| Value (V) | Vektor berisi informasi yang akan diambil. |
| Attention score | Skor kecocokan mentah antara query dan key. |
| Attention weight | Skor setelah softmax; total per query sama dengan 1. |
| Context vector | Hasil rata-rata berbobot dari value. |

## 2. Attention Paling Sederhana

Kita mulai dari contoh kecil. Misalkan setiap kata diwakili vektor dua angka. Angka pertama menggambarkan unsur “bencana” dan angka kedua menggambarkan unsur “permintaan”. Nilai ini **dibuat manual** supaya mudah dipahami; pada model nyata, nilainya dipelajari saat training.

```python
import numpy as np

kata = ["tolong", "rumah", "terendam"]

vektor = np.array([
    [0.1, 1.0],   # tolong   : unsur permintaan tinggi
    [0.3, 0.1],   # rumah    : netral
    [1.0, 0.2],   # terendam : unsur bencana tinggi
])

# Kita mencari kata yang berkaitan dengan "bencana"
query = np.array([1.0, 0.0])

skor = vektor @ query

for k, s in zip(kata, skor):
    print(f"{k:10s} skor = {s:.2f}")
```

Output:

```text
tolong     skor = 0.10
rumah      skor = 0.30
terendam   skor = 1.00
```

Simbol `@` adalah perkalian matriks. Di sini `@` menghitung dot product antara query dan vektor setiap kata. Kata *terendam* mendapat skor terbesar karena arahnya paling mirip dengan query.

### 2.1 Mengubah skor menjadi bobot

Skor belum mudah dibandingkan karena totalnya bebas. Softmax mengubahnya menjadi bobot positif yang berjumlah 1:

\[
\alpha_i = \frac{e^{s_i}}{\sum_j e^{s_j}}
\]

```python
def softmax(x, axis=-1):
    x = x - x.max(axis=axis, keepdims=True)   # menjaga angka tetap stabil
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)

bobot = softmax(skor)

for k, b in zip(kata, bobot):
    print(f"{k:10s} bobot = {b:.3f}")

print("Total bobot:", round(bobot.sum(), 3))
```

Output:

```text
tolong     bobot = 0.214
rumah      bobot = 0.261
terendam   bobot = 0.525
Total bobot: 1.0
```

### 2.2 Menghitung context vector

```python
context = bobot @ vektor
print("Context vector:", context.round(3))
```

Output:

```text
Context vector: [0.625 0.345]
```

Context vector adalah campuran ketiga vektor kata. Kata dengan bobot besar memberi sumbangan lebih besar.

## 3. Query, Key, dan Value

Analogi yang sering dipakai adalah mencari buku di perpustakaan:

| Attention | Perpustakaan |
|---|---|
| Query | Topik yang Anda cari, misalnya “penanganan banjir”. |
| Key | Judul atau label di punggung buku. |
| Value | Isi buku. |

Anda mencocokkan **query** dengan **key**, lalu mengambil **value**. Bedanya, attention tidak memilih satu buku saja, tetapi mengambil sedikit isi dari semua buku sesuai tingkat kecocokannya.

Pada contoh Bagian 2, key dan value memakai vektor yang sama. Pada Transformer, ketiganya dibuat dari embedding `X` dengan tiga matriks bobot yang berbeda:

\[
Q = XW_Q, \qquad K = XW_K, \qquad V = XW_V
\]

\(W_Q\), \(W_K\), dan \(W_V\) adalah parameter yang dipelajari selama training. Dengan begitu, model dapat belajar bahwa cara sebuah kata “bertanya” berbeda dari cara kata itu “ditemukan” oleh kata lain.

## 4. Scaled Dot-Product Attention

Rumus attention pada Transformer:

\[
\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V
\]

Rumus ini dapat dibaca dalam empat langkah:

| Langkah | Operasi | Arti |
|---|---|---|
| 1 | \(QK^T\) | Hitung skor setiap pasangan token. |
| 2 | dibagi \(\sqrt{d_k}\) | Perkecil skor agar training stabil. |
| 3 | softmax | Ubah skor menjadi bobot. |
| 4 | dikali \(V\) | Gabungkan informasi sesuai bobot. |

\(d_k\) adalah jumlah dimensi vektor key.

### 4.1 Implementasi dengan NumPy

```python
def attention(Q, K, V):
    d_k = K.shape[-1]
    skor = Q @ K.T / np.sqrt(d_k)
    bobot = softmax(skor, axis=-1)
    return bobot @ V, bobot

X = vektor                      # 3 token, 2 dimensi
output, bobot = attention(X, X, X)

print("Shape output:", output.shape)
print("Attention weights:")
print("            " + "".join(f"{k:>10s}" for k in kata))
for k, baris in zip(kata, bobot):
    print(f"{k:12s}" + "".join(f"{b:10.3f}" for b in baris))
```

Output:

```text
Shape output: (3, 2)
Attention weights:
                tolong     rumah  terendam
tolong           0.467     0.251     0.283
rumah            0.320     0.314     0.366
terendam         0.270     0.274     0.456
```

### 4.2 Membaca attention weights

- **Baris** adalah token yang sedang “bertanya” (query).
- **Kolom** adalah token yang diperhatikan (key).
- Jumlah setiap baris adalah 1.

Baris *tolong* menunjukkan seberapa banyak informasi yang diambil *tolong* dari setiap token, termasuk dari dirinya sendiri.

### 4.3 Mengapa dibagi akar d_k?

Semakin besar dimensi vektor, semakin besar pula rentang nilai dot product. Jika skor terlalu besar, softmax memberi bobot hampir 1 pada satu token dan hampir 0 pada yang lain. Akibatnya gradien menjadi sangat kecil dan model sulit belajar.

```python
rng = np.random.default_rng(42)
d_k = 512

q = rng.normal(size=d_k)
K = rng.normal(size=(4, d_k))
skor = K @ q

print("Skor tanpa scaling :", skor.round(1))
print("Bobot tanpa scaling:", softmax(skor).round(3))
print("Skor dengan scaling :", (skor / np.sqrt(d_k)).round(2))
print("Bobot dengan scaling:", softmax(skor / np.sqrt(d_k)).round(3))
```

Output:

```text
Skor tanpa scaling : [-15.8  -1.3 -13.3   8.1]
Bobot tanpa scaling: [0. 0. 0. 1.]
Skor dengan scaling : [-0.7  -0.06 -0.59  0.36]
Bobot dengan scaling: [0.145 0.275 0.162 0.417]
```

Dengan scaling, bobot terbagi lebih halus sehingga model masih dapat belajar dari semua token.

## 5. Self-Attention dan Cross-Attention

| Jenis | Sumber Q | Sumber K dan V | Contoh penggunaan |
|---|---|---|---|
| Self-attention | Kalimat A | Kalimat A | Memahami konteks dalam satu kalimat; dipakai BERT. |
| Cross-attention | Kalimat B | Kalimat A | Penerjemahan: kata terjemahan melihat kalimat sumber. |

Klasifikasi tweet dengan IndoBERT memakai **self-attention**. Setiap token pada tweet memperhatikan token lain dalam tweet yang sama.

Contoh manfaatnya adalah kata *tidak*:

- “Kami **butuh** bantuan.”
- “Kami tidak **butuh** bantuan.”

Dengan self-attention, representasi *butuh* pada kalimat kedua dapat memuat informasi dari *tidak*, sehingga vektornya berbeda dari kalimat pertama.

## 6. Self-Attention dengan PyTorch

Sekarang kita tambahkan \(W_Q\), \(W_K\), dan \(W_V\) sebagai layer linear.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class SelfAttention(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.W_q = nn.Linear(d_model, d_model, bias=False)
        self.W_k = nn.Linear(d_model, d_model, bias=False)
        self.W_v = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x, mask=None):
        Q, K, V = self.W_q(x), self.W_k(x), self.W_v(x)
        skor = Q @ K.transpose(-2, -1) / K.shape[-1] ** 0.5
        if mask is not None:
            # posisi bernilai 0 pada mask diberi skor minus tak hingga
            skor = skor.masked_fill(mask == 0, float("-inf"))
        bobot = F.softmax(skor, dim=-1)
        return bobot @ V, bobot

torch.manual_seed(42)

x = torch.randn(2, 4, 8)        # 2 kalimat, 4 token, 8 dimensi
layer = SelfAttention(d_model=8)
output, bobot = layer(x)

print("Input shape :", x.shape)
print("Output shape:", output.shape)
print("Bobot shape :", bobot.shape)
```

Output:

```text
Input shape : torch.Size([2, 4, 8])
Output shape: torch.Size([2, 4, 8])
Bobot shape : torch.Size([2, 4, 4])
```

### Memahami shape

| Tensor | Shape | Makna |
|---|---|---|
| `x` | `(2, 4, 8)` | 2 kalimat, 4 token, embedding 8 dimensi. |
| `output` | `(2, 4, 8)` | Setiap token mendapat vektor baru yang memuat konteks. |
| `bobot` | `(2, 4, 4)` | Untuk setiap kalimat, bobot 4 token terhadap 4 token. |

Bentuk input dan output sama. Karena itu, layer attention dapat ditumpuk berkali-kali seperti pada Transformer.

> **Catatan:** bobot layer masih acak karena belum dilatih. Contoh ini hanya menunjukkan alur dan bentuk tensor.

## 7. Padding Mask

Kalimat dalam satu batch harus sama panjang, sehingga kalimat pendek ditambah token `[PAD]`:

```text
tolong  kirim   perahu  karet
butuh   air     [PAD]   [PAD]
```

Token `[PAD]` tidak memiliki makna, jadi tidak boleh ikut diperhatikan. Caranya adalah memberi skor \(-\infty\) sebelum softmax, sehingga bobotnya menjadi 0.

```python
# 1 = token asli, 0 = padding
attention_mask = torch.tensor([
    [1, 1, 1, 1],
    [1, 1, 0, 0],
])

# tambah dimensi agar cocok dengan bobot (batch, query, key)
mask = attention_mask.unsqueeze(1)

output, bobot = layer(x, mask)

print("Shape mask:", mask.shape)
print("Bobot kalimat ke-2:")
print(torch.round(bobot[1], decimals=3).detach().numpy())
```

Output:

```text
Shape mask: torch.Size([2, 1, 4])
Bobot kalimat ke-2:
[[0.5   0.5   0.    0.   ]
 [0.476 0.524 0.    0.   ]
 [0.49  0.51  0.    0.   ]
 [0.576 0.424 0.    0.   ]]
```

Dua kolom terakhir bernilai 0: tidak ada token yang mengambil informasi dari padding. Nama `attention_mask` akan Anda temui lagi pada tokenizer IndoBERT dengan arti yang sama.

## 8. Multi-Head Attention

Satu attention hanya menghasilkan satu pola perhatian. Padahal hubungan antarkata bisa bermacam-macam. Pada kalimat “Ibu saya terjebak di atap rumah, tolong kirim perahu”, model dapat memerlukan:

- siapa yang terjebak: *ibu* ↔ *terjebak*;
- di mana: *terjebak* ↔ *atap*;
- apa yang dibutuhkan: *kirim* ↔ *perahu*.

**Multi-head attention** menjalankan beberapa attention secara paralel. Setiap *head* memiliki bobot sendiri, lalu hasilnya digabung.

```text
             Embedding (768 dimensi)
        ┌─────────┬───┴─────┬─────────┐
     Head 1    Head 2      ...     Head 12
    (64 dim)  (64 dim)            (64 dim)
        └─────────┴───┬─────┴─────────┘
                 Digabung (768)
                      ↓
                 Layer linear
```

Angka 768 dan 12 adalah konfigurasi BERT-base. Setiap head bekerja pada \(768 / 12 = 64\) dimensi.

> Pembagian tugas pada tiap head tidak ditentukan manual. Head juga tidak selalu dapat diartikan dengan rapi seperti contoh di atas.

PyTorch sudah menyediakan `nn.MultiheadAttention`:

```python
torch.manual_seed(42)

mha = nn.MultiheadAttention(embed_dim=8, num_heads=2, batch_first=True)

output, bobot = mha(
    x, x, x,                                  # Q, K, V dari input yang sama
    key_padding_mask=(attention_mask == 0),   # True = abaikan
    average_attn_weights=False,
)

print("Output shape:", output.shape)
print("Bobot shape :", bobot.shape, "-> (batch, head, query, key)")
```

Output:

```text
Output shape: torch.Size([2, 4, 8])
Bobot shape : torch.Size([2, 2, 4, 4]) -> (batch, head, query, key)
```

`embed_dim` harus habis dibagi `num_heads`. Jika tidak, PyTorch menampilkan error:

```python
try:
    nn.MultiheadAttention(embed_dim=8, num_heads=3)
except AssertionError as e:
    print("Error:", e)
```

Output:

```text
Error: embed_dim must be divisible by num_heads
```

> **Hati-hati:** `key_padding_mask` di PyTorch memakai `True` untuk token yang **diabaikan**. Ini kebalikan dari `attention_mask` pada Hugging Face, yang memakai `1` untuk token yang **dipakai**.

## 9. Attention Tidak Mengetahui Urutan

Attention hanya membandingkan vektor. Jika urutan token diacak, hasilnya ikut teracak tetapi nilainya sama. Mari kita buktikan:

```python
urutan_baru = [2, 0, 3, 1]

asli, _ = layer(x)
diacak, _ = layer(x[:, urutan_baru])

print("Hasil sama setelah urutan disesuaikan:",
      torch.allclose(asli[:, urutan_baru], diacak, atol=1e-6))
```

Output:

```text
Hasil sama setelah urutan disesuaikan: True
```

Artinya, tanpa informasi tambahan, “warga menolong tim SAR” dan “tim SAR menolong warga” menghasilkan kumpulan vektor yang sama. Karena itu, Transformer menambahkan **positional encoding**, yang dibahas pada materi berikutnya.

## 10. Mini Project: Melatih Attention untuk Klasifikasi

Kita latih model kecil untuk membedakan `Emergency` dan `Non-Emergency`, lalu melihat kata mana yang mendapat bobot terbesar. Datanya hanya delapan kalimat buatan, sehingga model ini adalah demonstrasi, bukan model yang siap dipakai.

### 10.1 Menyiapkan data

```python
data = [
    ("tolong rumah kami terendam", 1),
    ("tolong kirim perahu karet", 1),
    ("kami butuh evakuasi segera", 1),
    ("kami terjebak butuh bantuan", 1),
    ("hujan turun sejak pagi", 0),
    ("berita banjir pagi ini", 0),
    ("cuaca hari ini cerah", 0),
    ("jalan sudah kering kembali", 0),
]

vocab = {"[PAD]": 0, "[UNK]": 1}
for teks, _ in data:
    for w in teks.split():
        vocab.setdefault(w, len(vocab))

def encode(teks, max_len=5):
    ids = [vocab.get(w, vocab["[UNK]"]) for w in teks.split()][:max_len]
    return ids + [vocab["[PAD]"]] * (max_len - len(ids))

X_ids = torch.tensor([encode(t) for t, _ in data])
y = torch.tensor([label for _, label in data])

print("Ukuran vocabulary:", len(vocab))
print("Shape input:", X_ids.shape)
print("Contoh:", data[0][0], "->", X_ids[0].tolist())
```

Output:

```text
Ukuran vocabulary: 28
Shape input: torch.Size([8, 5])
Contoh: tolong rumah kami terendam -> [2, 3, 4, 5, 0]
```

### 10.2 Membuat model

Model memakai satu query yang dipelajari untuk menilai setiap kata. Teknik ini disebut **attention pooling**.

```python
class AttentionClassifier(nn.Module):
    def __init__(self, vocab_size, d_model=16, num_classes=2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.query = nn.Parameter(torch.randn(d_model))
        self.classifier = nn.Linear(d_model, num_classes)

    def forward(self, ids):
        e = self.embedding(ids)                        # (batch, token, d_model)
        skor = e @ self.query / e.shape[-1] ** 0.5     # (batch, token)
        skor = skor.masked_fill(ids == 0, float("-inf"))
        bobot = F.softmax(skor, dim=-1)
        context = (bobot.unsqueeze(-1) * e).sum(dim=1) # (batch, d_model)
        return self.classifier(context), bobot
```

### 10.3 Training

```python
torch.manual_seed(42)

model = AttentionClassifier(len(vocab))
optimizer = torch.optim.Adam(model.parameters(), lr=0.02)

for epoch in range(1, 61):
    optimizer.zero_grad()
    logits, _ = model(X_ids)
    loss = F.cross_entropy(logits, y)
    loss.backward()
    optimizer.step()
    if epoch % 20 == 0:
        akurasi = (logits.argmax(1) == y).float().mean().item()
        print(f"Epoch {epoch:2d} | loss {loss.item():.4f} | akurasi train {akurasi:.2f}")
```

Output:

```text
Epoch 20 | loss 0.0106 | akurasi train 1.00
Epoch 40 | loss 0.0005 | akurasi train 1.00
Epoch 60 | loss 0.0003 | akurasi train 1.00
```

Akurasi ini dihitung pada **data training**, jadi bukan bukti bahwa model bagus. Model sekecil ini dapat dengan mudah menghafal delapan kalimat.

### 10.4 Melihat attention weights

```python
label = ["Non-Emergency", "Emergency"]
teks = "tolong kami butuh perahu"

model.eval()
with torch.no_grad():
    logits, bobot = model(torch.tensor([encode(teks)]))

prob = F.softmax(logits, dim=-1)[0]
print("Teks    :", teks)
print("Prediksi:", label[prob.argmax()], f"({prob.max():.3f})")
for w, b in zip(teks.split(), bobot[0]):
    print(f"{w:8s} {b:.3f} " + "#" * int(b * 40))
```

Output:

```text
Teks    : tolong kami butuh perahu
Prediksi: Emergency (1.000)
tolong   0.290 ###########
kami     0.202 ########
butuh    0.433 #################
perahu   0.075 ##
```

### 10.5 Hati-hati menafsirkan bobot

Attention weight menunjukkan dari mana model **mengambil informasi**, bukan bukti bahwa kata itu **menyebabkan** prediksi. Untuk penjelasan prediksi yang lebih hati-hati, gunakan metode pada materi **Explainable AI**.

## 11. Perbandingan RNN dan Self-Attention

| Aspek | RNN/LSTM/GRU | Self-attention |
|---|---|---|
| Cara membaca | Berurutan | Semua token sekaligus |
| Komputasi paralel | Terbatas | Sangat mendukung |
| Hubungan kata jauh | Melewati banyak langkah | Langsung, satu langkah |
| Informasi urutan | Bawaan | Harus ditambahkan |
| Biaya terhadap panjang teks \(n\) | Sekitar \(n\) langkah | Sekitar \(n^2\) pasangan token |

Biaya \(n^2\) adalah alasan BERT umumnya membatasi panjang input sampai 512 token. Untuk tweet yang pendek, batas ini jarang menjadi masalah.

## 12. Kesalahan Umum

1. **Lupa padding mask** sehingga model ikut memperhatikan `[PAD]`.
2. **Tertukar arti mask** antara PyTorch dan Hugging Face.
3. **Softmax pada dimensi yang salah.** Softmax diterapkan pada dimensi key, yaitu dimensi terakhir.
4. **Lupa informasi posisi** sehingga urutan kata hilang.
5. **Menganggap attention sebagai penjelasan sebab-akibat.**

## 13. Latihan

### Latihan 1 — Menghitung manual

Diketahui skor `[2, 1, 0]`. Hitung softmax-nya dengan kalkulator, lalu cocokkan dengan fungsi `softmax()` di atas.

??? success "Kunci jawaban"

    \(e^2 = 7{,}389\), \(e^1 = 2{,}718\), \(e^0 = 1\), dan totalnya 11,107. Bobotnya sekitar `[0.665, 0.245, 0.090]`.

### Latihan 2 — Menebak shape

Input berukuran `(3, 10, 32)` masuk ke `nn.MultiheadAttention(32, 4, batch_first=True)` dengan `average_attn_weights=False`. Apa shape output dan bobotnya?

??? success "Kunci jawaban"

    Output `(3, 10, 32)` dan bobot `(3, 4, 10, 10)`.

### Latihan 3 — Mengubah query

Pada Bagian 2, ganti query menjadi `[0.0, 1.0]`. Kata mana yang sekarang mendapat bobot terbesar? Mengapa?

### Latihan 4 — Menguji mini project

Uji model pada kalimat “berita kami butuh hujan”. Amati prediksinya, lalu jelaskan mengapa model kecil ini mudah keliru.

## 14. Checklist Penguasaan

- [ ] Saya dapat menjelaskan information bottleneck pada RNN.
- [ ] Saya dapat menjelaskan Query, Key, dan Value.
- [ ] Saya memahami empat langkah scaled dot-product attention.
- [ ] Saya dapat membaca matriks attention weights.
- [ ] Saya memahami fungsi padding mask.
- [ ] Saya dapat menjelaskan multi-head attention.
- [ ] Saya memahami mengapa posisi token harus ditambahkan.
- [ ] Saya siap melanjutkan ke Transformer.

## 15. Ringkasan

- Attention adalah rata-rata berbobot; bobotnya berasal dari kecocokan query dan key.
- Scaled dot-product attention membagi skor dengan \(\sqrt{d_k}\) agar training stabil.
- Self-attention membuat setiap token memperhatikan token lain dalam kalimat yang sama.
- Padding mask membuat token `[PAD]` diabaikan.
- Multi-head attention menjalankan beberapa pola perhatian secara paralel.
- Attention tidak mengetahui urutan token, sehingga membutuhkan informasi posisi.
- Langkah berikutnya adalah **Transformer → BERT → IndoBERT**.

## Referensi

- Bahdanau, D., Cho, K., & Bengio, Y. (2015). *Neural Machine Translation by Jointly Learning to Align and Translate*. ICLR.
- Vaswani, A., dkk. (2017). *Attention Is All You Need*. NeurIPS.
