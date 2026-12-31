# Transformer untuk NLP

Pada materi sebelumnya Anda mempelajari attention. **Transformer** adalah arsitektur yang menyusun attention bersama beberapa komponen lain menjadi satu model utuh. Arsitektur ini diperkenalkan dalam makalah *Attention Is All You Need* (Vaswani dkk., 2017) dan menjadi dasar BERT, GPT, serta IndoBERT.

## Tujuan Pembelajaran

Setelah mempelajari materi ini, Anda diharapkan mampu:

1. Menjelaskan gambaran besar arsitektur Transformer.
2. Memahami fungsi positional encoding.
3. Menjelaskan multi-head attention, feed-forward network, residual connection, dan layer normalization.
4. Membangun satu encoder block dengan PyTorch.
5. Membedakan encoder-only, decoder-only, dan encoder-decoder.
6. Melatih Transformer kecil untuk klasifikasi teks.

## Prasyarat

- Materi **Attention Mechanism**, terutama Query, Key, Value, dan padding mask.
- Dasar PyTorch: `nn.Module`, loss, dan training loop.

```bash
pip install numpy torch
```

## 1. Apa Itu Transformer?

Transformer adalah arsitektur neural network yang memproses semua token secara paralel menggunakan attention, tanpa recurrent layer seperti RNN.

```text
RNN         : kata 1 → kata 2 → kata 3 → kata 4   (bergantian)

Transformer : kata 1  kata 2  kata 3  kata 4      (bersamaan)
                 └───────┴── attention ──┴───┘
```

### 1.1 Encoder dan decoder

Transformer asli dirancang untuk penerjemahan dan memiliki dua bagian:

| Bagian | Tugas |
|---|---|
| Encoder | Membaca dan memahami seluruh kalimat input. |
| Decoder | Menghasilkan kalimat output satu token demi satu token. |

Model modern sering hanya memakai salah satunya:

| Tipe | Contoh model | Cocok untuk |
|---|---|---|
| Encoder-only | BERT, IndoBERT | Klasifikasi, NER, pencarian kemiripan |
| Decoder-only | GPT | Menghasilkan teks |
| Encoder-decoder | T5, BART | Penerjemahan, peringkasan |

Penelitian ini mengklasifikasikan tweet, jadi fokus kita adalah **encoder**.

### 1.2 Alur encoder

```text
Token IDs
   ↓
Token embedding + Positional encoding
   ↓
┌──────────────── Encoder block ────────────────┐
│ Multi-head self-attention                     │
│   ↓                                           │
│ Add & Norm                                    │
│   ↓                                           │
│ Feed-forward network                          │
│   ↓                                           │
│ Add & Norm                                    │
└───────────────────────────────────────────────┘
   ↓  (diulang N kali; BERT-base memakai 12)
Vektor kontekstual untuk setiap token
```

Kita akan membangun setiap bagian satu per satu.

## 2. Token Embedding

Token ID adalah angka indeks yang belum memiliki makna. Embedding mengubah setiap ID menjadi vektor.

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(42)

vocab_size = 100
d_model = 16

embedding = nn.Embedding(vocab_size, d_model, padding_idx=0)

ids = torch.tensor([
    [5, 17, 42, 8],
    [9, 23, 0, 0],      # 0 = [PAD]
])
x = embedding(ids)

print("Shape token IDs :", ids.shape)
print("Shape embedding :", x.shape)
```

Output:

```text
Shape token IDs : torch.Size([2, 4])
Shape embedding : torch.Size([2, 4, 16])
```

`d_model` adalah ukuran vektor setiap token. Pada BERT-base nilainya 768.

## 3. Positional Encoding

Attention tidak mengetahui urutan token. Karena itu, kita **menambahkan** vektor posisi pada embedding:

```text
input = token embedding + vektor posisi
```

### 3.1 Rumus sinusoidal

Transformer asli memakai fungsi sinus dan cosinus:

\[
PE_{(pos, 2i)} = \sin\left(\frac{pos}{10000^{2i/d_{model}}}\right)
\]

\[
PE_{(pos, 2i+1)} = \cos\left(\frac{pos}{10000^{2i/d_{model}}}\right)
\]

Keterangan:

- \(pos\): posisi token, dimulai dari 0.
- \(i\): indeks pasangan dimensi.
- Dimensi genap memakai sinus, dimensi ganjil memakai cosinus.

```python
def positional_encoding(max_len, d_model):
    pos = torch.arange(max_len).unsqueeze(1).float()
    pembagi = torch.exp(torch.arange(0, d_model, 2).float()
                        * (-math.log(10000.0) / d_model))
    pe = torch.zeros(max_len, d_model)
    pe[:, 0::2] = torch.sin(pos * pembagi)
    pe[:, 1::2] = torch.cos(pos * pembagi)
    return pe

pe = positional_encoding(max_len=4, d_model=4)

for i, baris in enumerate(pe):
    print(f"Posisi {i}:", [round(v, 3) for v in baris.tolist()])
```

Output:

```text
Posisi 0: [0.0, 1.0, 0.0, 1.0]
Posisi 1: [0.841, 0.54, 0.01, 1.0]
Posisi 2: [0.909, -0.416, 0.02, 1.0]
Posisi 3: [0.141, -0.99, 0.03, 1.0]
```

Setiap posisi memiliki pola angka yang unik, sehingga model dapat membedakan kata pertama, kedua, dan seterusnya.

### 3.2 Bukti bahwa posisi berpengaruh

Pada kalimat “tim menolong tim”, kata *tim* muncul dua kali. Tanpa posisi, kedua vektornya sama persis.

```python
kalimat = torch.tensor([[7, 12, 7]])        # tim=7, menolong=12
e = embedding(kalimat)
dengan_posisi = e + positional_encoding(3, d_model)

print("Tanpa posisi, vektor sama :", torch.equal(e[0, 0], e[0, 2]))
print("Dengan posisi, vektor sama:", torch.equal(dengan_posisi[0, 0], dengan_posisi[0, 2]))
```

Output:

```text
Tanpa posisi, vektor sama : True
Dengan posisi, vektor sama: False
```

> BERT dan IndoBERT memakai **learned positional embedding**: vektor posisinya dipelajari saat training, bukan dihitung dengan sinus dan cosinus. Tujuannya sama.

## 4. Multi-Head Self-Attention

Bagian ini sudah dibahas pada materi sebelumnya. Berikut implementasi lengkap dengan beberapa head:

```python
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        assert d_model % num_heads == 0, "d_model harus habis dibagi num_heads"
        self.num_heads = num_heads
        self.d_head = d_model // num_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)   # membuat Q, K, V sekaligus
        self.out = nn.Linear(d_model, d_model)

    def forward(self, x, mask=None):
        B, T, C = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)

        # (B, T, C) -> (B, head, T, d_head)
        q, k, v = [t.view(B, T, self.num_heads, self.d_head).transpose(1, 2)
                   for t in (q, k, v)]

        skor = q @ k.transpose(-2, -1) / math.sqrt(self.d_head)
        if mask is not None:
            skor = skor.masked_fill(mask[:, None, None, :] == 0, float("-inf"))
        bobot = F.softmax(skor, dim=-1)

        # gabungkan kembali semua head
        hasil = (bobot @ v).transpose(1, 2).reshape(B, T, C)
        return self.out(hasil), bobot

mask = (ids != 0).long()
mha = MultiHeadAttention(d_model=16, num_heads=4)
hasil, bobot = mha(x, mask)

print("Mask:", mask.tolist())
print("Output shape:", hasil.shape)
print("Bobot shape :", bobot.shape, "-> (batch, head, query, key)")
```

Output:

```text
Mask: [[1, 1, 1, 1], [1, 1, 0, 0]]
Output shape: torch.Size([2, 4, 16])
Bobot shape : torch.Size([2, 4, 4, 4]) -> (batch, head, query, key)
```

## 5. Feed-Forward Network

Setelah attention mencampur informasi **antar-token**, feed-forward network (FFN) mengolah **setiap token secara terpisah** dengan bobot yang sama:

\[
\text{FFN}(x) = W_2 \, \text{aktivasi}(W_1 x + b_1) + b_2
\]

```python
d_ff = 64    # biasanya 4 x d_model

ffn = nn.Sequential(
    nn.Linear(d_model, d_ff),
    nn.GELU(),
    nn.Linear(d_ff, d_model),
)

print("Input :", x.shape)
print("Setelah layer 1:", ffn[0](x).shape)
print("Output:", ffn(x).shape)
```

Output:

```text
Input : torch.Size([2, 4, 16])
Setelah layer 1: torch.Size([2, 4, 64])
Output: torch.Size([2, 4, 16])
```

Vektor diperlebar menjadi 64 dimensi, diberi aktivasi, lalu dikembalikan menjadi 16 dimensi. Transformer asli memakai ReLU; BERT memakai GELU.

## 6. Residual Connection dan Layer Normalization

### 6.1 Residual connection

Residual connection menambahkan input ke output suatu layer:

\[
\text{output} = x + \text{Layer}(x)
\]

Manfaatnya:

- informasi asli tidak hilang;
- gradien memiliki “jalan pintas” sehingga model dalam lebih mudah dilatih.

### 6.2 Layer normalization

Layer normalization menjaga skala angka setiap token agar tetap stabil: rata-ratanya mendekati 0 dan standar deviasinya mendekati 1 (sebelum diskalakan kembali oleh parameter yang dipelajari).

```python
norm = nn.LayerNorm(4)
contoh = torch.tensor([[10.0, 20.0, 30.0, 40.0]])
hasil = norm(contoh)

print("Sebelum:", contoh.tolist())
print("Sesudah:", [round(v, 3) for v in hasil[0].tolist()])
print("Rata-rata sesudah:", round(abs(hasil.mean().item()), 3))
```

Output:

```text
Sebelum: [[10.0, 20.0, 30.0, 40.0]]
Sesudah: [-1.342, -0.447, 0.447, 1.342]
Rata-rata sesudah: 0.0
```

## 7. Menyusun Encoder Block

Sekarang semua komponen digabungkan:

```python
class EncoderBlock(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()
        self.attn = MultiHeadAttention(d_model, num_heads)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model))
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        a, _ = self.attn(x, mask)
        x = self.norm1(x + self.dropout(a))             # Add & Norm
        x = self.norm2(x + self.dropout(self.ffn(x)))   # Add & Norm
        return x

block = EncoderBlock(d_model=16, num_heads=4, d_ff=64)
print("Input :", x.shape)
print("Output:", block(x, mask).shape)
```

Output:

```text
Input : torch.Size([2, 4, 16])
Output: torch.Size([2, 4, 16])
```

Karena bentuk input dan output sama, block ini dapat ditumpuk sebanyak yang dibutuhkan.

> Susunan di atas disebut **post-norm** (normalisasi setelah penjumlahan), seperti Transformer asli dan BERT. Banyak model yang lebih baru memakai **pre-norm** (normalisasi sebelum attention dan FFN).

## 8. Transformer untuk Klasifikasi Teks

Encoder menghasilkan satu vektor untuk setiap token, sedangkan klasifikasi membutuhkan satu vektor untuk satu kalimat. Dua cara umum:

| Cara | Penjelasan |
|---|---|
| Mean pooling | Rata-rata vektor semua token selain padding. |
| Token `[CLS]` | Memakai vektor token khusus di awal kalimat; dipakai BERT. |

Kita gunakan mean pooling:

```python
class TransformerClassifier(nn.Module):
    def __init__(self, vocab_size, d_model=32, num_heads=4, d_ff=64,
                 num_layers=2, max_len=16, num_classes=2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.register_buffer("pe", positional_encoding(max_len, d_model))
        self.blocks = nn.ModuleList(
            EncoderBlock(d_model, num_heads, d_ff) for _ in range(num_layers))
        self.classifier = nn.Linear(d_model, num_classes)

    def forward(self, ids):
        mask = (ids != 0).long()
        x = self.embedding(ids) + self.pe[:ids.shape[1]]
        for block in self.blocks:
            x = block(x, mask)
        m = mask.unsqueeze(-1)
        rata = (x * m).sum(1) / m.sum(1)      # mean pooling tanpa [PAD]
        return self.classifier(rata)

torch.manual_seed(42)
model = TransformerClassifier(vocab_size=100)
print("Logits shape:", model(ids).shape)
print("Jumlah parameter:", f"{sum(p.numel() for p in model.parameters()):,}")
```

Output:

```text
Logits shape: torch.Size([2, 2])
Jumlah parameter: 20,354
```

## 9. Mini Project: Klasifikasi Emergency

Kita bandingkan akurasi pada data training dan data yang belum pernah dilihat. Dataset ini kecil dan dibuat manual untuk latihan.

```python
train = [
    ("tolong rumah kami terendam banjir", 1),
    ("tolong kirim perahu karet segera", 1),
    ("kami butuh evakuasi sekarang", 1),
    ("keluarga kami terjebak di atap", 1),
    ("butuh obat dan air bersih segera", 1),
    ("tolong ada warga tertimbun longsor", 1),
    ("hujan turun sejak pagi hari", 0),
    ("berita banjir pagi ini", 0),
    ("cuaca hari ini cerah", 0),
    ("jalan sudah kering kembali", 0),
    ("pemerintah rapat bahas banjir", 0),
    ("semoga warga selalu sehat", 0),
]
uji = [
    ("tolong kami butuh perahu", 1),
    ("warga terjebak butuh evakuasi", 1),
    ("berita cuaca pagi hari", 0),
    ("hujan sudah reda kembali", 0),
]

vocab = {"[PAD]": 0, "[UNK]": 1}
for teks, _ in train:                 # vocabulary hanya dari data training
    for w in teks.split():
        vocab.setdefault(w, len(vocab))

def encode(teks, max_len=8):
    ids = [vocab.get(w, 1) for w in teks.split()][:max_len]
    return ids + [0] * (max_len - len(ids))

X_train = torch.tensor([encode(t) for t, _ in train])
y_train = torch.tensor([l for _, l in train])
X_uji = torch.tensor([encode(t) for t, _ in uji])
y_uji = torch.tensor([l for _, l in uji])

print("Vocabulary:", len(vocab), "| Train:", X_train.shape, "| Uji:", X_uji.shape)
```

Output:

```text
Vocabulary: 45 | Train: torch.Size([12, 8]) | Uji: torch.Size([4, 8])
```

```python
torch.manual_seed(42)
model = TransformerClassifier(vocab_size=len(vocab))
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

for epoch in range(1, 41):
    model.train()
    optimizer.zero_grad()
    loss = F.cross_entropy(model(X_train), y_train)
    loss.backward()
    optimizer.step()
    if epoch % 10 == 0:
        print(f"Epoch {epoch} | loss {loss.item():.4f}")
```

Output:

```text
Epoch 10 | loss 0.4737
Epoch 20 | loss 0.1821
Epoch 30 | loss 0.0408
Epoch 40 | loss 0.0180
```

```python
label = ["Non-Emergency", "Emergency"]

model.eval()                          # mematikan dropout
with torch.no_grad():
    akurasi_train = (model(X_train).argmax(1) == y_train).float().mean().item()
    prob = F.softmax(model(X_uji), dim=-1)

print(f"Akurasi train: {akurasi_train:.2f}")
print(f"Akurasi uji  : {(prob.argmax(1) == y_uji).float().mean().item():.2f}\n")

for (teks, asli), p in zip(uji, prob):
    print(f"{teks:32s} asli={label[asli]:14s} prediksi={label[p.argmax()]} ({p.max():.2f})")
```

Output:

```text
Akurasi train: 1.00
Akurasi uji  : 1.00

tolong kami butuh perahu         asli=Emergency      prediksi=Emergency (0.99)
warga terjebak butuh evakuasi    asli=Emergency      prediksi=Emergency (0.99)
berita cuaca pagi hari           asli=Non-Emergency  prediksi=Non-Emergency (0.98)
hujan sudah reda kembali         asli=Non-Emergency  prediksi=Non-Emergency (0.98)
```

Empat kalimat uji terlalu sedikit untuk menyimpulkan kualitas model. Kalimat ujinya juga memakai banyak kata yang sama dengan data training. Tujuan mini project ini adalah memahami alur lengkap Transformer.

### Mengapa tidak melatih Transformer dari nol?

Model dari nol hanya mengenal kata pada data training. Kata baru menjadi `[UNK]`:

```python
teks = "mohon pertolongan ombak menerjang desa"
print("Token IDs:", encode(teks))
print("Kata yang dikenal:", [w for w in teks.split() if w in vocab])
```

Output:

```text
Token IDs: [1, 1, 1, 1, 1, 0, 0, 0]
Kata yang dikenal: []
```

Semua kata tidak dikenal, padahal kalimat itu jelas penting. Solusinya adalah memakai model yang sudah dilatih pada teks dalam jumlah sangat besar, yaitu **BERT** dan **IndoBERT**.

## 10. Menggunakan Encoder Bawaan PyTorch

Dalam praktik, Anda tidak perlu menulis semuanya sendiri:

```python
layer = nn.TransformerEncoderLayer(
    d_model=16, nhead=4, dim_feedforward=64,
    activation="gelu", batch_first=True)
encoder = nn.TransformerEncoder(layer, num_layers=2, enable_nested_tensor=False)

out = encoder(x, src_key_padding_mask=(ids == 0))   # True = padding
print("Output shape:", out.shape)
```

Output:

```text
Output shape: torch.Size([2, 4, 16])
```

## 11. Decoder dan Causal Mask

Decoder menghasilkan teks dari kiri ke kanan. Saat memprediksi kata ke-3, ia tidak boleh melihat kata ke-4. Aturan ini diterapkan dengan **causal mask**:

```python
causal_mask = torch.tril(torch.ones(4, 4, dtype=torch.int))
print(causal_mask)
```

Output:

```text
tensor([[1, 0, 0, 0],
        [1, 1, 0, 0],
        [1, 1, 1, 0],
        [1, 1, 1, 1]], dtype=torch.int32)
```

Angka 1 berarti boleh dilihat. Token pertama hanya melihat dirinya sendiri, sedangkan token keempat melihat semua token sebelumnya. Encoder seperti BERT **tidak** memakai causal mask, sehingga setiap token dapat melihat konteks kiri dan kanan.

## 12. Kelebihan dan Keterbatasan

**Kelebihan:**

- Memproses token secara paralel sehingga cocok untuk GPU.
- Menghubungkan kata yang berjauhan secara langsung.
- Dapat dilatih pada data besar lalu disesuaikan untuk banyak tugas.

**Keterbatasan:**

- Biaya attention naik secara kuadrat terhadap panjang teks.
- Memerlukan banyak data jika dilatih dari nol.
- Lebih berat daripada TF-IDF + SVM saat training dan prediksi.
- Tidak selalu lebih unggul daripada baseline pada dataset kecil, sehingga tetap perlu dibandingkan.

## 13. Kesalahan Umum

1. Lupa menambahkan positional encoding.
2. Lupa memanggil `model.eval()` sehingga dropout tetap aktif saat prediksi.
3. Ikut menghitung `[PAD]` pada mean pooling.
4. Membangun vocabulary dari seluruh data, termasuk data uji.
5. Memilih `num_heads` yang tidak dapat membagi habis `d_model`.

## 14. Latihan

### Latihan 1 — Menghitung dimensi

Jika `d_model = 768` dan `num_heads = 12`, berapa dimensi setiap head?

??? success "Kunci jawaban"

    \(768 / 12 = 64\) dimensi.

### Latihan 2 — Mengubah jumlah layer

Ubah `num_layers` menjadi 1, 2, dan 4. Catat jumlah parameter dan loss akhirnya.

### Latihan 3 — Menghapus posisi

Hapus `self.pe` dari `forward`, lalu latih ulang. Apakah hasil pada data kecil ini berubah banyak? Jelaskan alasannya.

??? tip "Petunjuk"

    Pada data ini, kelas dapat ditebak dari keberadaan kata seperti *tolong* tanpa memperhatikan urutannya.

### Latihan 4 — Encoder atau decoder?

Tentukan tipe model yang cocok untuk: (a) klasifikasi tweet, (b) chatbot, (c) penerjemahan bahasa daerah.

??? success "Kunci jawaban"

    (a) Encoder-only, (b) decoder-only, (c) encoder-decoder. Tipe lain mungkin juga dipakai, tetapi ini pilihan yang paling langsung.

## 15. Checklist Penguasaan

- [ ] Saya dapat menggambar alur encoder Transformer.
- [ ] Saya memahami fungsi positional encoding.
- [ ] Saya dapat menjelaskan perbedaan tugas attention dan FFN.
- [ ] Saya memahami residual connection dan layer normalization.
- [ ] Saya dapat membaca kode encoder block.
- [ ] Saya dapat membedakan encoder-only, decoder-only, dan encoder-decoder.
- [ ] Saya memahami mengapa pre-trained model dibutuhkan.

## 16. Ringkasan

- Transformer memproses semua token secara paralel dengan self-attention.
- Positional encoding memberi informasi urutan.
- Satu encoder block terdiri dari multi-head attention, FFN, residual connection, dan layer normalization.
- BERT dan IndoBERT adalah Transformer **encoder-only**.
- Transformer yang dilatih dari nol dengan data kecil hanya mengenal sedikit kata.
- Langkah berikutnya adalah **BERT**, yaitu encoder Transformer yang sudah dilatih lebih dahulu.

## Referensi

- Vaswani, A., dkk. (2017). *Attention Is All You Need*. NeurIPS.
- Dokumentasi PyTorch: `torch.nn.TransformerEncoder`.
