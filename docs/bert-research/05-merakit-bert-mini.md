# Merakit BERT Mini

Materi 01–04 membahas komponen BERT satu per satu. Sekarang kita merakit semuanya menjadi model utuh dengan NumPy. Tujuannya bukan kecepatan, melainkan memastikan tidak ada lagi bagian yang terasa misterius.

Materi ini merupakan pelengkap dan tidak berasal dari satu episode video tertentu.

## Tujuan Pembelajaran

Setelah mempelajari materi ini, Anda diharapkan mampu:

1. Menyusun daftar bobot BERT beserta ukurannya.
2. Menghitung jumlah parameter dari konfigurasi.
3. Menjalankan forward pass BERT dari ID token sampai prediksi.
4. Menguji apakah implementasi berperilaku benar.

## Prasyarat

- Materi **Di Dalam Encoder BERT** dan **Pre-training: MLM dan NSP**.

```bash
pip install numpy
```

## 1. Alur Lengkap

```text
input_ids, token_type_ids
   ↓  token + segmen + posisi → LayerNorm
embedding (T, H)
   ↓  ulangi L kali:
   │     self-attention multi-head → residual → LayerNorm
   │     FFN (GELU)                → residual → LayerNorm
hidden state (T, H)
   ├── [CLS] → pooler (tanh) → klasifikasi
   └── token → kepala MLM    → skor setiap kata di vocabulary
```

`T` adalah jumlah token, `H` dimensi vektor, dan `L` jumlah encoder.

## 2. Daftar Bobot

Seluruh BERT hanyalah kumpulan matriks. Kita tulis ukurannya lebih dahulu:

```python
import numpy as np

def ukuran_bobot(V, H, L, ffn, posisi=512):
    u = {"emb.token": (V, H), "emb.posisi": (posisi, H), "emb.segmen": (2, H),
         "emb.ln.skala": (H,), "emb.ln.geser": (H,)}
    for i in range(L):
        p = f"enc{i}."
        for n in ["q", "k", "v", "o"]:
            u[p + n + ".w"], u[p + n + ".b"] = (H, H), (H,)
        u[p + "naik.w"], u[p + "naik.b"] = (H, ffn), (ffn,)
        u[p + "turun.w"], u[p + "turun.b"] = (ffn, H), (H,)
        for ln in ["ln1", "ln2"]:
            u[p + ln + ".skala"], u[p + ln + ".geser"] = (H,), (H,)
    u["pooler.w"], u["pooler.b"] = (H, H), (H,)
    return u

def jumlah(u):
    return sum(int(np.prod(s)) for s in u.values())

base = ukuran_bobot(V=30522, H=768, L=12, ffn=3072)
large = ukuran_bobot(V=30522, H=1024, L=24, ffn=4096)
mini = ukuran_bobot(V=12, H=16, L=2, ffn=64, posisi=32)
print(f"BERT-base : {jumlah(base):>11,} parameter, {len(base)} tensor")
print(f"BERT-large: {jumlah(large):>11,} parameter")
print(f"BERT mini : {jumlah(mini):>11,} parameter")
```

Output:

```text
BERT-base : 109,482,240 parameter, 199 tensor
BERT-large: 335,141,888 parameter
BERT mini :       7,600 parameter
```

Jumlah untuk BERT-base sama dengan hitungan pada materi **Fine-Tuning BERT**. Video menyebut 201 tensor karena model klasifikasinya memiliki tambahan satu bobot dan satu bias.

## 3. Forward Pass

Kita isi bobot mini dengan angka acak, lalu menulis setiap tahapnya:

```python
rng = np.random.default_rng(0)
B = {n: np.ones(s) if n.endswith("skala") else
        np.zeros(s) if n.endswith((".b", "geser")) else
        rng.normal(scale=0.3, size=s) for n, s in mini.items()}

def softmax(x):
    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)

def gelu(x):                                     # versi pendekatan
    return 0.5 * x * (1 + np.tanh(np.sqrt(2/np.pi) * (x + 0.044715 * x**3)))

def ln(x, p):
    x = (x - x.mean(-1, keepdims=True)) / np.sqrt(x.var(-1, keepdims=True) + 1e-12)
    return x * B[p + ".skala"] + B[p + ".geser"]

def dense(x, p):
    return x @ B[p + ".w"] + B[p + ".b"]

def attention(x, mask, p, n_head):
    T, H = x.shape
    pisah = lambda m: m.reshape(T, n_head, H // n_head).transpose(1, 0, 2)
    q, k, v = (pisah(dense(x, p + n)) for n in "qkv")          # (head, T, d)
    skor = q @ k.transpose(0, 2, 1) / np.sqrt(H // n_head)
    bobot = softmax(np.where(mask[None, None, :] == 1, skor, -1e9))
    return dense((bobot @ v).transpose(1, 0, 2).reshape(T, H), p + "o"), bobot

def bert(ids, segmen, mask, L=2, n_head=4):
    ids, segmen, mask = map(np.array, (ids, segmen, mask))
    x = B["emb.token"][ids] + B["emb.segmen"][segmen] + B["emb.posisi"][:len(ids)]
    x, semua_bobot = ln(x, "emb.ln"), []
    for i in range(L):
        p = f"enc{i}."
        a, bobot = attention(x, mask, p, n_head)
        x = ln(x + a, p + "ln1")
        x = ln(x + dense(gelu(dense(x, p + "naik")), p + "turun"), p + "ln2")
        semua_bobot.append(bobot)
    return x, np.tanh(dense(x[0], "pooler")), semua_bobot
```

Jalankan pada kalimat pendek dengan dua padding:

```python
VOCAB = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]",
         "air", "naik", "tolong", "warga", "butuh", "perahu", "cerah"]
token = ["[CLS]", "warga", "butuh", "[MASK]", "[SEP]", "[PAD]", "[PAD]"]
ids = [VOCAB.index(t) for t in token]
mask = [int(t != "[PAD]") for t in token]

h, pooled, bobot = bert(ids, [0] * 7, mask)
print("Hidden state  :", h.shape)
print("Pooler [CLS]  :", pooled.shape)
print("Bobot attention per encoder (head, T, T):", bobot[0].shape)
```

Output:

```text
Hidden state  : (7, 16)
Pooler [CLS]  : (16,)
Bobot attention per encoder (head, T, T): (4, 7, 7)
```

## 4. Menguji Implementasi

Hasil dari bobot acak tidak bermakna, tetapi **perilakunya** dapat diuji:

```python
# 1. Setiap baris bobot attention berjumlah 1
print("Jumlah bobot = 1       :", np.allclose(bobot[0].sum(-1), 1))

# 2. Isi padding tidak boleh memengaruhi token asli
lain = ids[:5] + [VOCAB.index("cerah")] * 2
h2, _, _ = bert(lain, [0] * 7, mask)
print("Padding diabaikan      :", np.allclose(h[:5], h2[:5]))

# 3. Tanpa mask, padding ikut memengaruhi hasil
h3, _, _ = bert(ids, [0] * 7, [1] * 7)
print("Tanpa mask tetap sama  :", np.allclose(h[:5], h3[:5]))

# 4. Kata yang sama memperoleh vektor berbeda pada konteks berbeda
a, _, _ = bert([2, 5, 6, 3], [0] * 4, [1] * 4)      # air naik
b, _, _ = bert([2, 5, 11, 3], [0] * 4, [1] * 4)     # air cerah
print("Vektor 'air' tetap sama:", np.allclose(a[1], b[1]))
```

Output:

```text
Jumlah bobot = 1       : True
Padding diabaikan      : True
Tanpa mask tetap sama  : False
Vektor 'air' tetap sama: False
```

Uji keempat memperlihatkan sumber **contextual embedding**: vektor *air* berubah karena attention mencampurkan informasi dari kata di sebelahnya.

## 5. Kepala untuk Setiap Tugas

Encoder-nya sama; yang berganti hanya lapisan terakhir.

```python
def kepala_mlm(h):
    # Versi ringkas: bobot keluaran memakai tabel embedding yang sama
    return softmax(h @ B["emb.token"].T)

def kepala_klasifikasi(pooled, W):
    return softmax(pooled @ W)

p_mlm = kepala_mlm(h[3:4])[0]
p_kelas = kepala_klasifikasi(pooled, rng.normal(size=(16, 2)))
print("Skor MLM untuk [MASK]:", p_mlm.shape, "| jumlah:", round(float(p_mlm.sum()), 3))
print("Probabilitas kelas   :", p_kelas.shape, "| jumlah:", round(float(p_kelas.sum()), 3))
```

Output:

```text
Skor MLM untuk [MASK]: (12,) | jumlah: 1.0
Probabilitas kelas   : (2,) | jumlah: 1.0
```

BERT memakai ulang tabel embedding sebagai bobot keluaran MLM. Teknik ini disebut **weight tying** dan menghemat sekitar 23 juta parameter. Kepala MLM asli memiliki satu layer dense, GELU, dan LayerNorm sebelum bagian ini.

## 6. Dari Mini ke Sungguhan

| Aspek | BERT mini ini | BERT-base |
|---|---|---|
| Bobot | Acak | Hasil pre-training |
| Dropout | Tidak ada | 0,1 saat training |
| Training | Tidak ada | Backpropagation |
| Batch | Satu kalimat | Banyak kalimat |
| Perangkat | CPU | GPU |

Struktur perhitungannya sama. Yang membuat BERT “pintar” adalah isi bobotnya, bukan rumus yang berbeda. Untuk pekerjaan nyata, gunakan Hugging Face Transformers.

## 7. Kesalahan Umum

1. Menggabungkan head tanpa `transpose` sehingga urutan token tertukar.
2. Menerapkan mask setelah softmax.
3. Lupa membagi dengan akar dimensi **per head**, bukan dimensi penuh.
4. Menganggap keluaran model berbobot acak sebagai prediksi.

## 8. Latihan

### Latihan 1 — Mengubah konfigurasi

Hitung parameter model dengan `L=6` dan ukuran lain sama seperti BERT-base.

??? success "Kunci jawaban"

    66.955.008 parameter.

### Latihan 2 — Causal mask

Ubah `attention()` agar setiap token hanya melihat token sebelumnya, seperti GPT.

??? tip "Petunjuk"

    Gabungkan mask padding dengan `np.tril(np.ones((T, T)))`.

### Latihan 3 — Menghapus posisi

Hapus `emb.posisi`, lalu tukar dua kata. Apakah vektor `[CLS]` berubah? Jelaskan.

??? success "Kunci jawaban"

    Tidak. Tanpa posisi, `[CLS]` menerima kumpulan kata yang sama meskipun urutannya berbeda.

## 9. Checklist Penguasaan

- [ ] Saya dapat menyebutkan semua bobot dalam satu encoder.
- [ ] Saya dapat menghitung parameter dari konfigurasi.
- [ ] Saya dapat mengikuti ukuran data dari ID sampai keluaran.
- [ ] Saya dapat menguji pengaruh attention mask.
- [ ] Saya memahami weight tying.

## 10. Ringkasan

- BERT adalah embedding, tumpukan encoder, dan kepala sesuai tugas.
- Jumlah parameternya dapat dihitung langsung dari konfigurasi.
- Implementasi dapat diuji melalui perilakunya, bahkan dengan bobot acak.
- Langkah berikutnya adalah **Memakai Keluaran BERT**.

## Referensi

- Devlin, J., dkk. (2019). *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding*. NAACL.
- Hendrycks, D., & Gimpel, K. (2016). *Gaussian Error Linear Units (GELUs)*. arXiv:1606.08415.
- Press, O., & Wolf, L. (2017). *Using the Output Embedding to Improve Language Models*. EACL.
