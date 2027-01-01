# Di Dalam Encoder BERT

Materi ini menelusuri apa yang terjadi pada sebuah kata saat melewati satu encoder BERT, lengkap dengan ukuran matriksnya. Alurnya mengikuti Ep. 4–7 seri BERT Research, yang membahas artikel *The Illustrated Transformer* karya Jay Alammar.

Video: [Ep. 4](https://www.youtube.com/watch?v=C4jmYHLLG3A), [Ep. 5](https://www.youtube.com/watch?v=a1Hc9soLxts), [Ep. 6](https://www.youtube.com/watch?v=0U1irnILcN0), [Ep. 7](https://www.youtube.com/watch?v=YIEe7d7YqaU).

## Tujuan Pembelajaran

Setelah mempelajari materi ini, Anda diharapkan mampu:

1. Membedakan Transformer asli dan BERT.
2. Menjelaskan query, key, dan value sebagai proyeksi.
3. Menghitung self-attention dari vektor sampai bentuk matriks.
4. Menelusuri ukuran matriks pada multi-head attention.
5. Menjelaskan peran feed-forward network dan informasi posisi.

## Prasyarat

- Materi **Attention Mechanism** dan **Transformer**.

```bash
pip install numpy
```

## 1. Dari Transformer ke BERT

Transformer asli dirancang untuk menerjemahkan: encoder membaca kalimat sumber, decoder menulis hasilnya. BERT hanya mengambil **encoder**, lalu menambah jumlah lapisannya.

| Aspek | Transformer asli | BERT-base |
|---|---|---|
| Bagian | Encoder dan decoder | Encoder saja |
| Jumlah encoder | 6 | 12 |
| Dimensi vektor | 512 | 768 |
| Attention head | 8 × 64 | 12 × 64 |
| Dimensi FFN | 2048 | 3072 |
| Informasi posisi | Rumus sinus dan cosinus | Dipelajari saat training |

Semua encoder memiliki struktur yang sama, tetapi bobotnya berbeda.

## 2. Perjalanan Satu Kata

![Satu encoder BERT: self-attention melihat semua kata, sedangkan feed-forward memproses satu kata, beserta ukuran vektornya](images/encoder-bert.svg)

- **Self-attention**: saat memproses satu kata, encoder boleh melihat semua kata lain.
- **Feed-forward network**: memproses setiap kata secara terpisah dengan bobot yang sama.

Pada RNN, kata ketiga harus menunggu hasil kata kedua. Di sini semua kata dihitung bersamaan, sehingga GPU dapat dimanfaatkan dengan baik.

## 3. Self-Attention Langkah demi Langkah

![Enam langkah self-attention: proyeksi, skor, pembagian, softmax, pengalian value, dan penjumlahan](images/self-attention.svg)

### 3.1 Proyeksi

Query, key, dan value berasal dari embedding yang sama, tetapi dikalikan tiga matriks berbeda. Operasi ini disebut **proyeksi**: vektor dipindahkan ke “ruang” lain dengan makna lain.

Analoginya, daftar barang yang diminta sebuah posko dapat diproyeksikan menjadi vektor “jenis kebutuhan”. Dua posko dengan daftar berbeda dapat ternyata memiliki kebutuhan serupa:

```python
import numpy as np

barang = ["beras", "air", "obat", "perban", "tenda", "selimut"]
#                     pangan medis hunian
proyeksi = np.array([[1.0,   0.0,  0.0],
                     [0.9,   0.1,  0.0],
                     [0.0,   1.0,  0.0],
                     [0.0,   1.0,  0.0],
                     [0.0,   0.0,  1.0],
                     [0.0,   0.0,  1.0]])

posko_a = np.array([0, 0, 1, 0, 0, 0])       # obat
posko_b = np.array([0, 0, 0, 1, 0, 0])       # perban
print("Kemiripan daftar barang:", posko_a @ posko_b)
print("Kemiripan kebutuhan    :", (posko_a @ proyeksi) @ (posko_b @ proyeksi))
```

Output:

```text
Kemiripan daftar barang: 0
Kemiripan kebutuhan    : 1.0
```

Pada contoh ini matriksnya dibuat manual. Pada BERT, isi matriks dipelajari saat training.

### 3.2 Menghitung skor sampai hasil

Kita hitung self-attention untuk dua kata, mulai dari satu kata:

```python
def softmax(x):
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)

rng = np.random.default_rng(1)
d_model, d_k = 8, 4
X = rng.normal(size=(2, d_model))                 # "air", "naik"
W_q, W_k, W_v = (rng.normal(size=(d_model, d_k)) for _ in range(3))

# Cara vektor: hanya untuk kata pertama
q1 = X[0] @ W_q
skor = np.array([q1 @ (X[j] @ W_k) for j in range(2)]) / np.sqrt(d_k)
bobot = softmax(skor)
z1 = sum(bobot[j] * (X[j] @ W_v) for j in range(2))

# Cara matriks: semua kata sekaligus
Q, K, V = X @ W_q, X @ W_k, X @ W_v
B = softmax(Q @ K.T / np.sqrt(d_k))
Z = B @ V

print("Bobot kata 1:", bobot.round(3), "| jumlah:", bobot.sum().round(3))
print("Shape Q, skor, Z:", Q.shape, B.shape, Z.shape)
print("Hasil sama:", np.allclose(z1, Z[0]))
```

Output:

```text
Bobot kata 1: [0.801 0.199] | jumlah: 1.0
Shape Q, skor, Z: (2, 4) (2, 2) (2, 4)
Hasil sama: True
```

Kedua cara memberi hasil yang sama. Bentuk matriks dipakai karena lebih cepat:

\[
Z = \text{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)V
\]

### 3.3 Kapan skor menjadi tinggi?

Dot product dapat ditulis sebagai \(|q|\,|k|\cos\theta\). Skornya tinggi jika arah query dan key mirip, atau jika panjang vektornya besar.

Apakah sebuah kata selalu paling memperhatikan dirinya sendiri? Ep. 5 dan 6 mempertanyakan anggapan ini. Kita uji dengan 1.000 pasangan matriks acak pada kalimat dua kata:

```python
menang = 0
for _ in range(1000):
    x = rng.normal(size=(2, d_model))
    wq, wk = rng.normal(size=(2, d_model, d_k))
    s = (x @ wq) @ (x @ wk).T
    menang += s[0, 0] > s[0, 1]
print(f"Skor terhadap diri sendiri tertinggi: {menang / 1000:.0%}")
```

Output:

```text
Skor terhadap diri sendiri tertinggi: 50%
```

Hasilnya sekitar separuh, sama seperti menebak. Query dan key berasal dari matriks yang **berbeda**, sehingga tidak ada jaminan skor terhadap diri sendiri paling tinggi. Pola pada model terlatih ditentukan oleh training.

## 4. Multi-Head Attention

Satu head menghasilkan satu pola perhatian. BERT-base memakai 12 head dengan bobot berbeda, sehingga setiap head dapat menangkap hubungan yang berbeda.

![Dua belas head masing-masing menghasilkan vektor 64, lalu digabung menjadi 768 dan dikalikan matriks output](images/multi-head.svg)

Ukuran 64 dipilih agar 12 × 64 kembali menjadi 768. Di kode Hugging Face, semua head disimpan dalam satu matriks 768 × 768. Kita buktikan bahwa keduanya sama:

```python
T, H, n_head = 5, 768, 12
d = H // n_head
rng = np.random.default_rng(0)
X = rng.normal(size=(T, H))
W = rng.normal(size=(H, H))                          # satu matriks besar

besar = (X @ W).reshape(T, n_head, d)
kecil = np.stack([X @ W[:, h*d:(h+1)*d] for h in range(n_head)], axis=1)

print("Dimensi per head:", d)
print("Shape per head  :", besar[:, 0].shape)
print("Hasil sama      :", np.allclose(besar, kecil))
print("Setelah digabung:", besar.reshape(T, -1).shape)
```

Output:

```text
Dimensi per head: 64
Shape per head  : (5, 64)
Hasil sama      : True
Setelah digabung: (5, 768)
```

Karena ukurannya dibagi, 12 head kecil membutuhkan jumlah perhitungan yang hampir sama dengan satu head besar.

Setelah digabung, hasilnya dikalikan matriks output \(W^O\). Ukurannya memang sudah 768, tetapi matriks ini memungkinkan model **mencampur** informasi antar-head.

## 5. Feed-Forward Network

Hasil attention masuk ke dua layer dense: 768 → 3072 → 768, dengan fungsi aktivasi GELU di tengahnya.

```python
H = 768
attention = 4 * (H * H + H)                       # Q, K, V, dan output
ffn = (H * 4*H + 4*H) + (4*H * H + H)
print(f"Attention: {attention:,} parameter")
print(f"FFN      : {ffn:,} parameter")
print(f"Bagian FFN: {ffn / (attention + ffn):.0%}")
```

Output:

```text
Attention: 2,362,368 parameter
FFN      : 4,722,432 parameter
Bagian FFN: 67%
```

Dua pertiga parameter encoder berada di FFN. Attention **mengumpulkan** informasi dari kata lain, sedangkan FFN **mengolah** informasi itu per kata. Aktivasi GELU juga menambah kemampuan non-linear; tanpa aktivasi, dua layer dense setara dengan satu layer saja.

### 5.1 Residual connection dan layer normalization

Attention dan FFN masing-masing dibungkus dua komponen ini. Pada BERT, urutannya adalah:

\[
x \leftarrow \text{LayerNorm}(x + \text{Attention}(x)), \qquad
x \leftarrow \text{LayerNorm}(x + \text{FFN}(x))
\]

**Residual** menambahkan input ke hasil, sehingga informasi asli tidak hilang. **LayerNorm** menjaga skala angka setiap token. Video melewatkan bagian ini, padahal perannya besar pada model 12 lapis. Kita bandingkan dengan lapisan sederhana berbobot kecil:

```python
def layer_norm(x):
    return (x - x.mean(-1, keepdims=True)) / (x.std(-1, keepdims=True) + 1e-12)

rng = np.random.default_rng(0)
awal = rng.normal(size=(1, 64))
polos, lengkap = awal.copy(), layer_norm(awal)
for _ in range(12):
    W = rng.normal(scale=0.05, size=(64, 64))
    polos = np.tanh(polos @ W)
    lengkap = layer_norm(lengkap + np.tanh(lengkap @ W))

kemiripan = np.corrcoef(awal[0], lengkap[0])[0, 1]
print(f"Skala awal              : {awal.std():.3f}")
print(f"Tanpa residual+LayerNorm: {polos.std():.6f}")
print(f"Dengan keduanya         : {lengkap.std():.3f}")
print(f"Korelasi dengan input   : {kemiripan:.2f}")
```

Output:

```text
Skala awal              : 0.912
Tanpa residual+LayerNorm: 0.000009
Dengan keduanya         : 1.000
Korelasi dengan input   : 0.49
```

Tanpa keduanya, sinyal hampir lenyap setelah 12 lapis. Dengan keduanya, skala tetap 1 dan jejak input masih ada. Penjelasan dasarnya ada pada materi [Transformer, Bagian 6](../disaster-ai-system/03-transformer/12-transformer.md).

## 6. Informasi Posisi

Self-attention sendiri tidak mengetahui urutan. Jika kata diacak, hasil setiap kata tetap sama:

```python
def attention(X):
    return softmax((X @ W_q) @ (X @ W_k).T / np.sqrt(d_k)) @ (X @ W_v)

rng = np.random.default_rng(3)
kalimat = rng.normal(size=(4, d_model))            # empat kata
acak = [2, 0, 3, 1]
posisi = rng.normal(size=(4, d_model))             # satu vektor untuk setiap posisi

tanpa = np.allclose(attention(kalimat)[acak], attention(kalimat[acak]))
dengan = np.allclose(attention(kalimat + posisi)[acak],
                     attention(kalimat[acak] + posisi))
print("Tanpa posisi, hasil tetap sama :", tanpa)
print("Dengan posisi, hasil tetap sama:", dengan)
```

Output:

```text
Tanpa posisi, hasil tetap sama : True
Dengan posisi, hasil tetap sama: False
```

Solusinya adalah menambahkan vektor posisi ke embedding, cukup sekali sebelum encoder pertama.

!!! warning "Koreksi dari video"

    Ep. 7 menjelaskan vektor posisi sebagai rumus sinus dan cosinus yang tetap. Itu berlaku untuk **Transformer asli**. Pada BERT, vektor posisi **dipelajari** saat training, seperti dikoreksi pembuatnya sendiri di Ep. 8. Karena tabelnya hanya berisi 512 posisi, BERT tidak dapat menerima lebih dari 512 token.

## 7. Kesalahan Umum

1. Menganggap query, key, dan value adalah tiga input yang berbeda.
2. Menerapkan softmax pada kolom, bukan baris.
3. Mengira setiap head memakai dimensi 768.
4. Menganggap FFN mencampur informasi antarkata.
5. Menganggap BERT memakai positional encoding sinusoidal.

## 8. Latihan

### Latihan 1 — Menghitung softmax

Skor setelah dibagi adalah 14 dan 12. Berapa bobot kata pertama?

??? success "Kunci jawaban"

    \(e^{14}/(e^{14}+e^{12}) = 1/(1+e^{-2}) \approx 0{,}88\).

### Latihan 2 — Ukuran matriks

Kalimat berisi 10 token. Berapa ukuran matriks bobot attention untuk satu head, dan berapa jumlahnya di seluruh BERT-base?

??? success "Kunci jawaban"

    Ukurannya 10 × 10. Jumlahnya 12 encoder × 12 head = 144 matriks.

### Latihan 3 — Head lebih lebar

Jika setiap head berukuran 128 dengan 12 head, berapa ukuran \(W^O\) agar hasilnya kembali 768?

??? success "Kunci jawaban"

    1536 × 768.

## 9. Checklist Penguasaan

- [ ] Saya dapat menjelaskan perbedaan Transformer asli dan BERT.
- [ ] Saya dapat menjelaskan proyeksi dengan kata sendiri.
- [ ] Saya dapat menghitung self-attention dengan NumPy.
- [ ] Saya dapat menelusuri ukuran 768 → 12 × 64 → 768.
- [ ] Saya memahami pembagian tugas attention dan FFN.
- [ ] Saya dapat menjelaskan peran residual dan LayerNorm.
- [ ] Saya tahu bahwa posisi pada BERT dipelajari.

## 10. Ringkasan

- BERT adalah tumpukan encoder Transformer tanpa decoder.
- Query, key, dan value adalah tiga proyeksi dari vektor yang sama.
- Dua belas head melihat kalimat dengan cara berbeda, lalu digabung.
- FFN memuat dua pertiga parameter setiap encoder.
- Vektor posisi diperlukan karena attention tidak mengetahui urutan.
- Langkah berikutnya adalah **Pre-training: MLM dan NSP**.

## Referensi

- McCormick, C. *BERT Research* (seri video), Ep. 4–7. YouTube, kanal InnerWorkingsAI.
- Alammar, J. (2018). *The Illustrated Transformer*. jalammar.github.io.
- Vaswani, A., dkk. (2017). *Attention Is All You Need*. NeurIPS.
- Rush, A. (2018). *The Annotated Transformer*. Harvard NLP.
