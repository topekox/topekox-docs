# Fine-Tuning BERT

Materi ini menjelaskan **alasan** di balik setiap langkah fine-tuning, mengikuti Ep. 3 seri BERT Research. Kode training lengkap untuk IndoBERT sudah ada pada materi [Fine-Tuning IndoBERT](../disaster-ai-system/04-indobert/15-fine-tuning-IndoBERT.md), sehingga di sini kita fokus pada hal yang sering membingungkan.

Video: [bagian 1](https://www.youtube.com/watch?v=x66kkDnbzi4) dan [bagian 2](https://www.youtube.com/watch?v=Hnvb9b7a_Ps).

## Tujuan Pembelajaran

Setelah mempelajari materi ini, Anda diharapkan mampu:

1. Menjelaskan kelebihan dan keterbatasan fine-tuning BERT.
2. Menghitung jumlah parameter dan ukuran BERT.
3. Menyiapkan token khusus, padding, dan attention mask.
4. Menjelaskan setiap langkah training loop.
5. Memakai Matthews correlation coefficient (MCC).

## Prasyarat

- Materi **Konsep BERT dan WordPiece** serta **Fine-Tuning IndoBERT**.

```bash
pip install numpy scikit-learn
```

## 1. Kapan Fine-Tuning Cocok?

| Kelebihan | Keterbatasan |
|---|---|
| Waktu pengembangan lebih singkat | Model besar; training dan prediksi lebih lambat |
| Membutuhkan lebih sedikit data berlabel | Istilah khusus suatu bidang dapat kurang dikenal |
| Sering mengungguli model yang dirancang khusus | Tidak cocok untuk semua tugas |

BERT cocok untuk klasifikasi, NER, dan mencari jawaban di dalam sebuah bacaan. BERT tidak dirancang untuk menulis teks bebas atau menerjemahkan.

Jika biaya prediksi menjadi masalah, misalnya saat memproses aliran tweet yang besar, pertimbangkan **distillation**: model kecil dilatih meniru model besar.

### 1.1 Seberapa besar BERT?

```python
V, H, L, POS = 30522, 768, 12, 512        # BERT-base uncased (Inggris)

embedding = V*H + POS*H + 2*H + 2*H        # token, posisi, segmen, LayerNorm
attention = 4 * (H*H + H) + 2*H            # Q, K, V, output, LayerNorm
ffn = (H*4*H + 4*H) + (4*H*H + H) + 2*H    # 768 -> 3072 -> 768, LayerNorm
pooler = H*H + H
total = embedding + L * (attention + ffn) + pooler

print(f"Embedding        : {embedding:>12,}")
print(f"Satu encoder     : {attention + ffn:>12,}")
print(f"12 encoder       : {L * (attention + ffn):>12,}")
print(f"Total            : {total:>12,}")
print(f"Ukuran float32   : {total * 4 / 1024**2:.0f} MB")
print(f"Layer klasifikasi: {H*2 + 2:>12,}")
```

Output:

```text
Embedding        :   23,837,184
Satu encoder     :    7,087,872
12 encoder       :   85,054,464
Total            :  109,482,240
Ukuran float32   : 418 MB
Layer klasifikasi:        1,538
```

Layer klasifikasi untuk dua kelas hanya memiliki sekitar 1.500 parameter. Hampir semua “pengetahuan” berasal dari pre-training.

## 2. Alur Klasifikasi

![Token masuk ke dua belas encoder; hanya vektor CLS yang diteruskan ke layer klasifikasi](images/klasifikasi-cls.svg)

Setiap encoder menerima satu vektor per token dan mengeluarkan jumlah vektor yang sama. Untuk klasifikasi, hanya vektor `[CLS]` dari encoder terakhir yang dipakai.

### 2.1 Mengapa hanya `[CLS]`?

Melalui self-attention, `[CLS]` dapat mengambil informasi dari semua token. Karena loss dihitung dari vektor ini, training mendorong model mengumpulkan informasi penting di sana. Merata-ratakan semua vektor token (*mean pooling*) juga merupakan pilihan yang sah, jadi Anda dapat membandingkan keduanya.

## 3. Menyiapkan Input

Ada tiga syarat: token khusus, panjang yang sama, dan attention mask.

```python
import numpy as np

PAD, CLS, SEP = 0, 101, 102                # ID pada BERT-base uncased

def siapkan(ids, max_length):
    ids = [CLS] + ids[:max_length - 2] + [SEP]     # sisakan dua tempat
    mask = [1] * len(ids)
    sisa = max_length - len(ids)
    return ids + [PAD] * sisa, mask + [0] * sisa

for contoh in ([7, 8, 9], [11, 12, 13, 14, 15, 16, 17, 18]):
    ids, mask = siapkan(contoh, max_length=8)
    print("input_ids     :", ids)
    print("attention_mask:", mask)
```

Output:

```text
input_ids     : [101, 7, 8, 9, 102, 0, 0, 0]
attention_mask: [1, 1, 1, 1, 1, 0, 0, 0]
input_ids     : [101, 11, 12, 13, 14, 15, 16, 102]
attention_mask: [1, 1, 1, 1, 1, 1, 1, 1]
```

Pada contoh kedua, teks dipotong **sebelum** `[SEP]` ditambahkan, sehingga `[SEP]` tidak ikut hilang. Tokenizer Hugging Face mengerjakan semua ini lewat `padding=True` dan `truncation=True`. Panjang maksimal BERT adalah 512 token.

### 3.1 Apakah padding memengaruhi hasil?

Video membiarkan pertanyaan ini terbuka. Jawabannya: token `[PAD]` memang ikut dihitung sehingga memperlambat proses, tetapi attention mask membuat token asli **tidak memperhatikannya**. Skor ke `[PAD]` diganti angka yang sangat negatif sebelum softmax:

```python
def softmax(x):
    e = np.exp(x - x.max())
    return e / e.sum()

skor = np.array([2.0, 1.0, 0.5, 1.5, 1.5])      # dua terakhir adalah [PAD]
mask = np.array([1, 1, 1, 0, 0])

print("tanpa mask :", softmax(skor).round(3))
print("dengan mask:", softmax(np.where(mask == 1, skor, -1e9)).round(3))
print("tanpa PAD  :", softmax(skor[:3]).round(3))
```

Output:

```text
tanpa mask : [0.357 0.131 0.08  0.216 0.216]
dengan mask: [0.629 0.231 0.14  0.    0.   ]
tanpa PAD  : [0.629 0.231 0.14 ]
```

Bobot dengan mask sama persis dengan bobot saat `[PAD]` tidak ada. Jika Anda lupa mengirim `attention_mask`, hasilnya seperti baris pertama: `[PAD]` ikut diperhatikan.

!!! tip "Hemat waktu dengan dynamic padding"

    Samakan panjang hanya di dalam satu batch, bukan di seluruh dataset. Batch yang berisi kalimat pendek menjadi jauh lebih cepat.

## 4. Training Loop

```text
untuk setiap epoch:
    model.train()                   # dropout aktif
    untuk setiap batch:
        zero_grad()                 # hapus gradien lama
        loss = model(batch, label)  # forward
        loss.backward()             # hitung gradien
        clip_grad_norm_()           # cegah gradien meledak
        optimizer.step()            # perbarui bobot
        scheduler.step()            # ubah learning rate
    model.eval()                    # dropout mati
    with no_grad(): evaluasi pada validation
```

| Langkah | Penjelasan |
|---|---|
| `model.train()` | Tidak melatih apa pun; hanya mengubah mode dropout. |
| `zero_grad()` | PyTorch menjumlahkan gradien, jadi gradien lama harus dihapus. |
| `backward()` | Hanya **menghitung** gradien. |
| `optimizer.step()` | **Mengubah** bobot memakai gradien. |
| `scheduler.step()` | Menurunkan learning rate secara bertahap. |

### 4.1 Bagaimana optimizer mengubah model?

Tidak ada kode yang mengirim bobot baru ke model. Optimizer dan model menunjuk **objek yang sama** di memori:

```python
bobot = np.array([1.0, 2.0])
model = {"w": bobot}
optimizer = {"parameter": bobot}           # bukan salinan

optimizer["parameter"] -= 0.1 * np.array([1.0, -1.0])
print("Bobot di model:", model["w"])
```

Output:

```text
Bobot di model: [0.9 2.1]
```

### 4.2 Mengapa perlu `torch.no_grad()`?

Ini pertanyaan lain dari video: bukankah `backward()` memang tidak dipanggil saat validation? Betul, gradien tidak dihitung. Namun, selama forward PyTorch tetap **menyimpan hasil antara** untuk berjaga-jaga jika `backward()` dipanggil. `no_grad()` mematikan pencatatan itu sehingga memori lebih hemat dan proses lebih cepat.

`no_grad()` tidak mematikan dropout. Karena itu, `model.eval()` tetap diperlukan.

### 4.3 Learning rate dengan warmup

Pada langkah-langkah awal, learning rate dinaikkan perlahan agar bobot pre-training tidak langsung rusak oleh layer klasifikasi yang masih acak. Setelah itu, nilainya diturunkan.

```python
def learning_rate(langkah, total, warmup, puncak=2e-5):
    if langkah < warmup:
        return puncak * langkah / warmup
    return puncak * (total - langkah) / (total - warmup)

for s in [0, 5, 10, 55, 100]:
    print(f"langkah {s:3d}: {learning_rate(s, total=100, warmup=10):.1e}")
```

Output:

```text
langkah   0: 0.0e+00
langkah   5: 1.0e-05
langkah  10: 2.0e-05
langkah  55: 1.0e-05
langkah 100: 0.0e+00
```

Penulis BERT menyarankan batch 16 atau 32, learning rate 5e-5, 3e-5, atau 2e-5, dan 2–4 epoch.

## 5. Evaluasi dengan MCC

Video memakai dataset **CoLA**, yaitu menilai apakah sebuah kalimat bahasa Inggris benar secara tata bahasa. Sekitar 68% kalimat ujinya benar, sehingga model yang selalu menjawab “benar” memperoleh accuracy 68%. Karena itu, CoLA memakai **Matthews correlation coefficient**:

\[
MCC = \frac{TP \cdot TN - FP \cdot FN}{\sqrt{(TP+FP)(TP+FN)(TN+FP)(TN+FN)}}
\]

Nilai 1 berarti sempurna, 0 setara dengan tebakan tanpa informasi, dan −1 berarti selalu terbalik.

```python
from sklearn.metrics import accuracy_score, matthews_corrcoef

y = np.array([1] * 68 + [0] * 32)
selalu_benar = np.ones(100, dtype=int)
model_a = np.array([1] * 60 + [0] * 8 + [0] * 20 + [1] * 12)

for nama, p in [("Selalu 'benar'", selalu_benar), ("Model A", model_a)]:
    print(f"{nama:15s} accuracy {accuracy_score(y, p):.2f} | MCC {matthews_corrcoef(y, p):.3f}")
```

Output:

```text
Selalu 'benar'  accuracy 0.68 | MCC 0.000
Model A         accuracy 0.80 | MCC 0.527
```

Video memperoleh MCC sekitar 0,53 dengan BERT-base, dan skornya berubah-ubah antarpercobaan. Untuk penelitian, jalankan beberapa seed seperti pada materi [Eksperimen Penelitian](../disaster-ai-system/04-indobert/16-eksperimen-penelitian.md).

## 6. Catatan Versi

Video dibuat sekitar akhir 2019. Beberapa kodenya sudah berubah:

| Di video | Sekarang |
|---|---|
| `AdamW` dari Transformers | `torch.optim.AdamW` |
| Padding memakai helper Keras | `tokenizer(..., padding=True)` |
| Output model berupa tuple | Objek dengan atribut `.loss` dan `.logits` |

## 7. Kesalahan Umum

1. Lupa mengirim `attention_mask`.
2. Lupa memanggil `model.eval()` saat evaluasi.
3. Memakai learning rate terlalu besar, misalnya 1e-3.
4. Menganggap `model.train()` menjalankan training.
5. Menyimpulkan model lebih baik dari satu kali percobaan.

## 8. Latihan

### Latihan 1 — Menghitung parameter

Ubah `H` menjadi 1024 dan `L` menjadi 24 untuk BERT-large. Berapa totalnya?

??? success "Kunci jawaban"

    Sekitar 335 juta parameter.

### Latihan 2 — Truncation

Teks memiliki 130 token dan `max_length` 128. Berapa token teks yang hilang?

??? success "Kunci jawaban"

    Empat. Dua tempat dipakai `[CLS]` dan `[SEP]`, sehingga hanya 126 token teks yang muat.

### Latihan 3 — MCC pada tweet darurat

Hitung MCC untuk prediksi pada materi Eksperimen Penelitian. Apakah urutan modelnya sama dengan macro-F1?

## 9. Checklist Penguasaan

- [ ] Saya tahu kapan BERT cocok dan tidak cocok.
- [ ] Saya dapat menjelaskan peran `[CLS]`.
- [ ] Saya memahami pengaruh attention mask terhadap padding.
- [ ] Saya dapat menjelaskan setiap langkah training loop.
- [ ] Saya dapat membedakan `eval()` dan `no_grad()`.
- [ ] Saya dapat menjelaskan kelebihan MCC.

## 10. Ringkasan

- BERT-base memiliki sekitar 109 juta parameter, dan layer klasifikasinya sangat kecil.
- `[CLS]` mengumpulkan informasi seluruh kalimat untuk klasifikasi.
- Attention mask membuat padding tidak memengaruhi token asli.
- MCC lebih jujur daripada accuracy saat kelas tidak seimbang.
- Langkah berikutnya adalah **Di Dalam Encoder BERT**.

## Referensi

- McCormick, C. *BERT Research* (seri video), Ep. 3. YouTube, kanal InnerWorkingsAI.
- Devlin, J., dkk. (2019). *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding*. NAACL.
- Warstadt, A., Singh, A., & Bowman, S. R. (2019). *Neural Network Acceptability Judgments*. TACL.
- Sanh, V., dkk. (2019). *DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter*. arXiv:1910.01108.
