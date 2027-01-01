# Memakai Keluaran BERT

Klasifikasi hanya satu dari banyak kegunaan BERT. Materi ini menjelaskan cara memilih dan mengolah keluarannya untuk klasifikasi, NER, tanya jawab, dan pencarian kalimat yang mirip.

Vektor pada contoh kode adalah **angka simulasi** agar dapat dijalankan tanpa mengunduh model. Dengan model asli, ganti dengan `last_hidden_state`.

## Tujuan Pembelajaran

Setelah mempelajari materi ini, Anda diharapkan mampu:

1. Memilih keluaran BERT sesuai tugas.
2. Menyelaraskan label kata dengan subword untuk NER.
3. Mengambil jawaban dari skor awal dan akhir.
4. Membuat vektor kalimat dengan mean pooling yang benar.

## Prasyarat

- Materi **Konsep BERT dan WordPiece** serta **Di Dalam Encoder BERT**.

```bash
pip install numpy
```

## 1. Satu Encoder, Banyak Tugas

![Keluaran BERT dipakai untuk klasifikasi, NER, tanya jawab, dan kemiripan kalimat](images/keluaran-bert.svg)

| Tugas | Keluaran yang dipakai | Kelas di Hugging Face |
|---|---|---|
| Klasifikasi | Vektor `[CLS]` | `AutoModelForSequenceClassification` |
| NER | Vektor setiap token | `AutoModelForTokenClassification` |
| Tanya jawab ekstraktif | Skor awal dan akhir setiap token | `AutoModelForQuestionAnswering` |
| Tebak kata | Vektor token `[MASK]` | `AutoModelForMaskedLM` |
| Kemiripan kalimat | Rata-rata vektor token | `AutoModel` |

## 2. NER: Menyelaraskan Label dan Subword

Label NER dibuat per **kata**, sedangkan BERT bekerja per **subword**. Cara yang umum: label diberikan ke subword pertama, sedangkan sisanya diisi `-100` agar tidak dihitung dalam loss.

```python
def selaraskan(kata, label, pecah):
    token, hasil = ["[CLS]"], [-100]
    for k, l in zip(kata, label):
        potongan = pecah.get(k, [k])
        token += potongan
        hasil += [l] + [-100] * (len(potongan) - 1)
    return token + ["[SEP]"], hasil + [-100]

kata = ["longsor", "di", "desa", "sukamaju"]
label = ["O", "O", "B-LOC", "I-LOC"]
pecah = {"sukamaju": ["suka", "##maju"]}        # pemecahan contoh

for t, l in zip(*selaraskan(kata, label, pecah)):
    print(f"{t:9s} {l}")
```

Output:

```text
[CLS]     -100
longsor   O
di        O
desa      B-LOC
suka      I-LOC
##maju    -100
[SEP]     -100
```

Pada tokenizer Hugging Face, gunakan `is_split_into_words=True` dan `word_ids()` untuk mengetahui asal setiap subword. Saat training, ubah nama label menjadi angka.

## 3. Tanya Jawab Ekstraktif

BERT tidak mengarang jawaban. Ia menunjuk **potongan** dari bacaan yang diberikan. Model menghasilkan dua skor untuk setiap token: seberapa cocok sebagai awal dan sebagai akhir jawaban.

```python
import numpy as np

token = ["posko", "utama", "berada", "di", "balai", "desa", "sejak", "senin"]
awal = np.array([0.5, 0.1, 0.2, 1.0, 4.0, 1.5, 0.3, 2.0])
akhir = np.array([0.2, 0.6, 0.1, 0.3, 1.2, 3.8, 4.1, 2.5])

def cari_jawaban(awal, akhir, maks_panjang=2):
    terbaik = (-np.inf, 0, 0)
    for i in range(len(awal)):
        for j in range(i, min(i + maks_panjang, len(akhir))):   # akhir >= awal
            terbaik = max(terbaik, (awal[i] + akhir[j], i, j))
    return terbaik

print("Argmax terpisah:", " ".join(token[awal.argmax():akhir.argmax() + 1]))
skor, i, j = cari_jawaban(awal, akhir)
print("Dengan batas   :", " ".join(token[i:j + 1]), f"(skor {skor:.1f})")
```

Output:

```text
Argmax terpisah: balai desa sejak
Dengan batas   : balai desa (skor 7.8)
```

Pasangan awal dan akhir harus diperiksa bersama. Tanpa aturan, posisi akhir dapat terlalu jauh, bahkan berada sebelum posisi awal. Batas dua token hanya untuk contoh ini; pada praktiknya sering dipakai sekitar 30.

## 4. Vektor Kalimat

### 4.1 Mean pooling harus memakai mask

```python
rng = np.random.default_rng(0)
h = rng.normal(size=(6, 4))                    # 4 token asli + 2 [PAD]
mask = np.array([1, 1, 1, 1, 0, 0])

def mean_pool(h, mask):
    return (h * mask[:, None]).sum(0) / mask.sum()

benar = mean_pool(h, mask)
print("Sama dengan rata-rata token asli:", np.allclose(benar, h[:4].mean(0)))
print("Sama dengan rata-rata biasa     :", np.allclose(benar, h.mean(0)))
```

Output:

```text
Sama dengan rata-rata token asli: True
Sama dengan rata-rata biasa     : False
```

Tanpa mask, kalimat yang sama dapat memperoleh vektor berbeda hanya karena jumlah padding-nya berbeda.

### 4.2 Apakah vektor `[CLS]` langsung dapat dipakai?

Sebaiknya tidak. Sebelum fine-tuning, `[CLS]` dilatih untuk NSP, bukan untuk mengukur kemiripan. Mean pooling biasanya menjadi titik awal yang lebih baik, tetapi kemiripan dari BERT mentah sering **tinggi untuk hampir semua pasangan**.

Penyebabnya, vektor-vektor BERT cenderung memiliki arah umum yang sama. Kita simulasikan dengan menambahkan satu arah bersama ke vektor acak:

```python
def cos(a, b):
    return a @ b / (np.linalg.norm(a) * np.linalg.norm(b))

arah_umum = 3 * rng.normal(size=64)
kalimat = rng.normal(size=(200, 64)) + arah_umum       # 200 vektor kalimat

def rata_cos(V):
    return np.mean([cos(V[i], V[i + 1]) for i in range(0, len(V), 2)])

print(f"Rata-rata cosine awal            : {rata_cos(kalimat):.2f}")
print(f"Setelah dikurangi rata-rata korpus: {rata_cos(kalimat - kalimat.mean(0)):.2f}")
```

Output:

```text
Rata-rata cosine awal            : 0.90
Setelah dikurangi rata-rata korpus: -0.00
```

Semua pasangan di atas tidak berhubungan, tetapi skornya tinggi. Jadi, cosine 0,9 **tidak otomatis** berarti mirip. Gunakan peringkat, bandingkan dengan pasangan acak, atau pakai model yang dilatih khusus untuk kemiripan seperti keluarga **Sentence-BERT**.

Contoh dengan model asli ada pada materi [IndoBERT, Bagian 5](../disaster-ai-system/04-indobert/14-IndoBERT.md).

## 5. Memilih Lapisan

BERT-base menghasilkan 13 kumpulan vektor: satu dari embedding dan 12 dari encoder. Penelitian menemukan lapisan awal cenderung memuat informasi bentuk dan tata bahasa, sedangkan lapisan atas lebih banyak memuat makna dan tugas.

| Pilihan | Kapan dicoba |
|---|---|
| Lapisan terakhir | Pilihan awal, terutama setelah fine-tuning |
| Lapisan kedua dari akhir | Fitur tanpa fine-tuning |
| Rata-rata atau gabungan 4 lapisan terakhir | NER tanpa fine-tuning |

```python title="contoh_semua_lapisan.py"
out = model(**enc, output_hidden_states=True)
print(len(out.hidden_states))                         # 13 untuk BERT-base
fitur = torch.stack(out.hidden_states[-4:]).mean(0)   # rata-rata 4 terakhir
```

Anggap pilihan lapisan sebagai hyperparameter: tentukan dengan data validation, bukan data test.

## 6. Kesalahan Umum

1. Memberi label penuh pada semua subword tanpa menyadari bobot loss-nya berlipat.
2. Mengambil posisi awal dan akhir jawaban secara terpisah.
3. Merata-ratakan vektor bersama padding.
4. Menafsirkan nilai cosine tanpa pembanding.
5. Memilih lapisan berdasarkan hasil test.

## 7. Latihan

### Latihan 1 — Label subword

Kata `biringkanaya` berlabel `B-LOC` dan dipecah menjadi tiga subword. Apa labelnya?

??? success "Kunci jawaban"

    `B-LOC, -100, -100`.

### Latihan 2 — Batas jawaban

Ubah `maks_panjang` menjadi 4. Apa jawabannya? Apakah lebih baik?

??? success "Kunci jawaban"

    “balai desa sejak” dengan skor 8,1. Skornya lebih tinggi, tetapi jawabannya kurang tepat. Batas panjang membantu, namun model yang baik tetap diperlukan.

### Latihan 3 — Tweet serupa

Dengan IndoBERT, bandingkan cosine 20 pasangan tweet yang mirip dan 20 pasangan acak. Seberapa jauh bedanya?

## 8. Checklist Penguasaan

- [ ] Saya dapat memilih keluaran sesuai tugas.
- [ ] Saya dapat menyelaraskan label NER dengan subword.
- [ ] Saya dapat mencari rentang jawaban yang sah.
- [ ] Saya selalu memakai mask saat pooling.
- [ ] Saya berhati-hati menafsirkan cosine similarity.

## 9. Ringkasan

- Encoder yang sama dapat melayani banyak tugas dengan kepala berbeda.
- NER memakai setiap token, tanya jawab memakai skor awal dan akhir.
- Mean pooling harus mengabaikan padding.
- Kemiripan dari BERT mentah perlu pembanding.
- Langkah berikutnya adalah **Keluarga BERT dan Cara Memilihnya**.

## Referensi

- Devlin, J., dkk. (2019). *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding*. NAACL.
- Reimers, N., & Gurevych, I. (2019). *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks*. EMNLP.
- Ethayarajh, K. (2019). *How Contextual are Contextualized Word Representations?* EMNLP.
- Tenney, I., Das, D., & Pavlick, E. (2019). *BERT Rediscovers the Classical NLP Pipeline*. ACL.
