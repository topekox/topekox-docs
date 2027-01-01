# Keluarga BERT dan Cara Memilihnya

Setelah BERT terbit, banyak penelitian mengubah satu bagian tertentu: data, tugas latihan, atau ukurannya. Materi penutup ini membantu Anda mengenali perbedaannya dan memilih model dengan alasan yang dapat dipertanggungjawabkan.

## Tujuan Pembelajaran

Setelah mempelajari materi ini, Anda diharapkan mampu:

1. Menjelaskan perubahan utama pada RoBERTa, ALBERT, DistilBERT, dan ELECTRA.
2. Menghitung penghematan parameter ALBERT.
3. Memilih model berdasarkan bahasa, data, dan perangkat.
4. Menangani teks yang lebih panjang dari 512 token.
5. Menyebutkan keterbatasan BERT dengan jujur.

## Prasyarat

- Materi **Pre-training: MLM dan NSP** dan **Merakit BERT Mini**.

## 1. Apa yang Diubah Setiap Varian?

| Model | Perubahan utama | Akibat |
|---|---|---|
| RoBERTa | Tanpa NSP, data lebih banyak, token yang ditutup berubah setiap kali dilihat | Hasil lebih baik dengan arsitektur yang hampir sama |
| ALBERT | Semua encoder berbagi bobot, embedding difaktorkan | Parameter jauh lebih sedikit |
| DistilBERT | 6 encoder, dilatih meniru BERT | Lebih kecil dan cepat, akurasi sedikit turun |
| ELECTRA | Menebak token mana yang sudah diganti | Belajar dari semua token, lebih efisien |
| mBERT, XLM-R | Dilatih pada sekitar 100 bahasa | Dapat lintas bahasa |
| IndoBERT | Dilatih pada teks Indonesia | Mengenal kosakata Indonesia lebih baik |

Perhatikan polanya: arsitektur encoder hampir tidak berubah. Pemahaman dari materi 03 tetap berlaku untuk semuanya.

### 1.1 Bagaimana ALBERT menjadi kecil?

ALBERT memakai dua cara. Pertama, tabel embedding dibuat sempit (128), lalu diproyeksikan ke 768. Kedua, 12 encoder memakai **bobot yang sama**.

```python
H, ffn = 768, 3072
encoder = 4 * (H*H + H) + (H*ffn + ffn) + (ffn*H + H) + 4*H

def embedding(V, E):
    proyeksi = E*H + H if E != H else 0
    return V*E + 512*E + 2*E + 2*E + proyeksi

pooler = H*H + H
bert = embedding(30522, H) + 12 * encoder + pooler
albert = embedding(30000, 128) + 1 * encoder + pooler
distil = embedding(30522, H) - 2*H + 6 * encoder          # tanpa segmen dan pooler

for nama, n in [("BERT-base", bert), ("DistilBERT", distil), ("ALBERT-base", albert)]:
    print(f"{nama:12s} {n/1e6:6.1f} juta ({n/bert:.0%} dari BERT-base)")
```

Output:

```text
BERT-base     109.5 juta (100% dari BERT-base)
DistilBERT     66.4 juta (61% dari BERT-base)
ALBERT-base    11.7 juta (11% dari BERT-base)
```

!!! warning "Parameter sedikit bukan berarti cepat"

    ALBERT tetap menjalankan 12 encoder, hanya bobotnya yang sama. File dan memori bobotnya kecil, tetapi waktu prediksinya mirip BERT-base. DistilBERT lebih cepat karena jumlah encoder-nya memang separuh.

### 1.2 Mengapa DistilBERT dapat meniru?

Model kecil (*student*) tidak hanya belajar dari label, tetapi juga dari probabilitas model besar (*teacher*). Probabilitas itu dilunakkan dengan **temperature** agar kemiripan antarkelas terlihat:

```python
import numpy as np

def softmax(x, T=1.0):
    e = np.exp(np.array(x) / T - np.max(x) / T)
    return e / e.sum()

kelas = ["evakuasi", "penyelamatan", "info"]
logits = [6.0, 4.0, -1.0]
for T in [1, 4]:
    print(f"T={T}:", dict(zip(kelas, softmax(logits, T).round(3).tolist())))
```

Output:

```text
T=1: {'evakuasi': 0.88, 'penyelamatan': 0.119, 'info': 0.001}
T=4: {'evakuasi': 0.562, 'penyelamatan': 0.341, 'info': 0.098}
```

Pada T=4, terlihat bahwa *penyelamatan* cukup dekat dengan *evakuasi*, sedangkan *info* lebih jauh. Informasi seperti ini tidak ada pada label biasa.

## 2. Memilih Model

```text
Teks berbahasa Indonesia?
├── Ya  → mulai dari IndoBERT
│         ├── banyak bahasa daerah/campuran → bandingkan dengan XLM-R
│         └── perangkat terbatas → coba indobert-lite atau distillation
└── Banyak bahasa → mBERT atau XLM-R
```

| Pertanyaan | Mengapa penting |
|---|---|
| Bahasa dan ragam data latihnya apa? | Tweet berbeda dari berita dan Wikipedia |
| Cased atau uncased? | Memengaruhi nama tempat dan HURUF KAPITAL |
| Berapa panjang maksimalnya? | Umumnya 512 token |
| Apa lisensinya? | Menentukan boleh tidaknya dipakai dan dibagikan |
| Berapa waktu prediksinya? | Penting untuk aliran tweet |

Nama varian dan hasil benchmark hanya petunjuk awal. Keputusan akhir berasal dari eksperimen pada data validation Anda.

## 3. Teks Lebih dari 512 Token

Tweet jarang sepanjang itu, tetapi laporan posko atau berita dapat melewatinya. Salah satu cara adalah memotongnya menjadi jendela yang saling tumpang tindih:

```python
def jendela(ids, panjang=510, langkah=384):       # 510 + [CLS] + [SEP] = 512
    potongan, i = [], 0
    while True:
        potongan.append((i, min(i + panjang, len(ids))))
        if i + panjang >= len(ids):
            return potongan
        i += langkah

print(jendela(list(range(1200))))

prob = np.array([0.08, 0.91, 0.12])              # contoh probabilitas per jendela
print("Rata-rata:", prob.mean().round(2), "| Maksimum:", prob.max())
```

Output:

```text
[(0, 510), (384, 894), (768, 1200)]
Rata-rata: 0.37 | Maksimum: 0.91
```

Untuk mencari permintaan bantuan, nilai **maksimum** masuk akal karena satu bagian darurat sudah cukup. Namun, semakin banyak jendela, semakin besar peluang alarm palsu. Pilih cara penggabungan memakai data validation.

## 4. Keterbatasan BERT

- **Bias data.** Model meniru pola teks latihnya, termasuk stereotip.
- **Waktu.** Model tidak mengetahui kejadian dan istilah setelah data latihnya dikumpulkan.
- **Keyakinan semu.** Probabilitas tinggi tidak menjamin prediksi benar; lihat [Kalibrasi](../disaster-ai-system/05-research/19-imbalanced-dataset.md#62-kalibrasi-probabilitas).
- **Petunjuk dangkal.** Model dapat mengandalkan kata tertentu alih-alih makna; lihat [Explainable AI](../disaster-ai-system/05-research/20-explainable-AI.md).
- **Bukan generator.** Untuk meringkas atau menjawab bebas, diperlukan model lain.

### 4.1 BERT atau LLM?

| Pertimbangan | Model seperti BERT | LLM generatif |
|---|---|---|
| Data berlabel | Diperlukan | Dapat dicoba dengan sedikit contoh |
| Biaya per tweet | Umumnya lebih rendah | Umumnya lebih tinggi |
| Keluaran | Label dan skor tetap | Teks; formatnya perlu diperiksa |
| Privasi | Mudah dijalankan sendiri | Bergantung pada layanan atau perangkat |

LLM dapat menjadi pembanding yang menarik. Gunakan data test dan metrik yang sama agar perbandingannya adil.

## 5. Ide Penelitian

1. Apakah domain-adaptive pre-training dengan tweet bencana meningkatkan recall `Emergency`?
2. Seberapa besar penurunan kualitas IndoBERT setelah distillation?
3. Apakah model multilingual lebih tahan terhadap campuran bahasa daerah?
4. Bagaimana pengaruh kata yang terpecah menjadi banyak subword terhadap kesalahan?

Setiap ide memerlukan baseline, beberapa seed, dan uji statistik seperti pada materi [Eksperimen Penelitian](../disaster-ai-system/04-indobert/16-eksperimen-penelitian.md).

## 6. Kesalahan Umum

1. Memilih model hanya karena terbaru atau terpopuler.
2. Menganggap jumlah parameter sama dengan kecepatan.
3. Memakai tokenizer BERT untuk RoBERTa.
4. Membandingkan skor dari makalah yang memakai dataset berbeda.
5. Memotong teks panjang tanpa memeriksa bagian yang hilang.

## 7. Latihan

### Latihan 1 — Memilih varian

API Anda harus memproses ribuan tweet per menit di CPU. ALBERT atau model hasil distillation?

??? success "Kunci jawaban"

    Model hasil distillation, karena jumlah encoder yang dihitung memang lebih sedikit. ALBERT hanya menghemat penyimpanan bobot.

### Latihan 2 — Menghitung jendela

Dengan pengaturan di atas, berapa jendela untuk teks 500 token dan 900 token?

??? success "Kunci jawaban"

    Satu dan tiga. Jendela pertama mencakup token 0–510, kedua 384–894, dan ketiga 768–900.

### Latihan 3 — Kartu model

Buka halaman dua model IndoBERT di Hugging Face. Catat data latih, lisensi, dan keterbatasannya. Apa yang tidak dijelaskan?

## 8. Checklist Penguasaan

- [ ] Saya dapat menjelaskan perubahan utama setiap varian.
- [ ] Saya dapat membedakan ukuran file dan kecepatan.
- [ ] Saya dapat memberi alasan pemilihan model.
- [ ] Saya dapat memproses teks panjang.
- [ ] Saya dapat menuliskan keterbatasan BERT di laporan.

## 9. Ringkasan

- Varian BERT umumnya mengubah data, tugas latihan, atau ukuran, bukan ide dasarnya.
- ALBERT menghemat parameter, sedangkan DistilBERT menghemat waktu.
- Untuk tweet berbahasa Indonesia, IndoBERT adalah titik awal yang wajar.
- Pilihan akhir harus berdasarkan eksperimen yang adil.

Selamat, Anda sudah menyelesaikan bab **BERT Research**. Terapkan pemahaman ini pada [Fine-Tuning IndoBERT](../disaster-ai-system/04-indobert/15-fine-tuning-IndoBERT.md).

## Referensi

- Liu, Y., dkk. (2019). *RoBERTa: A Robustly Optimized BERT Pretraining Approach*. arXiv:1907.11692.
- Lan, Z., dkk. (2020). *ALBERT: A Lite BERT for Self-supervised Learning of Language Representations*. ICLR.
- Sanh, V., dkk. (2019). *DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter*. arXiv:1910.01108.
- Clark, K., dkk. (2020). *ELECTRA: Pre-training Text Encoders as Discriminators Rather Than Generators*. ICLR.
- Conneau, A., dkk. (2020). *Unsupervised Cross-lingual Representation Learning at Scale*. ACL.
- Wilie, B., dkk. (2020). *IndoNLU: Benchmark and Resources for Evaluating Indonesian Natural Language Understanding*. AACL-IJCNLP.
