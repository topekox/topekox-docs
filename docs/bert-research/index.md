# BERT Research

Banyak orang dapat menjalankan BERT, tetapi tidak banyak yang memahami apa yang terjadi di dalamnya. Bab ini membuka “kotak hitam” tersebut sedikit demi sedikit: dari cara BERT memecah kata, menghitung attention, sampai cara ia belajar bahasa tanpa data berlabel.

Alurnya mengikuti seri video [BERT Research](https://www.youtube.com/playlist?list=PLam9sigHPGwOBuH4_4fr-XvDbe5uneaf6) karya Chris McCormick. Penjelasan, contoh, ilustrasi, dan kodenya disusun ulang dalam bahasa Indonesia dengan contoh tweet bencana.

[Mulai Materi 01](01-konsep-bert-dan-wordpiece.md){ .md-button .md-button--primary }

## Untuk Siapa Bab Ini?

Bab ini cocok jika Anda:

- sudah mencoba BERT atau IndoBERT dan ingin tahu cara kerjanya;
- perlu menjelaskan arsitektur BERT di skripsi, tesis, atau sidang;
- ingin memahami penyebab kesalahan model, bukan hanya melihat skornya.

Jika Anda hanya ingin segera melatih model, mulailah dari [Fine-Tuning IndoBERT](../disaster-ai-system/04-indobert/15-fine-tuning-IndoBERT.md), lalu kembali ke sini saat muncul pertanyaan “mengapa”.

## Pertanyaan yang Akan Terjawab

- Bagaimana BERT menangani kata yang belum pernah dilihatnya?
- Mengapa hanya vektor `[CLS]` yang dipakai untuk klasifikasi?
- Dari mana asal query, key, dan value?
- Mengapa dimensi BERT 768 dan jumlah head-nya 12?
- Bagaimana BERT mengetahui urutan kata?
- Apa bedanya BERT dengan GPT?
- Bagaimana memakai BERT untuk NER, tanya jawab, dan pencarian kalimat mirip?
- Kapan memilih IndoBERT, ALBERT, atau DistilBERT?

## Peta Materi

![Alur kerja BERT dari teks, WordPiece, embedding, dan encoder menuju pre-training atau fine-tuning, beserta nomor materinya](images/peta-bert-research.svg)

| No. | Materi | Yang dipelajari | Video |
|---:|---|---|---|
| 01 | [Konsep BERT dan WordPiece](01-konsep-bert-dan-wordpiece.md) | Embedding dan subword | Ep. 1–2 |
| 02 | [Fine-Tuning BERT](02-fine-tuning-bert.md) | Padding, training, dan MCC | Ep. 3 |
| 03 | [Di Dalam Encoder BERT](03-di-dalam-encoder-bert.md) | Attention, FFN, dan posisi | Ep. 4–7 |
| 04 | [Pre-training: MLM dan NSP](04-pre-training-mlm-nsp.md) | Cara BERT dilatih, GPT | Ep. 8 |
| 05 | [Merakit BERT Mini](05-merakit-bert-mini.md) | BERT utuh dengan NumPy | – |
| 06 | [Memakai Keluaran BERT](06-memakai-keluaran-bert.md) | NER, tanya jawab, kemiripan | – |
| 07 | [Keluarga BERT](07-keluarga-bert.md) | Varian dan cara memilih | – |

Tautan setiap episode tersedia di awal materinya. Materi 05–07 adalah pelengkap di luar seri video.

Urutannya dimulai dari penggunaan, baru masuk ke bagian dalam. Anda melihat dahulu apa yang dilakukan BERT, kemudian mempelajari bagaimana ia melakukannya.

## Prasyarat

| Kebutuhan | Tempat belajar |
|---|---|
| Dasar Python dan NumPy | [Python untuk NLP](../disaster-ai-system/01-nlp/01-python-untuk-nlp.md) |
| Konsep embedding | [Word Embedding](../disaster-ai-system/02-deeplearning/08-word-embedding.md) |
| Gambaran attention | [Attention Mechanism](../disaster-ai-system/03-transformer/11-attention-mechanism.md) |
| Gambaran BERT | [BERT](../disaster-ai-system/03-transformer/13-BERT.md) |

RNN dan LSTM tidak wajib. Matematika yang dipakai hanya perkalian matriks, dot product, dan softmax.

Kode latihannya berjalan di CPU dan tidak perlu mengunduh model:

```bash
pip install numpy scikit-learn
```

## Cara Belajar yang Disarankan

1. Baca satu materi dan perhatikan ilustrasinya.
2. Jalankan kodenya, lalu ubah angkanya dan tebak hasilnya.
3. Tonton episode terkait jika ingin penjelasan yang lebih panjang. Videonya berbahasa Inggris.
4. Kerjakan latihan sebelum membuka kunci jawaban.
5. Jelaskan kembali dengan kata Anda sendiri.

## Istilah Singkat

| Istilah | Arti sederhana |
|---|---|
| Token | Potongan teks yang diproses model |
| Embedding | Daftar angka yang mewakili token |
| Encoder | Satu lapisan pengolah; BERT-base memiliki 12 |
| Attention | Cara sebuah kata mengambil informasi dari kata lain |
| Pre-training | Belajar bahasa dari teks tanpa label |
| Fine-tuning | Menyesuaikan model untuk tugas tertentu |

## Catatan tentang Sumber

- Seri video dibuat sekitar 2019–2020. Kode yang sudah berubah diberi catatan versi.
- Beberapa hal yang di video masih berupa pertanyaan atau kurang tepat dijelaskan di materi dan ditandai.
- Angka seperti 30.522 token berlaku untuk BERT-base *uncased* berbahasa Inggris. IndoBERT memiliki vocabulary sendiri.

## Referensi

- McCormick, C. *BERT Research* (seri video). YouTube, kanal InnerWorkingsAI.
- Devlin, J., dkk. (2019). *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding*. NAACL.
- Alammar, J. (2018). *The Illustrated Transformer*. jalammar.github.io.
