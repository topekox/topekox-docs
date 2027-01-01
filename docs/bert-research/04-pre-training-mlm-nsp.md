# Pre-training: MLM dan NSP

Bagaimana BERT belajar bahasa tanpa data berlabel? Materi ini membahas dua tugas latihannya, bentuk input sebenarnya, dan perbedaannya dengan GPT. Alurnya mengikuti [Ep. 8](https://www.youtube.com/watch?v=Fs8Zb4T-_CE) seri BERT Research.

## Tujuan Pembelajaran

Setelah mempelajari materi ini, Anda diharapkan mampu:

1. Menjelaskan ciri tugas pre-training yang baik.
2. Membuat contoh latihan MLM dengan aturan 80/10/10.
3. Menyusun input NSP dan segment embedding.
4. Menjelaskan mengapa GPT hanya melihat kata sebelumnya.

## Prasyarat

- Materi **Di Dalam Encoder BERT**.

```bash
pip install numpy
```

## 1. Tugas yang Tidak Perlu Berguna

Menebak kata yang ditutup bukan aplikasi yang kita butuhkan. Namun, untuk menebak dengan baik, model harus memahami tata bahasa dan makna. Setelah selesai, bagian penebaknya dibuang dan pengetahuannya kita pakai untuk tugas lain.

Ciri tugas pre-training yang baik:

- tidak memerlukan label manusia, sehingga teks apa pun dapat dipakai;
- cukup sulit sehingga model terpaksa memahami bahasa;
- tidak harus dapat diselesaikan dengan sempurna;
- memungkinkan model melihat konteks kiri dan kanan.

## 2. Masked Language Model

Sekitar 15% token dipilih untuk ditebak. Token yang terpilih diperlakukan dengan tiga cara:

![Contoh kalimat dengan token yang ditutup, diganti acak, dan dibiarkan, serta proporsinya](images/mlm.svg)

| Perlakuan | Dari token terpilih | Dari semua token |
|---|---:|---:|
| Diganti `[MASK]` | 80% | 12% |
| Diganti token acak | 10% | 1,5% |
| Dibiarkan, tetapi tetap ditebak | 10% | 1,5% |
| Tidak dipilih | – | 85% |

### 2.1 Membuat contoh latihan

```python
import numpy as np

MASK, ABAIKAN = 4, -100
rng = np.random.default_rng(42)

def buat_mlm(ids, ukuran_vocab, token_khusus=(2, 3)):
    ids = np.array(ids)
    masukan, target = ids.copy(), np.full(len(ids), ABAIKAN)
    boleh = ~np.isin(ids, token_khusus)               # [CLS], [SEP] tidak dipilih
    terpilih = boleh & (rng.random(len(ids)) < 0.15)
    target[terpilih] = ids[terpilih]                  # jawaban = token asli

    u = rng.random(len(ids))
    masukan[terpilih & (u < 0.8)] = MASK
    acak = terpilih & (u >= 0.8) & (u < 0.9)
    masukan[acak] = rng.integers(5, ukuran_vocab, acak.sum())
    return masukan, target

ids = rng.integers(5, 30000, 200_000)
masukan, target = buat_mlm(ids, 30000)
dipilih = target != ABAIKAN
print(f"Dipilih      : {dipilih.mean():.1%}")
print(f"[MASK]       : {(masukan == MASK).mean():.1%}")
print(f"Token acak   : {(dipilih & (masukan != MASK) & (masukan != ids)).mean():.1%}")
print(f"Dibiarkan    : {(dipilih & (masukan == ids)).mean():.1%}")
```

Output:

```text
Dipilih      : 15.0%
[MASK]       : 12.0%
Token acak   : 1.5%
Dibiarkan    : 1.5%
```

Nilai `-100` adalah tanda yang diabaikan oleh `CrossEntropyLoss` di PyTorch. Loss hanya dihitung pada token yang dipilih.

### 2.2 Mengapa tidak semuanya ditutup?

Saat dipakai di aplikasi, tidak ada `[MASK]` sama sekali. Jika model hanya dilatih menebak `[MASK]`, ia dapat terbiasa mengabaikan vektor kata itu sendiri dan hanya melihat tetangganya. Dengan sebagian token acak dan sebagian asli, model tidak tahu mana yang benar, sehingga harus mempertimbangkan kata **dan** konteksnya. Menurut percobaan di makalah BERT, perbedaannya tidak besar, tetapi campuran ini bekerja baik.

## 3. Next Sentence Prediction

Model menerima dua potongan teks. Separuh contoh memang berurutan, separuh lagi potongan kedua diambil secara acak. Vektor `[CLS]` dipakai untuk menebak keduanya berurutan atau tidak.

MLM dan NSP dilatih **bersamaan** pada input yang sama, dan loss keduanya dijumlahkan. Artinya, NSP juga bekerja pada teks yang sebagian tokennya sudah ditutup.

“Kalimat” di sini tidak selalu satu kalimat. Makalah BERT memakai potongan teks yang biasanya lebih panjang, dengan total maksimal 512 token.

!!! note "Apakah NSP masih dipakai?"

    Tidak selalu. Penelitian RoBERTa menemukan bahwa menghapus NSP tidak menurunkan hasil, bahkan kadang lebih baik. Baca konfigurasi model yang Anda pakai sebelum menjelaskannya di laporan.

## 4. Input BERT yang Sebenarnya

Bagaimana BERT mengetahui batas kalimat A dan B? Setiap token memperoleh tambahan **segment embedding**, lalu tiga vektor dijumlahkan:

![Embedding token, segmen, dan posisi dijumlahkan untuk setiap token](images/input-embedding.svg)

```python
token = ["[CLS]", "air", "naik", "[SEP]", "kami", "mengungsi", "[SEP]"]
batas = token.index("[SEP]") + 1
segmen = [0] * batas + [1] * (len(token) - batas)

rng = np.random.default_rng(0)
E_token = rng.normal(size=(len(token), 768))
E_segmen = rng.normal(size=(2, 768))               # hanya dua baris
E_posisi = rng.normal(size=(512, 768))             # satu baris per posisi

masuk = E_token + E_segmen[segmen] + E_posisi[:len(token)]
print("token_type_ids:", segmen)
print("Shape input   :", masuk.shape)
```

Output:

```text
token_type_ids: [0, 0, 0, 0, 1, 1, 1]
Shape input   : (7, 768)
```

Ketiga tabel tersebut dipelajari saat training. `[CLS]` dan `[SEP]` pertama termasuk segmen A, sedangkan `[SEP]` terakhir termasuk segmen B.

## 5. Mengapa Panjang Teks Mahal?

Setiap token dibandingkan dengan semua token, sehingga jumlah skor tumbuh secara kuadrat:

```python
for n in [64, 128, 256, 512]:
    print(f"{n:3d} token: {n * n:>7,} skor per head ({(n / 128) ** 2:.2f}x dari 128)")
```

Output:

```text
 64 token:   4,096 skor per head (0.25x dari 128)
128 token:  16,384 skor per head (1.00x dari 128)
256 token:  65,536 skor per head (4.00x dari 128)
512 token: 262,144 skor per head (16.00x dari 128)
```

Karena itu, pembuat BERT menjalankan 90% langkah pre-training dengan panjang 128, lalu 10% terakhir dengan panjang 512 agar posisi yang jauh juga terlatih. Untuk tweet, `max_length` 64 atau 128 biasanya sudah memadai; periksa distribusi data Anda.

## 6. BERT dan GPT

GPT generasi pertama muncul lebih dahulu dan ukurannya mirip BERT-base: 12 lapisan dengan dimensi 768. Perbedaan utamanya ada pada tugas latihan.

![GPT hanya melihat kata sebelumnya, sedangkan BERT melihat semua kata](images/bert-vs-gpt.svg)

GPT menebak kata **berikutnya**. Jika ia boleh melihat seluruh kalimat, jawabannya sudah terlihat. Karena itu, attention dibatasi dengan **causal mask**. BERT menutup jawabannya langsung di input, sehingga boleh melihat kedua arah.

```python
kata = ["warga", "butuh", "perahu", "karet"]
n = len(kata)
causal = np.tril(np.ones((n, n), dtype=int))       # GPT
penuh = np.ones((n, n), dtype=int)                 # BERT

print("GPT, baris = kata yang diproses:")
print(causal)
print("'perahu' pada GPT melihat :", [k for k, m in zip(kata, causal[2]) if m])
print("'perahu' pada BERT melihat:", [k for k, m in zip(kata, penuh[2]) if m])
```

Output:

```text
GPT, baris = kata yang diproses:
[[1 0 0 0]
 [1 1 0 0]
 [1 1 1 0]
 [1 1 1 1]]
'perahu' pada GPT melihat : ['warga', 'butuh', 'perahu']
'perahu' pada BERT melihat: ['warga', 'butuh', 'perahu', 'karet']
```

| Aspek | BERT | GPT |
|---|---|---|
| Arah konteks | Kiri dan kanan | Kiri saja |
| Tugas latihan | Menebak token yang dipilih | Menebak kata berikutnya |
| Target per teks | Sekitar 15% token | Hampir semua token |
| Cocok untuk | Memahami dan mengklasifikasi teks | Menghasilkan teks |

Karena hanya 15% token menjadi target, BERT sempat diperkirakan membutuhkan training jauh lebih lama. Menurut cerita penulisnya yang dikutip di Ep. 8, tambahannya ternyata hanya sekitar 20–30%.

!!! warning "Catatan atas video"

    - Video menyebut GPT memakai encoder. Istilah yang lebih umum adalah **decoder-only**, karena GPT memakai causal mask seperti decoder.
    - Video menyebut token pengganti acak dipilih menurut frekuensi kata. Makalah hanya menyebutnya kata acak, dan kode resmi BERT memilihnya secara merata dari vocabulary. Kode di Bagian 2.1 juga memilih secara merata.

## 7. Hubungan dengan Penelitian Anda

Jika bahasa tweet bencana sangat berbeda dari data pre-training, Anda dapat melanjutkan MLM memakai tweet **tanpa label** sebelum fine-tuning. Teknik ini disebut **domain-adaptive pre-training**.

```text
IndoBERT → MLM dengan tweet bencana tanpa label → fine-tuning dengan data berlabel
```

Jadikan teknik ini satu variasi dalam eksperimen dan bandingkan dengan fine-tuning biasa. Jangan memasukkan teks data test ke tahap MLM.

## 8. Kesalahan Umum

1. Mengira BERT asli dilatih dengan MLM, lalu NSP secara terpisah.
2. Menghitung loss pada semua token, bukan hanya yang dipilih.
3. Menutup `[CLS]` dan `[SEP]`.
4. Menganggap 15% token semuanya menjadi `[MASK]`.
5. Memakai BERT untuk menulis teks panjang.

## 9. Latihan

### Latihan 1 — Menghitung token

Teks memiliki 200 token biasa. Kira-kira berapa yang menjadi `[MASK]`?

??? success "Kunci jawaban"

    \(200 \times 15\% \times 80\% = 24\) token.

### Latihan 2 — Segmen

Tentukan `token_type_ids` untuk `[CLS] banjir surut [SEP] warga pulang [SEP]`.

??? success "Kunci jawaban"

    `[0, 0, 0, 0, 1, 1, 1]`.

### Latihan 3 — Memilih model

Anda ingin (a) menandai tweet darurat dan (b) menulis ringkasan kejadian. Jenis model mana yang cocok untuk masing-masing?

??? success "Kunci jawaban"

    (a) Model seperti BERT. (b) Model generatif seperti GPT; ringkasannya tetap harus diperiksa manusia.

## 10. Checklist Penguasaan

- [ ] Saya dapat menjelaskan alasan tugas pre-training tidak harus berguna.
- [ ] Saya dapat membuat contoh MLM dengan aturan 80/10/10.
- [ ] Saya memahami tiga embedding pada input BERT.
- [ ] Saya dapat menjelaskan biaya kuadrat attention.
- [ ] Saya dapat membedakan BERT dan GPT.

## 11. Ringkasan

- BERT belajar dari teks tanpa label melalui MLM dan NSP.
- Dari 15% token yang dipilih, 80% ditutup, 10% diacak, dan 10% dibiarkan.
- Input BERT adalah jumlah embedding token, segmen, dan posisi.
- GPT melihat ke kiri saja, sedangkan BERT melihat dua arah.
- Langkah berikutnya adalah **Merakit BERT Mini**.

## Referensi

- McCormick, C. *BERT Research* (seri video), Ep. 8. YouTube, kanal InnerWorkingsAI.
- Devlin, J., dkk. (2019). *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding*. NAACL.
- Radford, A., dkk. (2018). *Improving Language Understanding by Generative Pre-Training*. OpenAI.
- Liu, Y., dkk. (2019). *RoBERTa: A Robustly Optimized BERT Pretraining Approach*. arXiv:1907.11692.
- Gururangan, S., dkk. (2020). *Don't Stop Pretraining: Adapt Language Models to Domains and Tasks*. ACL.
