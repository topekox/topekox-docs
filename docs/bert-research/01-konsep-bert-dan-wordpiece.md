# Konsep BERT dan WordPiece

Materi ini menjawab dua pertanyaan awal: mengapa BERT berguna, dan bagaimana teks diubah menjadi angka sebelum masuk ke model. Alurnya mengikuti Ep. 1–2 seri BERT Research.

Video: [Ep. 1](https://www.youtube.com/watch?v=FKlPCK1uFrc) dan [Ep. 2](https://www.youtube.com/watch?v=zJW57aCBCTk).

## Tujuan Pembelajaran

Setelah mempelajari materi ini, Anda diharapkan mampu:

1. Menjelaskan mengapa transfer learning membuat BERT berguna.
2. Menentukan konsep mana yang perlu dipelajari sebelum BERT.
3. Menjelaskan tabel embedding dan cara pencariannya.
4. Membuat tokenizer WordPiece sederhana.
5. Membedakan WordPiece dengan FastText.

## Prasyarat

- Materi **Word Embedding** dan **BERT**.

```bash
pip install numpy
```

## 1. Mengapa BERT Menarik?

Melatih model sebesar BERT dari nol membutuhkan data yang sangat banyak dan perangkat keras yang mahal. Kabar baiknya, Google membagikan bobot hasil latihannya. Kita cukup mengganti lapisan keluaran, lalu melatihnya sebentar dengan data sendiri. Inilah **transfer learning**.

### 1.1 Haruskah belajar LSTM dahulu?

Banyak tutorial BERT mengasumsikan pembaca sudah memahami RNN, LSTM, encoder-decoder, dan attention. Secara sejarah memang begitu urutannya. Namun, Transformer tidak memakai recurrence, jadi LSTM **bukan syarat** untuk memahami BERT.

| Konsep | Perlu untuk memahami BERT? |
|---|---|
| Embedding dan dot product | Ya |
| Softmax dan neural network dasar | Ya |
| Self-attention | Ya, dibahas pada materi Di Dalam Encoder BERT |
| RNN dan LSTM | Tidak wajib, tetapi membantu memahami sejarahnya |

## 2. Dari Kata ke Vektor

Neural network tidak menghitung huruf. Setiap token dicari ID-nya di vocabulary, lalu ID itu menjadi nomor baris pada **tabel embedding**.

```python
import numpy as np

vocab = {"air": 0, "banjir": 1, "sofa": 2, "kursi": 3, "naik": 4}
rng = np.random.default_rng(0)
tabel = rng.normal(size=(len(vocab), 4)).round(2)     # 5 kata, 4 fitur

ids = [vocab[k] for k in "air banjir naik".split()]
print("ID:", ids)
print("Shape embedding kalimat:", tabel[ids].shape)
print("Vektor 'banjir':", tabel[vocab["banjir"]])
```

Output:

```text
ID: [0, 1, 4]
Shape embedding kalimat: (3, 4)
Vektor 'banjir': [-0.54  0.36  1.3   0.95]
```

Pada BERT-base *uncased* versi bahasa Inggris, tabel ini berisi 30.522 baris dan 768 kolom.

### 2.1 Yang penting adalah jarak antarvektor

Kata yang maknanya mirip sebaiknya berdekatan, sehingga pengetahuan tentang satu kata ikut berlaku untuk kata lainnya. Angka di dalam vektor sendiri tidak memiliki arti khusus. Buktinya, kita dapat memutar semua vektor tanpa mengubah jaraknya:

```python
titik = {"sofa": [2.0, 1.0], "kursi": [2.2, 1.3], "hutan": [-3.0, 0.5]}
A = np.array(list(titik.values()))

sudut = np.deg2rad(70)
putar = np.array([[np.cos(sudut), -np.sin(sudut)],
                  [np.sin(sudut),  np.cos(sudut)]])
B = A @ putar.T

jarak = lambda M, i, j: round(float(np.linalg.norm(M[i] - M[j])), 3)
print("sofa sebelum:", A[0], "| sesudah:", B[0].round(2))
print("jarak sofa-kursi:", jarak(A, 0, 1), "->", jarak(B, 0, 1))
print("jarak sofa-hutan:", jarak(A, 0, 2), "->", jarak(B, 0, 2))
```

Output:

```text
sofa sebelum: [2. 1.] | sesudah: [-0.26  2.22]
jarak sofa-kursi: 0.361 -> 0.361
jarak sofa-hutan: 5.025 -> 5.025
```

## 3. WordPiece

Vocabulary BERT bersifat **tetap** karena model dilatih bersama daftar token tersebut. Lalu bagaimana dengan kata yang tidak ada di dalamnya? BERT memecahnya menjadi potongan yang dikenal.

![Kata pengungsian dipecah menjadi tiga subword, lalu setiap subword memperoleh vektornya sendiri](images/wordpiece.svg)

Tanda `##` berarti “potongan ini menyambung ke potongan sebelumnya”. Tanda itu bukan wildcard, melainkan benar-benar bagian dari nama token di vocabulary. Karena itu, `an` dan `##an` adalah dua token berbeda dengan dua vektor berbeda.

### 3.1 Membuat WordPiece sendiri

Aturannya sederhana: dari kiri, ambil potongan **terpanjang** yang ada di vocabulary, lalu ulangi untuk sisanya.

```python
VOCAB = {"[UNK]", "banjir", "rumah", "kami", "ungsi", "peng", "ter", "rendam",
         "##ungsi", "##an", "##endam", "##rendam", "##nya", "b", "a", "t",
         "##a", "##b", "##g", "##i", "##r", "##u", "##n", "##k"}

def wordpiece(kata, vocab=VOCAB):
    hasil, awal = [], 0
    while awal < len(kata):
        akhir = len(kata)
        while akhir > awal:
            potongan = ("##" if awal else "") + kata[awal:akhir]
            if potongan in vocab:
                break
            akhir -= 1
        else:
            return ["[UNK]"]            # ada bagian yang sama sekali tidak dikenal
        hasil.append(potongan)
        awal = akhir
    return hasil

for kata in ["banjir", "pengungsian", "terendam", "banjirnya", "bau", "zona"]:
    print(f"{kata:12s} -> {wordpiece(kata)}")
```

Output:

```text
banjir       -> ['banjir']
pengungsian  -> ['peng', '##ungsi', '##an']
terendam     -> ['ter', '##endam']
banjirnya    -> ['banjir', '##nya']
bau          -> ['b', '##a', '##u']
zona         -> ['[UNK]']
```

Perhatikan tiga hal:

- `banjirnya` tetap memuat token `banjir`, sehingga pengetahuan tentang *banjir* ikut terpakai.
- `bau` tidak ada di vocabulary, tetapi masih dapat disusun dari huruf-hurufnya.
- `zona` menjadi `[UNK]` karena vocabulary mini ini tidak memiliki huruf `z`. Vocabulary BERT asli memuat hampir semua karakter umum, sehingga `[UNK]` jarang muncul.

Vocabulary di atas dibuat manual untuk belajar. Hasil tokenizer IndoBERT dapat berbeda.

### 3.2 WordPiece dan FastText

Keduanya memakai subword, tetapi hasil akhirnya tidak sama:

| Aspek | FastText | WordPiece pada BERT |
|---|---|---|
| Subword | Digabung menjadi satu vektor kata | Tetap menjadi token terpisah |
| Jumlah token kalimat | Sama dengan jumlah kata | Dapat lebih banyak |

Akibatnya, kalimat 10 kata dapat menjadi 12 token atau lebih. Hitung `max_length` berdasarkan **token**, bukan kata.

### 3.3 Apa isi vocabulary BERT?

Ep. 2 memeriksa vocabulary BERT-base *uncased* berbahasa Inggris. Beberapa temuannya:

- sekitar 1.000 posisi pertama dicadangkan, dan hanya sedikit yang dipakai, misalnya `[PAD]`, `[UNK]`, `[CLS]`, `[SEP]`, dan `[MASK]`;
- setelah itu ada karakter tunggal, lalu kata yang tampaknya terurut dari yang paling sering;
- hampir 20% isinya adalah subword berawalan `##`;
- ada ratusan angka, termasuk banyak angka tahun.

Coba pemeriksaan yang sama pada IndoBERT. Tokenizer diperoleh dari materi **BERT**:

```python title="contoh_periksa_vocab.py"
vocab = tokenizer.get_vocab()
subword = [t for t in vocab if t.startswith("##")]
print(len(vocab), len(subword) / len(vocab))
print([k for k in ["banjir", "longsor", "evakuasi", "tlg", "bpbd"] if k in vocab])
```

Kata kebencanaan yang sering terpecah bukan berarti model pasti gagal. Namun, daftar itu membantu Anda memahami kesalahan model.

## 4. Kesalahan Umum

1. Menganggap `##` sebagai wildcard.
2. Menambah kata ke vocabulary lalu berharap model langsung memahaminya. Vektor barunya masih acak dan harus dilatih.
3. Memakai tokenizer dari model yang berbeda.
4. Menghitung panjang teks dengan jumlah kata.

## 5. Latihan

### Latihan 1 — Menebak hasil

Tanpa menjalankan kode, apa hasil `wordpiece("rumahnya")` dan `wordpiece("ungsian")`?

??? success "Kunci jawaban"

    `['rumah', '##nya']` dan `['ungsi', '##an']`.

### Latihan 2 — Awal kata

Mengapa `pengungsian` tidak memakai token `ungsi`, padahal token itu ada di vocabulary?

??? success "Kunci jawaban"

    Karena *ungsi* muncul di tengah kata. Potongan selain yang pertama harus memakai bentuk berawalan `##`, yaitu `##ungsi`.

### Latihan 3 — Kata bencana

Ambil 20 kata dari dataset Anda, lalu hitung berapa yang terpecah oleh tokenizer IndoBERT.

## 6. Checklist Penguasaan

- [ ] Saya dapat menjelaskan manfaat transfer learning.
- [ ] Saya memahami hubungan token, ID, dan baris embedding.
- [ ] Saya dapat menjelaskan arti `##`.
- [ ] Saya dapat menjalankan aturan WordPiece secara manual.

## 7. Ringkasan

- BERT berguna karena bobot hasil pre-training dapat dipakai ulang.
- LSTM tidak wajib dipelajari sebelum BERT.
- Embedding adalah baris tabel; yang bermakna adalah hubungan antarvektor.
- WordPiece memecah kata asing menjadi potongan yang dikenal.
- Langkah berikutnya adalah **Fine-Tuning BERT**.

## Referensi

- McCormick, C. *BERT Research* (seri video), Ep. 1–2. YouTube, kanal InnerWorkingsAI.
- Devlin, J., dkk. (2019). *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding*. NAACL.
- Wu, Y., dkk. (2016). *Google's Neural Machine Translation System: Bridging the Gap between Human and Machine Translation*. arXiv:1609.08144.
