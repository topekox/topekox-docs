# Fine-Tuning IndoBERT untuk Klasifikasi Tweet Darurat

Pada materi ini kita melatih IndoBERT agar dapat membedakan `Emergency` dan `Non-Emergency`. Prosesnya dimulai dari membuat dataset latihan, melakukan tokenisasi, training, evaluasi, hingga menyimpan model untuk dipakai pada REST API.

## Tujuan Pembelajaran

Setelah mempelajari materi ini, Anda diharapkan mampu:

1. Menyiapkan dataset dan membaginya menjadi train, validation, dan test.
2. Melakukan tokenisasi dalam bentuk batch.
3. Menulis training loop fine-tuning dengan PyTorch.
4. Memilih checkpoint terbaik memakai data validation.
5. Mengevaluasi model pada data test.
6. Menyimpan dan memuat kembali model.
7. Mengenali overfitting dan memilih hyperparameter awal yang wajar.

## Prasyarat

- Materi **IndoBERT** dan **Evaluasi NLP Klasifikasi Text**.
- GPU sangat membantu, tetapi contoh kecil di materi ini dapat dijalankan pada CPU.

```bash
pip install torch transformers accelerate scikit-learn pandas
```

> **Tidak memiliki GPU?** Anda dapat memakai Google Colab dengan runtime GPU. Jangan mengunggah data pribadi atau data penelitian yang aksesnya dibatasi ke layanan pihak ketiga tanpa izin.

## 1. Apa yang Terjadi saat Fine-Tuning?

```text
Tweet
  ↓
Tokenizer IndoBERT
  ↓
IndoBERT (bobot awal dari pre-training)      ← diperbarui sedikit
  ↓
Layer klasifikasi (bobot awal acak)          ← belajar dari nol
  ↓
Emergency / Non-Emergency
```

Learning rate dibuat kecil, misalnya `2e-5`, agar pengetahuan bahasa yang sudah dimiliki IndoBERT tidak rusak.

### Istilah penting

| Istilah | Penjelasan |
|---|---|
| Epoch | Satu kali melewati seluruh data training. |
| Batch size | Jumlah contoh yang diproses sebelum bobot diperbarui. |
| Learning rate | Besar langkah pembaruan bobot. |
| Warmup | Learning rate dinaikkan perlahan pada awal training. |
| Checkpoint | Salinan bobot model pada suatu waktu. |
| Seed | Angka awal pengacakan agar eksperimen lebih mudah diulang. |

## 2. Menyiapkan Dataset Latihan

Dataset berikut berisi 80 kalimat **buatan** untuk belajar, terdiri dari 40 `Emergency` dan 40 `Non-Emergency`. Kalimat ini bukan tweet asli dan bukan data penelitian.

Data sengaja memuat kasus sulit. Ada kalimat `Non-Emergency` yang memakai kata *tolong* atau *bantuan*, dan ada kalimat `Emergency` tanpa kata *tolong*.

??? example "Kode dataset latihan (klik untuk membuka)"

    ```python
    import os
    import pandas as pd

    emergency = """\
    Tolong, rumah kami terendam banjir dan kami tidak bisa keluar
    Kami terjebak di atap rumah, tolong kirim perahu karet
    Air sudah sedada, ada lansia dan bayi di dalam rumah
    Butuh evakuasi segera, longsor menutup jalan ke dusun kami
    Ada warga tertimbun longsor, mohon kirim alat berat
    Mohon bantuan obat, ibu saya sesak napas di pengungsian
    Posko kami kehabisan air bersih sejak kemarin
    Tiga hari belum ada makanan masuk ke desa kami
    Bayi kami butuh susu dan popok di posko darurat
    Istri saya mau melahirkan, jalan terputus, butuh ambulans
    Kakak saya hilang terseret arus, tolong bantu cari
    Kami 12 orang terisolasi di lantai dua sekolah
    Api sudah dekat rumah warga, butuh pemadam sekarang
    Bangunan runtuh dan masih ada orang di dalam
    Tolong jemput nenek kami, beliau tidak bisa berjalan
    Perahu belum datang, air terus naik ke lantai dua
    Butuh tenda, kami tidur di pinggir jalan setelah gempa
    Korban luka parah belum mendapat pertolongan medis
    Kami kehabisan insulin, mohon bantuan tenaga medis
    Anak saya terjepit reruntuhan, tolong cepat datang
    Listrik padam dan pasien di klinik butuh oksigen
    Rumah kami hanyut, kami berlindung di atas pohon
    Siapa pun yang punya perahu, tolong jemput keluarga kami
    Desa kami terisolasi, stok beras habis malam ini
    Mohon dikirim selimut, banyak anak kedinginan di tenda
    tlg kirim bantuan ke kampung kami, blm ada yg datang
    min tolong, air masuk rumah, ortu sy sakit ga bisa jalan
    Ada puluhan orang terjebak di masjid karena banjir bandang
    Kami butuh tim penyelamat, tebing di belakang rumah retak dan runtuh
    Dua orang tenggelam, segera kirim tim SAR
    Pengungsi mulai diare, kami perlu obat dan dokter
    Jembatan putus, orang sakit di desa kami tidak bisa dirujuk
    Tolong hubungi petugas, tetangga kami terkurung di dalam rumah
    Asap sangat tebal, kami sulit bernapas dan butuh masker
    Ayah saya tertimpa tembok saat gempa, butuh ambulans
    Kami masih menunggu evakuasi, baterai ponsel hampir habis
    Tidak ada air minum untuk 200 pengungsi di lapangan
    Mobil kami terseret banjir, masih ada penumpang di dalam
    Butuh kursi roda dan perahu untuk mengungsikan warga difabel
    Gelombang tinggi menghantam rumah, kami perlu dijemput sekarang
    """.strip().splitlines()

    non_emergency = """\
    Hujan turun sejak pagi di Kota Palu
    Saya sedang membaca berita tentang banjir
    Pemerintah membahas anggaran penanggulangan bencana
    Banjir di kecamatan sebelah sudah surut
    Jalan utama kembali dibuka setelah longsor dibersihkan
    Terima kasih atas bantuan yang sudah kami terima
    Semoga para korban gempa diberi kekuatan
    Tolong jangan buang sampah ke sungai agar tidak banjir
    BMKG mencatat gempa magnitudo 4,2 tidak berpotensi tsunami
    Webinar mitigasi bencana akan diadakan hari Sabtu
    Relawan menyalurkan bantuan ke posko pengungsian kemarin
    Tolong bagikan info jadwal donor darah minggu depan
    Cuaca hari ini cerah dan angin sepoi-sepoi
    Film tentang tsunami itu sangat mengharukan
    Mahasiswa meneliti pola banjir di Makassar
    Warga sudah kembali ke rumah setelah air surut
    Kapan proyek tanggul sungai ini selesai dibangun
    Listrik sudah menyala kembali di seluruh kota
    Kami membuka donasi untuk pembangunan sekolah
    Latihan evakuasi gempa di kantor berjalan lancar
    Harga beras naik setelah musim hujan
    Banjir tahun lalu menjadi pelajaran bagi kita semua
    Petugas memasang rambu jalur evakuasi di pantai
    Tolong rekomendasi jas hujan yang bagus dong
    Macet banget gara-gara genangan air di jalan
    Berita longsor tadi pagi ternyata hoaks
    Bupati meninjau lokasi bekas kebakaran
    Tim SAR mendapat penghargaan dari gubernur
    Alhamdulillah semua keluarga kami selamat dan sehat
    Sekolah libur karena halaman tergenang air
    Buku tentang mitigasi gempa ini bagus sekali
    Gunung itu kini berstatus normal
    Stok obat di posko sudah mencukupi
    Kemarin ikut pelatihan pertolongan pertama, seru sekali
    Hujan bikin kangen kampung halaman
    Diskusi publik soal tata kota dan banjir malam ini
    min, tolong info jam buka kantor BPBD ya
    Jembatan darurat sudah bisa dilewati kendaraan kecil
    Kebakaran hutan tahun ini menurun dibanding tahun lalu
    Evakuasi sudah selesai dan semua warga aman
    """.strip().splitlines()

    os.makedirs("data", exist_ok=True)
    pd.DataFrame({
        "text": emergency + non_emergency,
        "label": ["Emergency"] * len(emergency) + ["Non-Emergency"] * len(non_emergency),
    }).to_csv("data/tweet_demo.csv", index=False)
    ```

```python
import pandas as pd

df = pd.read_csv("data/tweet_demo.csv")
print("Jumlah data:", len(df))
print(df["label"].value_counts().to_string())
print(df.sample(4, random_state=1).to_string(index=False))
```

Output:

```text
Jumlah data: 80
label
Emergency        40
Non-Emergency    40
                                                       text         label
               Tolong rekomendasi jas hujan yang bagus dong Non-Emergency
 Ada puluhan orang terjebak di masjid karena banjir bandang     Emergency
Jembatan putus, orang sakit di desa kami tidak bisa dirujuk     Emergency
                 Sekolah libur karena halaman tergenang air Non-Emergency
```

File `data/tweet_demo.csv` juga dipakai pada materi selanjutnya.

### 2.1 Mengubah label menjadi angka

```python
label2id = {"Non-Emergency": 0, "Emergency": 1}
id2label = {0: "Non-Emergency", 1: "Emergency"}

df["y"] = df["label"].map(label2id)
print(df.groupby("label")["y"].first().to_string())
```

Output:

```text
label
Emergency        1
Non-Emergency    0
```

### 2.2 Membagi data

```python
from sklearn.model_selection import train_test_split

train_df, sisa = train_test_split(
    df, test_size=0.3, stratify=df["y"], random_state=42)
val_df, test_df = train_test_split(
    sisa, test_size=0.5, stratify=sisa["y"], random_state=42)

for nama, d in [("train", train_df), ("validation", val_df), ("test", test_df)]:
    print(f"{nama:10s} {len(d):2d} data | Emergency: {d['y'].sum()}")
```

Output:

```text
train      56 data | Emergency: 28
validation 12 data | Emergency: 6
test       12 data | Emergency: 6
```

| Bagian | Kegunaan |
|---|---|
| Train | Memperbarui bobot model. |
| Validation | Memilih epoch dan hyperparameter. |
| Test | Evaluasi akhir; dipakai satu kali setelah semua keputusan dibuat. |

## 3. Tokenisasi

```python
import torch
from transformers import AutoTokenizer

NAMA_MODEL = "indobenchmark/indobert-base-p1"
REVISI = "refs/pr/5"          # versi dengan bobot safetensors

tokenizer = AutoTokenizer.from_pretrained(NAMA_MODEL)

panjang = train_df["text"].apply(lambda t: len(tokenizer(t)["input_ids"]))
print("Rata-rata token:", round(panjang.mean(), 1))
print("Token terpanjang:", panjang.max())
```

Output:

```text
Rata-rata token: 10.6
Token terpanjang: 15
```

Semua kalimat jauh lebih pendek daripada 32 token, jadi `max_length=32` aman untuk data ini. Tweet asli dapat lebih panjang; ulangi pemeriksaan ini pada data Anda.

### 3.1 Membuat DataLoader

`DataLoader` membagi data menjadi batch. Fungsi `collate` melakukan tokenisasi dan padding untuk setiap batch.

```python
from torch.utils.data import DataLoader

MAX_LENGTH = 32

def collate(baris):
    teks, y = zip(*baris)
    enc = tokenizer(list(teks), padding=True, truncation=True,
                    max_length=MAX_LENGTH, return_tensors="pt")
    enc["labels"] = torch.tensor(y)
    return enc

def buat_loader(d, batch_size=8, shuffle=False):
    data = list(zip(d["text"], d["y"]))
    return DataLoader(data, batch_size=batch_size, shuffle=shuffle,
                      collate_fn=collate)

batch = next(iter(buat_loader(train_df)))
for k, v in batch.items():
    print(f"{k:15s} {tuple(v.shape)}")
```

Output:

```text
input_ids       (8, 14)
token_type_ids  (8, 14)
attention_mask  (8, 14)
labels          (8,)
```

## 4. Memuat Model

```python
from transformers import AutoModelForSequenceClassification, set_seed

set_seed(42)

# Memakai GPU NVIDIA jika tersedia; jika tidak, memakai CPU
device = "cuda" if torch.cuda.is_available() else "cpu"

model = AutoModelForSequenceClassification.from_pretrained(
    NAMA_MODEL,
    revision=REVISI,
    use_safetensors=True,
    num_labels=2,
    id2label=id2label,
    label2id=label2id,
).to(device)

print("Device:", device)
print("Parameter yang dilatih:",
      f"{sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
```

Output:

```text
Device: cpu
Parameter yang dilatih: 124,442,882
```

Peringatan bahwa `classifier` baru diinisialisasi adalah hal normal, karena layer tersebut memang belum pernah dilatih.

## 5. Fungsi Evaluasi

```python
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, recall_score

def prediksi(model, d):
    """Mengembalikan probabilitas kelas Emergency."""
    model.eval()
    hasil = []
    with torch.no_grad():
        for batch in buat_loader(d, batch_size=16):
            batch = batch.to(device)
            batch.pop("labels")
            logits = model(**batch).logits
            hasil.append(logits.softmax(-1)[:, 1].cpu())
    return torch.cat(hasil).numpy()

def metrik(y, prob, ambang=0.5):
    pred = (prob >= ambang).astype(int)
    return {
        "accuracy": accuracy_score(y, pred),
        "recall_emergency": recall_score(y, pred),
        "macro_f1": f1_score(y, pred, average="macro"),
    }

awal = metrik(val_df["y"], prediksi(model, val_df))
print("Sebelum training:", {k: round(float(v), 3) for k, v in awal.items()})
```

Output:

```text
Sebelum training: {'accuracy': 0.5, 'recall_emergency': 1.0, 'macro_f1': 0.333}
```

Angka ini adalah titik awal sebelum model belajar.

## 6. Training Loop

```python
import copy
from torch.optim import AdamW
from transformers import get_linear_schedule_with_warmup

EPOCHS = 4
LR = 2e-5

set_seed(42)
train_loader = buat_loader(train_df, shuffle=True)
optimizer = AdamW(model.parameters(), lr=LR, weight_decay=0.01)
total_step = EPOCHS * len(train_loader)
scheduler = get_linear_schedule_with_warmup(
    optimizer, num_warmup_steps=int(0.1 * total_step),
    num_training_steps=total_step)

f1_terbaik, bobot_terbaik = -1, None

for epoch in range(1, EPOCHS + 1):
    model.train()
    total_loss = 0
    for batch in train_loader:
        batch = batch.to(device)
        optimizer.zero_grad()
        loss = model(**batch).loss            # forward + hitung loss
        loss.backward()                       # hitung gradien
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()                      # perbarui bobot
        scheduler.step()                      # perbarui learning rate
        total_loss += loss.item()

    m = metrik(val_df["y"], prediksi(model, val_df))
    print(f"Epoch {epoch} | loss train {total_loss / len(train_loader):.4f} "
          f"| val macro-F1 {m['macro_f1']:.3f} "
          f"| val recall Emergency {m['recall_emergency']:.3f}")

    if m["macro_f1"] > f1_terbaik:            # simpan checkpoint terbaik
        f1_terbaik = m["macro_f1"]
        bobot_terbaik = copy.deepcopy(model.state_dict())

model.load_state_dict(bobot_terbaik)
print("Macro-F1 validation terbaik:", round(float(f1_terbaik), 3))
```

Output:

```text
Epoch 1 | loss train 0.6032 | val macro-F1 0.916 | val recall Emergency 0.833
Epoch 2 | loss train 0.3161 | val macro-F1 1.000 | val recall Emergency 1.000
Epoch 3 | loss train 0.1174 | val macro-F1 1.000 | val recall Emergency 1.000
Epoch 4 | loss train 0.0532 | val macro-F1 1.000 | val recall Emergency 1.000
Macro-F1 validation terbaik: 1.0
```

### 6.1 Memahami setiap langkah

| Kode | Fungsi |
|---|---|
| `optimizer.zero_grad()` | Menghapus gradien dari batch sebelumnya. |
| `model(**batch).loss` | Menghitung prediksi dan cross-entropy loss. |
| `loss.backward()` | Menghitung gradien. |
| `clip_grad_norm_` | Membatasi gradien agar tidak terlalu besar. |
| `optimizer.step()` | Memperbarui bobot. |
| `scheduler.step()` | Menyesuaikan learning rate. |

Checkpoint dipilih dengan **validation**, bukan test. Jika test dipakai untuk memilih, hasil akhirnya menjadi terlalu optimistis.

## 7. Evaluasi pada Data Test

```python
from sklearn.metrics import classification_report, confusion_matrix

y_test = test_df["y"].to_numpy()
prob_test = prediksi(model, test_df)
pred_test = (prob_test >= 0.5).astype(int)

print(classification_report(
    y_test, pred_test, target_names=["Non-Emergency", "Emergency"], digits=3))
print("Confusion matrix (baris = aktual, kolom = prediksi):")
print(confusion_matrix(y_test, pred_test))
```

Output:

```text
               precision    recall  f1-score   support

Non-Emergency      0.750     1.000     0.857         6
    Emergency      1.000     0.667     0.800         6

     accuracy                          0.833        12
    macro avg      0.875     0.833     0.829        12
 weighted avg      0.875     0.833     0.829        12

Confusion matrix (baris = aktual, kolom = prediksi):
[[6 0]
 [2 4]]
```

Skor test lebih rendah daripada validation yang mencapai 1.000. Dua dari enam kalimat `Emergency` terlewat, atau disebut *false negative*. Perbedaan ini wajar pada data sekecil ini dan menunjukkan mengapa skor validation tidak boleh dilaporkan sebagai hasil akhir.

!!! warning "Jangan menarik kesimpulan dari 12 data"

    Test set di atas hanya memuat 12 kalimat. Satu kesalahan saja mengubah accuracy sekitar 8 poin persentase. Kalimatnya juga buatan dan mirip satu sama lain. Penelitian sesungguhnya memerlukan test set yang jauh lebih besar dan berasal dari data nyata.

### 7.1 Melihat prediksi yang paling ragu

```python
hasil = test_df[["text", "label"]].copy()
hasil["p_emergency"] = prob_test.round(3)
hasil["benar"] = pred_test == y_test
hasil["ragu"] = np.abs(prob_test - 0.5)

for _, r in hasil.sort_values("ragu").head(5).iterrows():
    tanda = "benar" if r["benar"] else "SALAH"
    print(f"{r['p_emergency']:.3f} | {tanda} | {r['label']:13s} | {r['text']}")
```

Output:

```text
0.488 | benar | Non-Emergency | Tolong jangan buang sampah ke sungai agar tidak banjir
0.485 | SALAH | Emergency     | Ada puluhan orang terjebak di masjid karena banjir bandang
0.559 | benar | Emergency     | Listrik padam dan pasien di klinik butuh oksigen
0.369 | benar | Non-Emergency | Alhamdulillah semua keluarga kami selamat dan sehat
0.294 | SALAH | Emergency     | Korban luka parah belum mendapat pertolongan medis
```

“Ada puluhan orang terjebak di masjid karena banjir bandang” berada sedikit di bawah ambang 0,5 sehingga terlewat. Pada penelitian ini, kesalahan seperti itu lebih berisiko daripada alarm palsu. Pemilihan ambang dibahas pada materi **Imbalanced Dataset**.

Membaca contoh secara langsung sering memberi petunjuk yang tidak terlihat dari angka metrik.

## 8. Mencoba Kalimat Baru

```python
def klasifikasi(teks):
    enc = tokenizer(teks, truncation=True, max_length=MAX_LENGTH,
                    return_tensors="pt").to(device)
    model.eval()
    with torch.no_grad():
        p = model(**enc).logits.softmax(-1)[0]
    i = int(p.argmax())
    return id2label[i], round(float(p[i]), 3)

for teks in [
    "Tolong, kami terjebak di lantai dua, air terus naik",
    "BMKG memprakirakan hujan ringan besok",
    "Anak saya demam tinggi di pengungsian, belum ada dokter",
    "Terima kasih, bantuan sudah kami terima",
]:
    print(klasifikasi(teks), "-", teks)
```

Output:

```text
('Emergency', 0.938) - Tolong, kami terjebak di lantai dua, air terus naik
('Non-Emergency', 0.931) - BMKG memprakirakan hujan ringan besok
('Emergency', 0.895) - Anak saya demam tinggi di pengungsian, belum ada dokter
('Non-Emergency', 0.51) - Terima kasih, bantuan sudah kami terima
```

Perhatikan kalimat terakhir. Labelnya tepat, tetapi keyakinannya hanya sekitar 0,51, artinya model hampir menebak. Model tampaknya masih bingung dengan kata *bantuan* yang muncul pada kedua kelas.

Angka di samping label adalah probabilitas dari model, bukan jaminan bahwa laporan tersebut benar.

## 9. Menyimpan dan Memuat Model

Simpan model **bersama tokenizer**:

```python
import os

FOLDER = "artifacts/indobert-emergency"
model.save_pretrained(FOLDER)
tokenizer.save_pretrained(FOLDER)

for f in sorted(os.listdir(FOLDER)):
    print(f"{f:25s} {os.path.getsize(f'{FOLDER}/{f}') / 1024**2:8.2f} MB")
```

Output:

```text
config.json                   0.00 MB
model.safetensors           474.73 MB
tokenizer.json                0.68 MB
tokenizer_config.json         0.00 MB
```

Uji bahwa hasilnya sama setelah dimuat kembali:

```python
model_baru = AutoModelForSequenceClassification.from_pretrained(FOLDER).to(device)
prob_baru = prediksi(model_baru, test_df)

print("Label tersimpan:", model_baru.config.id2label)
print("Prediksi sama  :", np.allclose(prob_test, prob_baru, atol=1e-5))
```

Output:

```text
Label tersimpan: {0: 'Non-Emergency', 1: 'Emergency'}
Prediksi sama  : True
```

Folder model berukuran ratusan MB, jadi jangan di-commit ke Git. Tambahkan `artifacts/` ke `.gitignore`.

## 10. Alternatif: Trainer dari Hugging Face

`Trainer` membungkus training loop sehingga kode lebih singkat. Memahami training loop manual tetap penting agar Anda mengetahui apa yang dikerjakan `Trainer`.

```python
from transformers import Trainer, TrainingArguments, DataCollatorWithPadding

class TweetDataset(torch.utils.data.Dataset):
    def __init__(self, d):
        self.enc = tokenizer(d["text"].tolist(), truncation=True,
                             max_length=MAX_LENGTH)
        self.y = d["y"].tolist()

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return {**{k: v[i] for k, v in self.enc.items()}, "labels": self.y[i]}

def compute_metrics(p):
    pred = p.predictions.argmax(-1)
    return {"macro_f1": f1_score(p.label_ids, pred, average="macro"),
            "recall_emergency": recall_score(p.label_ids, pred)}

args = TrainingArguments(
    output_dir="artifacts/trainer",
    num_train_epochs=4,
    learning_rate=2e-5,
    per_device_train_batch_size=8,
    weight_decay=0.01,
    eval_strategy="epoch",
    save_strategy="no",
    logging_strategy="no",
    report_to="none",
    disable_tqdm=True,
    use_cpu=(device == "cpu"),
    seed=42,
)

set_seed(42)
trainer = Trainer(
    model=AutoModelForSequenceClassification.from_pretrained(
        NAMA_MODEL, revision=REVISI, use_safetensors=True,
        num_labels=2, id2label=id2label, label2id=label2id),
    args=args,
    train_dataset=TweetDataset(train_df),
    eval_dataset=TweetDataset(val_df),
    data_collator=DataCollatorWithPadding(tokenizer),
    compute_metrics=compute_metrics,
)
trainer.train()

m = trainer.evaluate()
print("Trainer, macro-F1 validation:", round(float(m["eval_macro_f1"]), 3))
print("Trainer, recall Emergency   :", round(float(m["eval_recall_emergency"]), 3))
```

Output:

```text
{'eval_loss': '0.5217', 'eval_macro_f1': '0.9161', 'eval_recall_emergency': '0.8333', 'eval_runtime': '0.066', 'eval_samples_per_second': '181.9', 'eval_steps_per_second': '30.31', 'epoch': '1'}
{'eval_loss': '0.2541', 'eval_macro_f1': '1', 'eval_recall_emergency': '1', 'eval_runtime': '0.0492', 'eval_samples_per_second': '244.1', 'eval_steps_per_second': '40.69', 'epoch': '2'}
{'eval_loss': '0.1683', 'eval_macro_f1': '0.9161', 'eval_recall_emergency': '0.8333', 'eval_runtime': '0.0495', 'eval_samples_per_second': '242.5', 'eval_steps_per_second': '40.41', 'epoch': '3'}
{'eval_loss': '0.1388', 'eval_macro_f1': '0.9161', 'eval_recall_emergency': '0.8333', 'eval_runtime': '0.0494', 'eval_samples_per_second': '242.9', 'eval_steps_per_second': '40.48', 'epoch': '4'}
{'train_runtime': '6.517', 'train_samples_per_second': '34.37', 'train_steps_per_second': '4.296', 'train_loss': '0.3379', 'epoch': '4'}
{'eval_loss': '0.1388', 'eval_macro_f1': '0.9161', 'eval_recall_emergency': '0.8333', 'eval_runtime': '0.0476', 'eval_samples_per_second': '252.2', 'eval_steps_per_second': '42.03', 'epoch': '4'}
Trainer, macro-F1 validation: 0.916
Trainer, recall Emergency   : 0.833
```

Baris yang diawali `{` adalah log otomatis setiap epoch. Hasil `Trainer` dapat sedikit berbeda dari training loop manual karena urutan pengacakan dan pengaturan bawaannya tidak sama persis.

## 11. Memilih Hyperparameter

| Hyperparameter | Nilai awal | Coba juga | Catatan |
|---|---|---|---|
| Learning rate | `2e-5` | `3e-5`, `5e-5` | Terlalu besar membuat training tidak stabil. |
| Batch size | 16 | 8, 32 | Kecilkan jika memori GPU penuh. |
| Epoch | 3–4 | 2–5 | Pantau skor validation. |
| Max length | 64–128 | Sesuai data | Periksa distribusi panjang token. |
| Weight decay | 0.01 | 0–0.1 | Membantu regularisasi. |

Ubah **satu faktor dalam satu waktu** agar penyebab perubahan hasil dapat diketahui.

## 12. Mengenali Overfitting

| Loss train | Skor validation | Kemungkinan |
|---|---|---|
| Turun | Naik | Model belajar dengan baik. |
| Turun terus | Turun atau berhenti | Overfitting. |
| Tetap tinggi | Tetap rendah | Underfitting, learning rate kurang tepat, atau label bermasalah. |

Cara mengurangi overfitting: tambah data, kurangi epoch, gunakan early stopping, dan perbaiki kualitas label.

## 13. Masalah yang Sering Terjadi

| Gejala | Solusi |
|---|---|
| `CUDA out of memory` | Kecilkan batch size atau `max_length`. |
| Loss tidak turun | Periksa label, learning rate, dan pasangan tokenizer–model. |
| Semua prediksi satu kelas | Periksa keseimbangan kelas dan urutan label. |
| Hasil selalu berubah | Tetapkan seed dan laporkan rata-rata beberapa seed. |
| Skor nyaris sempurna | Periksa duplikasi antara train dan test. |
| Error `weights_only` | Gunakan `revision` dengan bobot safetensors seperti pada Bagian 4. |

## 14. Latihan

### Latihan 1 — Learning rate

Latih ulang dengan `LR = 5e-5` dan `LR = 1e-6`. Bandingkan loss setiap epoch.

### Latihan 2 — Menambah data

Tulis sepuluh kalimat baru, lima untuk setiap kelas, dengan gaya bahasa informal. Tambahkan ke data **train**, lalu latih ulang.

### Latihan 3 — Membekukan IndoBERT

Bekukan bobot IndoBERT sebelum training, lalu bandingkan hasilnya:

```python
for p in model.bert.parameters():
    p.requires_grad = False
```

??? tip "Petunjuk"

    Hanya layer klasifikasi yang belajar. Anda mungkin memerlukan learning rate lebih besar, misalnya `1e-3`, dan lebih banyak epoch.

### Latihan 4 — Mencari kelemahan model

Tulis lima kalimat yang menurut Anda dapat mengecoh model, misalnya sindiran atau kutipan berita. Catat mana yang salah.

## 15. Checklist Penguasaan

- [ ] Saya dapat membagi data dengan stratifikasi.
- [ ] Saya memahami isi satu batch.
- [ ] Saya dapat menjelaskan setiap langkah training loop.
- [ ] Saya memilih checkpoint memakai validation, bukan test.
- [ ] Saya dapat membaca classification report dan confusion matrix.
- [ ] Saya menyimpan model bersama tokenizer.
- [ ] Saya memahami keterbatasan hasil dari dataset kecil.

## 16. Ringkasan

- Fine-tuning memperbarui IndoBERT sedikit demi sedikit dan melatih layer klasifikasi dari awal.
- Gunakan learning rate kecil dan sedikit epoch.
- Validation dipakai untuk memilih model; test dipakai untuk evaluasi akhir.
- Simpan bobot, konfigurasi label, dan tokenizer dalam satu folder.
- Hasil di materi ini berasal dari data buatan yang kecil, bukan hasil penelitian.
- Langkah berikutnya adalah **Eksperimen Penelitian**: membandingkan IndoBERT dengan baseline secara adil.

## Referensi

- Devlin, J., dkk. (2019). *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding*. NAACL.
- Wilie, B., dkk. (2020). *IndoNLU: Benchmark and Resources for Evaluating Indonesian Natural Language Understanding*. AACL-IJCNLP.
- Dokumentasi Hugging Face Transformers: *Text classification* dan *Trainer*.
