# Dataset Penelitian

Model hanya sebaik data yang dipelajarinya. Materi ini membahas cara merancang, membersihkan, membagi, dan mendokumentasikan dataset tweet bencana secara bertanggung jawab.

## Tujuan Pembelajaran

Setelah mempelajari materi ini, Anda diharapkan mampu:

1. Menentukan kebutuhan data dari pertanyaan penelitian.
2. Memilih sumber data dan memahami batasan penggunaannya.
3. Merancang skema dataset.
4. Melindungi data pribadi.
5. Menghapus duplikat dan teks yang hampir sama.
6. Mencegah kebocoran data saat pembagian dataset.
7. Membuat dokumentasi dataset.

## Prasyarat

- Materi **Text Processing**, **Regex**, dan **Eksperimen Penelitian**.

```bash
pip install pandas scikit-learn
```

## 1. Alur Pembuatan Dataset

```text
Pertanyaan penelitian
        ↓
Kriteria data (inklusi dan eksklusi)
        ↓
Pengumpulan sesuai izin
        ↓
Anonimisasi
        ↓
Pembersihan dan deduplikasi
        ↓
Anotasi
        ↓
Audit kualitas
        ↓
Pembagian train / validation / test
        ↓
Dokumentasi
```

## 2. Menentukan Kriteria Data

Tulis kriteria sebelum mengumpulkan data:

| Kriteria | Contoh inklusi | Contoh eksklusi |
|---|---|---|
| Bahasa | Bahasa Indonesia, termasuk informal | Seluruhnya bahasa asing |
| Topik | Banjir, gempa, longsor | Kiasan seperti “banjir promo” |
| Waktu | Selama dan setelah kejadian | Di luar periode penelitian |
| Isi | Memiliki teks yang dapat dibaca | Hanya URL atau gambar |
| Keunikan | Unggahan asli | Repost dan spam |

## 3. Sumber Data

| Sumber | Kelebihan | Hal yang perlu diperiksa |
|---|---|---|
| API resmi X/Twitter | Data terbaru dan sesuai kebutuhan | Biaya, kuota, dan aturan penyimpanan serta pembagian |
| Dataset publik | Cepat dipakai dan mudah dibandingkan | Lisensi, bahasa, dan kualitas label |
| Data mitra atau lembaga | Relevan dengan kebutuhan nyata | Izin tertulis dan kerahasiaan |
| Data buatan | Aman untuk belajar | Tidak mewakili kondisi nyata |

Aturan platform dapat berubah. Baca ketentuan yang berlaku saat Anda mengumpulkan data, dan catat tanggal pemeriksaannya. Unggahan yang bersifat publik tidak otomatis bebas disebarkan ulang.

### 3.1 Contoh query pencarian

```text
(banjir OR longsor OR gempa) (tolong OR bantuan OR evakuasi OR terjebak) lang:in -is:retweet
```

Kode bahasa Indonesia pada X adalah `in`, bukan `id`.

!!! warning "Bias kata kunci"

    Jika Anda hanya mencari tweet dengan kata *tolong*, permintaan bantuan seperti “Air sudah sampai atap dan kami belum dijemput” tidak akan masuk. Model kemudian belajar bahwa semua permintaan bantuan memuat *tolong*. Kombinasikan beberapa kelompok kata kunci, dan ambil juga sampel tanpa kata permintaan.

### 3.2 Mengambil data lewat API resmi

Fungsi berikut memakai endpoint *recent search* X API v2. Hasil API datang per halaman, jadi kita terus meminta halaman berikutnya selama `next_token` tersedia.

```python
import time
import httpx

URL = "https://api.x.com/2/tweets/search/recent"

def ambil_tweet(client, query, maks=200):
    """Ambil tweet halaman demi halaman sampai jumlah maksimal tercapai."""
    hasil, token = [], None
    while len(hasil) < maks:
        params = {"query": query, "max_results": 100,
                  "tweet.fields": "created_at,author_id,lang"}
        if token:
            params["next_token"] = token
        r = client.get(URL, params=params)
        if r.status_code == 429:                    # kuota habis, tunggu dulu
            reset = int(r.headers.get("x-rate-limit-reset", time.time() + 60))
            time.sleep(max(reset - time.time(), 1))
            continue
        r.raise_for_status()
        isi = r.json()
        hasil += isi.get("data", [])
        token = isi.get("meta", {}).get("next_token")
        if token is None:
            break
    return hasil[:maks]
```

Kita uji dahulu memakai **server tiruan**, sehingga tidak memerlukan token dan tidak menghabiskan kuota:

```python
def server_tiruan(request):
    halaman_2 = "next_token" in request.url.params
    awal = 3 if halaman_2 else 1
    data = [{"id": str(i), "author_id": f"u{i}", "lang": "in",
             "created_at": "2026-01-10T06:00:00Z",
             "text": f"Contoh tweet {i}"} for i in range(awal, awal + 2)]
    return httpx.Response(200, json={
        "data": data, "meta": {} if halaman_2 else {"next_token": "abc"}})

with httpx.Client(transport=httpx.MockTransport(server_tiruan)) as client:
    tweet = ambil_tweet(client, "banjir -is:retweet")

print("Jumlah tweet:", len(tweet))
print([t["text"] for t in tweet])
```

Output:

```text
Jumlah tweet: 4
['Contoh tweet 1', 'Contoh tweet 2', 'Contoh tweet 3', 'Contoh tweet 4']
```

Untuk mengambil data sungguhan, simpan token di environment variable, lalu ganti client-nya:

```python title="contoh_penggunaan.py"
import os

headers = {"Authorization": f"Bearer {os.environ['X_BEARER_TOKEN']}"}
with httpx.Client(headers=headers, timeout=30) as client:
    tweet = ambil_tweet(client, "(banjir OR longsor) lang:in -is:retweet")
```

Catat query, waktu pengambilan, dan jumlah hasilnya. Endpoint ini hanya menjangkau tweet beberapa hari terakhir, sehingga pengumpulan perlu dijadwalkan selama kejadian. Nama endpoint, kuota, dan biaya dapat berubah; periksa dokumentasi resmi sebelum memulai.

## 4. Skema Dataset

| Kolom | Tipe | Keterangan |
|---|---|---|
| `id` | teks | ID internal, bukan ID akun |
| `user_hash` | teks | Penanda pengguna yang sudah disamarkan |
| `created_at` | waktu | Waktu unggahan |
| `event` | teks | Kejadian, misalnya `banjir_a` |
| `text` | teks | Teks yang sudah disamarkan |
| `label` | teks | `Emergency` atau `Non-Emergency` |

Kita buat data mentah kecil sebagai contoh. Semua akun, nomor, dan tautannya fiktif:

```python
import pandas as pd

raw = pd.DataFrame([
    ("t01", "warga_a", "2026-01-10 06:10", "banjir_a", "Tolong @posko_demo rumah kami terendam! Hub 081200000001"),
    ("t02", "warga_b", "2026-01-10 06:12", "banjir_a", "tolong @posko_demo rumah kami terendam hub 081200000001 https://contoh.id/a"),
    ("t03", "berita_x", "2026-01-10 07:00", "banjir_a", "Banjir merendam tiga kelurahan sejak dini hari"),
    ("t04", "berita_y", "2026-01-10 07:05", "banjir_a", "Banjir merendam 3 kelurahan sejak dini hari"),
    ("t05", "warga_c", "2026-01-10 07:30", "banjir_a", "Butuh perahu untuk lansia di RT 02"),
    ("t06", "warga_d", "2026-02-02 13:00", "gempa_b", "Kami butuh tenda dan selimut malam ini"),
    ("t07", "warga_d", "2026-02-02 13:20", "gempa_b", "Masih menunggu tenda, anak-anak kedinginan"),
    ("t08", "warga_e", "2026-02-02 14:00", "gempa_b", "   "),
    ("t09", "warga_f", "2026-02-02 15:00", "gempa_b", "Gempanya terasa sampai kantor, semoga semua aman"),
    ("t10", "warga_g", "2026-03-05 09:00", "longsor_c", "Jalan ke dusun tertutup longsor, ada orang sakit"),
], columns=["id", "user", "created_at", "event", "text"])
raw["created_at"] = pd.to_datetime(raw["created_at"])

print("Jumlah baris:", len(raw))
print(raw["event"].value_counts().to_string())
```

Output:

```text
Jumlah baris: 10
event
banjir_a     5
gempa_b      4
longsor_c    1
```

## 5. Audit Awal

Periksa kondisi data sebelum mengubah apa pun:

```python
print("Teks kosong      :", (raw["text"].str.strip() == "").sum())
print("Duplikat persis  :", raw["text"].duplicated().sum())
print("Memuat URL       :", raw["text"].str.contains(r"https?://").sum())
print("Memuat mention   :", raw["text"].str.contains(r"@\w+").sum())
print("Memuat no. telp  :", raw["text"].str.contains(r"\b08\d{8,11}\b").sum())
```

Output:

```text
Teks kosong      : 1
Duplikat persis  : 0
Memuat URL       : 1
Memuat mention   : 2
Memuat no. telp  : 2
```

Hasil “duplikat persis” adalah 0. Namun, `t01` dan `t02` jelas hampir sama. Kita tangani pada Bagian 7.

## 6. Melindungi Data Pribadi

Permintaan bantuan sering memuat nama, nomor telepon, dan alamat. Prinsipnya:

- kumpulkan hanya data yang diperlukan;
- samarkan identitas sebelum anotasi;
- batasi akses ke data mentah;
- jangan menampilkan tweet asli dalam publikasi tanpa pertimbangan etis, karena teksnya dapat dicari kembali;
- ikuti peraturan yang berlaku, termasuk UU Pelindungan Data Pribadi, dan mintalah peninjauan etik jika institusi Anda mewajibkannya.

### 6.1 Menyamarkan pengguna

```python
import hashlib
import hmac

# Contoh saja. Pada proyek nyata, simpan kunci acak di environment variable.
KUNCI = b"kunci-contoh-jangan-dipakai"

def samarkan_user(user):
    return hmac.new(KUNCI, user.encode(), hashlib.sha256).hexdigest()[:10]

print("warga_d ->", samarkan_user("warga_d"))
print("warga_d ->", samarkan_user("warga_d"), "(selalu sama)")
print("warga_e ->", samarkan_user("warga_e"))
```

Output:

```text
warga_d -> a6f215a5d5
warga_d -> a6f215a5d5 (selalu sama)
warga_e -> 91da3fb703
```

Pengguna yang sama selalu mendapat kode yang sama, sehingga kita tetap dapat mengelompokkan datanya. Kunci rahasia diperlukan karena hash biasa mudah ditebak dengan mencoba daftar nama akun. Selama kunci masih ada, data ini tergolong **pseudonim**, belum sepenuhnya anonim.

### 6.2 Menyamarkan isi teks

```python
import re

def samarkan_teks(teks):
    teks = re.sub(r"https?://\S+", "[URL]", teks)
    teks = re.sub(r"@\w+", "[USER]", teks)
    teks = re.sub(r"(?:\+62|\b0)8\d{8,11}\b", "[TELP]", teks)
    return re.sub(r"\s+", " ", teks).strip()

data = raw.copy()
data["user_hash"] = data["user"].map(samarkan_user)
data["text"] = data["text"].map(samarkan_teks)
data = data.drop(columns="user")
data = data[data["text"] != ""].reset_index(drop=True)

print("Sisa baris:", len(data))
print(data[["id", "text"]].head(3).to_string(index=False))
```

Output:

```text
Sisa baris: 9
 id                                               text
t01      Tolong [USER] rumah kami terendam! Hub [TELP]
t02 tolong [USER] rumah kami terendam hub [TELP] [URL]
t03     Banjir merendam tiga kelurahan sejak dini hari
```

Regex tidak dapat menemukan semua nama orang dan alamat. Pemeriksaan manual tetap diperlukan.

## 7. Menghapus Teks yang Hampir Sama

Berita yang sama sering disalin dengan sedikit perubahan. Kita gunakan TF-IDF berbasis karakter dan cosine similarity:

```python
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
sim = cosine_similarity(vec.fit_transform(data["text"].str.lower()))

AMBANG = 0.7
for i in range(len(data)):
    for j in range(i + 1, len(data)):
        if sim[i, j] >= AMBANG:
            print(f"{sim[i, j]:.2f} | {data.id[i]}: {data.text[i]}")
            print(f"     | {data.id[j]}: {data.text[j]}")
```

Output:

```text
0.86 | t01: Tolong [USER] rumah kami terendam! Hub [TELP]
     | t02: tolong [USER] rumah kami terendam hub [TELP] [URL]
0.92 | t03: Banjir merendam tiga kelurahan sejak dini hari
     | t04: Banjir merendam 3 kelurahan sejak dini hari
```

Simpan satu data dari setiap pasangan:

```python
buang = {j for i in range(len(data)) for j in range(i + 1, len(data))
         if sim[i, j] >= AMBANG}
bersih = data.drop(index=list(buang)).reset_index(drop=True)

print("Sebelum:", len(data), "| Sesudah:", len(bersih))
print("ID tersisa:", bersih["id"].tolist())
```

Output:

```text
Sebelum: 9 | Sesudah: 7
ID tersisa: ['t01', 't03', 't05', 't06', 't07', 't09', 't10']
```

Ambang 0,7 hanya contoh. Periksa beberapa pasangan di sekitar ambang untuk menentukan nilai yang cocok bagi data Anda.

> Cara ini membandingkan semua pasangan sehingga lambat untuk ratusan ribu data. Untuk data besar, gunakan teknik seperti MinHash LSH.

## 8. Membagi Dataset tanpa Kebocoran

**Data leakage** terjadi ketika informasi dari data test ikut dipelajari saat training. Akibatnya, skor terlihat lebih tinggi daripada kemampuan sebenarnya.

| Strategi | Mencegah | Kapan dipakai |
|---|---|---|
| Acak berstratifikasi | Ketimpangan kelas antarbagian | Data independen |
| Berdasarkan pengguna | Gaya bahasa pengguna bocor | Banyak unggahan per pengguna |
| Berdasarkan kejadian | Nama tempat dan detail kejadian bocor | Menguji bencana baru |
| Berdasarkan waktu | Informasi masa depan bocor | Meniru penggunaan nyata |

Untuk sistem tanggap bencana, pertanyaan pentingnya adalah: *apakah model tetap bekerja pada bencana berikutnya?* Karena itu, pembagian berdasarkan kejadian sangat berguna.

```python
from sklearn.model_selection import GroupShuffleSplit

gss = GroupShuffleSplit(n_splits=1, test_size=1, random_state=42)
tr, te = next(gss.split(bersih, groups=bersih["event"]))

event_train = set(bersih.loc[tr, "event"])
event_test = set(bersih.loc[te, "event"])

print("Kejadian train:", sorted(event_train))
print("Kejadian test :", sorted(event_test))
print("Tumpang tindih:", event_train & event_test or "tidak ada")
```

Output:

```text
Kejadian train: ['gempa_b', 'longsor_c']
Kejadian test : ['banjir_a']
Tumpang tindih: tidak ada
```

Bedakan `test_size=1` dan `test_size=1.0`. Bilangan bulat `1` berarti satu kelompok kejadian.

### 8.1 Pemeriksaan kebocoran otomatis

```python
def cek_kebocoran(train, test):
    for kolom in ["id", "text", "user_hash"]:
        sama = set(train[kolom]) & set(test[kolom])
        print(f"{kolom:10s}: {'AMAN' if not sama else f'BOCOR ({len(sama)})'}")

print("Pembagian per kejadian:")
cek_kebocoran(bersih.iloc[tr], bersih.iloc[te])

print("Pembagian asal potong:")
cek_kebocoran(bersih.iloc[:4], bersih.iloc[4:])
```

Output:

```text
Pembagian per kejadian:
id        : AMAN
text      : AMAN
user_hash : AMAN
Pembagian asal potong:
id        : AMAN
text      : AMAN
user_hash : BOCOR (1)
```

Pada pembagian asal potong, pengguna yang sama muncul di train dan test. Model dapat mengenali gaya bahasa atau topik pengguna tersebut, sehingga skornya kurang dapat dipercaya.

## 9. Berapa Banyak Data yang Dibutuhkan?

Tidak ada satu angka yang berlaku untuk semua penelitian. Cara praktisnya adalah membuat **learning curve**: latih model dengan jumlah data yang terus bertambah, lalu lihat apakah skor masih naik.

```python
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, learning_curve
from sklearn.pipeline import make_pipeline

demo = pd.read_csv("data/tweet_demo.csv")
model = make_pipeline(TfidfVectorizer(), LogisticRegression(max_iter=1000))

ukuran, _, skor = learning_curve(
    model, demo["text"], demo["label"],
    train_sizes=[16, 32, 48, 64], scoring="f1_macro",
    cv=StratifiedKFold(5, shuffle=True, random_state=42),
    shuffle=True, random_state=42)

for n, s in zip(ukuran, skor.mean(axis=1)):
    print(f"{n:3d} data train | macro-F1 {s:.3f} " + "#" * int(s * 30))
```

Output:

```text
 16 data train | macro-F1 0.534 ################
 32 data train | macro-F1 0.718 #####################
 48 data train | macro-F1 0.832 ########################
 64 data train | macro-F1 0.874 ##########################
```

Pada data latihan ini kurva masih naik.

- Kurva masih naik: tambahan data kemungkinan masih membantu.
- Kurva mendatar: perbaiki kualitas label atau modelnya.

Untuk data test, pastikan jumlah contoh `Emergency` cukup banyak. Jika hanya ada 10 contoh, satu kesalahan sudah mengubah recall sebesar 10 poin persentase.

## 10. Statistik Deskriptif

Tampilkan ringkasan dataset dalam laporan:

```python
demo["jumlah_kata"] = demo["text"].str.split().str.len()
print(demo.groupby("label")["jumlah_kata"]
      .agg(["count", "mean", "min", "max"]).round(1).to_string())
```

Output:

```text
               count  mean  min  max
label
Emergency         40   8.6    7   11
Non-Emergency     40   6.8    5    9
```

Pada data latihan, kalimat `Emergency` sedikit lebih panjang. Periksa apakah panjang teks sangat berbeda antarkelas. Jika ya, model dapat menebak dari panjang teks, bukan dari maknanya.

## 11. Dokumentasi Dataset

Dokumentasi membantu orang lain memahami isi dan batas pemakaian data. Contoh kerangka `data/README.md`:

```markdown
# Dataset Tweet Bencana

## Ringkasan
- Tujuan:
- Jumlah data dan distribusi kelas:
- Periode dan jenis kejadian:

## Pengumpulan
- Sumber, query, dan tanggal pengambilan:
- Kriteria inklusi dan eksklusi:

## Anotasi
- Jumlah annotator dan pedoman:
- Nilai kesepakatan (kappa):

## Privasi dan etika
- Cara penyamaran:
- Siapa yang boleh mengakses:

## Keterbatasan
- Bias yang diketahui:
- Penggunaan yang tidak disarankan:
```

### 11.1 Mencatat versi file

Checksum membuktikan bahwa file yang dipakai benar-benar sama:

```python
with open("data/tweet_demo.csv", "rb") as f:
    print("SHA-256:", hashlib.sha256(f.read()).hexdigest())
```

Output:

```text
SHA-256: 5bc2b5735b038c5ac72200d6e47d7e85008b717e0c71f9aeed010f8c8bbe639a
```

Jika satu huruf saja berubah, nilai checksum ikut berubah. Catat nilai ini bersama hasil eksperimen.

## 12. Kesalahan Umum

1. Mengumpulkan data hanya dengan satu kata kunci.
2. Membagi data sebelum menghapus teks yang hampir sama.
3. Membagikan data mentah yang memuat identitas.
4. Mengabaikan ketentuan platform.
5. Tidak mencatat tanggal dan query pengambilan data.
6. Hanya memakai satu kejadian, lalu mengklaim model berlaku untuk semua bencana.

## 13. Latihan

### Latihan 1 — Kriteria

Tulis tiga kriteria inklusi dan tiga kriteria eksklusi untuk penelitian Anda.

### Latihan 2 — Menguji regex

Uji `samarkan_teks()` pada nomor `+6281200000001` dan `0812-0000-0001`. Mana yang gagal disamarkan? Perbaiki polanya.

??? tip "Petunjuk"

    Nomor yang memakai tanda hubung tidak cocok dengan pola `\d{8,11}`. Izinkan karakter `-` atau spasi di antara angka.

### Latihan 3 — Ambang kemiripan

Ubah `AMBANG` menjadi 0,3 dan 0,95. Data mana yang ikut terhapus atau lolos?

### Latihan 4 — Strategi pembagian

Dataset Anda berisi banjir tahun 2024, 2025, dan 2026. Bagaimana cara menguji kesiapan model untuk kejadian mendatang?

??? success "Kunci jawaban"

    Latih dengan data 2024, gunakan 2025 sebagai validation, dan uji pada 2026. Urutan waktu tetap terjaga.

## 14. Checklist Penguasaan

- [ ] Saya menulis kriteria data sebelum pengumpulan.
- [ ] Saya memeriksa ketentuan dan lisensi sumber data.
- [ ] Saya dapat mengambil data per halaman dan menangani batas kuota.
- [ ] Saya menyamarkan data pribadi.
- [ ] Saya menghapus duplikat dan teks yang hampir sama.
- [ ] Saya memilih strategi pembagian yang sesuai tujuan.
- [ ] Saya memeriksa kebocoran data.
- [ ] Saya mendokumentasikan dataset dan versinya.

## 15. Ringkasan

- Dataset dirancang berdasarkan pertanyaan penelitian.
- Data publik tetap memiliki aturan dan risiko privasi.
- Teks yang hampir sama harus ditangani sebelum pembagian data.
- Pembagian per kejadian atau waktu lebih mendekati penggunaan nyata.
- Dokumentasi membuat penelitian dapat dipahami dan diperiksa.
- Langkah berikutnya adalah **Data Annotation**, yaitu memberi label secara konsisten.

## Referensi

- Gebru, T., dkk. (2021). *Datasheets for Datasets*. Communications of the ACM.
- Bender, E. M., & Friedman, B. (2018). *Data Statements for Natural Language Processing*. TACL.
