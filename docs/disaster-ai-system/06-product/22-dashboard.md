# Dashboard Informasi Bencana

REST API menghasilkan JSON yang mudah dibaca program, tetapi kurang nyaman untuk manusia. **Dashboard** menyajikan prediksi dalam bentuk ringkasan, grafik, dan daftar laporan. Pada materi ini kita membuatnya dengan **Streamlit**, sehingga cukup memakai Python.

## Tujuan Pembelajaran

Setelah mempelajari materi ini, Anda diharapkan mampu:

1. Merancang dashboard berdasarkan kebutuhan pengguna.
2. Mengirim teks ke REST API dan menyimpan hasilnya.
3. Mengolah prediksi menjadi ringkasan dengan pandas.
4. Membuat dashboard Streamlit dengan filter, metrik, grafik, dan tabel.
5. Menangani kondisi saat API tidak aktif.
6. Menguji dashboard secara otomatis.
7. Menampilkan prediksi secara bertanggung jawab.

## Prasyarat

- REST API dari materi sebelumnya.
- File `data/tweet_demo.csv`.

```bash
pip install streamlit pandas httpx
```

## 1. Mulai dari Pengguna

Sebelum membuat grafik, tentukan siapa yang memakai dashboard dan keputusan apa yang harus mereka ambil.

| Pengguna | Pertanyaan | Komponen |
|---|---|---|
| Petugas | Laporan mana yang harus dibaca dahulu? | Daftar prioritas |
| Koordinator | Apakah laporan sedang meningkat? | Grafik per jam |
| Peneliti | Di mana model ragu? | Daftar yang perlu ditinjau |

Komponen yang tidak membantu menjawab pertanyaan sebaiknya tidak ditampilkan.

### 1.1 Arsitektur

```text
Laporan (CSV / database)
        ↓
Skrip prediksi ──► REST API ──► IndoBERT
        ↓
Hasil prediksi (CSV / database)
        ↓
Dashboard Streamlit
        ↓
Petugas meninjau dan memverifikasi
```

Dashboard tidak memuat model secara langsung. Dengan begitu, model dapat diperbarui tanpa mengubah dashboard.

## 2. Menyiapkan Data Prediksi

Pastikan API menyala di terminal lain:

```bash
uvicorn src.api.main:app
```


Skrip berikut mengirim 80 kalimat latihan ke API dalam beberapa batch, lalu menyimpan hasilnya. Waktu laporan dibuat acak untuk **simulasi**.

```python title="scripts/buat_prediksi.py"
import httpx
import numpy as np
import pandas as pd

API_URL = "http://127.0.0.1:8000"

df = pd.read_csv("data/tweet_demo.csv")[["text"]]
hasil = []
with httpx.Client(base_url=API_URL, timeout=30) as client:
    for i in range(0, len(df), 32):                 # batas API: 32 teks
        r = client.post("/predict/batch",
                        json={"texts": df["text"][i:i + 32].tolist()})
        r.raise_for_status()
        hasil += r.json()

rng = np.random.default_rng(42)
df = pd.concat([df, pd.DataFrame(hasil)], axis=1)
df.insert(0, "waktu", pd.Timestamp("2026-01-10 06:00")
          + pd.to_timedelta(rng.integers(0, 6 * 60, len(df)), unit="min"))
df = df.sort_values("waktu").reset_index(drop=True)
df.to_csv("data/prediksi_demo.csv", index=False)

print("Tersimpan:", len(df), "laporan")
print(df[["waktu", "label", "prob_emergency"]].head(4).to_string(index=False))
```

Output:

```text
Tersimpan: 80 laporan
              waktu         label  prob_emergency
2026-01-10 06:15:00 Non-Emergency          0.2912
2026-01-10 06:22:00     Emergency          0.9141
2026-01-10 06:24:00 Non-Emergency          0.1256
2026-01-10 06:27:00 Non-Emergency          0.3688
```

## 3. Mengolah Data

Pisahkan logika pengolahan dari tampilan agar mudah diuji. Simpan sebagai `src/dashboard/olah.py`:

```python title="src/dashboard/olah.py"
import pandas as pd

BATAS_RAGU = (0.3, 0.7)


def muat(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["waktu"])
    df["perlu_tinjau"] = df["prob_emergency"].between(*BATAS_RAGU)
    return df


def saring(df: pd.DataFrame, min_prob: float = 0.0, kata: str = "") -> pd.DataFrame:
    hasil = df[df["prob_emergency"] >= min_prob]
    if kata.strip():
        hasil = hasil[hasil["text"].str.contains(kata.strip(), case=False, regex=False)]
    return hasil.sort_values("prob_emergency", ascending=False)


def ringkasan(df: pd.DataFrame) -> dict:
    return {
        "total": len(df),
        "emergency": int((df["label"] == "Emergency").sum()),
        "perlu_tinjau": int(df["perlu_tinjau"].sum()),
    }


def per_jam(df: pd.DataFrame) -> pd.DataFrame:
    return (df.groupby([df["waktu"].dt.strftime("%H:00"), "label"])
            .size().unstack(fill_value=0))
```

`regex=False` membuat kata pencarian diperlakukan sebagai teks biasa. Tanpa itu, mengetik `(` dapat menyebabkan error.

### 3.1 Mencoba fungsi

```python
from src.dashboard.olah import muat, per_jam, ringkasan, saring

data = muat("data/prediksi_demo.csv")
print(ringkasan(data))
```

Output:

```text
{'total': 80, 'emergency': 39, 'perlu_tinjau': 8}
```

```python
print(per_jam(data).to_string())
```

Output:

```text
label  Emergency  Non-Emergency
waktu
06:00          5              7
07:00          5              4
08:00          7             11
09:00          8              2
10:00          8             12
11:00          6              5
```

```python
print("Prioritas teratas:")
for _, r in saring(data).head(5).iterrows():
    print(f"{r['prob_emergency']:.3f}  {r['text']}")

print("\nPencarian 'perahu':", len(saring(data, kata="perahu")), "laporan")
```

Output:

```text
Prioritas teratas:
0.946  Rumah kami hanyut, kami berlindung di atas pohon
0.944  Kami terjebak di atap rumah, tolong kirim perahu karet
0.940  Butuh tenda, kami tidur di pinggir jalan setelah gempa
0.937  Siapa pun yang punya perahu, tolong jemput keluarga kami
0.936  Jembatan putus, orang sakit di desa kami tidak bisa dirujuk

Pencarian 'perahu': 4 laporan
```

## 4. Membuat Dashboard

Simpan sebagai `src/dashboard/app.py`:

```python title="src/dashboard/app.py"
import os
import sys
from pathlib import Path

import httpx
import streamlit as st

sys.path.append(str(Path(__file__).resolve().parents[2]))
from src.dashboard.olah import muat, per_jam, ringkasan, saring  # noqa: E402

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="Dashboard Bencana", layout="wide")
st.title("Dashboard Laporan Bencana")
st.warning("Label berasal dari prediksi model dan belum diverifikasi. "
           "Untuk keadaan darurat, hubungi layanan resmi.")

data = muat("data/prediksi_demo.csv")

# Filter
st.sidebar.header("Filter")
min_prob = st.sidebar.slider("Probabilitas Emergency minimum", 0.0, 1.0, 0.0, 0.05)
kata = st.sidebar.text_input("Cari kata")
hasil = saring(data, min_prob, kata)

# Ringkasan
r = ringkasan(hasil)
k1, k2, k3 = st.columns(3)
k1.metric("Total laporan", r["total"])
k2.metric("Prediksi Emergency", r["emergency"])
k3.metric("Perlu ditinjau", r["perlu_tinjau"])

if hasil.empty:
    st.info("Tidak ada laporan yang cocok dengan filter.")
else:
    st.subheader("Jumlah laporan per jam")
    st.bar_chart(per_jam(hasil))

    st.subheader("Daftar laporan")
    st.dataframe(
        hasil[["waktu", "text", "label", "prob_emergency", "perlu_tinjau"]],
        hide_index=True)

# Mencoba teks baru
st.subheader("Coba klasifikasi")
with st.form("coba"):
    teks = st.text_area("Teks laporan", max_chars=1000)
    kirim = st.form_submit_button("Klasifikasikan")

if kirim:
    try:
        resp = httpx.post(f"{API_URL}/predict", json={"text": teks}, timeout=10)
        if resp.status_code == 422:
            st.error("Teks harus berisi 3 sampai 1000 karakter.")
        else:
            resp.raise_for_status()
            p = resp.json()
            st.success(f"{p['label']} (probabilitas Emergency {p['prob_emergency']:.2f})")
    except httpx.HTTPError:
        st.error("API tidak dapat dihubungi. Pastikan server sudah menyala.")
```

Jalankan:

```bash
streamlit run src/dashboard/app.py
```

Browser akan membuka `http://localhost:8501`.

![Tampilan dashboard laporan bencana dengan filter, ringkasan, grafik per jam, dan daftar laporan](images/dashboard.png)

*Tampilan dashboard dengan data simulasi. Klik gambar untuk memperbesar.*

### 4.1 Cara kerja Streamlit

Streamlit menjalankan **seluruh skrip dari atas ke bawah** setiap kali pengguna mengubah filter atau menekan tombol. `st.form` menunda pengiriman teks sampai tombol ditekan.

| Komponen | Fungsi |
|---|---|
| `st.sidebar` | Panel samping untuk filter. |
| `st.metric` | Kartu angka ringkasan. |
| `st.bar_chart` | Grafik batang. |
| `st.dataframe` | Tabel yang dapat diurutkan. |
| `st.form` | Mengumpulkan input sebelum dikirim. |

> Jika data besar dan jarang berubah, tambahkan `@st.cache_data(ttl=60)` pada fungsi pemuat data agar file tidak dibaca ulang pada setiap interaksi.

## 5. Menguji Dashboard

Streamlit menyediakan `AppTest` untuk menjalankan dashboard tanpa browser:

```python
from streamlit.testing.v1 import AppTest

at = AppTest.from_file("src/dashboard/app.py", default_timeout=30).run()

print("Error:", len(at.exception))
print("Judul:", at.title[0].value)
for m in at.metric:
    print(f"  {m.label:20s} {m.value}")
```

Output:

```text
Error: 0
Judul: Dashboard Laporan Bencana
  Total laporan        80
  Prediksi Emergency   39
  Perlu ditinjau       8
```

### 5.1 Menguji filter

```python
at.sidebar.slider[0].set_value(0.8).run()
print("Probabilitas minimum 0.8:", [(m.label, m.value) for m in at.metric])

at.sidebar.text_input[0].set_value("katayangtidakada").run()
print("Pencarian tanpa hasil   :", at.info[0].value)
```

Output:

```text
Probabilitas minimum 0.8: [('Total laporan', '33'), ('Prediksi Emergency', '33'), ('Perlu ditinjau', '0')]
Pencarian tanpa hasil   : Tidak ada laporan yang cocok dengan filter.
```

### 5.2 Menguji klasifikasi

```python
at = AppTest.from_file("src/dashboard/app.py", default_timeout=30).run()
at.text_area[0].set_value("Kami terjebak banjir, tolong kirim perahu")
at.button[0].click().run()
print("Teks valid  :", at.success[0].value)

at.text_area[0].set_value("a")
at.button[0].click().run()
print("Teks pendek :", at.error[0].value)
```

Output:

```text
Teks valid  : Emergency (probabilitas Emergency 0.93)
Teks pendek : Teks harus berisi 3 sampai 1000 karakter.
```

### 5.3 Saat API mati

Dashboard yang baik tetap terbuka walaupun API bermasalah. Kita uji dengan alamat yang tidak aktif:

```python
import os

os.environ["API_URL"] = "http://127.0.0.1:9"      # tidak ada server di sini
at = AppTest.from_file("src/dashboard/app.py", default_timeout=30).run()
at.text_area[0].set_value("Kami butuh bantuan")
at.button[0].click().run()

print("Pesan      :", at.error[0].value)
print("Metrik ada :", len(at.metric) == 3)
del os.environ["API_URL"]
```

Output:

```text
Pesan      : API tidak dapat dihubungi. Pastikan server sudah menyala.
Metrik ada : True
```

Ringkasan tetap tampil karena berasal dari file prediksi, sedangkan bagian klasifikasi memberi pesan yang jelas.


## 6. Memilih Visualisasi

| Tujuan | Pilihan yang cocok |
|---|---|
| Satu angka penting | Metric |
| Perubahan terhadap waktu | Grafik garis atau batang |
| Membandingkan kategori | Grafik batang |
| Membaca laporan | Tabel |
| Persebaran lokasi | Peta, jika lokasinya valid dan aman ditampilkan |

Hindari grafik 3D dan pie chart dengan banyak bagian karena sulit dibandingkan.

### 6.1 Hati-hati dengan peta

Lokasi pada tweet dapat keliru, dan nama tempat yang sama dapat berada di beberapa daerah. Menampilkan titik yang tepat juga dapat membahayakan pelapor. Gunakan wilayah umum seperti kecamatan, dan beri keterangan bahwa lokasi belum diverifikasi.

## 7. Menampilkan Prediksi secara Bertanggung Jawab

- Selalu tulis bahwa label adalah **prediksi**.
- Sediakan daftar “perlu ditinjau” untuk prediksi yang meragukan.
- Jangan menyembunyikan `Non-Emergency`; false negative mungkin ada di sana.
- Jangan hanya mengandalkan warna. Sertakan teks label untuk pengguna yang sulit membedakan warna.
- Tampilkan waktu pembaruan data.
- Samarkan data pribadi sebelum ditampilkan.
- Sediakan cara bagi petugas untuk mengoreksi label.

Koreksi petugas dapat menjadi data training berikutnya setelah diperiksa. Namun, jangan mencampurkannya ke data test.

## 8. Dari Prototipe ke Produk

| Prototipe | Produk |
|---|---|
| CSV | Database seperti PostgreSQL (lihat [REST API, Bagian 10.1](21-rest-api.md#101-menyimpan-prediksi-ke-database)) |
| Terbuka tanpa login | Autentikasi dan hak akses |
| Dimuat ulang manual | Pembaruan berkala |
| Satu komputer | Server dengan pemantauan dan cadangan data |

Streamlit cocok untuk prototipe dan alat internal. Untuk website publik dengan tampilan khusus, frontend web seperti React atau Vue dapat memakai REST API yang sama.

## 9. Kesalahan Umum

1. Membuat banyak grafik tanpa pertanyaan yang jelas.
2. Menampilkan prediksi seolah-olah fakta.
3. Memuat model langsung di dashboard pada setiap interaksi.
4. Tidak menangani API yang mati atau data kosong.
5. Menampilkan nomor telepon dan alamat pelapor.

## 10. Latihan

### Latihan 1 — Filter label

Tambahkan `st.sidebar.multiselect` untuk memilih label yang ditampilkan.

### Latihan 2 — Unduh data

Tambahkan `st.download_button` agar hasil filter dapat diunduh sebagai CSV.

### Latihan 3 — Menguji fungsi

Tulis pengujian untuk `saring()`: pastikan hasilnya terurut dari probabilitas tertinggi dan pencarian tidak membedakan huruf besar dan kecil.

### Latihan 4 — Wawancara pengguna

Minta satu orang mencoba dashboard Anda tanpa penjelasan. Catat tiga hal yang membuatnya bingung.

## 11. Checklist Penguasaan

- [ ] Saya menentukan pengguna dan pertanyaan sebelum membuat grafik.
- [ ] Dashboard mengambil prediksi melalui API.
- [ ] Logika data terpisah dari tampilan.
- [ ] Dashboard menangani data kosong dan API mati.
- [ ] Saya memiliki pengujian otomatis.
- [ ] Prediksi diberi keterangan belum diverifikasi.
- [ ] Data pribadi tidak ditampilkan.

## 12. Ringkasan

- Dashboard mengubah prediksi menjadi informasi yang mudah dibaca.
- Streamlit memungkinkan pembuatan prototipe hanya dengan Python.
- Memisahkan API, pengolahan data, dan tampilan membuat sistem mudah dirawat.
- Dashboard bencana harus jujur tentang ketidakpastian model.
- Langkah berikutnya adalah **Jadikan Penelitian**, yaitu menyusun seluruh pekerjaan menjadi karya ilmiah.

## Referensi

- Dokumentasi Streamlit: *API reference* dan *App testing*.
- Dokumentasi pandas: *Group by*.
