# Pipeline ETL

Materi ini membahas tiga tugas utama data engineer, lalu membangun pipeline ETL yang mencatat data rusak dan aman dijalankan berulang kali.

Video: 206 *What Is A Data Engineer 4?*

## Tujuan Pembelajaran

Setelah mempelajari materi ini, Anda diharapkan mampu:

1. Menyebutkan tiga tugas utama data engineer.
2. Membedakan ingestion, ETL, dan ELT.
3. Membuat ETL sederhana dengan Python dan SQLite.
4. Menjelaskan idempotensi dan mengujinya.
5. Menambahkan pemeriksaan kualitas data.

## 1. Tiga Tugas Utama

| Tugas | Artinya | Contoh |
|---|---|---|
| Membangun pipeline ETL | Mengambil, mengubah, dan memuat data | Laporan aplikasi masuk ke warehouse setiap jam |
| Membangun alat analisis dan pemantauan | Pemakai dapat bertanya, tim tahu saat sistem rusak | Dashboard dan peringatan “data tidak masuk” |
| Merawat lake dan warehouse | Data tetap dapat diakses, aman, dan terkendali biayanya | Mengatur hak akses dan menghapus data lama |

Tugas kedua dan ketiga sering kurang terlihat, padahal pipeline yang dibuat sekali lalu ditinggalkan cepat atau lambat akan rusak. Sumber data dapat berubah tanpa pemberitahuan.

## 2. Apa Itu ETL?

![Tiga tahap ETL: extract mengambil dari sumber, transform membersihkan dan menyeragamkan, load memasukkan ke warehouse, sedangkan data rusak masuk karantina](images/etl.svg)

- **Extract**: mengambil data dari sumber tanpa mengganggu kerjanya.
- **Transform**: membersihkan, menyeragamkan, menggabungkan, dan menghitung.
- **Load**: memasukkan hasilnya ke warehouse.

**Ingestion** hanya memindahkan data. ETL memindahkan **sekaligus mengubah** bentuknya.

Bahasa yang umum dipakai adalah Python, Java, Scala, Go, dan SQL.

### 2.1 ETL dan ELT

![Perbandingan urutan ETL yang mengubah data sebelum dimuat dengan ELT yang memuat data mentah dahulu lalu mengubahnya di warehouse](images/etl-vs-elt.svg)

| Aspek | ETL | ELT |
|---|---|---|
| Urutan | Ubah, lalu muat | Muat, lalu ubah |
| Tempat mengubah | Program terpisah | Di dalam warehouse, umumnya dengan SQL |
| Kelebihan | Data sensitif dapat dibuang sebelum masuk | Data mentah tersedia untuk diolah ulang |
| Cocok untuk | Aturan privasi ketat, sumber rumit | Warehouse cloud dengan daya hitung besar |

ELT tidak disebut di video, tetapi sekarang banyak dipakai bersama warehouse cloud.

## 3. Membangun ETL

Data latihan kita sengaja dibuat berantakan seperti di lapangan:

```python
import sqlite3
from datetime import datetime

sumber = [
    {"id": "L1", "waktu": "2026-01-10 08:15", "kab": " demak ", "tinggi": "80"},
    {"id": "L2", "waktu": "10/01/2026 09:00", "kab": "Kudus",   "tinggi": "45 cm"},
    {"id": "L2", "waktu": "10/01/2026 09:00", "kab": "Kudus",   "tinggi": "45 cm"},
    {"id": "L3", "waktu": "2026-01-10 10:30", "kab": "",        "tinggi": "60"},
    {"id": "L4", "waktu": "2026-01-10 11:00", "kab": "DEMAK",   "tinggi": "sepinggang"},
    {"id": "L5", "waktu": "2026-01-11 07:45", "kab": "Demak",   "tinggi": "1.2 m"},
]
print("Baris sumber:", len(sumber))
```

Output:

```text
Baris sumber: 6
```

Masalahnya: dua format tanggal, huruf besar-kecil tidak seragam, satu duplikat, satu lokasi kosong, tinggi tanpa angka, dan dua satuan.

### 3.1 Transform

Setiap kolom diberi fungsi kecil agar mudah diuji. Fungsi melempar `ValueError` jika nilainya tidak dapat dipahami:

```python
def baca_waktu(teks):
    for pola in ("%Y-%m-%d %H:%M", "%d/%m/%Y %H:%M"):
        try:
            return datetime.strptime(teks, pola).isoformat(sep=" ", timespec="minutes")
        except ValueError:
            pass
    raise ValueError("format waktu tidak dikenal")

def baca_tinggi(teks):
    bagian = teks.lower().split()
    try:
        angka = float(bagian[0])
    except (ValueError, IndexError):
        raise ValueError("tinggi bukan angka") from None
    satuan = bagian[1] if len(bagian) > 1 else "cm"
    if satuan not in ("cm", "m"):
        raise ValueError("satuan tidak dikenal")
    return round(angka * 100 if satuan == "m" else angka)

def baca_kabupaten(teks):
    if not teks.strip():
        raise ValueError("kabupaten kosong")
    return teks.strip().title()

def transform(baris_mentah):
    bersih, karantina = {}, []
    for b in baris_mentah:
        try:
            bersih[b["id"]] = (b["id"], baca_waktu(b["waktu"]),
                               baca_kabupaten(b["kab"]), baca_tinggi(b["tinggi"]))
        except ValueError as e:
            karantina.append((b["id"], str(e)))
    return list(bersih.values()), karantina

bersih, karantina = transform(sumber)
for b in bersih:
    print(b)
print("Karantina:", karantina)
```

Output:

```text
('L1', '2026-01-10 08:15', 'Demak', 80)
('L2', '2026-01-10 09:00', 'Kudus', 45)
('L5', '2026-01-11 07:45', 'Demak', 120)
Karantina: [('L3', 'kabupaten kosong'), ('L4', 'tinggi bukan angka')]
```

Dua keputusan penting:

1. **Duplikat** hilang karena hasil disimpan berdasarkan `id`.
2. **Data rusak** masuk **karantina** beserta alasannya, sehingga dapat diperiksa manusia. “Sepinggang” mungkin laporan darurat yang nyata.

### 3.2 Load yang aman diulang

Jaringan dapat putus di tengah jalan, lalu pipeline dijalankan ulang. Jika setiap pengulangan menambah baris, jumlah laporan akan berlipat. Pipeline disebut **idempoten** jika dijalankan sekali atau sepuluh kali menghasilkan keadaan akhir yang sama.

```python
wh = sqlite3.connect(":memory:")
wh.execute("""CREATE TABLE laporan (
    id TEXT PRIMARY KEY, waktu TEXT NOT NULL,
    kabupaten TEXT NOT NULL, tinggi_cm INTEGER NOT NULL)""")

def load(baris):
    with wh:                       # satu transaksi: semua masuk atau semua batal
        wh.executemany("""
            INSERT INTO laporan VALUES (?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                waktu = excluded.waktu,
                kabupaten = excluded.kabupaten,
                tinggi_cm = excluded.tinggi_cm""", baris)

for percobaan in range(1, 4):
    load(bersih)
    jumlah = wh.execute("SELECT COUNT(*) FROM laporan").fetchone()[0]
    print(f"Percobaan {percobaan}: {jumlah} baris")
```

Output:

```text
Percobaan 1: 3 baris
Percobaan 2: 3 baris
Percobaan 3: 3 baris
```

Perintah “tambahkan, atau perbarui jika sudah ada” disebut **upsert**.

## 4. Memeriksa Kualitas Data

Pipeline yang selesai tanpa error belum tentu benar. Periksa hasilnya sebelum dipakai orang lain:

```python
def periksa(jumlah_sumber, bersih, karantina, batas_rusak=0.2):
    unik = len({b[0] for b in bersih} | {k[0] for k in karantina})
    rasio = len(karantina) / unik
    return {
        "ada data": len(bersih) > 0,
        "tinggi masuk akal": all(0 <= b[3] <= 1000 for b in bersih),
        "data rusak <= 20%": rasio <= batas_rusak,
    }, rasio

hasil, rasio = periksa(len(sumber), bersih, karantina)
for nama, lolos in hasil.items():
    print("LOLOS" if lolos else "GAGAL", "-", nama)
print(f"Rasio rusak: {rasio:.0%}")
```

Output:

```text
LOLOS - ada data
LOLOS - tinggi masuk akal
GAGAL - data rusak <= 20%
Rasio rusak: 40%
```

Pemeriksaan terakhir gagal karena dua dari lima laporan rusak. Di sistem nyata, kegagalan seperti ini mengirim peringatan kepada tim. Batas 20% hanyalah contoh; tentukan dari data Anda sendiri.

| Yang dipantau | Pertanyaan |
|---|---|
| Kesegaran | Kapan data terakhir masuk? |
| Jumlah | Apakah jauh berbeda dari biasanya? |
| Kelengkapan | Berapa persen kolom yang kosong? |
| Keunikan | Apakah ada `id` ganda? |
| Kewajaran | Apakah nilainya mungkin terjadi? |

## 5. Menjadwalkan Pipeline

Pipeline kecil dapat dijalankan `cron` atau Task Scheduler. Saat langkahnya banyak dan saling bergantung, tim memakai **orchestrator** seperti Apache Airflow. Alat ini mengatur urutan, mengulang langkah yang gagal, dan menampilkan riwayat.

Urutan langkahnya digambarkan sebagai **DAG** (*directed acyclic graph*), yaitu alur satu arah tanpa putaran:

```python
from graphlib import TopologicalSorter

dag = {
    "transform": {"ambil_aplikasi", "ambil_sensor"},
    "load": {"transform"},
    "periksa": {"load"},
    "perbarui_dashboard": {"periksa"},
}
urutan = TopologicalSorter(dag)
urutan.prepare()
tahap = 1
while urutan.is_active():
    siap = sorted(urutan.get_ready())
    print(f"Tahap {tahap}: {', '.join(siap)}")
    urutan.done(*siap)
    tahap += 1
```

Output:

```text
Tahap 1: ambil_aplikasi, ambil_sensor
Tahap 2: transform
Tahap 3: load
Tahap 4: periksa
Tahap 5: perbarui_dashboard
```

Dua langkah pengambilan tidak saling bergantung, jadi dapat berjalan bersamaan. Dashboard baru diperbarui setelah pemeriksaan selesai.

## 6. Kesalahan Umum

1. Membuang data rusak tanpa jejak.
2. Memakai `INSERT` biasa sehingga pengulangan menggandakan data.
3. Menganggap “tidak ada error” sama dengan “data benar”.
4. Menulis kata sandi database langsung di dalam kode.
5. Menjalankan extract berat pada database aplikasi saat jam sibuk.

## 7. Latihan

### Latihan 1 — ETL atau ELT?

Data mengandung nomor telepon korban yang tidak boleh masuk warehouse. Mana yang lebih aman?

??? success "Kunci jawaban"

    ETL, karena nomor telepon dapat dihapus atau disamarkan sebelum data dimuat.

### Latihan 2 — Uji idempotensi

Ganti upsert dengan `INSERT INTO laporan VALUES (?, ?, ?, ?)`. Apa yang terjadi pada percobaan kedua?

??? success "Kunci jawaban"

    Muncul `IntegrityError` karena `id` adalah primary key. Jika tabel tidak memiliki primary key, datanya justru berlipat tanpa error, dan itu lebih berbahaya.

### Latihan 3 — Format baru

Aplikasi baru mengirim waktu `20260112T0730`. Apa yang harus diubah?

??? success "Kunci jawaban"

    Tambahkan pola `"%Y%m%dT%H%M"` pada `baca_waktu`. Sebelum ditambahkan, barisnya masuk karantina sehingga tidak hilang.

## 8. Checklist Penguasaan

- [ ] Saya dapat menyebutkan tiga tugas utama data engineer.
- [ ] Saya dapat membedakan ingestion, ETL, dan ELT.
- [ ] Saya dapat membuat transform yang mengarantina data rusak.
- [ ] Saya dapat menjelaskan dan menguji idempotensi.
- [ ] Saya dapat menulis pemeriksaan kualitas sederhana.

## 9. Ringkasan

- ETL mengambil data, mengubahnya, lalu memuatnya ke warehouse.
- Data rusak dikarantina, bukan dibuang diam-diam.
- Upsert dan transaksi membuat pipeline aman diulang.
- Kualitas hasil harus diperiksa dan dipantau.
- Langkah berikutnya adalah **Jenis Database**.

## Referensi

- Neagoie, A., & Bourke, D. *Complete A.I. & Machine Learning, Data Science Bootcamp*, video 206. Udemy.
- Reis, J., & Housley, M. (2022). *Fundamentals of Data Engineering*. O'Reilly.
- Apache Software Foundation. *Apache Airflow Documentation*. airflow.apache.org.
