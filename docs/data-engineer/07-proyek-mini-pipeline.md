# Proyek Mini: Pipeline Laporan Banjir

Materi penutup ini menyatukan semuanya: data lake, ETL, warehouse, pemeriksaan, dan laporan. Semuanya berjalan di laptop dengan pustaka bawaan Python.

Materi ini adalah pelengkap di luar kursus. Datanya buatan.

## Tujuan Pembelajaran

Setelah mempelajari materi ini, Anda diharapkan mampu:

1. Merancang alur data dari sumber sampai laporan.
2. Menyimpan data mentah dengan partisi tanggal.
3. Membuat tabel fakta dan tabel dimensi.
4. Menjalankan ulang pipeline tanpa menggandakan data.
5. Menangani laporan yang datang terlambat.

## Prasyarat

- Materi 01–04. Materi 05–06 membantu untuk bagian pengembangan.

## 1. Rancangan

**Pertanyaan yang harus dijawab:** kabupaten mana yang paling membutuhkan perahu setiap hari?

![Rancangan proyek mini: file JSON harian masuk lake, diubah Python, rusak ke karantina, bersih ke tabel fakta dan dimensi, lalu menjadi laporan](images/proyek-mini.svg)

Mulailah dari pertanyaan, bukan dari alat. Pertanyaan ini memberi tahu bahwa kita memerlukan tanggal, kabupaten, dan jenis kebutuhan.

| Bagian | Di proyek ini | Di skala besar |
|---|---|---|
| Lake | Folder dan file JSON Lines | S3 atau HDFS |
| Transformasi | Fungsi Python | Spark |
| Warehouse | SQLite | BigQuery atau Redshift |
| Penjadwal | `for` untuk setiap tanggal | Airflow |

## 2. Mengisi Data Lake

Format **JSON Lines** menyimpan satu JSON per baris. File yang besar dapat dibaca sedikit demi sedikit:

```python
import json, sqlite3, tempfile
from pathlib import Path

akar = Path(tempfile.mkdtemp())        # ganti dengan Path("proyek") agar tersimpan
lake = akar / "lake" / "laporan"

def simpan_ke_lake(tanggal, catatan):
    folder = lake / f"tanggal={tanggal}"
    folder.mkdir(parents=True, exist_ok=True)
    isi = "\n".join(json.dumps(c, ensure_ascii=False) for c in catatan)
    (folder / "data.jsonl").write_text(isi, encoding="utf-8")

simpan_ke_lake("2026-01-10", [
    {"id": "A1", "kab": "demak", "tinggi_cm": 80,  "butuh": ["perahu", "air"]},
    {"id": "A2", "kab": "Kudus", "tinggi_cm": 45,  "butuh": ["air"]},
    {"id": "A3", "kab": "Demak", "tinggi_cm": 120, "butuh": ["perahu"]},
    {"id": "A4", "kab": "",      "tinggi_cm": 60,  "butuh": ["obat"]},
])
simpan_ke_lake("2026-01-11", [
    {"id": "B1", "kab": "Kudus", "tinggi_cm": 95,   "butuh": ["perahu", "obat"]},
    {"id": "B2", "kab": "Pati",  "tinggi_cm": -5,   "butuh": ["air"]},
    {"id": "B3", "kab": "Demak", "tinggi_cm": 70,   "butuh": []},
])
for f in sorted(lake.rglob("*.jsonl")):
    print(f.relative_to(akar).as_posix(), "-", len(f.read_text(encoding="utf-8").splitlines()), "baris")
```

Output:

```text
lake/laporan/tanggal=2026-01-10/data.jsonl - 4 baris
lake/laporan/tanggal=2026-01-11/data.jsonl - 3 baris
```

## 3. Merancang Warehouse

Kita memakai **star schema**: tabel **fakta** berisi kejadian, tabel **dimensi** berisi keterangannya.

- `dim_kabupaten`: daftar kabupaten.
- `fakta_laporan`: satu baris untuk setiap laporan.
- `fakta_kebutuhan`: satu baris untuk setiap barang yang dibutuhkan.
- `karantina`: baris yang ditolak dan alasannya.

```python
wh = sqlite3.connect(akar / "warehouse.db")
wh.execute("PRAGMA foreign_keys = ON")
wh.executescript("""
CREATE TABLE dim_kabupaten (
    id INTEGER PRIMARY KEY,
    nama TEXT NOT NULL UNIQUE
);
CREATE TABLE fakta_laporan (
    id TEXT PRIMARY KEY,
    tanggal TEXT NOT NULL,
    kabupaten_id INTEGER NOT NULL REFERENCES dim_kabupaten(id),
    tinggi_cm INTEGER NOT NULL CHECK (tinggi_cm BETWEEN 0 AND 1000)
);
CREATE TABLE fakta_kebutuhan (
    laporan_id TEXT NOT NULL REFERENCES fakta_laporan(id) ON DELETE CASCADE,
    barang TEXT NOT NULL,
    PRIMARY KEY (laporan_id, barang)
);
CREATE TABLE karantina (
    tanggal TEXT NOT NULL, id TEXT NOT NULL, alasan TEXT NOT NULL, isi TEXT NOT NULL
);
""")
print("Tabel:", [r[0] for r in wh.execute(
    "SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name")])
```

Output:

```text
Tabel: ['dim_kabupaten', 'fakta_kebutuhan', 'fakta_laporan', 'karantina']
```

## 4. Menulis Pipeline

Pipeline memproses **satu tanggal** dalam satu transaksi. Data lama tanggal itu dihapus, lalu diisi ulang. Pola ini disebut *delete-insert per partisi*.

```python
def validasi(c):
    if not c["kab"].strip():
        return "kabupaten kosong"
    if not 0 <= c["tinggi_cm"] <= 1000:
        return "tinggi tidak masuk akal"
    return None

def jalankan(tanggal):
    berkas = lake / f"tanggal={tanggal}" / "data.jsonl"
    with berkas.open(encoding="utf-8") as f:                    # extract
        catatan = [json.loads(b) for b in f if b.strip()]

    masuk = ditolak = 0
    with wh:                                                    # satu transaksi
        wh.execute("DELETE FROM fakta_laporan WHERE tanggal = ?", (tanggal,))
        wh.execute("DELETE FROM karantina WHERE tanggal = ?", (tanggal,))
        for c in catatan:
            alasan = validasi(c)                                # transform
            if alasan:
                wh.execute("INSERT INTO karantina VALUES (?, ?, ?, ?)",
                           (tanggal, c["id"], alasan, json.dumps(c)))
                ditolak += 1
                continue
            kab = c["kab"].strip().title()
            wh.execute("INSERT INTO dim_kabupaten (nama) VALUES (?) ON CONFLICT DO NOTHING", (kab,))
            kab_id = wh.execute("SELECT id FROM dim_kabupaten WHERE nama = ?", (kab,)).fetchone()[0]
            wh.execute("INSERT INTO fakta_laporan VALUES (?, ?, ?, ?)",     # load
                       (c["id"], tanggal, kab_id, c["tinggi_cm"]))
            wh.executemany("INSERT INTO fakta_kebutuhan VALUES (?, ?)",
                           [(c["id"], b) for b in sorted(set(c["butuh"]))])
            masuk += 1

    assert masuk + ditolak == len(catatan), "ada baris yang hilang"
    print(f"{tanggal}: dibaca {len(catatan)}, masuk {masuk}, karantina {ditolak}")

for t in ("2026-01-10", "2026-01-11"):
    jalankan(t)
```

Output:

```text
2026-01-10: dibaca 4, masuk 3, karantina 1
2026-01-11: dibaca 3, masuk 2, karantina 1
```

Baris `assert` adalah pemeriksaan rekonsiliasi: setiap baris harus masuk atau dikarantina, tanpa kecuali.

## 5. Menguji Pipeline

### 5.1 Dijalankan dua kali

```python
def isi():
    return [wh.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
            for t in ("fakta_laporan", "fakta_kebutuhan", "karantina")]

sebelum = isi()
jalankan("2026-01-10")
print("Sebelum:", sebelum, "| Sesudah:", isi(), "| Sama:", sebelum == isi())
```

Output:

```text
2026-01-10: dibaca 4, masuk 3, karantina 1
Sebelum: [5, 6, 2] | Sesudah: [5, 6, 2] | Sama: True
```

### 5.2 Laporan terlambat

Satu laporan tanggal 10 baru terkirim setelah sinyal pulih. Karena pipeline bekerja per tanggal, kita cukup menambahkan data ke lake dan memproses ulang tanggal itu:

```python
berkas = lake / "tanggal=2026-01-10" / "susulan.jsonl"
berkas.write_text(json.dumps({"id": "A5", "kab": "Pati", "tinggi_cm": 110, "butuh": ["perahu"]}), encoding="utf-8")
jalankan("2026-01-10")
```

Output:

```text
2026-01-10: dibaca 4, masuk 3, karantina 1
```

Hasilnya **belum berubah**: pipeline hanya membaca `data.jsonl`. Ini kesalahan yang sering terjadi, dan mudah terlewat karena tidak ada pesan error. Perbaikannya ada di Latihan 1.

## 6. Menjawab Pertanyaan

```python
for baris in wh.execute("""
    SELECT l.tanggal, k.nama, COUNT(*) AS laporan_perahu, MAX(l.tinggi_cm) AS tertinggi
    FROM fakta_kebutuhan b
    JOIN fakta_laporan l ON l.id = b.laporan_id
    JOIN dim_kabupaten k ON k.id = l.kabupaten_id
    WHERE b.barang = 'perahu'
    GROUP BY l.tanggal, k.nama
    ORDER BY l.tanggal, laporan_perahu DESC"""):
    print(baris)

print("Perlu diperiksa:")
for baris in wh.execute("SELECT tanggal, id, alasan FROM karantina ORDER BY id"):
    print(" ", baris)
wh.close()
```

Output:

```text
('2026-01-10', 'Demak', 2, 120)
('2026-01-11', 'Kudus', 1, 95)
Perlu diperiksa:
  ('2026-01-10', 'A4', 'kabupaten kosong')
  ('2026-01-11', 'B2', 'tinggi tidak masuk akal')
```

Pada 10 Januari Demak paling membutuhkan perahu, sedangkan pada 11 Januari Kudus. Sertakan jumlah karantina saat menyampaikan hasil, karena laporan `A4` dan `B2` mungkin tetap membutuhkan pertolongan.

!!! warning "Jumlah laporan bukan jumlah korban"
    Daerah tanpa sinyal mengirim lebih sedikit laporan. Jangan menyimpulkan bahwa daerah tersebut aman hanya karena datanya sedikit.

## 7. Mengembangkan Proyek

1. Ganti sumber buatan dengan data terbuka, lalu perhatikan izin pemakaiannya.
2. Pindahkan konfigurasi dan kata sandi ke variabel lingkungan.
3. Jadwalkan dengan `cron` atau Task Scheduler.
4. Kirim peringatan saat rasio karantina melewati batas.
5. Hubungkan hasilnya ke [Dashboard](../disaster-ai-system/06-product/22-dashboard.md).

## 8. Kesalahan Umum

1. Memilih alat sebelum menentukan pertanyaan.
2. Menulis ke warehouse tanpa transaksi, sehingga data setengah jadi terlihat pemakai.
3. Hanya menguji jalur yang berhasil, tidak menguji pengulangan dan data terlambat.
4. Menyimpan hasil perhitungan tanpa menyimpan data mentahnya.

## 9. Latihan

### Latihan 1 — Membaca semua file

Ubah bagian extract agar membaca semua file `.jsonl` pada tanggal itu. Berapa laporan yang masuk untuk 10 Januari?

??? success "Kunci jawaban"

    ```python
    folder = lake / f"tanggal={tanggal}"
    catatan = [json.loads(b)
               for berkas in sorted(folder.glob("*.jsonl"))
               for b in berkas.read_text(encoding="utf-8").splitlines() if b.strip()]
    ```

    Dibaca 5, masuk 4, karantina 1. Jalankan sebelum `wh.close()`. Pati muncul sebagai daerah yang membutuhkan perahu.

### Latihan 2 — Kueri baru

Tulis SQL untuk menampilkan barang yang paling banyak diminta di seluruh tanggal.

??? success "Kunci jawaban"

    ```sql
    SELECT barang, COUNT(*) AS jumlah
    FROM fakta_kebutuhan
    GROUP BY barang
    ORDER BY jumlah DESC, barang;
    ```

    Dengan data awal: perahu 3, air 2, obat 1.

### Latihan 3 — Keputusan rancangan

Relawan meminta peringatan dalam 10 detik jika tinggi air melebihi 100 cm. Bagian mana yang ditambahkan?

??? success "Kunci jawaban"

    Jalur stream: laporan dikirim ke Kafka, lalu consumer memeriksa tinggi air. Jalur batch tetap dipakai untuk rekap harian.

## 10. Checklist Penguasaan

- [ ] Saya dapat merancang pipeline dari sebuah pertanyaan.
- [ ] Saya dapat membuat lake dengan partisi tanggal.
- [ ] Saya dapat membedakan tabel fakta dan dimensi.
- [ ] Saya telah menguji pipeline dengan menjalankannya dua kali.
- [ ] Saya dapat menangani data rusak dan data terlambat.

## 11. Ringkasan

- Rancangan yang baik berawal dari pertanyaan yang harus dijawab.
- Data mentah disimpan, hasilnya dapat dibuat ulang kapan saja.
- Transaksi per tanggal membuat pipeline aman diulang.
- Pengulangan, data rusak, dan data terlambat wajib diuji.
- Alat boleh berganti saat data membesar, prinsipnya tetap sama.

## Referensi

- Kimball, R., & Ross, M. (2013). *The Data Warehouse Toolkit* (edisi ke-3). Wiley.
- Reis, J., & Housley, M. (2022). *Fundamentals of Data Engineering*. O'Reilly.
- Python Software Foundation. *sqlite3 — DB-API 2.0 interface for SQLite databases*. docs.python.org.
