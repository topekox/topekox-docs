# Data Lake dan Data Warehouse

Materi ini mengikuti data dari sumber sampai ke pemakai, lalu membedakan dua tempat penyimpanan yang paling sering tertukar: data lake dan data warehouse.

Video: 204 *What Is A Data Engineer 2?*, 205 *What Is A Data Engineer 3?*

## Tujuan Pembelajaran

Setelah mempelajari materi ini, Anda diharapkan mampu:

1. Menjelaskan aliran data dengan analogi air.
2. Membedakan data lake dan data warehouse.
3. Menjelaskan schema-on-read dan schema-on-write.
4. Menentukan tempat data yang cocok untuk setiap peran.

## 1. Analogi Air

Kursus memakai analogi yang mudah diingat: menyediakan data mirip menyediakan air minum.

![Analogi air: hujan, sungai, danau, penyaringan, dan keran disejajarkan dengan sumber data, ingestion, data lake, transformasi, dan data warehouse](images/analogi-air.svg)

| Air | Data | Yang terjadi |
|---|---|---|
| Hujan | Sumber data | Aplikasi, sensor, dan situs menghasilkan data |
| Sungai | **Ingestion** | Data dialirkan dari banyak sumber |
| Danau | **Data lake** | Data mentah ditampung di satu tempat |
| Penyaringan | **Transformasi** | Data dibersihkan dan diseragamkan |
| Tandon dan keran | **Data warehouse** | Data siap pakai bagi seluruh organisasi |

Danau yang tidak dikelola akan meluap atau tercemar. Data lake juga begitu: tanpa penamaan, pemilik, dan aturan hapus, ia menjadi **data swamp** (rawa data) yang tidak berani dipakai siapa pun.

## 2. Lake dan Warehouse

![Perbandingan data lake yang berisi berbagai format mentah dengan data warehouse yang berisi tabel rapi](images/lake-vs-warehouse.svg)

| Aspek | Data lake | Data warehouse |
|---|---|---|
| Isi | Mentah, semua format | Terstruktur, sudah diolah |
| Tujuan | Bisa belum ditentukan | Sudah jelas |
| Skema | Ditentukan saat dibaca | Ditentukan sebelum ditulis |
| Biaya per GB | Umumnya lebih murah | Umumnya lebih mahal |
| Pemakai utama | Data scientist, data engineer | Analyst, tim bisnis |
| Contoh | Hadoop HDFS, Amazon S3, Azure Data Lake Storage | Google BigQuery, Amazon Redshift, Snowflake |

!!! note "Catatan: Amazon Athena"
    Video menyebut Athena sebagai contoh data warehouse. Lebih tepatnya, Athena adalah **mesin kueri SQL** yang membaca file langsung di S3. Ia tidak menyimpan data sendiri.

### 2.1 Mengapa data mentah disimpan?

- **Dapat diproses ulang** saat ditemukan kesalahan pada kode pembersih.
- **Dapat menjawab pertanyaan baru** yang belum terpikir saat data dikumpulkan.
- **Menjadi bukti** ketika angka di laporan dipertanyakan.

Karena itu aturan umumnya: data mentah **tidak diubah**. Perbaikan ditulis sebagai salinan baru.

!!! warning "Data pribadi"
    Menyimpan semuanya “siapa tahu berguna” berisiko jika berisi nama, nomor telepon, atau lokasi korban. Simpan seperlunya, batasi akses, dan tetapkan kapan data dihapus.

## 3. Membuat Data Lake Kecil

Data lake pada dasarnya adalah kumpulan file dengan aturan nama. Pola yang umum adalah membagi folder berdasarkan sumber dan tanggal:

```python
import json, tempfile
from pathlib import Path

lake = Path(tempfile.mkdtemp()) / "lake"

def simpan_mentah(sumber, tanggal, nama, isi):
    folder = lake / sumber / f"tanggal={tanggal}"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / nama).write_text(isi, encoding="utf-8")

simpan_mentah("aplikasi", "2026-01-10", "a.json", '{"kab": "Demak", "tinggi": 80}')
simpan_mentah("aplikasi", "2026-01-11", "b.json", '{"kab": "Kudus", "tinggi": "45 cm"}')
simpan_mentah("sensor", "2026-01-11", "c.csv", "kab,tinggi\nDemak,92\n")

for f in sorted(lake.rglob("*.*")):
    print(f.relative_to(lake).as_posix())
```

Output:

```text
aplikasi/tanggal=2026-01-10/a.json
aplikasi/tanggal=2026-01-11/b.json
sensor/tanggal=2026-01-11/c.csv
```

Pembagian seperti ini disebut **partisi**. Untuk membaca data tanggal 11, program cukup membuka folder tanggal itu dan melewati yang lain.

Perhatikan bahwa `80` dan `"45 cm"` sama-sama diterima. Lake tidak memeriksa isinya.

## 4. Schema-on-Read dan Schema-on-Write

- **Schema-on-read** (lake): simpan dahulu, tafsirkan saat membaca.
- **Schema-on-write** (warehouse): bentuk diperiksa sebelum data boleh masuk.

Pada lake, kode pembaca yang menanggung keragaman data:

```python
import csv, re

def ke_angka(nilai):
    return int(re.search(r"\d+", str(nilai)).group())

bersih = []
for f in sorted(lake.rglob("*.*")):
    tanggal = f.parent.name.split("=")[1]
    if f.suffix == ".json":
        catatan = [json.loads(f.read_text(encoding="utf-8"))]
    else:
        with f.open(encoding="utf-8") as berkas:
            catatan = list(csv.DictReader(berkas))
    for c in catatan:
        bersih.append((tanggal, c["kab"], ke_angka(c["tinggi"])))

print(bersih)
```

Output:

```text
[('2026-01-10', 'Demak', 80), ('2026-01-11', 'Kudus', 45), ('2026-01-11', 'Demak', 92)]
```

Pada warehouse, tabel yang menolak data salah:

```python
import sqlite3

wh = sqlite3.connect(":memory:")
wh.execute("""
CREATE TABLE tinggi_air (
    tanggal   TEXT    NOT NULL,
    kabupaten TEXT    NOT NULL,
    tinggi_cm INTEGER NOT NULL CHECK (typeof(tinggi_cm) = 'integer' AND tinggi_cm >= 0)
)""")
wh.executemany("INSERT INTO tinggi_air VALUES (?, ?, ?)", bersih)

try:
    wh.execute("INSERT INTO tinggi_air VALUES ('2026-01-12', 'Pati', '45 cm')")
except sqlite3.IntegrityError as e:
    print("Ditolak:", type(e).__name__)

for baris in wh.execute("""
    SELECT kabupaten, MAX(tinggi_cm) FROM tinggi_air
    GROUP BY kabupaten ORDER BY kabupaten"""):
    print(baris)
```

Output:

```text
Ditolak: IntegrityError
('Demak', 92)
('Kudus', 45)
```

SQLite dipakai karena sudah tersedia di Python. Warehouse sungguhan dirancang untuk data yang jauh lebih besar, tetapi gagasannya sama.

## 5. Siapa Memakai yang Mana?

![Pembagian peran: software engineer menghasilkan data, data engineer membangun pipeline, data scientist memakai lake, dan analyst memakai warehouse](images/peran-data.svg)

1. **Software engineer** membuat aplikasi yang menghasilkan data.
2. **Data engineer** membangun aliran ke lake dan warehouse.
3. **Data scientist** sering mengambil dari lake, karena model dapat memanfaatkan data mentah yang banyak dan beragam.
4. **Data analyst** dan tim **business intelligence** (BI) memakai warehouse, karena angkanya sudah bersih dan definisinya seragam.

Ini kecenderungan, bukan larangan. Data scientist juga boleh memakai warehouse, dan batas pekerjaan berbeda di setiap perusahaan.

!!! tip "Banyak belum tentu lebih baik"
    Video menekankan bahwa semakin banyak data semakin baik untuk machine learning. Syaratnya, data itu relevan dan labelnya benar. Ribuan laporan duplikat tidak menambah pengetahuan model.

## 6. Perkembangan: Lakehouse

Menyimpan data di dua tempat berarti dua salinan yang harus dijaga agar sama. **Lakehouse** mencoba menggabungkannya: file tetap berada di penyimpanan murah seperti lake, lalu diberi lapisan tabel yang mendukung transaksi dan pemeriksaan skema. Contoh format tabelnya adalah Delta Lake dan Apache Iceberg. Topik ini tidak dibahas di video.

## 7. Kesalahan Umum

1. Menganggap data lake hanya nama lain dari database.
2. Mengubah file mentah langsung di tempatnya.
3. Menyimpan file tanpa aturan nama dan tanggal.
4. Memberi analyst data mentah, lalu setiap orang membersihkannya dengan cara berbeda.

## 8. Latihan

### Latihan 1 — Lake atau warehouse?

(a) Foto drone pascabencana. (b) Tabel jumlah bantuan per posko per hari. (c) Respons API yang belum jelas kegunaannya.

??? success "Kunci jawaban"

    (a) Lake. (b) Warehouse. (c) Lake, asalkan tidak memuat data pribadi yang tidak diperlukan.

### Latihan 2 — Menemukan kesalahan

Kode pembersih ternyata salah mengubah meter menjadi sentimeter selama sebulan. Apa yang menyelamatkan Anda?

??? success "Kunci jawaban"

    Data mentah di lake. Perbaiki kodenya, lalu proses ulang partisi bulan tersebut dan ganti isi warehouse.

### Latihan 3 — Kode

Pada bagian 3, tulis kode untuk membaca file tanggal 11 saja tanpa membuka folder lain.

??? success "Kunci jawaban"

    ```python
    for f in sorted(lake.glob("*/tanggal=2026-01-11/*")):
        print(f.name)
    ```

    Hasilnya `b.json` dan `c.csv`.

## 9. Checklist Penguasaan

- [ ] Saya dapat menceritakan aliran data dengan analogi air.
- [ ] Saya dapat menyebut tiga perbedaan lake dan warehouse.
- [ ] Saya tahu mengapa data mentah tidak diubah.
- [ ] Saya memahami schema-on-read dan schema-on-write.
- [ ] Saya dapat menjelaskan manfaat partisi.

## 10. Ringkasan

- Ingestion mengalirkan data dari sumber ke penyimpanan.
- Lake menampung data mentah; warehouse menyajikan data rapi.
- Lake memeriksa bentuk saat dibaca, warehouse saat ditulis.
- Data scientist cenderung memakai lake, analyst cenderung memakai warehouse.
- Langkah berikutnya adalah **Pipeline ETL**, yaitu penghubung keduanya.

## Referensi

- Neagoie, A., & Bourke, D. *Complete A.I. & Machine Learning, Data Science Bootcamp*, video 204–205. Udemy.
- Armbrust, M., dkk. (2021). *Lakehouse: A New Generation of Open Platforms that Unify Data Warehousing and Advanced Analytics*. CIDR.
- Kleppmann, M. (2017). *Designing Data-Intensive Applications*, bab 3. O'Reilly.
