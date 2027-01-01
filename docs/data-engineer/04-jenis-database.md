# Jenis Database

Jumlah database sangat banyak karena kebutuhannya berbeda-beda. Materi ini memberi Anda peta: relasional, NoSQL, dan NewSQL, lalu OLTP dan OLAP.

Video: 207 *Types Of Databases*, 209 *Optional: OLTP Databases*. Materi 208 dan 210 berupa catatan singkat tentang video opsional dan SQL.

## Tujuan Pembelajaran

Setelah mempelajari materi ini, Anda diharapkan mampu:

1. Menjelaskan database dan DBMS.
2. Menulis SQL dasar, termasuk JOIN.
3. Menjelaskan primary key, foreign key, dan transaksi ACID.
4. Membandingkan database relasional, NoSQL, dan NewSQL.
5. Membedakan OLTP dan OLAP.

## 1. Database dan DBMS

**Database** adalah kumpulan data yang tersimpan secara tetap: komputer dimatikan, datanya masih ada. **DBMS** (*database management system*) adalah perangkat lunak untuk mengaksesnya, misalnya PostgreSQL. DBMS mengatur pencarian, perubahan, hak akses, dan banyak pemakai yang bekerja bersamaan.

Mengapa tidak memakai file biasa? Mencari satu laporan di file berarti membaca semuanya dari awal. DBMS memiliki **indeks**, mirip indeks di belakang buku.

!!! note "Lebih tepatnya"
    Video menyebut database “hanyalah komputer dengan hard drive”. Itu penyederhanaan. Database adalah data dan perangkat lunaknya; ia dapat berjalan di satu komputer, di banyak komputer, atau cukup di memori.

## 2. Database Relasional

Data disimpan dalam tabel. Setiap tabel membahas satu hal, lalu dihubungkan dengan **key**:

- **Primary key**: penanda unik setiap baris.
- **Foreign key**: kolom yang menunjuk primary key (atau kolom unik) di tabel lain.
- **Schema**: rancangan tabel, kolom, tipe, dan hubungannya, yang dibuat sebelum data dimasukkan.

### 2.1 SQL dasar

```python
import sqlite3

db = sqlite3.connect(":memory:")
db.execute("PRAGMA foreign_keys = ON")   # SQLite perlu diaktifkan
db.executescript("""
CREATE TABLE posko (
    id INTEGER PRIMARY KEY,
    nama TEXT NOT NULL,
    kabupaten TEXT NOT NULL
);
CREATE TABLE stok (
    id INTEGER PRIMARY KEY,
    posko_id INTEGER NOT NULL REFERENCES posko(id),
    barang TEXT NOT NULL,
    jumlah INTEGER NOT NULL CHECK (jumlah >= 0)
);
INSERT INTO posko VALUES (1, 'Posko Sayung', 'Demak'), (2, 'Posko Mejobo', 'Kudus');
INSERT INTO stok (posko_id, barang, jumlah) VALUES
    (1, 'air', 120), (1, 'selimut', 30), (2, 'air', 60), (2, 'obat', 15);
""")

for baris in db.execute("SELECT nama FROM posko WHERE kabupaten = 'Demak'"):
    print(baris)
```

Output:

```text
('Posko Sayung',)
```

Bacalah SQL seperti kalimat: *pilih* kolom `nama`, *dari* tabel `posko`, *yang* kabupatennya Demak.

| Perintah | Fungsi |
|---|---|
| `SELECT` | Membaca data |
| `INSERT` | Menambah baris |
| `UPDATE` | Mengubah baris |
| `DELETE` | Menghapus baris |

### 2.2 Menggabungkan tabel

`JOIN` mencocokkan foreign key dengan primary key:

```python
for baris in db.execute("""
    SELECT p.nama, s.barang, s.jumlah
    FROM stok s
    JOIN posko p ON p.id = s.posko_id
    WHERE s.barang = 'air'
    ORDER BY s.jumlah DESC"""):
    print(baris)

try:
    db.execute("INSERT INTO stok (posko_id, barang, jumlah) VALUES (99, 'air', 5)")
except sqlite3.IntegrityError as e:
    print("Ditolak:", e)
```

Output:

```text
('Posko Sayung', 'air', 120)
('Posko Mejobo', 'air', 60)
Ditolak: FOREIGN KEY constraint failed
```

Nama posko cukup disimpan sekali. Jika namanya berubah, satu baris saja yang diperbarui. Foreign key juga mencegah stok milik posko yang tidak ada.

### 2.3 Transaksi dan ACID

Memindahkan 50 air dari Sayung ke Mejobo memerlukan dua perubahan. Jika sistem gagal di tengah, airnya tidak boleh hilang. **Transaksi** menjamin keduanya terjadi, atau tidak sama sekali:

```python
def pindah(dari, ke, barang, n):
    try:
        with db:
            db.execute("UPDATE stok SET jumlah = jumlah + ? WHERE posko_id = ? AND barang = ?", (n, ke, barang))
            db.execute("UPDATE stok SET jumlah = jumlah - ? WHERE posko_id = ? AND barang = ?", (n, dari, barang))
        return "berhasil"
    except sqlite3.IntegrityError:
        return "dibatalkan"

def stok_air():
    return db.execute("SELECT posko_id, jumlah FROM stok WHERE barang = 'air' ORDER BY posko_id").fetchall()

print(pindah(1, 2, "air", 50), stok_air())
print(pindah(1, 2, "air", 500), stok_air())
```

Output:

```text
berhasil [(1, 70), (2, 110)]
dibatalkan [(1, 70), (2, 110)]
```

Pada percobaan kedua, penambahan 500 sempat dijalankan. Karena pengurangannya melanggar `CHECK`, semuanya dibatalkan dan stok kembali seperti semula.

| Huruf | Jaminan |
|---|---|
| **A**tomicity | Semua langkah berhasil atau semuanya batal |
| **C**onsistency | Aturan data tetap terpenuhi |
| **I**solation | Transaksi bersamaan tidak saling mengacaukan |
| **D**urability | Yang sudah disimpan tidak hilang saat listrik padam |

Contoh: PostgreSQL, MySQL, SQL Server, Oracle, SQLite.

## 3. Database NoSQL

Sekitar tahun 2000-an, data perusahaan internet tumbuh melebihi satu mesin. Ada dua cara memperbesar kapasitas:

- **Scale up**: mengganti dengan komputer yang lebih besar. Mudah, tetapi ada batasnya.
- **Scale out**: menambah komputer. Hampir tanpa batas, tetapi data harus dibagi dan disamakan.

Banyak database NoSQL dirancang untuk scale out dan skema yang lentur. “NoSQL” umumnya diartikan *not only SQL*.

| Jenis | Cara menyimpan | Contoh | Cocok untuk |
|---|---|---|---|
| Dokumen | Dokumen mirip JSON | MongoDB, CouchDB | Profil, katalog |
| Key-value | Kunci dan nilai | Redis, DynamoDB | Sesi, cache |
| Wide-column | Baris dengan kolom lentur | Cassandra, HBase | Tulisan sangat banyak |
| Graf | Titik dan hubungan | Neo4j | Jaringan sosial, rute |

### 3.1 Tabel atau dokumen?

![Satu posko disimpan sebagai dua tabel terhubung pada database relasional, dan sebagai satu dokumen utuh pada database dokumen](images/relasional-vs-dokumen.svg)

```python
dokumen = [
    {"nama": "Posko Sayung", "stok": {"air": 70, "selimut": 30}, "relawan": ["Ani", "Budi"]},
    {"nama": "Posko Mejobo", "stok": {"air": 110, "obat": 15}},
]

print("Satu posko:", dokumen[0])
print("Total air :", sum(d["stok"].get("air", 0) for d in dokumen))
```

Output:

```text
Satu posko: {'nama': 'Posko Sayung', 'stok': {'air': 70, 'selimut': 30}, 'relawan': ['Ani', 'Budi']}
Total air : 180
```

- **Mengambil satu posko lengkap**: dokumen unggul karena semuanya ada di satu tempat.
- **Menghitung total air semua posko**: tabel `stok` lebih cocok. Pada dokumen, setiap posko harus dibuka.
- **Menambah kolom baru** seperti `relawan`: dokumen tidak memerlukan perubahan skema, tetapi kode harus siap jika kolomnya tidak ada.

!!! note "Batasnya semakin kabur"
    PostgreSQL dapat menyimpan JSON dan direplikasi ke beberapa mesin. MongoDB mendukung transaksi beberapa dokumen. Pilihlah dari kebutuhan, bukan dari label.

## 4. NewSQL

NewSQL mencoba menggabungkan keduanya: memakai SQL dan transaksi ACID, tetapi tersebar di banyak mesin. Contohnya CockroachDB dan VoltDB. Imbalannya, mesin-mesin harus bersepakat lewat jaringan sebelum menyimpan, sehingga satu transaksi dapat lebih lambat dibanding satu database lokal.

| Aspek | Relasional | NoSQL | NewSQL |
|---|---|---|---|
| Skema | Tegas | Umumnya lentur | Tegas |
| Transaksi ACID | Kuat | Bervariasi | Kuat |
| Scale out | Perlu usaha tambahan | Dirancang untuk itu | Dirancang untuk itu |
| Bahasa | SQL | Berbeda-beda | SQL |

## 5. OLTP dan OLAP

![OLTP melayani banyak transaksi kecil dan menyimpan data per baris, sedangkan OLAP melayani analisis besar dan menyimpan data per kolom](images/oltp-vs-olap.svg)

| Aspek | OLTP | OLAP |
|---|---|---|
| Kepanjangan | *Online transaction processing* | *Online analytical processing* |
| Dipakai oleh | Aplikasi dan penggunanya | Analyst dan dashboard |
| Pola kerja | Banyak operasi kecil | Sedikit kueri besar |
| Contoh | “Simpan laporan ini” | “Rata-rata tinggi air per bulan” |
| Penyimpanan | Umumnya per baris | Umumnya per kolom |
| Produk | PostgreSQL, MySQL | BigQuery, Redshift, ClickHouse |

### 5.1 Mengapa per kolom?

Misalkan tabel memiliki 20 kolom, dan kita hanya menghitung rata-rata satu kolom:

```python
baris_data, kolom, byte_per_nilai = 1_000_000, 20, 8

per_baris = baris_data * kolom * byte_per_nilai
per_kolom = baris_data * 1 * byte_per_nilai
print(f"Simpan per baris: baca {per_baris / 1e6:.0f} MB")
print(f"Simpan per kolom: baca {per_kolom / 1e6:.0f} MB")
```

Output:

```text
Simpan per baris: baca 160 MB
Simpan per kolom: baca 8 MB
```

Penyimpanan per kolom melewati 19 kolom yang tidak diperlukan. Nilai sejenis yang berdekatan juga lebih mudah dikompres. Sebaliknya, menyimpan satu laporan baru berarti menulis ke 20 tempat, sehingga cara ini kurang cocok untuk OLTP. Perhitungan ini mengabaikan indeks dan kompresi.

!!! warning "Jangan menganalisis di database aplikasi"
    Kueri besar dapat memperlambat aplikasi yang sedang dipakai orang. Inilah alasan data disalin dari OLTP ke warehouse.

## 6. Alat dengan Tugas Khusus

- **Pencarian teks**: Elasticsearch dan Apache Solr.
- **Perhitungan besar**: Apache Spark. Spark adalah **mesin pemroses**, bukan database; datanya tetap tersimpan di tempat lain.

## 7. Cara Memilih

1. Mulailah dari database relasional jika belum ada alasan lain.
2. Pilih dokumen jika data selalu dibaca utuh dan bentuknya sering berubah.
3. Pilih key-value untuk data sementara yang harus sangat cepat.
4. Tambahkan warehouse saat analisis mulai mengganggu aplikasi.
5. Pertimbangkan database tersebar hanya jika satu mesin benar-benar tidak cukup.

## 8. Kesalahan Umum

1. Mengira NoSQL selalu lebih cepat.
2. Menyusun SQL dengan menyambung teks dari pengguna. Gunakan parameter `?` seperti contoh di atas agar terhindar dari SQL injection.
3. Lupa bahwa SQLite tidak memeriksa foreign key secara bawaan.
4. Menganggap skema lentur berarti tidak perlu merancang data.

## 9. Latihan

### Latihan 1 — OLTP atau OLAP?

(a) Relawan memperbarui stok. (b) Pimpinan meminta tren bantuan setahun. (c) Pengguna masuk ke aplikasi.

??? success "Kunci jawaban"

    (a) OLTP. (b) OLAP. (c) OLTP.

### Latihan 2 — Menulis SQL

Tampilkan jumlah seluruh barang untuk setiap posko, dari yang terbanyak.

??? success "Kunci jawaban"

    ```sql
    SELECT p.nama, SUM(s.jumlah) AS total
    FROM stok s
    JOIN posko p ON p.id = s.posko_id
    GROUP BY p.id
    ORDER BY total DESC;
    ```

    Setelah contoh transaksi dijalankan, hasilnya Posko Mejobo 125 dan Posko Sayung 100.

### Latihan 3 — Memilih database

Formulir laporan berubah setiap jenis bencana, dan laporan selalu dibuka satu per satu. Apa pilihan Anda?

??? success "Kunci jawaban"

    Database dokumen cocok. Alternatifnya PostgreSQL dengan kolom JSON: bagian yang tetap disimpan sebagai kolom biasa, bagian yang berubah sebagai JSON.

## 10. Checklist Penguasaan

- [ ] Saya dapat membedakan database dan DBMS.
- [ ] Saya dapat menulis SELECT dan JOIN sederhana.
- [ ] Saya dapat menjelaskan ACID dengan contoh.
- [ ] Saya dapat menyebut kelebihan dan kekurangan NoSQL.
- [ ] Saya dapat membedakan OLTP dan OLAP.

## 11. Ringkasan

- Relasional unggul pada aturan dan transaksi.
- NoSQL menawarkan skema lentur dan pembagian ke banyak mesin.
- NewSQL mencoba menyatukan SQL, ACID, dan scale out.
- OLTP menjalankan aplikasi, OLAP menjawab pertanyaan analisis.
- Langkah berikutnya adalah **Hadoop dan Spark**.

## Referensi

- Neagoie, A., & Bourke, D. *Complete A.I. & Machine Learning, Data Science Bootcamp*, video 207–210. Udemy.
- Kleppmann, M. (2017). *Designing Data-Intensive Applications*, bab 2, 3, dan 7. O'Reilly.
- PostgreSQL Global Development Group. *PostgreSQL Documentation: Tutorial*. postgresql.org.
