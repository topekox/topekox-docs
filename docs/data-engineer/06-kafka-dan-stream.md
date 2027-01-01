# Kafka dan Stream Processing

Peringatan banjir tidak berguna jika baru dihitung nanti malam. Materi ini membahas pemrosesan data begitu data datang, serta peran Kafka sebagai jalur pengirimannya.

Video: 212 *Apache Spark and Apache Flink* (bagian stream), 213 *Kafka and Stream Processing*

## Tujuan Pembelajaran

Setelah mempelajari materi ini, Anda diharapkan mampu:

1. Membandingkan batch dan stream processing.
2. Menjelaskan producer, topic, partition, offset, dan consumer.
3. Membuat tiruan Kafka sederhana dengan Python.
4. Menghitung window berdasarkan waktu kejadian.
5. Menjelaskan peran Kafka, Flink, Spark, dan Kinesis.

## 1. Batch dan Stream

![Batch mengumpulkan data lalu memprosesnya sekaligus, sedangkan stream memproses setiap data saat tiba](images/batch-vs-stream.svg)

| Aspek | Batch | Stream |
|---|---|---|
| Kapan diproses | Terjadwal | Saat data tiba |
| Jeda hasil | Menit sampai hari | Milidetik sampai detik |
| Kerumitan | Lebih sederhana | Lebih rumit, berjalan terus-menerus |
| Mengulang proses | Mudah | Perlu perencanaan |
| Contoh | Rekap bantuan harian | Peringatan tinggi air |

Pertanyaan penentunya: **apakah keputusan akan berubah jika hasilnya datang lebih cepat?** Jika rekap hanya dibaca setiap Senin, batch sudah cukup.

## 2. Masalah yang Diselesaikan Kafka

Misalkan lima sumber mengirim ke empat tujuan secara langsung. Setiap pasangan memerlukan sambungan sendiri:

```python
sumber, tujuan = 5, 4
print("Sambungan langsung :", sumber * tujuan)
print("Melalui Kafka      :", sumber + tujuan)
```

Output:

```text
Sambungan langsung : 20
Melalui Kafka      : 9
```

**Apache Kafka** berada di tengah: menerima pesan dari semua sumber, menyimpannya, lalu melayani siapa pun yang membutuhkan. Sumber tidak perlu mengetahui siapa pembacanya.

## 3. Cara Kerja Kafka

![Producer menulis ke topic yang terbagi menjadi tiga partition, lalu dua consumer group membaca dengan offset masing-masing](images/kafka-topic.svg)

| Istilah | Arti | Analogi |
|---|---|---|
| **Producer** | Pengirim pesan | Penulis |
| **Topic** | Kategori pesan | Buku catatan |
| **Partition** | Bagian dari topic | Jilid buku |
| **Offset** | Nomor urut pesan dalam partition | Nomor baris |
| **Consumer** | Pembaca pesan | Pembaca |
| **Consumer group** | Tim pembaca yang berbagi tugas | Tim yang membagi jilid |
| **Broker** | Server Kafka | Rak buku |

Tiga sifat penting:

1. **Pesan tidak hilang setelah dibaca.** Pesan disimpan selama masa retensi, sehingga pembaca lain dapat membacanya atau mengulang dari awal.
2. **Urutan dijamin hanya di dalam satu partition.** Pesan dengan kunci yang sama masuk ke partition yang sama, selama jumlah partition tidak berubah.
3. **Dalam satu consumer group, setiap partition dibaca satu consumer.** Maka jumlah partition membatasi banyaknya pembaca yang bekerja bersamaan.

### 3.1 Membuat tiruan Kafka

```python
from zlib import crc32

class Topic:
    def __init__(self, jumlah_partition):
        self.partition = [[] for _ in range(jumlah_partition)]
        self.offset = {}                       # (group, partition) -> posisi baca

    def kirim(self, kunci, nilai):
        p = crc32(kunci.encode()) % len(self.partition)
        self.partition[p].append((kunci, nilai))
        return p, len(self.partition[p]) - 1

    def baca(self, group, maksimal=100):
        hasil = []
        for p, pesan in enumerate(self.partition):
            mulai = self.offset.get((group, p), 0)
            ambil = pesan[mulai:mulai + maksimal]
            self.offset[(group, p)] = mulai + len(ambil)
            hasil += ambil
        return hasil

topic = Topic(3)
for kab, tinggi in [("Demak", 80), ("Kudus", 45), ("Pati", 30), ("Demak", 95), ("Demak", 120)]:
    p, o = topic.kirim(kab, tinggi)
    print(f"{kab:5} {tinggi:3} -> partition {p}, offset {o}")
```

Output:

```text
Demak  80 -> partition 1, offset 0
Kudus  45 -> partition 1, offset 1
Pati   30 -> partition 0, offset 0
Demak  95 -> partition 1, offset 2
Demak 120 -> partition 1, offset 3
```

Semua pesan Demak masuk ke partition yang sama, sehingga kenaikan 80 → 95 → 120 terbaca berurutan.

Sekarang dua tim membaca topic yang sama:

```python
print("Peringatan:", [n for _, n in topic.baca("peringatan") if n >= 90])
print("Arsip     :", len(topic.baca("arsip")), "pesan")

topic.kirim("Kudus", 100)
print("Peringatan:", topic.baca("peringatan"))
print("Arsip     :", topic.baca("arsip"))
```

Output:

```text
Peringatan: [95, 120]
Arsip     : 5 pesan
Peringatan: [('Kudus', 100)]
Arsip     : [('Kudus', 100)]
```

Setiap group mempunyai offset sendiri. Group peringatan tidak mengambil jatah group arsip, dan keduanya hanya menerima pesan yang belum dibaca.

!!! note "Yang tidak ada di tiruan ini"
    Kafka asli menyimpan pesan di disk, mereplikasinya ke beberapa broker, dan membagi partition secara otomatis di dalam group. Sejak versi 4.0, Kafka berjalan tanpa ZooKeeper, sehingga panduan lama yang meminta Anda memasang ZooKeeper sudah tidak berlaku.

### 3.2 Pesan dapat terbaca dua kali

Consumer dapat mati setelah memproses pesan tetapi sebelum mencatat offset. Setelah hidup lagi, pesan itu dibaca ulang. Jaminan ini disebut **at-least-once**: tidak ada yang hilang, tetapi bisa ganda.

```python
pesan = [("L1", 10), ("L2", 5), ("L2", 5), ("L3", 8)]     # L2 terkirim ulang

print("Dijumlah langsung:", sum(n for _, n in pesan))
print("Berdasarkan id   :", sum(dict(pesan).values()))
```

Output:

```text
Dijumlah langsung: 28
Berdasarkan id   : 23
```

Solusinya sudah kita kenal dari materi 03: buat prosesnya **idempoten** dengan `id` unik.

## 4. Window: Menghitung Data yang Tidak Berakhir

Data stream tidak memiliki akhir, jadi “rata-rata semuanya” tidak pernah selesai. Kita menghitung per potongan waktu yang disebut **window**.

Ada dua jenis waktu:

- **Event time**: kapan kejadian berlangsung.
- **Processing time**: kapan sistem menerimanya.

Keduanya berbeda saat sinyal di lokasi bencana buruk. Gunakan event time agar data masuk ke periode yang benar.

![Kejadian ditempatkan pada window lima menit menurut waktu kejadian, dengan satu data terlambat yang masih diterima dan satu yang melewati batas](images/window-stream.svg)

**Watermark** adalah perkiraan “data sampai waktu ini seharusnya sudah tiba”. Data yang lebih lama dari batas itu dianggap terlalu terlambat.

```python
LEBAR, TOLERANSI = 5, 3            # menit
# (waktu kejadian, tinggi) menurut urutan TIBA
aliran = [(1, 50), (3, 60), (6, 80), (4, 70), (11, 90), (2, 65), (13, 95)]

window, terlambat, terbesar = {}, [], 0
for waktu, tinggi in aliran:
    terbesar = max(terbesar, waktu)
    watermark = terbesar - TOLERANSI
    awal = waktu // LEBAR * LEBAR
    if awal + LEBAR <= watermark:          # window-nya sudah ditutup
        terlambat.append((waktu, tinggi))
        continue
    window.setdefault(awal, []).append(tinggi)

for awal, nilai in sorted(window.items()):
    print(f"Menit {awal:2}-{awal + LEBAR - 1:2}: maksimum {max(nilai)}, {len(nilai)} data")
print("Terlalu terlambat:", terlambat)
```

Output:

```text
Menit  0- 4: maksimum 70, 3 data
Menit  5- 9: maksimum 80, 1 data
Menit 10-14: maksimum 95, 2 data
Terlalu terlambat: [(2, 65)]
```

Data menit 4 tiba setelah data menit 6, tetapi masih diterima karena watermark baru di menit 3. Data menit 2 tiba saat watermark sudah di menit 8, sehingga window 0–4 telah ditutup.

Toleransi lebih panjang menangkap lebih banyak data, tetapi hasil akhirnya lebih lama ditunggu. Data terlambat sebaiknya disimpan terpisah, tidak dibuang.

## 5. Siapa Mengerjakan Apa?

| Alat | Peran utama |
|---|---|
| **Apache Kafka** | Menerima, menyimpan, dan mengalirkan pesan |
| **Apache Flink** | Memproses stream kejadian demi kejadian |
| **Spark Structured Streaming** | Memproses stream, bawaannya sebagai *micro-batch* |
| **Amazon Kinesis** | Layanan stream terkelola di AWS |
| **Apache Storm** | Pemroses stream generasi awal |

**Micro-batch** berarti data dikumpulkan dalam potongan sangat kecil, lalu setiap potongan diproses sebagai batch. Jedanya dapat di bawah satu detik, sehingga cukup untuk banyak kebutuhan. Flink lebih menarik jika jedanya harus sangat rendah atau logika kejadiannya rumit.

!!! note "Posisi Kinesis"
    Video menempatkan Kinesis di dua posisi: sebagai pemroses dan sebagai pengganti Kafka. Keduanya masuk akal karena Kinesis adalah keluarga layanan. Kinesis Data Streams sejajar dengan Kafka, sedangkan pemrosesannya dikerjakan layanan lain.

## 6. Gambaran Lengkap

Semua materi kini dapat disatukan:

![Arsitektur lengkap: sumber masuk ke Kafka, bercabang ke jalur stream untuk peringatan dan jalur batch melalui data lake dan Spark ke warehouse](images/arsitektur-lengkap.svg)

1. Aplikasi dan sensor mengirim pesan ke **Kafka**.
2. **Flink** membaca pesan dan mengirim peringatan dalam hitungan detik.
3. Pesan yang sama disimpan ke **data lake** (HDFS atau S3).
4. **Spark** membersihkan data setiap malam dan mengisi **warehouse**.
5. Analyst memakai warehouse, data scientist memakai lake.

Tidak semua organisasi memerlukan semua kotak ini. Mulailah dari jalur batch, lalu tambahkan stream ketika ada keputusan yang memang mendesak.

## 7. Kesalahan Umum

1. Memilih stream karena terdengar modern, padahal hasilnya dibaca seminggu sekali.
2. Mengharapkan urutan pesan antarpartition.
3. Menambah consumer melebihi jumlah partition, lalu heran karena sebagian menganggur.
4. Menganggap setiap pesan pasti diproses tepat satu kali.
5. Mengelompokkan data menurut waktu tiba, bukan waktu kejadian.

## 8. Latihan

### Latihan 1 — Batch atau stream?

(a) Laporan bulanan donasi. (b) Deteksi kenaikan air mendadak. (c) Melatih ulang model setiap minggu.

??? success "Kunci jawaban"

    (a) Batch. (b) Stream. (c) Batch.

### Latihan 2 — Jumlah pembaca

Topic memiliki 3 partition. Satu consumer group berisi 5 consumer. Berapa yang bekerja?

??? success "Kunci jawaban"

    Tiga. Dua lainnya menganggur sebagai cadangan. Tambahkan partition jika perlu, tetapi ingat bahwa pembagian kuncinya dapat berubah.

### Latihan 3 — Mengubah toleransi

Pada kode window, ubah `TOLERANSI` menjadi 7. Apakah data menit 2 diterima?

??? success "Kunci jawaban"

    Ya. Saat data itu tiba, watermark = 11 − 7 = 4, sedangkan window 0–4 baru ditutup ketika watermark mencapai 5. Window itu menjadi berisi 4 data.

## 9. Checklist Penguasaan

- [ ] Saya dapat memilih batch atau stream dengan alasan.
- [ ] Saya dapat menjelaskan topic, partition, dan offset.
- [ ] Saya tahu kapan urutan pesan dijamin.
- [ ] Saya dapat membedakan event time dan processing time.
- [ ] Saya dapat menjelaskan posisi setiap alat pada gambar arsitektur.

## 10. Ringkasan

- Batch sederhana dan hemat; stream memberi hasil cepat.
- Kafka menyimpan pesan dan melayani banyak pembaca secara terpisah.
- Pesan dapat terbaca ganda, jadi prosesnya harus idempoten.
- Window dan watermark membuat data tanpa akhir dapat dihitung.
- Langkah berikutnya adalah **Proyek Mini**.

## Referensi

- Neagoie, A., & Bourke, D. *Complete A.I. & Machine Learning, Data Science Bootcamp*, video 212–213. Udemy.
- Apache Software Foundation. *Apache Kafka Documentation*. kafka.apache.org.
- Apache Software Foundation. [*Apache Kafka 4.0.0 Release Announcement*](https://kafka.apache.org/blog/2025/03/18/apache-kafka-4.0.0-release-announcement/).
- Apache Software Foundation. [*Structured Streaming Programming Guide*](https://spark.apache.org/docs/3.5.6/structured-streaming-programming-guide.html).
- Kleppmann, M. (2017). *Designing Data-Intensive Applications*, bab 11. O'Reilly.
