# Hadoop dan Spark

Apa yang dilakukan jika data tidak muat di satu komputer? Materi ini membahas cara menyimpannya dengan HDFS, memprosesnya dengan MapReduce, dan alasan Spark kemudian lebih banyak dipakai.

Video: 211 *Hadoop, HDFS and MapReduce*, 212 *Apache Spark and Apache Flink* (bagian Spark)

## Tujuan Pembelajaran

Setelah mempelajari materi ini, Anda diharapkan mampu:

1. Menjelaskan bagian-bagian utama Hadoop.
2. Menghitung blok dan replika pada HDFS.
3. Menulis MapReduce sederhana dengan Python.
4. Menjelaskan perbedaan MapReduce dan Spark.
5. Menilai kapan alat ini diperlukan.

## 1. Apa Itu Hadoop?

Hadoop adalah kerangka kerja open source untuk menyimpan dan memproses data besar di banyak komputer biasa.

| Bagian | Tugas |
|---|---|
| **HDFS** | Menyimpan file di banyak komputer |
| **MapReduce** | Memproses data di banyak komputer |
| **YARN** | Membagi CPU dan memori untuk setiap pekerjaan |

!!! note "Asal-usul Hadoop"
    Video menyebut Hadoop dikembangkan Yahoo lalu disumbangkan ke Apache. Riwayatnya sedikit berbeda: Doug Cutting dan Mike Cafarella memulainya di dalam proyek mesin pencari **Nutch**, terinspirasi dari makalah Google. Pada 2006 kodenya dipisahkan menjadi Hadoop di Apache, dan Yahoo menjadi pendukung besar pengembangannya.

Hadoop bekerja di balik layar. Aplikasi yang dipakai pengguna tetap memerlukan database OLTP.

## 2. HDFS: Satu File di Banyak Komputer

![File 300 MB dipecah menjadi tiga blok, lalu setiap blok disalin ke tiga dari empat DataNode, dengan NameNode mencatat lokasinya](images/hdfs.svg)

1. File dipecah menjadi **blok**, umumnya 128 MB.
2. Setiap blok disalin, umumnya **3 replika**, di komputer berbeda.
3. **NameNode** mencatat letak setiap blok. **DataNode** menyimpan isinya.

```python
import math

def hitung_hdfs(ukuran_mb, blok_mb=128, replika=3):
    return math.ceil(ukuran_mb / blok_mb), ukuran_mb * replika

for ukuran in (300, 1_000_000):
    blok, total = hitung_hdfs(ukuran)
    print(f"File {ukuran:,} MB -> {blok:,} blok, memakai {total:,} MB")
```

Output:

```text
File 300 MB -> 3 blok, memakai 900 MB
File 1,000,000 MB -> 7,813 blok, memakai 3,000,000 MB
```

Replika membuat penyimpanan tiga kali lipat, tetapi data tetap tersedia saat komputer rusak. Kita simulasikan:

```python
from itertools import combinations

node = ["A", "B", "C", "D"]
letak = {f"blok{i+1}": {node[(i + j) % 4] for j in range(3)} for i in range(3)}
for b, n in letak.items():
    print(b, sorted(n))

def selamat(mati):
    return all(n - set(mati) for n in letak.values())

for k in (1, 2, 3):
    aman = [selamat(m) for m in combinations(node, k)]
    print(f"{k} node mati: aman pada {sum(aman)} dari {len(aman)} kemungkinan")
```

Output:

```text
blok1 ['A', 'B', 'C']
blok2 ['B', 'C', 'D']
blok3 ['A', 'C', 'D']
1 node mati: aman pada 4 dari 4 kemungkinan
2 node mati: aman pada 6 dari 6 kemungkinan
3 node mati: aman pada 1 dari 4 kemungkinan
```

Dengan tiga replika, dua komputer mana pun boleh rusak bersamaan. Saat satu node hilang, HDFS membuat salinan baru di node lain. Penempatan pada simulasi dibuat sederhana; HDFS asli juga mempertimbangkan rak server.

!!! warning "Replika bukan backup"
    Jika seseorang menghapus file, semua replikanya ikut terhapus.

HDFS kurang cocok untuk jutaan file kecil karena NameNode harus mengingat semuanya di memori.

## 3. MapReduce

Gagasan utamanya: **kirim program ke tempat data**, bukan mengirim data ke program. Program berukuran kecil, sedangkan datanya besar.

![Alur MapReduce: setiap node melakukan map, hasilnya dikelompokkan berdasarkan kunci pada shuffle, lalu reduce menjumlahkan](images/mapreduce.svg)

| Tahap | Yang dilakukan | Contoh |
|---|---|---|
| **Map** | Mengubah setiap catatan menjadi pasangan kunci-nilai | `("air", 1)` |
| **Shuffle** | Mengumpulkan kunci yang sama | `"air": [1, 1, 1]` |
| **Reduce** | Merangkum setiap kunci | `("air", 3)` |

Kita menghitung kebutuhan dari laporan yang tersebar di tiga node:

```python
from collections import defaultdict

bagian = [
    ["butuh air dan obat", "butuh air"],
    ["butuh selimut", "obat habis"],
    ["air kotor", "butuh selimut dan air"],
]
BARANG = {"air", "obat", "selimut"}

def map_laporan(teks):
    return [(kata, 1) for kata in teks.split() if kata in BARANG]

hasil_map = [[p for teks in node_ini for p in map_laporan(teks)] for node_ini in bagian]
for i, h in enumerate(hasil_map, 1):
    print(f"Map node {i}:", h)

kelompok = defaultdict(list)                 # shuffle
for h in hasil_map:
    for kunci, nilai in h:
        kelompok[kunci].append(nilai)

hasil = {k: sum(v) for k, v in sorted(kelompok.items())}   # reduce
print("Reduce:", hasil)
```

Output:

```text
Map node 1: [('air', 1), ('obat', 1), ('air', 1)]
Map node 2: [('selimut', 1), ('obat', 1)]
Map node 3: [('air', 1), ('selimut', 1), ('air', 1)]
Reduce: {'air': 4, 'obat': 2, 'selimut': 2}
```

Di sini semuanya berjalan di satu komputer. Pada Hadoop, setiap `map` berjalan di node yang berbeda secara bersamaan.

**Shuffle** biasanya paling mahal karena data berpindah lewat jaringan. Salah satu cara menguranginya adalah menjumlahkan dahulu di setiap node, yang disebut *combiner*:

```python
from collections import Counter

hasil_combine = [Counter(k for k, _ in h) for h in hasil_map]
print("Pasangan tanpa combiner :", sum(len(h) for h in hasil_map))
print("Pasangan dengan combiner:", sum(len(c) for c in hasil_combine))
print("Hasil sama?", dict(sum(hasil_combine, Counter())) == hasil)
```

Output:

```text
Pasangan tanpa combiner : 8
Pasangan dengan combiner: 6
Hasil sama? True
```

Penghematannya kecil pada contoh ini, tetapi sangat besar jika satu node memuat jutaan kata yang sama.

### 3.1 Hive

Menulis MapReduce untuk setiap pertanyaan terasa melelahkan. **Apache Hive** menerima kueri mirip SQL, lalu menerjemahkannya menjadi pekerjaan di cluster:

```sql
SELECT barang, COUNT(*) FROM kebutuhan GROUP BY barang;
```

Dengan Hive, file di data lake dapat ditanyai seperti tabel. Ini tidak menjadikannya database OLTP: satu kueri dapat berjalan beberapa detik sampai beberapa menit.

## 4. Apache Spark

MapReduce menyimpan hasil setiap pekerjaan ke disk. Jika prosesnya terdiri atas sepuluh langkah, disk ditulis dan dibaca berulang kali. **Spark** menyusun langkah-langkah itu menjadi satu rencana dan menyimpan data antara **di memori** bila memungkinkan.

![MapReduce menulis ke disk di antara setiap langkah, sedangkan Spark meneruskan hasil antara lewat memori](images/mapreduce-vs-spark.svg)

| Aspek | MapReduce | Spark |
|---|---|---|
| Hasil antara | Disk | Memori, disk jika tidak cukup |
| Penulisan kode | Map dan reduce | DataFrame, SQL, Python, Scala, Java |
| Proses berulang, seperti machine learning | Lambat | Jauh lebih sesuai |
| Penyimpanan sendiri | Tidak, memakai HDFS | Tidak, membaca HDFS, S3, dan lainnya |

Spark **tidak menggantikan seluruh Hadoop**. Ia terutama menggantikan MapReduce, dan dapat tetap membaca data dari HDFS.

### 4.1 Lazy evaluation

Spark tidak langsung bekerja saat Anda menulis transformasi. Ia mencatat rencana, lalu menjalankannya ketika hasil diminta. Generator Python bersifat serupa:

```python
def baca():
    for n in (80, 45, 120):
        print("  membaca", n)
        yield n

rencana = (n for n in baca() if n > 50)
print("Rencana dibuat, belum ada yang dibaca")
print("Hasil:", list(rencana))
```

Output:

```text
Rencana dibuat, belum ada yang dibaca
  membaca 80
  membaca 45
  membaca 120
Hasil: [80, 120]
```

Karena mengetahui seluruh rencana, Spark dapat menghilangkan langkah yang tidak perlu, misalnya hanya membaca kolom yang dipakai.

### 4.2 Contoh kode Spark (opsional)

Contoh ini memerlukan Java dan `pip install pyspark`. Kodenya tidak dijalankan saat materi ini disusun, jadi outputnya tidak ditampilkan.

```python
from pyspark.sql import SparkSession, functions as F

spark = SparkSession.builder.appName("laporan").getOrCreate()
df = spark.createDataFrame(
    [("Demak", 80), ("Kudus", 45), ("Demak", 120)], ["kabupaten", "tinggi_cm"])

ringkas = (df.filter(F.col("tinggi_cm") > 50)
             .groupBy("kabupaten")
             .agg(F.max("tinggi_cm").alias("tertinggi")))
ringkas.show()      # baru di sini Spark bekerja
spark.stop()
```

Mirip pandas, tetapi kode yang sama dapat berjalan di laptop maupun di ratusan komputer.

## 5. Batch Processing

MapReduce dan Spark biasa dipakai untuk **batch processing**: kumpulkan data, lalu proses sekaligus, misalnya setiap malam. Hasilnya tersedia pagi hari.

Cara ini sederhana dan hemat, tetapi laporan pukul 08.00 baru terlihat keesokan harinya. Jika itu terlalu lama, diperlukan stream processing pada materi 06.

## 6. Apakah Anda Membutuhkannya?

| Ukuran data | Titik awal yang wajar |
|---|---|
| Muat di memori | pandas |
| Muat di disk satu komputer | SQL, DuckDB, atau Polars |
| Tidak muat atau terlalu lama di satu komputer | Spark atau warehouse cloud |

Banyak tim kini memakai penyimpanan objek seperti Amazon S3 sebagai data lake, sehingga tidak perlu merawat cluster HDFS sendiri. Konsep blok, replika, dan shuffle tetap berguna untuk memahami sistem tersebut.

## 7. Kesalahan Umum

1. Menganggap Hadoop sebagai satu database.
2. Menganggap replika sebagai backup.
3. Mengira Spark selalu lebih cepat. Untuk data kecil, persiapan cluster justru lebih lama.
4. Memanggil `collect()` pada data besar sehingga memori komputer utama penuh.

## 8. Latihan

### Latihan 1 — Menghitung blok

File 1.000 MB disimpan dengan blok 128 MB dan 3 replika. Berapa bloknya, dan berapa penyimpanan yang dipakai?

??? success "Kunci jawaban"

    ⌈1.000 / 128⌉ = 8 blok. Penyimpanannya 3.000 MB, karena blok terakhir hanya memakai ukuran sebenarnya.

### Latihan 2 — Merancang MapReduce

Cari tinggi air **maksimum** setiap kabupaten. Apa isi map dan reduce?

??? success "Kunci jawaban"

    Map menghasilkan `(kabupaten, tinggi)`. Reduce mengambil `max(nilai)`. Combiner aman dipakai karena maksimum dari beberapa maksimum tetap benar.

### Latihan 3 — Hati-hati dengan rata-rata

Mengapa combiner tidak boleh langsung menghitung rata-rata?

??? success "Kunci jawaban"

    Rata-rata dari rata-rata dapat salah. Node 1 berisi 10 dan 20 (rata-rata 15), node 2 berisi 60. Rata-rata keduanya 37,5, padahal yang benar 30. Kirimkan pasangan `(jumlah, banyak)` lalu bagi di akhir.

## 9. Checklist Penguasaan

- [ ] Saya dapat menjelaskan tugas HDFS, MapReduce, dan YARN.
- [ ] Saya dapat menghitung blok dan replika.
- [ ] Saya dapat menulis map, shuffle, dan reduce.
- [ ] Saya dapat menjelaskan mengapa Spark lebih cepat untuk proses bertahap.
- [ ] Saya dapat menilai apakah data saya memerlukan cluster.

## 10. Ringkasan

- HDFS memecah file menjadi blok dan menyimpan beberapa salinannya.
- MapReduce memproses data di tempatnya, lalu menggabungkan berdasarkan kunci.
- Hive memberi antarmuka SQL di atas data lake.
- Spark mengurangi bolak-balik ke disk dan menjadi pilihan batch yang populer.
- Langkah berikutnya adalah **Kafka dan Stream Processing**.

## Referensi

- Neagoie, A., & Bourke, D. *Complete A.I. & Machine Learning, Data Science Bootcamp*, video 211–212. Udemy.
- Apache Software Foundation. [*HDFS Architecture*](https://hadoop.apache.org/docs/r3.3.0/hadoop-project-dist/hadoop-hdfs/HdfsDesign.html).
- CIO. [*Apache Hadoop turns 10*](https://www.cio.com/article/3027631/apache-hadoop-turns-10.html).
- Dean, J., & Ghemawat, S. (2004). *MapReduce: Simplified Data Processing on Large Clusters*. OSDI.
- Zaharia, M., dkk. (2012). *Resilient Distributed Datasets*. NSDI.
