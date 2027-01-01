# Pengantar Data Engineer

Sebelum model dilatih atau dashboard dibuat, seseorang harus memastikan datanya ada, lengkap, dan dapat dipercaya. Itulah pekerjaan **data engineer**. Bab ini menjelaskan perjalanan data dari sumber yang berantakan sampai siap dipakai.

Alurnya mengikuti bagian **Data Engineering** (video 201–213) pada kursus Udemy [Complete A.I. & Machine Learning, Data Science Bootcamp](https://www.udemy.com/course/complete-machine-learning-and-data-science-zero-to-mastery/learn/lecture/17657678) dari Zero To Mastery. Penjelasan, contoh, ilustrasi, dan kodenya disusun ulang dalam bahasa Indonesia, lalu diperdalam.

[Mulai Materi 01](01-data-dan-data-engineer.md){ .md-button .md-button--primary }

## Untuk Siapa Bab Ini?

Bab ini cocok jika Anda:

- belajar data science atau machine learning dan ingin tahu asal datanya;
- sering mendengar Hadoop, Spark, atau Kafka tetapi belum tahu fungsinya;
- ingin membangun pipeline data kecil dengan Python.

## Pertanyaan yang Akan Terjawab

- Apa beda data engineer, data scientist, dan data analyst?
- Apa beda data lake dan data warehouse?
- Apa itu ETL, dan mengapa pipeline harus aman dijalankan ulang?
- Mengapa jenis database begitu banyak?
- Bagaimana data disimpan dan dihitung di banyak komputer?
- Kapan data cukup diproses setiap malam, dan kapan harus saat itu juga?

## Peta Materi

![Alur data dari sumber, ingestion, data lake, transformasi, data warehouse, sampai pemakai, beserta nomor materinya](images/peta-data-engineer.svg)

| No. | Materi | Yang dipelajari | Video |
|---:|---|---|---|
| 01 | [Data dan Data Engineer](01-data-dan-data-engineer.md) | Empat bentuk data, big data, peran | 201–203 |
| 02 | [Data Lake dan Data Warehouse](02-data-lake-dan-warehouse.md) | Aliran data, siapa memakai apa | 204–205 |
| 03 | [Pipeline ETL](03-pipeline-etl.md) | Extract, transform, load, pemantauan | 206 |
| 04 | [Jenis Database](04-jenis-database.md) | SQL, NoSQL, NewSQL, OLTP, OLAP | 207–210 |
| 05 | [Hadoop dan Spark](05-hadoop-dan-spark.md) | HDFS, MapReduce, Hive, batch | 211–212 |
| 06 | [Kafka dan Stream Processing](06-kafka-dan-stream.md) | Topic, partition, window, Flink | 212–213 |
| 07 | [Proyek Mini](07-proyek-mini-pipeline.md) | Pipeline utuh dengan Python | – |

Materi 07 adalah pelengkap di luar kursus.

## Prasyarat

| Kebutuhan | Tempat belajar |
|---|---|
| Dasar Python | [Python untuk NLP](../disaster-ai-system/01-nlp/01-python-untuk-nlp.md) |
| Dasar regex | [Regex](../disaster-ai-system/01-nlp/03-regex.md) |

SQL dijelaskan dari awal di materi 04. Semua latihan memakai pustaka bawaan Python, termasuk SQLite, sehingga **tidak ada yang perlu dipasang**. Contoh kode Spark di materi 05 bersifat opsional.

## Cara Belajar yang Disarankan

1. Baca berurutan. Setiap materi memakai istilah dari materi sebelumnya.
2. Dalam satu halaman, jalankan kode dari atas ke bawah karena potongannya saling menyambung.
3. Ubah datanya, misalnya tambahkan baris rusak, lalu lihat akibatnya.
4. Kerjakan latihan sebelum membuka kunci jawaban.

Anda tidak perlu menghafal semua nama alat. Pahami **masalah yang diselesaikannya**; cara memakainya dapat dipelajari saat dibutuhkan.

## Istilah Singkat

| Istilah | Arti sederhana |
|---|---|
| Ingestion | Mengambil data dari sumber ke tempat penyimpanan |
| Data lake | Tempat menyimpan data mentah dalam berbagai format |
| Data warehouse | Tempat data rapi yang siap dianalisis |
| ETL | Ambil, ubah, lalu muat data |
| Batch | Memproses sekumpulan data sekaligus, terjadwal |
| Stream | Memproses data begitu data datang |
| Cluster | Banyak komputer yang bekerja sebagai satu sistem |

## Catatan tentang Sumber

- Videonya dibuat beberapa tahun lalu. Bagian yang sudah berubah atau terlalu disederhanakan diberi catatan di materinya.
- Kursusnya berbayar dan berbahasa Inggris. Anda dapat mempelajari bab ini tanpa menontonnya.

## Referensi

- Neagoie, A., & Bourke, D. *Complete A.I. & Machine Learning, Data Science Bootcamp*, bagian Data Engineering. Udemy.
- Reis, J., & Housley, M. (2022). *Fundamentals of Data Engineering*. O'Reilly.
- Kleppmann, M. (2017). *Designing Data-Intensive Applications*. O'Reilly.
