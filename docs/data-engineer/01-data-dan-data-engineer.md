# Data dan Data Engineer

Materi ini menjawab dua pertanyaan dasar: seperti apa bentuk data di dunia nyata, dan mengapa perusahaan membutuhkan orang khusus untuk mengurusnya.

Video: 201 *Data Engineering Introduction*, 202 *What Is Data?*, 203 *What Is A Data Engineer?*

## Tujuan Pembelajaran

Setelah mempelajari materi ini, Anda diharapkan mampu:

1. Menjelaskan posisi data engineer di antara peran data lainnya.
2. Membedakan data terstruktur, semi-terstruktur, tidak terstruktur, dan biner.
3. Membaca keempat bentuk data itu dengan Python.
4. Menjelaskan data mining, big data, dan data pipeline.

## 1. Pertanyaan yang Sering Terlewat

Saat belajar machine learning, data biasanya sudah berupa satu file rapi. Di tempat kerja, file itu tidak muncul sendiri:

- Dari mana datanya berasal?
- Siapa yang menggabungkan data aplikasi, sensor, dan laporan manual?
- Di mana data disimpan, dan berapa lama?
- Siapa yang tahu jika data hari ini tidak masuk?

Data engineer membangun sistem yang menjawab semua itu. Mirip **pustakawan**: pustakawan tidak menulis semua buku, tetapi mengumpulkan, menata, dan memastikan buku mudah ditemukan.

![Data engineer berada di antara sumber data seperti aplikasi, sensor, dan laporan, dengan pemakai seperti data scientist dan analyst](images/posisi-data-engineer.svg)

| Peran | Pertanyaan utama | Contoh hasil |
|---|---|---|
| Data engineer | Apakah datanya tersedia dan benar? | Pipeline laporan banjir setiap jam |
| Data analyst | Apa yang sudah terjadi? | Grafik laporan per kabupaten |
| Data scientist | Apa pola dan prediksinya? | Model jenis bantuan yang dibutuhkan |
| ML engineer | Bagaimana model berjalan stabil? | API klasifikasi tweet |

Perusahaan kecil sering belum memiliki data engineer. Satu orang mengerjakan semuanya, sampai data menjadi terlalu banyak untuk diurus sambil lalu.

## 2. Mengapa Data Bernilai?

Data berguna jika mengubah keputusan. Ada tiga pemakaian umum:

1. **Menjadi bagian produk**, misalnya rekomendasi video.
2. **Memantau keadaan**, misalnya jumlah laporan yang belum ditangani.
3. **Memperbaiki sesuatu**, misalnya menemukan halaman aplikasi yang lambat.

## 3. Empat Bentuk Data

![Empat bentuk data dari yang paling mudah sampai paling sulit diolah: terstruktur, semi-terstruktur, tidak terstruktur, dan biner](images/empat-bentuk-data.svg)

| Bentuk | Ciri | Contoh |
|---|---|---|
| Terstruktur | Baris dan kolom, tipe data ditetapkan | Tabel PostgreSQL atau MySQL |
| Semi-terstruktur | Ada penanda, tetapi bentuknya lentur | JSON, XML, CSV |
| Tidak terstruktur | Teks bebas tanpa kolom | Email, PDF, tweet |
| Biner | Deretan byte yang perlu didekode | Foto, audio, video |

!!! note "Di mana posisi CSV?"
    Kursus memasukkan CSV ke semi-terstruktur, sedangkan sumber lain menyebutnya terstruktur. Keduanya punya alasan: CSV memiliki baris dan kolom, tetapi tidak menyimpan tipe data dan tidak mencegah isi yang salah.

Foto tetap dapat disimpan rapi di dalam folder. Yang sulit adalah **memahami isinya** tanpa model tambahan.

### 3.1 Satu kejadian, empat bentuk

Satu laporan banjir dapat datang dalam empat bentuk. Kita mulai dari CSV dan JSON:

```python
import csv, io, json, re

teks_csv = "id,lokasi,tinggi_cm\n1,Demak,80\n"
baris = next(csv.DictReader(io.StringIO(teks_csv)))
print("CSV :", baris)
print("Tipe tinggi_cm:", type(baris["tinggi_cm"]).__name__)

teks_json = '{"id": 1, "lokasi": {"kab": "Demak", "desa": "Sayung"}, "butuh": ["perahu", "air"]}'
data = json.loads(teks_json)
print("JSON:", data["lokasi"]["desa"], "|", data["butuh"])
```

Output:

```text
CSV : {'id': '1', 'lokasi': 'Demak', 'tinggi_cm': '80'}
Tipe tinggi_cm: str
JSON: Sayung | ['perahu', 'air']
```

Dua hal terlihat di sini. CSV membaca `80` sebagai teks (`str`), sehingga kita yang harus mengubahnya menjadi angka. JSON dapat bertingkat dan memuat daftar, sesuatu yang sulit ditulis dalam satu baris CSV.

Selanjutnya teks bebas dan biner:

```python
pesan = "Tolong min, banjir di Sayung sudah 80 cm, butuh perahu!!"
cocok = re.search(r"(\d+)\s*cm", pesan)
print("Tinggi air:", int(cocok.group(1)))

awal_file = bytes([0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A])
print("Isi biner :", awal_file)
print("File PNG? :", awal_file.startswith(b"\x89PNG"))
```

Output:

```text
Tinggi air: 80
Isi biner : b'\x89PNG\r\n\x1a\n'
File PNG? : True
```

Regex hanya berhasil jika penulis memakai pola yang kita duga. “Air sepinggang” tidak akan terbaca. Dari biner, kita baru mengetahui jenis filenya; isi fotonya memerlukan model pengenal gambar.

## 4. Tiga Istilah Penting

### 4.1 Data mining

**Data mining** berarti mengolah data untuk menemukan pengetahuan di dalamnya, misalnya “laporan kekurangan air naik dua hari setelah banjir”. Yang ditambang adalah pola, bukan datanya.

### 4.2 Big data

Data disebut **big data** ketika satu komputer tidak lagi sanggup menyimpan atau memprosesnya dengan wajar. Ukurannya relatif, jadi perkirakan lebih dahulu:

```python
laporan_per_hari = 50_000
byte_per_laporan = 2_000
foto_per_hari = 20_000
byte_per_foto = 3_000_000

teks = laporan_per_hari * byte_per_laporan * 365
foto = foto_per_hari * byte_per_foto * 365
print(f"Teks setahun: {teks / 1e9:,.1f} GB")
print(f"Foto setahun: {foto / 1e12:,.1f} TB")
```

Output:

```text
Teks setahun: 36.5 GB
Foto setahun: 21.9 TB
```

Teksnya masih muat di laptop, sedangkan fotonya sudah memerlukan penyimpanan lain. Selain jumlah (*volume*), pertimbangkan juga kecepatan datangnya (*velocity*) dan keragamannya (*variety*).

!!! warning "Tidak semua data adalah big data"
    Jika data Anda puluhan GB, satu server dengan database biasa umumnya sudah cukup. Cluster menambah biaya dan pekerjaan perawatan.

### 4.3 Data pipeline

**Data pipeline** adalah rangkaian langkah otomatis yang memindahkan dan mengubah data dari sumber ke tempat pemakaian. Kata kuncinya *otomatis*: menyalin file sekali dengan tangan belum merupakan pipeline.

```python
def ambil():
    return ["Demak;80", "Kudus;45", "rusak", "Demak;95"]

def bersihkan(baris):
    for b in baris:
        bagian = b.split(";")
        if len(bagian) == 2:
            yield bagian[0], int(bagian[1])

def ringkas(data):
    hasil = {}
    for kab, tinggi in data:
        hasil[kab] = max(hasil.get(kab, 0), tinggi)
    return hasil

print(ringkas(bersihkan(ambil())))
```

Output:

```text
{'Demak': 95, 'Kudus': 45}
```

Tiga fungsi kecil ini sudah memiliki bentuk pipeline: ambil, bersihkan, sajikan. Kekurangannya, baris `rusak` hilang **diam-diam**. Materi 03 memperbaiki hal ini.

## 5. Kesalahan Umum

1. Menganggap data engineer hanya “mengurus database”.
2. Memakai alat big data untuk data yang muat di satu komputer.
3. Percaya bahwa kolom CSV sudah memiliki tipe yang benar.
4. Membuang data rusak tanpa mencatat jumlahnya.

## 6. Latihan

### Latihan 1 — Tentukan bentuknya

Kelompokkan: rekaman suara relawan, tabel stok gudang di MySQL, respons API cuaca berformat JSON, isi grup chat.

??? success "Kunci jawaban"

    Rekaman suara: biner. Tabel stok: terstruktur. Respons API: semi-terstruktur. Isi grup chat: tidak terstruktur.

### Latihan 2 — Siapa yang mengerjakan?

“Setiap pagi data sensor sungai kosong sejak pukul 02.00.” Peran mana yang pertama kali memeriksa?

??? success "Kunci jawaban"

    Data engineer, karena masalahnya ada pada ketersediaan data, bukan pada analisis atau modelnya.

### Latihan 3 — Memperkirakan ukuran

Sebanyak 200 sensor mengirim 100 byte setiap 10 detik. Berapa GB dalam setahun? Apakah ini big data?

??? success "Kunci jawaban"

    200 × 100 × 8.640 pengiriman per hari × 365 ≈ 63 GB. Ukurannya masih dapat ditangani satu server, jadi belum big data.

## 7. Checklist Penguasaan

- [ ] Saya dapat menjelaskan tugas data engineer dengan satu analogi.
- [ ] Saya dapat membedakan empat bentuk data beserta contohnya.
- [ ] Saya tahu mengapa nilai CSV perlu diubah tipenya.
- [ ] Saya dapat memperkirakan ukuran data sebelum memilih alat.
- [ ] Saya dapat menjelaskan apa itu data pipeline.

## 8. Ringkasan

- Data engineer membuat data tersedia, rapi, dan dapat dipercaya.
- Semakin bebas bentuk data, semakin besar usaha untuk memahaminya.
- Big data adalah soal kemampuan komputer, bukan soal angka tertentu.
- Pipeline adalah langkah pengolahan yang berjalan otomatis.
- Langkah berikutnya adalah **Data Lake dan Data Warehouse**.

## Referensi

- Neagoie, A., & Bourke, D. *Complete A.I. & Machine Learning, Data Science Bootcamp*, video 201–203. Udemy.
- Reis, J., & Housley, M. (2022). *Fundamentals of Data Engineering*. O'Reilly.
