# REST API untuk Model IndoBERT

Model yang sudah dilatih masih berupa folder di komputer Anda. Agar dapat dipakai oleh website, dashboard, atau aplikasi lain, model perlu dibungkus menjadi **REST API**. Pada materi ini kita membuatnya dengan **FastAPI**.

## Tujuan Pembelajaran

Setelah mempelajari materi ini, Anda diharapkan mampu:

1. Menjelaskan konsep API, endpoint, request, dan response.
2. Memisahkan kode model dari kode API.
3. Membuat endpoint `/health`, `/predict`, dan `/predict/batch`.
4. Memvalidasi input dengan Pydantic.
5. Menguji API secara otomatis.
6. Mengukur waktu respons.
7. Memahami dasar keamanan dan deployment.

## Prasyarat

- Folder `artifacts/indobert-emergency` dari materi **Fine-Tuning IndoBERT**.
- Dasar JSON dari materi **Python untuk NLP**.

```bash
pip install fastapi "uvicorn[standard]" torch transformers httpx pytest
```

## 1. Apa Itu REST API?

API adalah cara satu program meminta layanan dari program lain. Analoginya adalah restoran:

| Restoran | REST API |
|---|---|
| Pelanggan | Website atau dashboard |
| Pelayan | API |
| Pesanan | Request |
| Dapur | Model IndoBERT |
| Makanan | Response |

Pelanggan tidak perlu mengetahui cara dapur bekerja. Begitu pula, website tidak perlu memahami PyTorch.

```text
Website ──request (JSON)──► FastAPI ──teks──► IndoBERT
Website ◄──response (JSON)── FastAPI ◄─label── IndoBERT
```

### 1.1 Istilah penting

| Istilah | Penjelasan |
|---|---|
| Endpoint | Alamat layanan, misalnya `/predict`. |
| GET | Mengambil informasi. |
| POST | Mengirim data untuk diproses. |
| Status code | Kode hasil: 200 berhasil, 422 input tidak valid, 500 kesalahan server. |
| Schema | Aturan bentuk data. |

## 2. Struktur Folder

```text
disaster-emergency-nlp/
├── artifacts/
│   └── indobert-emergency/     # model dan tokenizer
├── src/
│   └── api/
│       ├── classifier.py       # memuat model dan memprediksi
│       └── main.py             # endpoint FastAPI
└── tests/
    └── test_api.py
```

Kode model dan API dipisahkan supaya masing-masing mudah diuji dan diganti.

## 3. Membuat Kelas Prediksi

Simpan kode berikut sebagai `src/api/classifier.py`:

```python title="src/api/classifier.py"
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


class EmergencyClassifier:
    def __init__(self, folder: str, ambang: float = 0.5, max_length: int = 128):
        self.tokenizer = AutoTokenizer.from_pretrained(folder)
        self.model = AutoModelForSequenceClassification.from_pretrained(folder)
        self.model.eval()
        self.ambang = ambang
        self.max_length = max_length
        # Baca posisi label dari konfigurasi, jangan menebak urutannya
        self.idx = self.model.config.label2id["Emergency"]

    @torch.inference_mode()
    def predict(self, daftar_teks: list[str]) -> list[dict]:
        enc = self.tokenizer(
            daftar_teks, padding=True, truncation=True,
            max_length=self.max_length, return_tensors="pt")
        prob = self.model(**enc).logits.softmax(-1)[:, self.idx].tolist()
        hasil = []
        for p in prob:
            darurat = p >= self.ambang
            hasil.append({
                "label": "Emergency" if darurat else "Non-Emergency",
                "confidence": round(p if darurat else 1 - p, 4),
                "prob_emergency": round(p, 4),
            })
        return hasil
```

`torch.inference_mode()` mematikan pencatatan gradien sehingga prediksi lebih hemat memori.

Uji kelas ini sebelum membuat API:

```python
from src.api.classifier import EmergencyClassifier

clf = EmergencyClassifier("artifacts/indobert-emergency")
for teks in ["Tolong, rumah kami terendam!", "Cuaca hari ini cerah"]:
    print(teks, "->", clf.predict([teks])[0])
```

Output:

```text
Tolong, rumah kami terendam! -> {'label': 'Emergency', 'confidence': 0.9085, 'prob_emergency': 0.9085}
Cuaca hari ini cerah -> {'label': 'Non-Emergency', 'confidence': 0.9043, 'prob_emergency': 0.0957}
```

## 4. Membuat API

Simpan sebagai `src/api/main.py`:

```python title="src/api/main.py"
import os
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import FastAPI, Request
from pydantic import BaseModel, Field, StringConstraints

from src.api.classifier import EmergencyClassifier

FOLDER_MODEL = os.getenv("MODEL_DIR", "artifacts/indobert-emergency")
AMBANG = float(os.getenv("AMBANG", "0.5"))

# Teks dibersihkan dari spasi tepi, lalu panjangnya diperiksa
Teks = Annotated[str, StringConstraints(
    strip_whitespace=True, min_length=3, max_length=1000)]


class PredictRequest(BaseModel):
    text: Teks


class BatchRequest(BaseModel):
    texts: list[Teks] = Field(min_length=1, max_length=32)


class PredictResponse(BaseModel):
    label: str
    confidence: float
    prob_emergency: float


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Model dimuat satu kali saat server menyala
    app.state.clf = EmergencyClassifier(FOLDER_MODEL, ambang=AMBANG)
    yield


app = FastAPI(title="Disaster Emergency API", version="0.1.0", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok", "ambang": AMBANG}


@app.post("/predict", response_model=PredictResponse)
def predict(body: PredictRequest, request: Request):
    return request.app.state.clf.predict([body.text])[0]


@app.post("/predict/batch", response_model=list[PredictResponse])
def predict_batch(body: BatchRequest, request: Request):
    return request.app.state.clf.predict(body.texts)
```

### 4.1 Penjelasan kode

| Bagian | Fungsi |
|---|---|
| `lifespan` | Memuat model sekali saat server menyala, bukan pada setiap request. |
| `PredictRequest` | Memastikan `text` ada dan panjangnya 3–1000 karakter. |
| `response_model` | Menjamin bentuk response konsisten. |
| `os.getenv` | Mengatur folder model dan ambang tanpa mengubah kode. |
| `def` pada endpoint | FastAPI menjalankannya di thread terpisah, sehingga prediksi tidak memblokir server. |

## 5. Menjalankan Server

Jalankan dari folder utama proyek:

```bash
uvicorn src.api.main:app --reload
```

Lalu buka `http://127.0.0.1:8000/docs`. FastAPI otomatis membuat halaman dokumentasi interaktif untuk mencoba setiap endpoint.

`--reload` memuat ulang server saat kode berubah. Gunakan hanya saat pengembangan.

## 6. Mencoba API

`TestClient` memungkinkan kita memanggil API dari Python tanpa menyalakan server:

```python
import json
from fastapi.testclient import TestClient
from src.api.main import app

client = TestClient(app)
client.__enter__()          # menjalankan lifespan agar model dimuat

r = client.get("/health")
print(r.status_code, r.json())
```

Output:

```text
200 {'status': 'ok', 'ambang': 0.5}
```

### 6.1 Prediksi satu teks

```python
r = client.post("/predict", json={
    "text": "Tolong bantu kami, rumah sudah terendam banjir."})
print("Status:", r.status_code)
print(json.dumps(r.json(), indent=2))
```

Output:

```text
Status: 200
{
  "label": "Emergency",
  "confidence": 0.8718,
  "prob_emergency": 0.8718
}
```

`confidence` adalah probabilitas untuk label yang dipilih, sedangkan `prob_emergency` selalu merupakan probabilitas kelas `Emergency`. Keduanya bukan bukti bahwa laporan itu benar.

### 6.2 Prediksi beberapa teks

```python
teks = [
    "Butuh perahu untuk evakuasi lansia",
    "Selamat pagi, semoga harimu menyenangkan",
    "Air bersih habis di posko pengungsian",
]
r = client.post("/predict/batch", json={"texts": teks})
for t, h in zip(teks, r.json()):
    print(f"{h['label']:13s} {h['prob_emergency']:.3f}  {t}")
```

Output:

```text
Non-Emergency 0.424  Butuh perahu untuk evakuasi lansia
Non-Emergency 0.260  Selamat pagi, semoga harimu menyenangkan
Non-Emergency 0.273  Air bersih habis di posko pengungsian
```

Perhatikan bahwa **dua prediksi keliru**. “Butuh perahu untuk evakuasi lansia” dan “Air bersih habis di posko pengungsian” seharusnya `Emergency`. API-nya berfungsi dengan benar, tetapi modelnya hanya dilatih dengan 56 kalimat. API yang berjalan lancar tidak berarti modelnya siap dipakai.

### 6.3 Memanggil dengan curl

Saat server menyala, aplikasi apa pun dapat memanggilnya:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "Tolong bantu kami, rumah sudah terendam banjir."}'
```

Hasilnya adalah JSON dengan bentuk yang sama seperti pada Bagian 6.1.

## 7. Input yang Tidak Valid

API akan menerima input yang salah, sengaja maupun tidak. Mari kita uji:

```python
kasus = {
    "teks kosong": {"text": "   "},
    "kolom salah": {"teks": "halo semua"},
    "bukan teks": {"text": 123},
    "terlalu panjang": {"text": "a" * 1001},
}
for nama, body in kasus.items():
    r = client.post("/predict", json=body)
    print(f"{nama:16s} -> {r.status_code}: {r.json()['detail'][0]['msg']}")
```

Output:

```text
teks kosong      -> 422: String should have at least 3 characters
kolom salah      -> 422: Field required
bukan teks       -> 422: Input should be a valid string
terlalu panjang  -> 422: String should have at most 1000 characters
```

Pydantic menolak semuanya dengan status 422 dan pesan yang jelas, sebelum teks mencapai model.

## 8. Mengukur Kecepatan

```python
import statistics
import time

contoh = {"text": "Air terus naik dan kami belum dievakuasi"}
client.post("/predict", json=contoh)           # pemanasan

waktu = []
for _ in range(30):
    mulai = time.perf_counter()
    client.post("/predict", json=contoh)
    waktu.append((time.perf_counter() - mulai) * 1000)

print(f"Median   : {statistics.median(waktu):.1f} ms")
print(f"Terlama  : {max(waktu):.1f} ms")
```

Output:

```text
Median   : 41.1 ms
Terlama  : 92.9 ms
```

Angka ini bergantung pada komputer Anda dan belum termasuk waktu jaringan. Laporkan median serta nilai terlama atau persentil ke-95, bukan hanya rata-rata.

Jika terlalu lambat, coba kirim data secara batch, kecilkan `max_length`, atau gunakan GPU.

## 9. Pengujian Otomatis

Simpan sebagai `tests/test_api.py`:

```python title="tests/test_api.py"
import pytest
from fastapi.testclient import TestClient

from src.api.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health(client):
    assert client.get("/health").json()["status"] == "ok"


def test_bentuk_response(client):
    r = client.post("/predict", json={"text": "Tolong kirim perahu"})
    assert r.status_code == 200
    data = r.json()
    assert data["label"] in {"Emergency", "Non-Emergency"}
    assert 0 <= data["prob_emergency"] <= 1


@pytest.mark.parametrize("teks", ["", "   ", "a" * 1001])
def test_input_tidak_valid(client, teks):
    assert client.post("/predict", json={"text": teks}).status_code == 422


def test_batch_menjaga_urutan(client):
    teks = ["Tolong kirim perahu", "Cuaca hari ini cerah"]
    batch = client.post("/predict/batch", json={"texts": teks}).json()
    satuan = [client.post("/predict", json={"text": t}).json() for t in teks]
    for b, s in zip(batch, satuan):
        assert b["prob_emergency"] == pytest.approx(s["prob_emergency"], abs=1e-3)
```

Jalankan:

```bash
python -m pytest tests/test_api.py -v
```


Output:

```text
tests/test_api.py::test_health PASSED
tests/test_api.py::test_bentuk_response PASSED
tests/test_api.py::test_input_tidak_valid[] PASSED
tests/test_api.py::test_input_tidak_valid[   ] PASSED
tests/test_api.py::test_input_tidak_valid[teks2] PASSED
tests/test_api.py::test_batch_menjaga_urutan PASSED
6 passed
```

Pengujian ini memeriksa **perilaku API**, bukan kualitas model. Kualitas model diukur dengan metrik pada materi evaluasi.

## 10. Menyimpan Log dengan Aman

Log membantu pemantauan, tetapi teks laporan dapat memuat data pribadi. Catat seperlunya:

| Boleh dicatat | Sebaiknya dihindari |
|---|---|
| Waktu dan durasi request | Isi teks lengkap |
| Label dan probabilitas | Nomor telepon dan alamat |
| Versi model | Identitas pengirim |

Jika teks memang perlu disimpan untuk perbaikan model, samarkan dahulu, batasi akses, dan tentukan masa penyimpanannya.

### 10.1 Menyimpan prediksi ke database

Database menyimpan riwayat prediksi dan hasil tinjauan petugas. Contoh ini memakai SQLite karena sudah tersedia di Python:

```python title="src/api/penyimpanan.py"
import sqlite3

SKEMA = """
CREATE TABLE IF NOT EXISTS prediksi (
    id              INTEGER PRIMARY KEY,
    dibuat_pada     TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    teks_tersamar   TEXT NOT NULL,
    label           TEXT NOT NULL,
    prob_emergency  REAL NOT NULL CHECK (prob_emergency BETWEEN 0 AND 1),
    versi_model     TEXT NOT NULL,
    label_petugas   TEXT
)"""

def simpan(db, teks_tersamar, hasil, versi_model):
    # Tanda ? mencegah SQL injection; jangan menyusun query dengan f-string
    cur = db.execute(
        "INSERT INTO prediksi (teks_tersamar, label, prob_emergency, versi_model) "
        "VALUES (?, ?, ?, ?)",
        (teks_tersamar, hasil["label"], hasil["prob_emergency"], versi_model))
    db.commit()
    return cur.lastrowid

def koreksi(db, id_prediksi, label_petugas):
    db.execute("UPDATE prediksi SET label_petugas = ? WHERE id = ?",
               (label_petugas, id_prediksi))
    db.commit()
```

Coba dengan database sementara di memori:

```python
db = sqlite3.connect(":memory:")
db.execute(SKEMA)

a = simpan(db, "Tolong kirim perahu, hubungi [TELEPON]",
           {"label": "Emergency", "prob_emergency": 0.91}, "v1")
b = simpan(db, "Posko kami kehabisan air bersih",
           {"label": "Non-Emergency", "prob_emergency": 0.36}, "v1")
koreksi(db, a, "Emergency")
koreksi(db, b, "Emergency")          # petugas menemukan false negative

for baris in db.execute("SELECT id, label, label_petugas FROM prediksi"):
    print(baris)
salah = db.execute("SELECT COUNT(*) FROM prediksi "
                   "WHERE label_petugas <> label").fetchone()[0]
print("Prediksi yang dikoreksi:", salah)
```

Output:

```text
(1, 'Emergency', 'Emergency')
(2, 'Non-Emergency', 'Emergency')
Prediksi yang dikoreksi: 1
```

Untuk beberapa pengguna sekaligus, gunakan PostgreSQL. Polanya sama dengan driver `psycopg`, tetapi penanda parameternya `%s`, kolom `id` memakai `GENERATED ALWAYS AS IDENTITY`, dan waktu memakai `TIMESTAMPTZ`.

### 10.2 Memantau perubahan data

Setelah API dipakai, bahasa dan jenis kejadian dapat berbeda dari data training. Perubahan ini disebut **data drift**. Label asli biasanya belum tersedia, jadi pantau dahulu sebaran probabilitasnya dengan **Population Stability Index** (PSI):

\[
PSI = \sum_i (a_i - r_i)\,\ln\frac{a_i}{r_i}
\]

\(r_i\) adalah proporsi data acuan pada kelompok ke-\(i\), sedangkan \(a_i\) adalah proporsi data terbaru.

```python
import numpy as np

def psi(acuan, terbaru, kelompok=5):
    batas = np.linspace(0, 1, kelompok + 1)
    r = np.histogram(acuan, batas)[0] / len(acuan)
    a = np.histogram(terbaru, batas)[0] / len(terbaru)
    r, a = np.clip(r, 1e-4, None), np.clip(a, 1e-4, None)   # hindari log(0)
    return float(np.sum((a - r) * np.log(a / r)))

rng = np.random.default_rng(42)          # probabilitas simulasi
acuan = rng.beta(2, 5, 1000)
print("Minggu normal  :", round(psi(acuan, rng.beta(2, 5, 500)), 3))
print("Kejadian baru  :", round(psi(acuan, rng.beta(4, 3, 500)), 3))
```

Output:

```text
Minggu normal  : 0.019
Kejadian baru  : 2.64
```

Patokan yang sering dipakai: di bawah 0,1 stabil, 0,1–0,25 perlu diperhatikan, dan di atas 0,25 berubah besar. Patokan ini hanya aturan praktis. PSI tinggi juga wajar saat bencana benar-benar terjadi, sehingga artinya adalah **periksa datanya**, bukan langsung latih ulang.

| Yang dipantau | Tindakan jika berubah |
|---|---|
| PSI probabilitas | Baca sampel tweet terbaru |
| Persentase koreksi petugas | Hitung recall dan precision pada sampel berlabel |
| Waktu respons dan jumlah error | Periksa server |

Ambil juga sampel acak prediksi `Non-Emergency` untuk ditinjau. Jika hanya `Emergency` yang diperiksa, false negative tidak akan pernah terlihat. Sebelum mengganti model, bandingkan model lama dan baru pada test set yang sama, lalu simpan model lama agar dapat dikembalikan.

## 11. Keamanan Dasar

Sebelum API dapat diakses publik:

- gunakan HTTPS;
- tambahkan autentikasi, misalnya API key;
- batasi jumlah request (*rate limiting*);
- atur CORS hanya untuk domain website Anda;
- simpan rahasia di environment variable, bukan di kode;
- jangan menampilkan detail error internal kepada pengguna.

Contoh pemeriksaan API key:

```python title="contoh_api_key.py"
import os
import secrets
from fastapi import Depends, FastAPI, HTTPException
from fastapi.security import APIKeyHeader

os.environ["API_KEY"] = "kunci-contoh"      # hanya untuk demo

header = APIKeyHeader(name="X-API-Key", auto_error=False)

def cek_kunci(kunci: str | None = Depends(header)):
    if not secrets.compare_digest(kunci or "", os.environ["API_KEY"]):
        raise HTTPException(status_code=401, detail="API key tidak valid")

demo = FastAPI()

@demo.get("/rahasia", dependencies=[Depends(cek_kunci)])
def rahasia():
    return {"pesan": "akses diterima"}

c = TestClient(demo)
print(c.get("/rahasia").status_code, c.get("/rahasia").json())
print(c.get("/rahasia", headers={"X-API-Key": "kunci-contoh"}).json())
```

Output:

```text
401 {'detail': 'API key tidak valid'}
{'pesan': 'akses diterima'}
```

## 12. Deployment dengan Docker

Docker mengemas aplikasi beserta dependensinya agar berjalan sama di berbagai komputer.

```dockerfile
FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY src/ src/
COPY artifacts/indobert-emergency/ artifacts/indobert-emergency/
RUN useradd --create-home appuser
USER appuser
EXPOSE 8000
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

```bash
docker build -t disaster-api .
docker run --rm -p 8000:8000 disaster-api
```

`Dockerfile` ini adalah contoh awal. Pastikan `requirements.txt` proyek model Anda memuat versi paket yang sudah diuji. Setiap worker Uvicorn memuat salinan model sendiri, sehingga dua worker memerlukan memori sekitar dua kali lipat.

## 13. Kesalahan Umum

1. Memuat model pada setiap request sehingga API sangat lambat.
2. Tidak membatasi panjang teks dan jumlah data batch.
3. Menganggap indeks 1 pasti `Emergency` tanpa membaca `label2id`.
4. Preprocessing di API berbeda dari saat training.
5. Menyimpan API key di repository.
6. Memicu tindakan darurat otomatis hanya dari prediksi model.

## 14. Latihan

### Latihan 1 — Endpoint info

Tambahkan endpoint `GET /model-info` yang mengembalikan nama folder model, ambang, dan `max_length`.

### Latihan 2 — Mengubah ambang

Jalankan API dengan `AMBANG=0.3`. Kalimat mana yang labelnya berubah?

??? tip "Petunjuk"

    Linux/macOS: `AMBANG=0.3 uvicorn src.api.main:app`. PowerShell: `$env:AMBANG="0.3"; uvicorn src.api.main:app`.

### Latihan 3 — Status tinjauan

Tambahkan kolom `perlu_tinjau` yang bernilai `true` jika `prob_emergency` berada antara 0,3 dan 0,7. Tulis juga pengujiannya.

### Latihan 4 — Batas batch

Kirim 33 teks ke `/predict/batch`. Status code apa yang muncul? Mengapa?

??? success "Kunci jawaban"

    422, karena `BatchRequest` membatasi jumlah teks maksimal 32.

## 15. Checklist Penguasaan

- [ ] Saya memahami request, response, dan status code.
- [ ] Model dimuat satu kali saat server menyala.
- [ ] Input divalidasi sebelum masuk ke model.
- [ ] Saya dapat menguji API dengan TestClient.
- [ ] Saya memiliki pengujian otomatis.
- [ ] Saya mempertimbangkan privasi pada log.
- [ ] Saya dapat menyimpan prediksi dan koreksi petugas.
- [ ] Saya tahu cara memantau perubahan data.
- [ ] Saya memahami dasar keamanan API.

## 16. Ringkasan

- REST API membuat model dapat dipakai aplikasi lain.
- FastAPI menangani endpoint, validasi, dan dokumentasi otomatis.
- Kode model sebaiknya dipisahkan dari kode API.
- Pengujian memastikan API tetap benar saat kode berubah.
- Prediksi adalah alat bantu penyaringan, bukan laporan terverifikasi.
- Langkah berikutnya adalah **Dashboard**, yaitu tampilan yang memakai API ini.

## Referensi

- Dokumentasi FastAPI: *Lifespan Events*, *Testing*, dan *Security*.
- Dokumentasi Pydantic.
