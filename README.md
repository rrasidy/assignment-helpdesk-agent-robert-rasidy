# IT Helpdesk Assistant: RAG + Workflow Routing

Backend API untuk menjawab dua jenis permintaan karyawan ke tim People & IT Operations dalam satu endpoint: pertanyaan kebijakan (dijawab dengan **RAG**) dan pengecekan status tiket (dijawab dengan **tool call**).

**Peserta:** Robert Rasidy · **Assignment 4:** End-to-End RAG & AI Agent Development, AI Engineering Bootcamp

**Teknologi:** Python 3.11, FastAPI, FAISS, Gemini API, Docker

## Daftar Isi

1. [Problem Statement](#1-problem-statement)
2. [Desain Workflow](#2-desain-workflow)
3. [Struktur Project](#3-struktur-project)
4. [Cara Menjalankan](#4-cara-menjalankan)
5. [Endpoint API](#5-endpoint-api)
6. [Hasil Pengujian](#6-hasil-pengujian)
7. [Keterbatasan Sistem](#7-keterbatasan-sistem)

## 1. Problem Statement

### Objective

Tim People & IT Operations menerima ratusan pertanyaan berulang setiap hari. Sistem ini menjawab pertanyaan tersebut secara otomatis, sehingga karyawan mendapat jawaban lebih cepat dan tim dapat fokus pada kasus yang memang membutuhkan manusia.

### Dua jenis permintaan yang ditangani

| Jenis | Kebutuhan user | Contoh | Komponen |
|---|---|---|---|
| `faq` | Informasi atau kebijakan umum | "Berapa jatah cuti saya?", "Bagaimana cara reset password VPN?" | RAG |
| `ticket_status` | Data spesifik satu tiket | "Apa status tiket TICKET-0042 saya?" | Tool call |

Status tiket tidak dicari dengan RAG karena semantic search mencari teks yang *mirip*, sedangkan nomor tiket harus cocok *persis*. Bagi model embedding, `TICKET-0004` dan `TICKET-0005` hampir sama, padahal isinya berbeda.

### Batasan dan asumsi

- Sumber jawaban hanya data dari starter repository: 31 FAQ dan 15 tiket mock. Isi datanya tidak diubah.
- Knowledge base berisi kebijakan umum, bukan data pribadi. "Berapa jatah cuti saya?" dijawab dengan kebijakan jatah cuti, bukan sisa cuti milik penanya.
- User menulis dalam Bahasa Indonesia, dan setiap request berdiri sendiri (tidak ada riwayat percakapan).
- Belum ada autentikasi, sehingga nama pemilik tiket sengaja tidak ditampilkan di response.

## 2. Desain Workflow

```mermaid
flowchart TD
    A["Client: POST /ask"] --> B["main.py: validasi request"]
    B --> C{"router.py: intent detection"}
    C -->|faq| D["rag.py: embedding query"]
    D --> E["FAISS: ambil 3 dokumen terdekat"]
    E --> F["Prompt Persona/Task/Context/Format"]
    F --> G["LLM Gemini menyusun jawaban"]
    C -->|ticket_status| H["Ekstrak ticket_id"]
    H --> I["tools.py: cari di mock_tickets.csv"]
    C -->|unknown| J["Pesan: permintaan tidak dipahami"]
    G --> K["Response: status, intent, data"]
    I --> K
    J --> K
```

### Kriteria intent

| Intent | Kriteria | Contoh |
|---|---|---|
| `ticket_status` | Query memuat nomor tiket, **atau** meminta perkembangan tiket yang sudah dibuat | "Cek TICKET-0005", "Tiket saya sudah sampai mana?" |
| `faq` | Menanyakan informasi, kebijakan, atau prosedur kerja, termasuk prosedur yang dilakukan *melalui* tiket | "Apakah minta laptop baru harus buat tiket?" |
| `unknown` | Di luar topik kerja, hanya sapaan, atau tidak dapat dipahami | "Rekomendasikan restoran enak" |

Kata "tiket" saja tidak cukup sebagai pembeda, karena banyak kebijakan di knowledge base memang menyebut tiket IT. Pembedanya adalah apakah user menanyakan **cara/aturan** atau **perkembangan tiket yang sudah ada**.

### Cara kerja intent detection

1. **Aturan regex.** Jika ada nomor tiket, intent langsung `ticket_status`. Hasilnya pasti, cepat, dan tidak memakai kuota LLM.
2. **Klasifikasi LLM.** Jika tidak ada nomor tiket, Gemini memilih satu label: `faq`, `ticket_status`, atau `unknown`.
3. **Baseline keyword.** Dipakai sebagai cadangan jika LLM gagal atau menjawab di luar label.

Variasi penulisan seperti `ticket-5`, `tiket nomor 5`, dan `TICKET 0005` diseragamkan menjadi `TICKET-0005`.

### Keputusan teknis pada RAG

| Aspek | Pilihan | Alasan |
|---|---|---|
| Model embedding | `gemini-embedding-001` | `text-embedding-004` dari starter code [sudah dimatikan Google per 14 Januari 2026](https://ai.google.dev/gemini-api/docs/deprecations) |
| Unit retrieval | 1 baris FAQ = 1 dokumen (kategori + pertanyaan + jawaban) | Setiap FAQ sudah pendek dan utuh, tidak perlu dipotong |
| Index | `IndexFlatIP` dengan vektor ternormalisasi | Setara cosine similarity; pencarian eksak masih sangat cepat untuk 31 dokumen |
| Pembangunan index | Sekali saat startup, dicoba lagi pada request FAQ berikutnya jika gagal | Tidak membuat embedding ulang di setiap request |
| LLM | `gemini-3.5-flash-lite` | Ringan, cepat, dan memiliki free tier |

## 3. Struktur Project

```
assignment-helpdesk-agent-robert-rasidy/
├── app/
│   ├── main.py       # FastAPI: endpoint /ask dan /health, penanganan error
│   ├── router.py     # Intent detection, ekstraksi ticket_id, routing
│   ├── rag.py        # Embedding, FAISS, semantic search, jawaban LLM
│   └── tools.py      # Tool call: pengecekan status tiket
├── data/
│   ├── it_helpdesk_knowledge_base.csv
│   └── mock_tickets.csv
├── tests/
│   ├── run_scenarios.py       # Menguji /ask pada aplikasi yang sedang berjalan
│   └── hasil_pengujian.json   # Response asli dari pengujian terakhir
├── Dockerfile
├── .env.example
├── requirements.txt
└── README.md
```

## 4. Cara Menjalankan

### Persiapan API key

Buat API key di [Google AI Studio](https://aistudio.google.com/apikey), lalu salin `.env.example` menjadi `.env`:

```bash
cp .env.example .env      # Windows (cmd): copy .env.example .env
```

Isi `GEMINI_API_KEY` di file `.env`, **tanpa tanda kutip**. File `.env` sudah terdaftar di `.gitignore` dan `.dockerignore`, sehingga tidak ikut ter-commit maupun masuk ke image.

| Variabel | Wajib | Default |
|---|---|---|
| `GEMINI_API_KEY` | Ya | - |
| `GEMINI_LLM_MODEL` | Tidak | `gemini-3.5-flash-lite` |
| `GEMINI_EMBEDDING_MODEL` | Tidak | `gemini-embedding-001` |

### Opsi A: Docker

```bash
docker build -t it-helpdesk-assistant .
docker run -d --name helpdesk -p 8000:8000 --env-file .env it-helpdesk-assistant
docker logs helpdesk      # tunggu sampai muncul "Index FAISS siap: 31 dokumen"
```

Untuk menghentikan: `docker rm -f helpdesk`

### Opsi B: Lokal tanpa Docker

Membutuhkan Python 3.11 atau lebih baru.

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

### Mencoba endpoint

Buka dokumentasi interaktif di <http://localhost:8000/docs>, atau gunakan curl:

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"query": "berapa jatah cuti tahunan saya?"}'
```

Di Windows (cmd):

```bat
curl -X POST http://localhost:8000/ask -H "Content-Type: application/json" -d "{\"query\": \"berapa jatah cuti tahunan saya?\"}"
```

Untuk menjalankan seluruh skenario pengujian sekaligus:

```bash
python tests/run_scenarios.py
```

## 5. Endpoint API

| Method | Path | Fungsi |
|---|---|---|
| `POST` | `/ask` | Menerima `{"query": "..."}` dan mengembalikan jawaban |
| `GET` | `/health` | Memastikan service berjalan |

Response `/ask` selalu memiliki struktur yang sama, termasuk saat terjadi error:

```json
{
  "status": "success",
  "intent": "ticket_status",
  "data": "Tiket TICKET-0005 (Reset password VPN gagal terus) berstatus: Diproses. Pembaruan terakhir: 2026-08-27."
}
```

| Kondisi | HTTP | `status` | `intent` |
|---|---|---|---|
| Pertanyaan kebijakan terjawab | 200 | `success` | `faq` |
| Tiket ditemukan, atau dipastikan tidak ada di data | 200 | `success` | `ticket_status` |
| User meminta status tiket tanpa menyebut nomornya | 200 | `error` | `ticket_status` |
| Intent tidak dikenali / di luar cakupan | 200 | `error` | `unknown` |
| Request tidak valid (query kosong, lebih dari 1000 karakter, bukan JSON) | 422 | `error` | `unknown` |
| LLM gagal merespons (key salah, kuota habis, timeout) | 503 | `error` | `faq` |
| Error lain yang tidak terduga | 500 | `error` | `unknown` |

Error sementara dari Gemini (429/5xx) dicoba hingga 3 kali sebelum dianggap gagal. Jika Gemini tetap mati, pengecekan tiket dengan nomor tetap berfungsi karena tidak memerlukan LLM.

## 6. Hasil Pengujian

Pengujian dilakukan pada 26 Desember 2026 dengan `tests/run_scenarios.py` dari **luar container**, terhadap image Docker yang sedang berjalan dan Gemini API asli. **Hasil: 9 dari 9 skenario sesuai harapan.** Response lengkap ada di [`tests/hasil_pengujian.json`](tests/hasil_pengujian.json).

### 5 skenario wajib

| # | Query | Intent terdeteksi | Response (`data`) | Sesuai |
|---|---|---|---|---|
| 1 | "Berapa jatah cuti saya?" | `faq` → RAG | Karyawan tetap mendapat jatah 12 hari cuti tahunan yang dapat diambil setelah masa kerja minimal 3 bulan. | ✅ |
| 2 | "Bagaimana cara reset password VPN?" | `faq` → RAG | Reset password VPN dapat dilakukan mandiri melalui portal self-service IT atau dengan menghubungi tim IT Support jika akun terkunci. | ✅ |
| 3 | "Apa status tiket TICKET-0005 saya?" | `ticket_status` → tool call | Tiket TICKET-0005 (Reset password VPN gagal terus) berstatus: Diproses. Pembaruan terakhir: 2026-08-27. | ✅ |
| 4 | "Apa status tiket TICKET-0042 saya?" (tidak ada di data) | `ticket_status` → tool call | Tiket TICKET-0042 tidak ditemukan. Mohon periksa kembali nomor tiket Anda atau hubungi tim IT Support. | ✅ |
| 5 | "Rekomendasikan restoran enak di dekat kantor dong" (di luar cakupan) | `unknown` | Maaf, saya tidak memahami permintaan Anda. Saya dapat membantu pertanyaan seputar kebijakan HR/IT perusahaan atau pengecekan status tiket (contoh: TICKET-0005). | ✅ |

**Observasi**

- **Skenario 1 dan 2:** router mengarahkan ke RAG. Dokumen teratas memang FAQ yang tepat, yaitu `faq_id=1` (skor 0,791) dan `faq_id=8` (skor 0,803). Fakta pada jawaban LLM sama dengan isi knowledge base, tanpa tambahan.
- **Skenario 3:** judul tiketnya, "Reset password VPN gagal terus", sangat mirip dengan topik FAQ di skenario 2. Router tetap memilih tool call karena keputusan didasarkan pada nomor tiket di query, bukan kemiripan topik.
- **Skenario 4:** tiket yang tidak ada menghasilkan pesan yang jelas. Aplikasi tidak crash dan tidak mengarang status.
- **Skenario 5:** query berhenti di router, sehingga tidak ada retrieval maupun jawaban karangan.

### Skenario tambahan

Empat skenario ini menguji kasus yang rawan salah arah.

| # | Query | Intent terdeteksi | Response (`data`) | Sesuai |
|---|---|---|---|---|
| 6 | "Kalau mau minta laptop baru, apakah harus buat tiket?" | `faq` → RAG | Ya, permintaan laptop baru diajukan melalui tiket IT dengan menyertakan justifikasi kebutuhan serta memerlukan persetujuan manajer dan tim IT Asset. | ✅ |
| 7 | "Apakah kantor menyediakan tempat parkir untuk karyawan?" | `faq` → RAG | Informasi tersebut tidak ditemukan di knowledge base, silakan menghubungi tim People & IT Operations untuk bantuan lebih lanjut. | ✅ |
| 8 | "Tiket saya sudah sampai mana ya?" | `ticket_status` | Untuk mengecek status tiket, mohon sertakan nomor tiketnya, contoh: TICKET-0005. | ✅ |
| 9 | Query kosong | `unknown` (HTTP 422) | Request tidak valid. Kirim JSON dengan field 'query' berisi teks 1-1000 karakter. | ✅ |

**Observasi**

- **Skenario 6 dan 8** sama-sama memuat kata "tiket", tetapi diarahkan ke intent yang berbeda dengan benar. Tanpa nomor tiket, pembedanya adalah klasifikasi LLM.
- **Skenario 7** masih topik kantor sehingga masuk ke RAG, tetapi jawabannya tidak ada di knowledge base. Skor tertingginya 0,692, lebih rendah dari skenario 1, 2, dan 6 (0,79-0,84). LLM mengakui tidak menemukan informasi dan tidak mengarang jawaban.

### Verifikasi Docker

| Pemeriksaan | Hasil |
|---|---|
| `docker build` | Berhasil, ukuran image 434 MB |
| Status container | `Up (healthy)`, port `0.0.0.0:8000->8000/tcp` |
| Log startup | `Index FAISS siap: 31 dokumen, 3072 dimensi` |
| Akses dari luar container | `/health` dan `/ask` merespons |

## 7. Keterbatasan Sistem

- **Tanpa autentikasi.** Siapa pun yang mengetahui nomor tiket dapat melihat statusnya. Sebelum dipakai sungguhan, tiket perlu dicocokkan dengan identitas karyawan.
- **Satu intent per query.** "Status TICKET-0005 apa, dan bagaimana cara reset VPN?" hanya dijawab bagian tiketnya. Jika ada beberapa nomor tiket, hanya yang pertama dicek.
- **Tidak ada memori percakapan.** Setelah diminta menyebutkan nomor tiket, user harus mengirim pertanyaan lengkap, bukan hanya angkanya.
- **Tidak ada ambang batas skor retrieval.** Tiga dokumen teratas selalu dikirim ke LLM walaupun kurang relevan. Penolakan jawaban bergantung pada kepatuhan LLM terhadap prompt.
- **Baseline keyword lebih kasar dari LLM.** Saat LLM gagal, baseline hanya mengenal `faq` dan `ticket_status`, sehingga pertanyaan di luar cakupan akan dianggap `faq`.
- **Bergantung pada Gemini API.** Jalur RAG membutuhkan internet dan kuota. Setiap pertanyaan FAQ memakai 2 panggilan LLM dan 1 embedding.
- **Index disimpan di memori.** Perubahan knowledge base baru terbaca setelah aplikasi dijalankan ulang, dan embedding dibuat ulang di setiap startup.
