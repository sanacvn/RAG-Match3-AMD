# RAG-Match3-AMD: Dokumentasi End-to-End

Dari penggunaan CLI, pemrosesan dokumen, dan pencarian hybrid hingga jawaban berbukti.

**Tanggal pemeriksaan:** 14 Desember 2026.  
**Repository:** <https://github.com/sanacvn/RAG-Match3-AMD>  
**Dasar dokumentasi:** kode sumber, konfigurasi, dependency, dan pengujian pada commit di bawah.

| Sumber | Commit | Keterangan |
|---|---|---|
| `main` | `81e9ca2` | Acuan dokumen ini; hasil merge pull request #7. |
| `feat/qdrant` | `d2151ea` | Penggantian Chroma Cloud dengan Qdrant dan OpenAI dengan OpenRouter. |

**Perubahan sejak dokumentasi 16 Oktober 2026 (commit `115304c`):**

| Komponen | Sebelumnya | Sekarang |
|---|---|---|
| Vector database | Chroma Cloud | Qdrant |
| Dense embedding | Qwen (hosted Chroma) | `baai/bge-m3` lewat OpenRouter |
| Sparse | SPLADE (hosted Chroma) | BM25 (bobot term di aplikasi, IDF di Qdrant) |
| Jawaban dan vision | OpenAI `gpt-4.1-mini` | `anthropic/claude-haiku-5.5` lewat OpenRouter |
| Skrip migrasi snapshot | Tersedia | Dihapus; dokumen diindeks ulang dari file asli |

Alasan perpindahan: saat indexing, Chroma Cloud menjawab bahwa layanannya *read-only* sejak 7 Desember 2026 dan pembacaan hanya tersedia sampai 22 Desember 2026.

## Daftar isi

1. Ringkasan proyek
2. Gambaran arsitektur
3. Proses dari sisi pengguna
4. Ingestion dan indexing
5. Dari pertanyaan menjadi jawaban
6. Peran masing-masing model
7. Penyimpanan dan pengelolaan data
8. Konfigurasi dan instalasi
9. Lifecycle worker
10. Contoh penelusuran end-to-end
11. Pengujian dan evaluasi
12. Troubleshooting
13. Keterbatasan dan pengembangan berikutnya
14. Glosarium

# 1. Ringkasan proyek

RAG-Match3-AMD menjawab pertanyaan dari kumpulan dokumen dengan jawaban singkat yang disertai file sumber. Sistem membaca dokumen, mencari potongan relevan, meminta model menyusun jawaban, lalu **memeriksa jawaban itu terhadap kutipan asli**. Kalau buktinya tidak lolos, hasilnya kosong.

**RAG** (*Retrieval-Augmented Generation*) menggabungkan pencarian informasi (*retrieval*) dengan pembuatan jawaban oleh model bahasa (*generation*). Model tidak dilatih ulang dengan dokumen pengguna.

Antarmukanya **CLI** (perintah terminal). Tidak ada antarmuka web, halaman login, atau server HTTP.

| Profil | `RAG_BACKEND` | Jawaban dan vision | Pencarian | Kebutuhan |
|---|---|---|---|---|
| Cloud (contoh di `.env.example`) | `openai` | OpenRouter | Qdrant | Key OpenRouter dan Qdrant, Internet |
| Model lokal + Qdrant | `transformers` | PyTorch lokal | Qdrant (embedding lewat OpenRouter) | Bobot lokal, key Qdrant dan OpenRouter |
| Offline | `transformers` | PyTorch lokal | BM25/BGE lokal (E0–E5) | Bobot lokal |
| Diagnostik | `extractive` | Ekstraksi key/value, tanpa LLM | BM25 lokal | Dependency parsing saja |

Nilai `openai` pada `RAG_BACKEND` berarti **API yang kompatibel dengan OpenAI**, termasuk OpenRouter. Nama variabel `OPENAI_*` mengikuti konvensi yang sama.

Proyek ini juga menargetkan AMD AI League Match 3. Kelulusan pada hardware dan evaluator resmi **belum diverifikasi**. Profil cloud memerlukan Internet, sehingga tidak cocok untuk evaluator yang melarang jaringan.

# 2. Gambaran arsitektur

## 2.1 Komponen dan lokasi eksekusi

**Worker** adalah proses Python yang tetap hidup dan memegang indeks serta model. CLI berbicara dengannya lewat **Unix socket**, saluran antarproses di satu mesin.

```mermaid
flowchart TB
    U["Pengguna: file dan pertanyaan"] --> C["CLI: ask.py, app.py"]
    C <-->|Unix socket| W["worker.py / Pipeline"]
    W --> P["Parser subprocess + chunk"]
    W <--> R["Retriever"]
    W <--> G["Generator jawaban"]
    W --> V["Validator bukti"]
    V --> O["Terminal, JSON, trace"]
    R <--> Q["Qdrant: dense + BM25, RRF"]
    R <--> E["OpenRouter: embedding bge-m3"]
    G <--> L["OpenRouter: Claude Haiku 5.5"]
    P <--> L
```

| Komponen | Input | Proses | Output |
|---|---|---|---|
| `ask.py` | Path dan pertanyaan | Validasi, salin file tunggal, cek indeks | Jawaban di terminal, lokasi JSON |
| `app.py` | Argumen indexing atau query | Kelola permintaan, deadline, file hasil | Pesan socket, JSON, trace |
| `worker.py` | Pesan socket | Operasi `ping`, `index_status`, `index`, `query` | Respons terstruktur |
| `rag/parsers.py` | File corpus | Parsing di subprocess, tugas vision, chunking | Evidence dan manifest |
| `rag/qdrant_search.py` | Evidence atau pertanyaan | Embedding, upload, pencarian hybrid | Kandidat evidence |
| `rag/openai_models.py` | Evidence atau gambar | Memanggil model lewat API | JSON jawaban atau transkripsi |
| `rag/evidence.py` | Jawaban model dan evidence | Periksa quote, ID, nilai, rantai | `answer` dan `citations` |

**Corpus** adalah kumpulan dokumen yang boleh menjadi sumber. **Evidence** adalah potongan corpus yang membawa identitas asalnya.

## 2.2 Kontrak jawaban

Output hanya berisi string `answer` dan list `citations`:

```json
{"answer":"nilai dari dokumen","citations":["folder/sumber.txt"]}
```

Jawaban bukan esai: validator hanya menerima **satu baris, maksimal 200 karakter**, yang muncul utuh di kutipan sumber. Permintaan ringkasan panjang atau perhitungan baru akan ditolak.

# 3. Proses dari sisi pengguna

## 3.1 Menyiapkan tempat kerja

Buat virtual environment, pasang dependency, dan isi `.env` (bagian 8). Simpan dokumen di luar folder `state/`, `output/`, dan `models/`; pipeline menolak corpus yang mencakup folder tersebut.

## 3.2 Memberikan file atau folder dan pertanyaan

Dari root repository:

```bash
.venv/bin/python ask.py ~/Desktop/AI_Eng.docx 'apa materi Hari 8?'
```

Tanpa pertanyaan, aplikasi akan memintanya:

```bash
.venv/bin/python ask.py ~/Desktop/AI_Eng.docx
```

Untuk bertanya lintas file, berikan folder:

```bash
.venv/bin/python ask.py '/path/folder-dokumen' 'Apa nomor komponen kipas produk PX-713?'
```

Path file harus nyata. Cara termudah di Mac: ketik `.venv/bin/python ask.py ` lalu seret file dari Finder ke Terminal.

Opsi: `--reindex` memaksa indexing ulang; `--diagnostic` memakai mode tanpa LLM.

## 3.3 Membaca hasil

```text
Memeriksa worker dan indeks...
Menggunakan indeks yang sudah tersedia.
Jawaban: Install LangChain — kenalan struktur library, LCEL (LangChain Expression Language)
Sumber:
- /Users/<nama>/Desktop/AI_Eng.docx
JSON: <repo>/output/ask_<uuid>_output.json
```

`Tidak ditemukan jawaban dengan bukti yang cukup.` berarti model menolak atau validator menolak. Alasannya tercatat di `state/traces/<query-id>.json`.

# 4. Ingestion dan indexing

## 4.1 Validasi dan staging

`ask.prepare_corpus()` memeriksa path, format, dan ukuran. File tunggal disalin ke `state/ask-inputs/<hash-path>/` karena pipeline menerima folder. File asli tidak diubah.

## 4.2 Parser per format

| Format | Yang diambil | Batasan |
|---|---|---|
| TXT, LOG, PY | Teks dan nomor baris | Kode Python hanya dibaca, tidak dieksekusi |
| DOCX | Paragraf dan tabel, dengan dua paragraf sebelumnya sebagai konteks | Gambar tertanam tidak dibaca; judul bagian yang jauh tidak ikut |
| XLSX | Semua sheet, header, baris | Memakai nilai formula tersimpan |
| CSV | Header dan baris | Delimiter `,` `;` tab `\|` |
| PDF | Teks per halaman dan tabel | PDF terenkripsi gagal; halaman scan atau bergambar dikirim ke vision |
| PNG, JPG, JPEG | Transkripsi vision | Perlu backend vision aktif |

Parser berjalan di **subprocess** dengan batas default 15 detik per file, 100 MiB per file. Hasil per file (`parsed`, `partial`, `failed`, `skipped`) dicatat di `state/manifest.json`. Symlink tidak diikuti.

Pada backend API, gambar diperkecil maksimal 1600 × 1600 piksel, dikirim sebagai PNG, dan diminta hanya mentranskripsikan teks yang jelas terlihat.

## 4.3 Chunk dan provenance

Teks dipotong per baris, ukuran 384 kata (perkiraan whitespace) dengan overlap 64. Baris tabel dipertahankan bersama header. Untuk Qdrant ada batas tambahan **8000 byte UTF-8** per chunk; baris yang lebih panjang dipotong pada batas karakter.

Setiap evidence membawa `chunk_id`, `source_path`, `content`, `kind`, dan `location` (halaman, sheet, baris, block, tabel, atau region).

## 4.4 Embedding dan BM25

Setiap chunk mendapat dua vektor:

- **Dense** (`dense`, jarak cosine): embedding `baai/bge-m3` lewat endpoint embeddings. Dimensinya mengikuti model; collection dibuat sesuai ukuran vektor pertama.
- **Sparse** (`bm25`): dihitung di aplikasi. Tiap term dipetakan ke angka 32-bit dari SHA-256. Bobot memakai saturasi BM25 dengan `k1=1.2`, `b=0.75`, dan panjang rata-rata tetap 256 term, sehingga vektor tersimpan tidak bergantung pada isi corpus lain. **IDF** dihitung Qdrant (`Modifier.IDF`).

Upload dilakukan per batch 64. Sebelum upload, aplikasi memeriksa point yang sudah ada dan hanya meng-embed yang belum ada. Isi payload point lama dicocokkan, bukan hanya dihitung.

## 4.5 Collection, revision, dan cache

Nama collection: `match3-<hash scope>-<hash corpus>-<hash schema>`. Hash schema mencakup versi schema, batas byte chunk, dan nama model embedding, sehingga mengganti model embedding membuat collection baru.

| Field payload | Peran |
|---|---|
| `revision` | Membatasi pencarian ke versi corpus aktif; diberi payload index |
| `source_path`, `kind`, `location` | Asal informasi |
| `chunk_id` | Identitas evidence lokal |
| `content` | Teks chunk |

**Fingerprint** corpus mencakup path, ukuran, waktu ubah, izin, dan status symlink. **Revision** menggabungkan fingerprint, signature konfigurasi, dan identitas model. ID point berbentuk UUID dari revision dan `chunk_id`.

`ask` memakai ulang indeks jika fingerprint masih cocok. Indeks baru diaktifkan hanya setelah semua langkah berhasil dan fingerprint sebelum dan sesudah sama. Upload parsial yang gagal bisa meninggalkan point, tetapi tidak menjadi indeks aktif.

# 5. Dari pertanyaan menjadi jawaban

## 5.1 Penerimaan permintaan

`ask.py` membuat query ID, memastikan worker siap, lalu memanggil `app.py`. Pesan socket memuat operasi, path corpus, pertanyaan, signature konfigurasi, dan waktu kedaluwarsa. Worker menolak konfigurasi yang berbeda, corpus yang belum diindeks, atau corpus yang sudah berubah. Pertanyaan tidak ditulis ulang oleh LLM sebelum pencarian.

## 5.2 Retrieval hybrid

```mermaid
flowchart LR
    Q["Pertanyaan"] --> D["Embedding bge-m3"]
    Q --> S["Vektor BM25"]
    D --> A["Prefetch dense: 20"]
    S --> B["Prefetch BM25: 20"]
    A --> F["RRF, k=60"]
    B --> F
    F --> C["Prioritas 3 chunk per dokumen"]
    C --> K["6 chunk konteks"]
```

| Metode config | Mode Qdrant | Mode lokal |
|---|---|---|
| `hybrid` | RRF atas dense dan BM25 di Qdrant | RRF atas BM25 dan BGE lokal |
| `dense` | Hanya vektor dense | Hanya BGE lokal |
| `bm25` | Hanya vektor sparse BM25 | BM25 di aplikasi |

**RRF** (*Reciprocal Rank Fusion*) menggabungkan dua daftar berdasarkan peringkat, bukan menjumlahkan skor mentah. Kedua cabang difilter dengan `revision` aktif. Setiap hasil dicocokkan lagi dengan evidence lokal; yang berbeda ditolak.

## 5.3 Pemilihan konteks

Tiga chunk pertama dari tiap dokumen diprioritaskan agar satu dokumen tidak memenuhi konteks. Chunk selebihnya diletakkan di belakang, sehingga corpus satu file tetap mengisi penuh `context_k=6`.

Identifier expansion dan reranker tersedia untuk mode lokal; keduanya nonaktif di `configs/cloud.json`. Backend API menolak `rerank=true`.

## 5.4 Generasi jawaban

Model menerima system prompt, pertanyaan asli, dan evidence dalam JSON. Ia diminta mengembalikan `answer`, `evidence_ids`, `proofs` (berisi `quote` dan `role`), serta `links`. Path citation tidak ditentukan model.

Pemanggilan API:

- `response_format` JSON untuk jawaban.
- Untuk OpenRouter, mode *reasoning* dimatikan agar tidak menghabiskan token dan waktu.
- Tanpa retry otomatis.
- `finish_reason` selain `stop` dianggap error.
- Durasi dibatasi `bounded_call()` sesuai sisa deadline.

## 5.5 Validasi dan penulisan hasil

`select_output()` memeriksa:

1. Jawaban satu baris, maksimal 200 karakter.
2. Evidence ID berasal dari kandidat yang diberikan.
3. Setiap quote adalah potongan persis isi evidence.
4. Jawaban muncul utuh di quote; revisi, fiscal year, dan angka tidak terpotong.
5. Minimal satu bukti berperan `anchor` dan berbagi kata dengan pertanyaan.
6. Untuk lintas file, ada pengenal eksplisit yang menghubungkan rantai bukti, tanpa sumber yang tidak perlu.
7. Path citation relatif dan aman.

Jika gagal, hasilnya `{"answer":"","citations":[]}`. **Abstention** (tidak menjawab) berbeda dari kegagalan operasional seperti timeout atau error API: yang kedua mengembalikan exit code bukan nol dan mencatat error di trace. File JSON ditulis secara atomik.

Pemeriksaan ini menolak kutipan palsu, tetapi tidak menjamin kebenaran semantik.

# 6. Peran masing-masing model

| Fungsi | Model | Lokasi | Dipakai saat |
|---|---|---|---|
| Jawaban | `anthropic/claude-haiku-5.5` | OpenRouter | Backend `openai` |
| Vision | `anthropic/claude-haiku-5.5` | OpenRouter | Indexing gambar dan PDF scan |
| Dense embedding | `baai/bge-m3` | OpenRouter | Pencarian Qdrant |
| Generator lokal | `Qwen/Qwen2.5-3B-Instruct` | PyTorch lokal | Backend `transformers` |
| Vision lokal | `Qwen/Qwen2.5-VL-3B-Instruct` | PyTorch lokal | Backend `transformers` |
| Embedding lokal | `BAAI/bge-small-en-v1.5` (bahasa Inggris) | PyTorch lokal | Pencarian `local` dense/hybrid |
| Reranker lokal | `BAAI/bge-reranker-base` | PyTorch lokal | Config `rerank=true` |

Model lokal adalah kandidat pengembangan, bukan hasil benchmark terbaik. Pada komputer RAM 8 GB, generator dan vision lokal tidak muat dimuat bersamaan di CPU.

# 7. Penyimpanan dan pengelolaan data

## 7.1 Apa disimpan di mana

| Lokasi | Isi |
|---|---|
| Qdrant | Vektor dense, vektor BM25, teks chunk, metadata |
| `state/index.json` | Evidence, fingerprint, identitas model dan config, referensi collection |
| `state/manifest.json` | Status parsing tiap file |
| `state/startup.json` | Statistik indexing |
| `state/traces/<query-id>.json` | Catatan query dan alasan keputusan |
| `state/worker.log` | Log dan error worker |
| `state/ask-inputs/<hash>/` | Salinan file tunggal |
| `state/dense.npy` | Embedding lokal (mode `local` saja) |
| `output/<query-id>_output.json` | Jawaban dan citation |
| `models/` | Bobot model lokal |

`.env`, `state/`, `output/`, `work/`, dan `models/` diabaikan Git. Itu bukan enkripsi; jangan membagikan folder tersebut sembarangan.

## 7.2 Struktur folder

```text
RAG-Match3-AMD/
├── ask, ask.py, app.py, main.py, worker.py
├── rag/
│   ├── config.py, pipeline.py, parsers.py, parse_job.py
│   ├── qdrant_search.py, retrieval.py, deadlines.py
│   ├── openai_models.py, models.py
│   └── evidence.py, schema.py, protocol.py
├── configs/      # E0–E5, cloud.json, qdrant.json, kandidat model
├── scripts/      # download bobot, smoke check, evaluasi
├── tests/        # core, ask, qdrant, openai
├── docs/         # dokumentasi
└── requirements*.txt, .env.example
```

## 7.3 Revision lama dan data di cloud

Tidak ada penghapusan otomatis. Revision lama tetap tersimpan di Qdrant; kelola atau hapus collection lewat dashboard. `QDRANT_SCOPE` memisahkan kelompok data, tetapi bukan pengganti kontrol akses: siapa pun yang memegang API key bisa membaca.

Indeks lama dari Chroma Cloud tidak bisa dipakai. Jalankan `ask` pada file asli untuk mengindeks ulang.

# 8. Konfigurasi dan instalasi

## 8.1 Instalasi profil cloud

```bash
python3 -m venv .venv
```

```bash
.venv/bin/python -m pip install -r requirements-cloud.txt
```

Versi utama: `qdrant-client 1.20.1`, `openai 2.29.0`, `httpx 0.28.1`, `PyMuPDF 1.25.5`, `python-docx 1.1.2`, `openpyxl 3.1.5`, `Pillow 11.2.1`; `numpy 2.2.6` (Python di bawah 3.14) atau `2.3.5` (3.14 ke atas).

## 8.2 `.env` profil cloud

Salin `.env.example` menjadi `.env` hanya jika `.env` belum ada. Isi minimal:

```dotenv
RAG_BACKEND=openai
RAG_SEARCH_BACKEND=qdrant
RAG_CONFIG=configs/cloud.json
OPENROUTER_API_KEY=<key OpenRouter>
QDRANT_URL=<URL cluster https>
QDRANT_API_KEY=<key Qdrant>
RAG_DEVICE=cpu
RAG_REQUIRE_ROCM=false
RAG_MAX_NEW_TOKENS=1024
```

OpenRouter memerlukan credit di akun.

## 8.3 Profil lokal dan diagnostik

Untuk generator lokal dengan Qdrant: pasang PyTorch, lalu `requirements.txt` dan `requirements-qdrant.txt`, set `RAG_BACKEND=transformers` dan `RAG_CONFIG=configs/qdrant.json`, kemudian unduh bobot:

```bash
.venv/bin/python scripts/download_models.py --roles generator vision
```

Untuk offline penuh set `RAG_SEARCH_BACKEND=local` dan pilih config E0–E5. Untuk diagnostik tanpa LLM:

```bash
.venv/bin/python ask.py --diagnostic '/path/catatan.txt' 'What is the batch timeout?'
```

## 8.4 Variabel environment

Variabel yang sudah diekspor mengalahkan `.env`; `.env` mengalahkan default. `.env` dibaca tanpa mengeksekusi shell.

| Variabel | Default | Keterangan |
|---|---|---|
| `RAG_ENV_FILE` | `.env` | Lokasi file konfigurasi |
| `RAG_BACKEND` | `transformers` | `openai`, `transformers`, `extractive` |
| `RAG_SEARCH_BACKEND` | `qdrant` untuk `openai`, selain itu `local` | `qdrant` atau `local` |
| `RAG_CONFIG` | `cloud.json` untuk `openai`, selain itu `E0.json` | Parameter retrieval |
| `OPENROUTER_API_KEY` | — | Wajib bila base URL OpenRouter |
| `OPENAI_API_KEY` | — | Hanya bila base URL bukan OpenRouter |
| `OPENAI_BASE_URL` | `https://openrouter.ai/api/v1` | Wajib HTTPS |
| `OPENAI_MODEL`, `OPENAI_VISION_MODEL` | `anthropic/claude-haiku-5.5` | Model jawaban dan vision |
| `OPENAI_EMBEDDING_MODEL` | `baai/bge-m3` | Model dense embedding |
| `QDRANT_URL`, `QDRANT_API_KEY` | — | Wajib untuk Qdrant |
| `QDRANT_SCOPE` | `default` | Pemisah kelompok data |
| `RAG_CORPUS_ID` | path corpus | Identitas corpus tetap |
| `QDRANT_BATCH_SIZE` | 64 | Rentang 1–256 |
| `QDRANT_CHUNK_BYTES` | 8000 | Rentang 512–8000 |
| `QDRANT_CHUNKS_PER_DOCUMENT` | 3 | Chunk prioritas per dokumen |
| `RAG_DEVICE` | `cpu` untuk `openai`, selain itu `cuda` | Perangkat model lokal |
| `RAG_REQUIRE_ROCM` | `false` untuk `openai`, selain itu `true` | Wajib GPU AMD |
| `RAG_MODEL_DIR` | `models` | Folder bobot lokal |
| `RAG_VERIFY_WEIGHTS` | `true` | Periksa checksum bobot |
| `RAG_SOCKET` | `/tmp/match3-rag.sock` | Socket worker |
| `RAG_STATE_DIR`, `RAG_OUTPUT_DIR` | `state`, `output` | Harus di luar corpus |
| `RAG_QUERY_TIMEOUT` | 26 detik | Kurang dari 30 |
| `RAG_STARTUP_TIMEOUT` | 570 detik | Kurang dari 600 |
| `RAG_PARSE_TIMEOUT` | 15 detik | Per tugas parsing atau vision |
| `RAG_MAX_FILE_MB` | 100 | Per file |
| `RAG_MAX_NEW_TOKENS` | 512 | Batas output jawaban |

Parameter `method`, `chunk_size`, `chunk_overlap`, `candidates`, `context_k`, `rrf_c`, `rerank`, `expand`, dan `expansion_ids` berada di file JSON config.

## 8.5 Pemeriksaan awal

```bash
.venv/bin/python scripts/check_qdrant.py
```

Skrip mengunggah dua dokumen sintetis, memeriksa upload, baca, dan pencarian hybrid, lalu menghapus collection ujinya. Skrip memanggil API embedding, sehingga memakai sedikit credit.

Tujuan jaringan yang diperlukan: `openrouter.ai` dan host cluster Qdrant.

# 9. Lifecycle worker

Worker mengambil file lock, memuat backend, mencoba memulihkan indeks, lalu membuka Unix socket berizin `0600`. `ask.py` dan `app.py --index` boleh memulai worker; query lewat `app.py --corpus` tidak.

Worker melayani satu permintaan dalam satu waktu dan memegang **satu indeks aktif**. Berpindah dokumen memicu indexing ulang (point yang sudah ada tidak di-embed lagi bila revision sama).

Restart worker setelah mengubah kode, `.env`, model, atau config:

```bash
pkill -f "RAG-Match3-AMD/worker.py"
```

Perintah berikutnya dari `ask.py` akan memulai worker baru. Perubahan signature konfigurasi ditolak klien, tetapi **perubahan kode tidak terdeteksi**, sehingga restart manual tetap perlu.

# 10. Contoh penelusuran end-to-end

Dokumen: `AI_Eng.docx`, sebuah kurikulum belajar yang menghasilkan 116 chunk.

| Tahap | Yang terjadi |
|---|---|
| 1. CLI | `ask.py` menerima path dan pertanyaan |
| 2. Staging | File disalin ke `state/ask-inputs/<hash>/` |
| 3. Parser | Paragraf dan tabel DOCX menjadi evidence |
| 4. Indexing | Tiap chunk mendapat vektor bge-m3 dan BM25, lalu di-upsert ke Qdrant |
| 5. Retrieval | Dense dan BM25 digabung RRF; 6 chunk dipilih |
| 6. Generation | Claude Haiku 5.5 mengembalikan jawaban dan quote |
| 7. Validasi | Quote dicocokkan dengan sumber |
| 8. Hasil | JSON, trace, dan tampilan terminal |

```mermaid
sequenceDiagram
    actor U as Pengguna
    participant A as ask.py
    participant W as Worker
    participant O as OpenRouter
    participant Q as Qdrant
    U->>A: File + pertanyaan
    A->>W: Cek indeks, index bila perlu
    W->>O: Embedding chunk (bge-m3)
    W->>Q: Upsert dense + BM25
    A->>W: query
    W->>O: Embedding pertanyaan
    W->>Q: Hybrid RRF, filter revision
    Q-->>W: Kandidat
    W->>O: Pertanyaan + 6 chunk (Haiku)
    O-->>W: answer + proofs
    W->>W: Validasi
    W-->>A: answer + citations
    A-->>U: Jawaban dan sumber
```

## Real case

Hasil eksekusi nyata di Terminal macOS, dengan pertanyaan bahasa sehari-hari.

![Terminal: pertanyaan "hari ke 8 ngapain" dijawab dengan sumber AI_Eng.docx](images/real-case.png)

Pertanyaan tidak memakai kata "materi", tetapi baris yang benar tetap ditemukan dan jawabannya lolos validasi. Indeks yang sudah ada dipakai ulang, sehingga dokumen tidak diindeks lagi.

Percobaan lain pada dokumen yang sama:

| Pertanyaan | Hasil |
|---|---|
| `hari ke 8 ngapain` | Terjawab (contoh di atas) |
| `apa materi Hari 8?` | Terjawab, jawaban sama |
| `apa materi di bulan 1 hari ke 8?` | Ditolak |

Penyebab penolakan: judul `BULAN 1` berada jauh di atas baris `Hari 8`, sehingga tidak ada satu chunk pun yang menyatakan Hari 8 termasuk bulan 1. Model memilih tidak menjawab (lihat bagian 13).

# 11. Pengujian dan evaluasi

## 11.1 Tes otomatis

```bash
.venv/bin/python -m unittest discover -s tests -v
```

Hasil pada commit `81e9ca2` (Python 3.14.7, macOS): **37 tes dijalankan, 37 lulus**. `pip check` tidak menemukan dependency rusak.

| File | Jumlah | Yang diperiksa |
|---|---|---|
| `tests/test_core.py` | 17 | Parser, validasi evidence, retrieval lokal, worker, snapshot, config |
| `tests/test_openai.py` | 9 | Jawaban dan vision, pemisahan key per penyedia, quote palsu, error API |
| `tests/test_qdrant.py` | 7 | Ranking tiga metode, upload idempoten, isolasi revision, batas per dokumen, config |
| `tests/test_ask.py` | 4 | File dan folder, input interaktif, pakai ulang indeks, input gagal |

Tes Qdrant memakai engine Qdrant in-memory; API model dipalsukan di batas HTTP. Tes tidak memanggil layanan berbayar.

`scripts/check_qdrant.py` juga berhasil dijalankan terhadap Qdrant Cloud dan OpenRouter asli.

## 11.2 Evaluasi end-to-end pada data sintetis

Data dibuat `scripts/make_synthetic.py`: 20 soal development dan 20 soal holdout (19 bisa dijawab, 1 tidak). Perbaikan prompt dan mode *reasoning* hanya memakai set development; **angka berikut dari set holdout**.

| Holdout, 20 soal | Hybrid | Dense | BM25 |
|---|---|---|---|
| Jawaban dan sitasi benar | 90% | 85% | 90% |
| Sumber benar masuk konteks (6 chunk) | 100% | 97,4% | 100% |
| Jawaban dikarang pada soal tanpa jawaban | 0 | 0 | 0 |
| Waktu per soal, p95 | 2,9 detik | 2,9 detik | 1,9 detik |

Pada set development, joint accuracy naik dari 20% menjadi 85% setelah model diminta menandai bukti `anchor` dan mode reasoning dimatikan.

Cara membaca angka ini:

- Data kecil dan satu templat; tidak mewakili akurasi pada dokumen nyata.
- Hybrid **tidak lebih baik** dari BM25 di data ini.
- Hanya satu soal tanpa jawaban di holdout.
- Evaluasi dijalankan sebelum perbaikan batas chunk per dokumen. File uji hanya menghasilkan satu chunk per dokumen, sehingga perbaikan itu tidak memengaruhi hasilnya.

## 11.3 Yang belum dibuktikan

| Hal | Status |
|---|---|
| Akurasi pada dokumen nyata | Belum diukur sistematis |
| Model lokal end-to-end | Belum dijalankan |
| GPU AMD, ROCm, Docker, image resmi | Belum diverifikasi |
| Batas waktu dan VRAM resmi | Belum diuji pada hardware resmi |
| Biaya API per dokumen atau query | Belum diukur |

`scripts/evaluate.py` dan `scripts/run_experiments.py` tersedia untuk evaluasi berikutnya dengan label di luar corpus.

# 12. Troubleshooting

| Gejala | Kemungkinan penyebab | Tindakan |
|---|---|---|
| `No such file or directory: '/path'` | Path contoh belum diganti | Seret file asli ke Terminal |
| `arguments are required: path` | File belum diberikan | Tambahkan path setelah `ask.py` |
| `Set OPENROUTER_API_KEY ...` | Key kosong atau `.env` belum disimpan | Isi dan simpan `.env` |
| `429 billing_not_active` atau error saldo | Akun penyedia tidak aktif atau tanpa credit | Periksa halaman billing penyedia |
| `Set QDRANT_URL ...` | URL kosong | Salin URL cluster dari dashboard |
| `RAG_SEARCH_BACKEND must be local or qdrant` | `.env` masih berisi `chroma` | Ganti menjadi `qdrant` |
| `OpenAI mode requires RAG_SEARCH_BACKEND=qdrant` | Backend API dipasangkan dengan `local` | Pakai `qdrant` |
| Konfigurasi client dan worker berbeda | Worker lama masih hidup | `pkill -f "RAG-Match3-AMD/worker.py"` |
| `incomplete or refused response (length)` | Output terpotong | Naikkan `RAG_MAX_NEW_TOKENS` |
| Jawaban kosong | Model menolak atau validator menolak | Baca `reason` di `state/traces/`; coba pertanyaan yang memakai kata di dokumen |
| `No module named 'torch'` | Backend `transformers` tanpa PyTorch | Pasang PyTorch atau pakai profil cloud |

Log worker: `state/worker.log`. Jangan menyalin API key ke chat atau issue.

# 13. Keterbatasan dan pengembangan berikutnya

## 13.1 Keterbatasan

- **Judul bagian DOCX tidak ikut tiap chunk.** Pertanyaan yang bergantung pada judul jauh (misalnya "bulan 1") bisa ditolak.
- Jawaban dibatasi satu baris 200 karakter.
- Vektor BM25 memakai panjang rata-rata tetap, dan IDF dihitung atas seluruh collection, termasuk revision lama.
- Tokenisasi BM25 tanpa stemming bahasa Indonesia.
- Satu worker, satu indeks aktif; bukan layanan multiuser.
- Revision lama tidak dibersihkan otomatis.
- Dockerfile masih untuk runtime GPU/offline: memasang `requirements.txt` yang tidak memuat `qdrant-client`, dan meminta bobot lokal.
- `docs/VALIDATION.md` dan `docs/PR.md` adalah catatan historis, sebagian masih menyebut Chroma.

## 13.2 Privasi dan biaya

Pada profil cloud, **teks chunk dan pertanyaan dikirim ke OpenRouter** (dan penyedia model di baliknya), gambar dikirim untuk vision, dan **teks chunk tersimpan di Qdrant**. Jangan memakai dokumen rahasia tanpa memeriksa kebijakan data penyedia. Embedding, jawaban, vision, dan penyimpanan dapat menimbulkan biaya.

Parser tidak mengeksekusi kode corpus dan prompt memperlakukan isi dokumen sebagai data, tetapi ini tidak menjamin kebal terhadap *prompt injection*.

## 13.3 Rencana yang disarankan

1. Sertakan judul bagian (`BULAN 1 > Minggu 2`) pada tiap chunk DOCX.
2. Buat soal evaluasi dari dokumen nyata.
3. Tambahkan pembersihan revision lama.
4. Perbarui Dockerfile atau pisahkan image untuk profil cloud.
5. Verifikasi pada hardware AMD bila tetap diikutkan kompetisi.

# 14. Glosarium

| Istilah | Arti |
|---|---|
| Abstention | Keputusan tidak menjawab karena bukti kurang |
| API | Antarmuka untuk memanggil layanan dari program |
| BM25 | Skor pencarian kata kunci berbasis frekuensi dan kelangkaan kata |
| Chunk | Potongan dokumen sebagai satuan pencarian |
| Citation | File sumber yang mendukung jawaban |
| Collection | Kelompok data dengan indeks di Qdrant |
| Corpus | Kumpulan dokumen yang boleh dicari |
| Dense embedding | Vektor yang mewakili makna teks |
| Evidence | Potongan sumber beserta identitasnya |
| Fingerprint | Ringkasan keadaan corpus untuk mendeteksi perubahan |
| Holdout | Data uji yang tidak dipakai untuk penyetelan |
| Hybrid search | Gabungan pencarian dense dan sparse |
| IDF | Bobot yang lebih tinggi untuk kata yang jarang |
| Payload | Data pendamping vektor di Qdrant |
| RAG | Jawaban model yang didukung hasil pencarian |
| Revision | Versi indeks dari suatu keadaan corpus dan konfigurasi |
| RRF | Penggabungan peringkat dari beberapa daftar hasil |
| Sparse vector | Vektor dengan sedikit dimensi aktif, mewakili kata |
| Trace | Catatan perjalanan satu query |
| Unix socket | Saluran komunikasi antarproses di satu mesin |
| Upsert | Tambah atau perbarui data berdasarkan ID |
| Vision | Kemampuan model membaca gambar |
| Worker | Proses yang tetap hidup dan melayani permintaan |
