# Mesin Pencari Semantik — Ekonomi & Ketenagakerjaan (Streamlit)

Dashboard: **Pencarian** (Semantic / BM25 / Hybrid RRF, mode perbandingan 3 metode), **Evaluasi**
(P@K, R@K, MRR, MAP), **Dataset** (statistik dan penjelajah dokumen), **Tentang** (parameter & model).

## 1. Siapkan data (sekali saja)
1. Jalankan notebook Tugas 3 di Colab sampai sel **"Ekspor Data untuk Aplikasi Streamlit"**.
2. Ekstrak `streamlit_data.zip`, salin isinya ke folder `data/`:
   `dataset.csv`, `chunk_embeddings.npy`, dan `ground_truth_label.csv` (opsional).

## 2. Jalankan lokal
```bash
pip install -r requirements.txt
streamlit run app.py
```

## 3. Deploy ke Streamlit Community Cloud
1. Buat repositori GitHub berisi: `app.py`, `requirements.txt`, `.streamlit/config.toml`, dan folder `data/` beserta isinya.
2. Buka https://share.streamlit.io → **New app** → pilih repositori, branch, dan file utama `app.py` → **Deploy**.
3. Start pertama lebih lama (mengunduh model ±470 MB dari Hugging Face dan membangun stemmer Sastrawi); selanjutnya di-cache.

## Catatan
- `chunk_embeddings.npy` dipakai agar server tidak menghitung ulang embedding dokumen. Jika file tidak ada/jumlah chunk tidak cocok, embedding dihitung ulang saat startup (lambat di CPU).
- Ukuran file di GitHub dibatasi 100 MB per file; embedding 300 dokumen hanya beberapa MB.
- `requirements.txt` memakai torch versi CPU agar instalasi ringan di Streamlit Cloud.
- Sistem menghitung kedekatan vektor, bukan memahami makna seperti manusia.
