# 🛒 BigMart Sales — DTW-KMeans Clustering Dashboard

Dashboard interaktif untuk analisis clustering produk BigMart berdasarkan pola penjualan menggunakan metode **Dynamic Time Warping + K-Means (DTW-KMeans)**.

## 🔗 Live Demo
> Deploy ke Streamlit Cloud — lihat panduan di bawah

---

## 📊 Fitur Dashboard

| Tab | Isi |
|---|---|
| 📊 Ringkasan | Metrik utama, distribusi cluster, statistik per cluster |
| 🔍 Eksplorasi Data | Distribusi penjualan, tipe produk, korelasi fitur |
| 📈 Penentuan Cluster Optimal | Elbow Method + Silhouette Score |
| 🎯 Hasil Clustering | Centroid, heatmap tipe produk, boxplot, scatter MRP vs Sales |
| 📋 Tabel Data | Filter & download hasil clustering |

---

## 🚀 Cara Deploy ke Streamlit Cloud

1. **Fork / upload repo ini ke GitHub kamu**

2. **Buka** [share.streamlit.io](https://share.streamlit.io)

3. **Login** dengan akun GitHub

4. Klik **"New app"** → pilih repo ini

5. Isi:
   - **Main file path:** `app.py`
   - **Branch:** `main`

6. Klik **Deploy** — selesai! 🎉

---

## 💻 Cara Jalankan Lokal

```bash
# Clone repo
git clone https://github.com/USERNAME/NAMA_REPO.git
cd NAMA_REPO

# Install dependensi
pip install -r requirements.txt

# Jalankan Streamlit
streamlit run app.py
```

---

## 📁 Struktur File

```
├── app.py              # File utama Streamlit dashboard
├── requirements.txt    # Daftar library Python
└── README.md           # Dokumentasi ini
```

---

## 📦 Dataset

**BigMart Sales Data** — Kaggle  
🔗 https://www.kaggle.com/datasets/brijbhushannanda1979/bigmart-sales-data

- 8.523 baris data transaksi
- 1.559 produk unik di 10 outlet
- Variabel target: `Item_Outlet_Sales`

---

## 🧪 Metode Analisis

**DTW-KMeans (Dynamic Time Warping + K-Means)**

- Time series dibentuk dari pola penjualan produk lintas outlet
- DTW digunakan sebagai metrik jarak untuk menangkap kemiripan pola meskipun ada pergeseran
- Jumlah cluster optimal ditentukan dengan Elbow Method dan Silhouette Score

---

## 🛠️ Library

- `streamlit` — framework dashboard
- `tslearn` — DTW-KMeans
- `plotly` — visualisasi interaktif
- `pandas`, `numpy`, `scikit-learn`, `seaborn`, `matplotlib`
