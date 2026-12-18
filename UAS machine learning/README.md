# Aplikasi Web Machine Learning (Tugas UAS)

Aplikasi web interaktif berbasis **Streamlit** untuk alur Machine Learning *end-to-end* (EDA, Preprocessing, Modeling `RandomForestRegressor`, Evaluasi Metrik, dan Simulasi Prediksi Real-Time).

## Fitur Utama
- **Deteksi Skema Otomatis:** Mendukung target `SalePrice` (Ames Housing) maupun fallback otomatis ke `W` (Wins) untuk dataset statistik baseball `train.csv`, dengan pilihan target dinamis di sidebar.
- **EDA Standar:** Ringkasan jumlah baris, kolom, *missing values*, pratinjau `head(10)`, statistik target, histogram distribusi target, dan grafik korelasi fitur teratas.
- **Preprocessing & Modeling:** `Pipeline` + `ColumnTransformer` (`SimpleImputer` + `StandardScaler` untuk numerik; `SimpleImputer` + `OneHotEncoder(handle_unknown="ignore")` untuk kategorikal jika ada) dengan `RandomForestRegressor(random_state=42)`.
- **Evaluasi & Visualisasi:** Metrik MAE, RMSE, dan $R^2$ Score, *scatter plot* Actual vs Predicted dengan garis ideal, serta tabel Top 10 Feature Importances.
- **Simulasi Prediksi:** Form input fitur utama untuk memprediksi nilai target secara *real-time*.

## Cara Menjalankan Secara Lokal

1. Pastikan file dataset (`AmesHousing.csv` atau `train.csv`) berada di direktori yang sama dengan `app.py`.
2. Instal dependensi:
   ```bash
   pip install -r requirements.txt
   ```
3. Jalankan aplikasi Streamlit:
   ```bash
   streamlit run app.py
   ```
4. Buka URL lokal yang muncul di terminal (biasanya `http://localhost:8501`).

## Langkah Deploy ke GitHub & Streamlit Community Cloud

1. **Upload ke GitHub:**
   - Buat repository baru di GitHub.
   - Commit dan push file `app.py`, `requirements.txt`, `README.md`, dan `AmesHousing.csv` ke branch `main`:
     ```bash
     git init
     git add app.py requirements.txt README.md AmesHousing.csv
     git commit -m "Initial commit: Streamlit ML app for UAS"
     git branch -M main
     git remote add origin https://github.com/<username>/<repo-name>.git
     git push -u origin main
     ```
2. **Deploy di Streamlit Community Cloud:**
   - Buka [share.streamlit.io](https://share.streamlit.io) dan login menggunakan akun GitHub.
   - Klik **New app** → pilih repository GitHub Anda, branch `main`, dan main file path `app.py`.
   - Klik **Deploy!** dan tunggu hingga proses instalasi paket dari `requirements.txt` selesai.
