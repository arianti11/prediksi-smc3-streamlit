# Aplikasi Prediksi Kelembapan Tanah SMC3

Aplikasi Streamlit untuk demonstrasi prediksi SMC3 (kedalaman 42–68 cm) 24 jam ke depan menggunakan:
- Persistence Baseline (nilai SMC3 terakhir sebagai pembanding)
- Random Forest Single-depth (riwayat SMC3 24 jam)
- Random Forest Multidepth (riwayat SMC1, SMC2, dan SMC3 24 jam)

## Isi folder

- `app.py`: aplikasi Streamlit.
- `models_smc3.joblib`: dua model Random Forest yang dilatih menggunakan prosedur pada notebook proyek.
- `model_metadata.json`: metadata training dan hasil evaluasi.
- `sample_history_24_jam.csv`: contoh input 24 pengamatan.
- `train_models.py`: skrip untuk melatih ulang model dari file Excel sumber.
- `requirements.txt`: dependensi Python.

## Menjalankan secara lokal

1. Gunakan Python 3.12 (dependensi model dipatok pada versi yang tercantum di `requirements.txt`).
2. Buka terminal di folder aplikasi.
3. Instal dependensi:

   ```bash
   pip install -r requirements.txt
   ```

4. Jalankan aplikasi:

   ```bash
   streamlit run app.py
   ```

## Format CSV input

CSV harus memiliki tepat 24 baris dan kolom berikut:

- `DATE`: timestamp dengan interval tepat satu jam.
- `SMC1`: kelembapan tanah kedalaman 0–10 cm.
- `SMC2`: kelembapan tanah kedalaman 10–42 cm.
- `SMC3`: kelembapan tanah kedalaman 42–68 cm.

Urutkan data secara kronologis dari waktu paling lama ke waktu paling baru. Baris paling baru adalah waktu prediksi dibuat (`t`). Aplikasi memakai `lag_0` sebagai data pada waktu `t`, `lag_1` sebagai satu jam sebelumnya, hingga `lag_23` sebagai 23 jam sebelumnya. Target adalah SMC3 pada `t+24 jam`.

Contoh format tersedia pada `sample_history_24_jam.csv` dan dapat diunduh dari sidebar aplikasi.

## Deploy ke Streamlit Community Cloud

1. Buat repository GitHub baru.
2. Upload seluruh isi folder aplikasi ini ke root repository.
3. Buka https://share.streamlit.io dan masuk menggunakan akun GitHub.
4. Pilih **Create app**.
5. Pilih repository, branch, dan file utama `app.py`.
6. Pilih Python 3.12 pada Advanced settings bila opsi pemilihan versi tersedia, lalu deploy.
7. Setelah aplikasi aktif, buka URL `*.streamlit.app` yang diberikan dan uji dengan mode contoh serta CSV sendiri.

## Catatan validitas model

Pada pengujian kronologis proyek, persistence baseline memperoleh MAE 0.5676 dan RMSE 0.7743; Random Forest single-depth memperoleh MAE 6.6689 dan RMSE 9.3630; Random Forest multidepth memperoleh MAE 6.6891 dan RMSE 9.4021. Dengan hasil tersebut, aplikasi ini merupakan prototipe demonstrasi akademik, bukan sistem operasional untuk rekomendasi irigasi.

## Melatih ulang model

Jika dataset sumber tersedia, jalankan:

```bash
python train_models.py HRZSI_Dataset_and_Analysis.xlsx
```

Skrip mengambil sheet `Object_df_raw`, membentuk target dan fitur lag, membagi data secara kronologis 80:20 dengan gap 24 jam, lalu menyimpan ulang `models_smc3.joblib` dan `model_metadata.json`.


## Atribusi dataset

Wiratmoko, A., & Nugroho, A. P. (2026). *Dataset for: Smart Multidepth Soil Sensing System with an Embedded Hydrothermal Root Zone Stress Index (HRZSI) in Hardpan-Limited Tropical Spodosol Oil Palm Systems* (Version 3) [Data set]. Zenodo. https://doi.org/10.5281/zenodo.20092399. Lisensi dataset: CC BY 4.0.
