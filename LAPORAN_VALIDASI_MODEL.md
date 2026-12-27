# Laporan Validasi Model — Prediksi Harga Laptop

| | |
|---|---|
| Tanggal pengujian | 27 Desember 2026 |
| Objek uji | `model_prediksi_harga_laptop` (joblib, `Pipeline`: ColumnTransformer + **LassoCV**, `alpha_ = 12.619,2`, 14 fitur) |
| Data | `laptop_clean.csv` — 1.303 baris, 912 latih / 391 uji (`test_size=0.3`, `random_state=42`) |
| Penguji | sub agent `model-price-validator` (validasi internal) + agen riset harga pasar (validasi eksternal) |
| Lini masa harga pasar | seluruh harga pasar dilihat pada 27-12-2026 dari sumber Indonesia |

---

## 1. Ringkasan eksekutif

**Verdict: model layak dipakai sebagai alat bantu estimasi kasar dengan rentang, belum layak dijadikan angka harga final.** Tiga dasar keputusannya:

1. **Daya gunanya nyata.** Pada data uji bebas-bocor: MAE **Rp 3.719.289**, RMSE Rp 5.412.435, R² **0,909**, MAPE median **11,72%**. Bandingkan dengan baseline naif (median harga global: MAPE median 38,5%) — model 3,3 kali lebih baik. Tidak ada satu pun prediksi negatif di data uji.
2. **Terhadap harga toko sungguhan, 9 dari 15 unit (60%) jatuh dalam ±15%.** Rata-rata galat absolut **±15,9%**, sedangkan rata-rata galat bertanda hanya **−1,4%** — model tidak bias ke atas atau ke bawah secara agregat, tetapi per unit bisa meleset jauh (terburuk +43,0%).
3. **Metrik yang dilaporkan bersih dari kebocoran** — angka R² 0,909 berasal dari `model_best["lasso"]` yang dinilai sebelum refit, dan sudah direplikasi independen. Yang perlu dijaga hanya satu hal: artefak `model_prediksi_harga_laptop` yang dipakai API di-*refit* pada 1.303 baris, jadi **artefak itu tidak boleh dipakai untuk menghitung metrik** (skor uji artifact = 0,933, terlalu indah). Masalah data yang nyata bukan metodologi, melainkan labelnya: `laptop_price_2026.csv` tidak koheren — spesifikasi identik dihargai berbeda dan nama laptop 2016–2018 dipasangkan dengan CPU 2026.

---

## 2. Metode

**Validasi internal.** Resep pelatihan notebook direplikasi persis dan dijalankan dua kali: pada **MODEL JUJUR** (fit hanya 912 baris latih) dan pada **ARTEFAK** (file yang dipakai API, refit 1.303 baris). Metrik dihitung di atas 391 baris uji, dilengkapi galat per merek, per `TypeName`, dan per kantong harga; lalu uji perilaku pada kategori tak dikenal dan kombinasi spesifikasi ekstrem.

**Validasi eksternal.** 16 unit mewakili tiap segmen dicari padanan barang yang benar-benar dijual di Indonesia (Tokopedia, Shopee, Blibli, iBox/Digimap, toko resmi merek, idprice/LaptopMedia), masing-masing dengan URL dan tanggal lihat. Selisih % dihitung terhadap titik tengah rentang min–max.

**Catatan metode yang penting.** Dataset adalah hibrida: nama lini produk berasal dari generasi lama (Legion Y520-15IKBN, Inspiron 3567, HP 250 G6, MSI GL62M, Pixelbook) sementara spesifikasinya silikon 2025–2026 (Apple M5, Core Ultra Series 3, RTX 50-series). **SKU persisnya tidak pernah dijual**, jadi setiap angka pasar adalah *padanan sekelas*, bukan produk identik.

---

## 3. Hasil validasi internal

### 3.1 Metrik utama dan besarnya overfit

| Model / data | n | MAE | RMSE | R² | MAPE median | MAPE mean | >10% | >20% | >30% |
|---|---|---|---|---|---|---|---|---|---|
| **JUJUR @uji** | 391 | **Rp 3.719.289** | Rp 5.412.435 | **0,9094** | **11,72%** | 14,48% | 55,50% | 24,30% | 10,23% |
| JUJUR @latih | 912 | Rp 3.037.690 | Rp 4.155.452 | 0,9370 | 9,99% | 13,01% | 50,00% | 19,74% | 8,00% |
| ARTEFAK @uji *(bocor)* | 391 | Rp 3.385.485 | Rp 4.658.377 | 0,9329 | 11,00% | 13,51% | 55,50% | 23,53% | 9,46% |
| ARTEFAK @latih | 912 | Rp 3.189.953 | Rp 4.444.442 | 0,9279 | 10,23% | 13,44% | 51,21% | 22,48% | 8,00% |

- Gap latih→uji (model jujur): R² −0,0276, MAE +22,4%, RMSE +30,2%. **Overfit ringan**, karena `alpha_` Lasso besar sehingga 583 dari 667 kolom dummy dipangkas jadi nol.
- **Kenapa ada dua angka di tabel ini.** Notebook me-*refit* `model_best["lasso"]` pada seluruh 1.303 baris sebelum `joblib.dump` (baris 2239–2244; output sel: "Model final di-refit pada 1303 baris", `alpha_: 12619,2`). Refit-all untuk model produksi adalah praktik yang benar dan justru membuat API mengenal 593 produk alih-alih 464. Konsekuensinya hanya satu: baris ARTEFAK di tabel ini **bukan kinerja sesungguhnya** (+0,0235 R², MAE 9,0% lebih baik) karena 391 baris uji sudah dilihatnya. Angka yang sah dikutip adalah baris **JUJUR @uji**.
- Distribusi galat persentil (jujur @uji): P25 5,08% · **P50 11,72%** · P75 19,78% · P90 **30,1%** · P95 37,9% · maks 68,15%. Hanya 44,5% prediksi masuk ±10%.
- Arah: 214 overprediksi vs 177 underprediksi → sedikit condong **terlalu mahal**.
- Baseline pembanding pada uji yang sama: median global MAE 12.781.368 (MAPEmed 38,5%) · per `TypeName` 10.171.680 (31,3%) · per `Company` 11.440.533 (33,2%) · per (ram, storage) 7.890.297 (24,7%). Model memotong MAE **70,9%** vs median global.

### 3.2 Galat per segmen

**Per merek** (n ≥ 10) — MSI 8,3% → Acer 17,8%:

| Company | n | MAE | MAPE median | >20% | >30% | bias |
|---|---|---|---|---|---|---|
| MSI | 18 | Rp 3.847.985 | **8,3%** | 5,6% | 5,6% | −244.213 |
| Lenovo | 80 | Rp 3.429.698 | 10,1% | 18,8% | 8,8% | +331.803 |
| HP | 85 | Rp 3.542.711 | 11,2% | 24,7% | 8,2% | +309.410 |
| Dell | 95 | Rp 3.571.597 | 12,4% | 22,1% | 9,5% | +462.661 |
| Asus | 49 | Rp 4.811.606 | 13,2% | 30,6% | 10,2% | +261.404 |
| Toshiba | 10 | Rp 4.116.932 | 14,6% | 30,0% | 10,0% | +52.734 |
| Acer | 28 | Rp 2.532.009 | **17,8%** | **39,3%** | **21,4%** | −451.345 |
| Apple | 4 | Rp 4.297.641 | 15,7% | 25,0% | — | −1.471.080 |

Ekor kecil: Razer (n=3) MAE **Rp 11.919.129**, LG (n=2) Rp 11.327.923, Vero (n=1) meleset 54,5%.

**Per jenis laptop:**

| TypeName | n | MAE | MAPE median | >30% | bias |
|---|---|---|---|---|---|
| Gaming | 68 | Rp 4.989.603 | **9,6%** | 4,4% | −223.498 |
| Netbook | 5 | Rp 4.448.394 | 10,5% | 0,0% | −199.203 |
| Notebook | 218 | Rp 2.793.120 | 11,5% | 11,9% | +168.378 |
| Ultrabook | 51 | Rp 5.022.085 | 13,1% | 7,8% | **+1.184.191** |
| Workstation | 7 | Rp 7.666.888 | 14,4% | 14,3% | **+2.795.908** |
| 2 in 1 Convertible | 42 | Rp 4.143.149 | **15,3%** | 14,3% | **+2.542.754** |

**Per kantong harga:**

| Kantong | n | MAE | MAPE median | P90 APE | >20% | >30% | bias |
|---|---|---|---|---|---|---|---|
| < 8 juta | 22 | Rp 1.239.474 | 13,8% | **51,5%** | **40,9%** | **22,7%** | +239.457 |
| 8–15 juta | 65 | Rp 2.070.018 | **15,6%** | 33,3% | 33,8% | 15,4% | +559.745 |
| 15–30 juta | 168 | Rp 2.969.407 | 11,5% | 30,1% | 24,4% | 10,7% | +656.386 |
| > 30 juta | 136 | Rp 5.835.014 | **10,5%** | 26,6% | 16,9% | **5,1%** | −1.493.696 |

Akurasi **relatif** membaik seiring harga naik (13,8% → 10,5%), tetapi galat **absolut** memburuk 4,7 kali (Rp 1,24 jt → Rp 5,84 jt).

### 3.3 Dua belas prediksi paling meleset (model jujur @uji)

| Company / Product | TypeName | CPU | GPU | RAM | Storage | Harga asli | Prediksi | Selisih |
|---|---|---|---|---|---|---|---|---|
| Asus G701VO-IH74K | Gaming | Ultra 9 275HX | RTX 5070 | 64 | 1.024 | Rp 31.583.000 | Rp 53.105.320 | **+68,1%** |
| Lenovo Ideapad 320-15IKBR | Notebook | Core 7 150U | Iris Xe | 24 | 1.000 | Rp 14.322.000 | Rp 23.785.957 | +66,1% |
| HP 15-ba043na | Notebook | Ryzen AI 5 (400) | AMD Radeon | 16 | 2.000 | Rp 14.793.000 | Rp 24.191.219 | +63,5% |
| HP 15-AY023na | Notebook | Intel N355 | UHD | 16 | 2.000 | Rp 9.148.000 | Rp 14.846.009 | +62,3% |
| Asus E402WA-GA010T | Notebook | Ryzen 3 7320U | Radeon 610M | 8 | 128 | Rp 4.680.000 | Rp 7.482.356 | +59,9% |
| Vero V131 | Notebook | Intel N150 | UHD | 8 | 128 | Rp 4.609.000 | Rp 7.118.792 | +54,5% |
| HP 250 G6 | Notebook | Intel N150 | UHD | 8 | 256 | Rp 7.032.000 | Rp 3.361.872 | **−52,2%** |
| Asus Q304UA-BHI5T11 | 2 in 1 | Core 5 120U | Iris Xe | 16 | 1.000 | Rp 15.028.000 | Rp 22.414.278 | +49,2% |
| Dell Inspiron 3567 | Notebook | Core 5 120U | Iris Xe | 16 | 2.000 | Rp 13.108.000 | Rp 19.546.982 | +49,1% |
| Acer SP315-51 | Notebook | Core 7 150U | Iris Xe | 24 | 1.000 | Rp 15.498.000 | Rp 22.928.961 | +47,9% |
| Dell Inspiron 5379 | 2 in 1 | Core 5 120U | Iris Xe | 16 | 1.000 | Rp 15.498.000 | Rp 22.850.535 | +47,4% |
| HP EliteBook 850 | Notebook | Ultra 5 (S3) | Arc | 8 | 512 | Rp 21.918.000 | Rp 32.297.196 | +47,4% |

Pola: **11 dari 12 overprediksi**, 9 dari 12 ber-`TypeName` Notebook, dan **8 dari 12 nama produknya tidak ada di data latih**. 12 baris ini hanya menyumbang 11,8% dari total galat — dibuang pun MAE cuma turun 3,5% (3.719.289 → 3.588.889). **Kesalahannya menyeluruh, bukan karena beberapa outlier.**

### 3.4 Perilaku pada kategori tak dikenal

`OneHotEncoder(handle_unknown="ignore")` membuat blok dummy jadi nol semua: **tidak error, tapi informasi kategorinya hilang** dan sisa intercept Rp 27.390.174 yang berbicara.

| Uji (numerik identik) | Prediksi | Δ vs baseline Rp 22.051.931 |
|---|---|---|
| `Company` fiktif | Rp 22.713.889 | +661.958 |
| `TypeName` fiktif | Rp 25.261.850 | +3.209.919 |
| `OpSys` fiktif | Rp 20.813.741 | −1.238.190 |
| **semua kategori fiktif** | Rp 24.685.618 | **+12,0%** |
| netbook termurah yang diizinkan API (kategori fiktif) | Rp 20.460.892 vs Rp 7.340.805 | **+178,7%** |

Bukti kolom paling berbahaya adalah GPU: `RTX 4060`/`RTX 6090 Ti` (tak dikenal) menghasilkan **Rp 28.291.506**, yaitu 39% **lebih mahal** dari RTX 3050 yang jelas lebih lemah dan 62% lebih murah dari RTX 5090 (Rp 75.389.137). Satu-satunya baris uji ber-GPU tak dikenal meleset **63,5%**.

### 3.5 Perilaku pada kombinasi ekstrem

Tidak ada ledakan angka — `log1p` + scaler + Lasso menekan ekstrapolasi, semua hasil tetap di dalam rentang harga riil (Rp 4,1–150,6 jt). Puncak mentok dengan kategori premium (MSI Titan + RTX 5090 + Ultra 9 285H + 96 GB/3 TB/4K/18,4") menghasilkan Rp 114.959.048, hanya 0,8% dari median riil baris RTX 5090 (Rp 115.923.000). **Tapi tiga arah koefisiennya terbalik:**

| Fitur | Koefisien | Seharusnya |
|---|---|---|
| `Inches` | **−277.959 per inci** | makin besar layar makin mahal |
| `OLED` | **−4.313.371** | median riil OLED=1 Rp 43,48 jt vs OLED=0 Rp 22,50 jt |
| `IPS` | −180.305 | netral/positif |
| `Storage_GB` | +10,2% untuk 16× lipat storage | praktis tidak berpengaruh |
| Resolusi | Res_H 9.675.667 > Res_W 8.965.207 | **lebih menentukan daripada RAM** |

---

## 4. Hasil validasi eksternal terhadap harga pasar (27-12-2026)

✅ = dalam ±15% dari titik tengah pasar · ❌ = di luar.

| # | Unit (dataset) | Harga pasar padanan | Tengah | Prediksi model | Selisih | Kecocokan |
|---|---|---|---|---|---|---|
| 1 | Apple MacBook Pro 13,3" M5 16/1TB | Rp 35,50–39,00 jt (iBox, Digimap) | 37,25 jt | Rp 34.766.079 | **−6,7%** ✅ | setara |
| 2 | Apple MacBook Air 13,3" M5 16/512 | Rp 22,85–25,25 jt (Digimap, iBox, Shopee) | 24,05 jt | Rp 26.064.814 | **+8,4%** ✅ | setara |
| 3 | Asus VivoBook Max Core 5 120U | Rp 11,15–16,50 jt (Tokopedia, Asus.id) | 13,82 jt | Rp 12.964.677 | **−6,2%** ✅ | setara |
| 4 | Asus ROG Strix Ultra 5(S3) + RTX 5070 | Rp 48,00–56,80 jt (ROG.id, Kanakomputer) | 52,40 jt | Rp 40.579.825 | **−22,6%** ❌ | kira-kira |
| 5 | Lenovo Legion + Ultra 7 255HX + RTX 5050 | Rp 28,66–29,00 jt (Shopee, Tokopedia) | 28,83 jt | Rp 25.738.399 | **−10,7%** ✅ | kira-kira |
| 6 | Lenovo ThinkPad X1 Ultra 7 + Arc 16/1TB | Rp 36,29–45,75 jt (Blibli, Shopee, Tokopedia) | 41,02 jt | Rp 50.976.027 | **+24,3%** ❌ | setara |
| 7 | Acer Nitro Ultra 7 255HX + RTX 5060 | Rp 27,50–31,50 jt (Tokopedia, Blibli) | 29,50 jt | Rp 29.115.168 | **−1,3%** ✅ | setara |
| 8 | Acer Aspire 3 Ryzen 3 7320U 8/512 | Rp 5,30–8,11 jt (Shopee, Blibli, Lazada) | 6,70 jt | Rp 7.942.958 | **+18,5%** ❌ | setara |
| 9 | HP "250 G6" Core 5 210H + RTX 3050 | Rp 14,47–18,50 jt (Tokopedia HP, HP.id) | 16,49 jt | Rp 10.964.429 | **−33,5%** ❌ | kira-kira |
| 10 | HP EliteBook 840 Ultra 7 + Arc 16/512 | Rp 25,69–28,50 jt (Tokopedia, Padium) | 27,09 jt | Rp 38.755.967 | **+43,0%** ❌ **terburuk** | setara |
| 11 | Dell XPS 13 Ultra 5(S3) + Arc 16/512 | Rp 25,00–47,90 jt (Agres, Blibli, Shopee) | 36,45 jt | Rp 33.253.608 | **−8,8%** ✅ | setara |
| 12 | Dell Inspiron 3567 Core 5 120U 16/2TB | Rp 11,26–22,50 jt (Tokopedia, Blibli) | 16,88 jt | Rp 18.227.169 | **+8,0%** ✅ | kira-kira |
| 13 | MSI GL62M Ultra 7 255HX + RTX 5050 | Rp 23,20–25,85 jt (Tokopedia) | 24,52 jt | Rp 26.155.808 | **+6,7%** ✅ | kira-kira |
| 14 | Chuwi Lapbook N150 8/128 | Rp 7,23–12,80 jt (Shopee, Tokopedia) | 10,01 jt | Rp 6.698.900 | **−33,1%** ❌ | kira-kira |
| 15 | Google Pixelbook Ultra 5(S3) Chrome OS | **tidak dapat diverifikasi** | — | Rp 37.212.270 | n/a | mustahil |
| 16 | Microsoft Surface Laptop Ultra 7 + Arc | Rp 39,50–54,00 jt (Blibli, Tokopedia) | 46,75 jt | Rp 43.799.822 | **−6,3%** ✅ | setara |

**Tidak terverifikasi (1 unit).** Google Pixelbook: lini mati sejak ±2019, tidak pernah masuk resmi ke Indonesia (TKDN). Yang tersedia hanya unit bekas 2017–2019 Rp 2,5–4,99 jt — tidak sekelas. Agen riset **menolak** memakai angka alternatif sebagai pembanding, dan itu keputusan yang benar.

**Terverifikasi sebagian** (konfigurasi permintaannya tidak dijual): varian Linux Asus VivoBook, ThinkPad X1 ber-Core Ultra Series 3, HP 250 ber-RTX 3050 (tidak pernah ada), Inspiron storage 2 TB, Chuwi 8 GB/128 GB, MacBook Pro 13,3", ROG Strix 17,3" ber-RTX 5070.

---

## 5. Temuan lintas kedua pengujian

1. **Artefak API = hasil refit semua data, jadi bukan alat ukur.** Diverifikasi dua arah: dokumen (`X_full = df_clean[...]` lalu `best_model.fit(X_full, y_full)` sebelum `joblib.dump`, dengan output tersimpan "Model final di-refit pada 1303 baris" dan `alpha_` artefak 12619,2 yang cocok) dan perilaku (clone resep artefak, fit ulang pada 912 baris → R²@uji 0,9094 & MAE 3.718.709, sedangkan artefak 0,9329 & 3.385.485). **Evaluasi di notebook tidak tercemar** karena metrik dihitung sebelum refit; yang keliru hanya bila seseorang memuat artefak lalu menghitung skor di `X_test`.
2. **Sebagian "kesalahan model" sebenarnya kesalahan label.** Contoh paling tajam: unit 9 (HP 250 + RTX 3050). Harga di dataset Rp 10.833.000, harga pasar Rp 14,5–18,5 jt, prediksi model Rp 10.964.429 → model meleset −33,5% dari pasar **tetapi hanya +1,2% dari dataset**. Prediksinya konsisten dengan data latih; data latihnya yang tidak konsisten dengan pasar.
3. **Kesalahan model membelah menurut kelas.** Terlalu murah di entry-level/value (Chuwi −33,1%, ROG Strix −22,6%) tetapi terlalu mahal di ultrabook bisnis premium (EliteBook +43,0%, ThinkPad X1 +24,3%). Segmen paling akurat: gaming Rp 25–32 jt (−1,3% dan +6,7%).
4. **Model bekerja sebagai mesin pencocok katalog, bukan penalaran hardware.** Hanya 84 dari 667 dummy yang tidak nol (12,6%); `Product` menyumbang 42 kolom aktif, `Company` 6 dari 19. Daya jalar terbesar adalah `Gpu` (rentang koefisien −11,19 jt s/d +47,10 jt). Konsekuensinya: di luar katalog, model kehilangan pijakan (buta 12%–179%), dan API yang menolak kategori tak dikenal dengan 422 berarti **sistem tidak bisa memprediksi laptop baru sama sekali** — padahal itu kasus penggunaan utama data "2026".
5. **Ada floor galat yang tidak bisa dihilangkan model mana pun.** 219 dari 1.303 baris (16,8%) berada dalam 90 kelompok spesifikasi identik namun harganya berbeda rata-rata 11,5% (maks 52,0%). Batas bawah MAPE median ≈ **2,8%**. Jadi dari 11,72% galat, sebagian bukan salah model.
6. **Dua fitur yang tersedia tapi tidak dipakai/diabaikan.** `bobot_laptop` dibuang dari model padahal kolomnya ada di `laptop_clean.csv`; dan tidak ada fitur turunan yang masuk akal secara fisik (`ppi`, `total_pixel`, kelas GPU ordinal).
7. **UI perlu dikoreksi.** Kartu statistik hero menyebut **"13 Jumlah Fitur"** padahal model memakai **14** fitur, dan **"1.303 Data Latih"** padahal latih sesungguhnya 912 baris. Angka **"3.719.289 Total Residu"** justru benar dan paling berhak dipertahankan — itu persis MAE model jujur pada data uji.

---

## 6. Keterbatasan

- Harga pasar adalah **padanan sekelas**, bukan SKU identik, karena dataset mencampur rangka lama dengan silikon 2026.
- Rentang min–max antar toko sangat lebar untuk beberapa unit (XPS 13 Rp 25–47,9 jt; Chuwi Rp 7,2–12,8 jt), sehingga titik tengah sebagai pembanding punya ketidakpastian sendiri.
- 1 dari 16 unit tidak terverifikasi sama sekali.
- Galat per segmen untuk merek dengan n kecil (Apple 4, Toshiba 10, Razer 3, LG 2, Vero 1) tidak cukup kuat untuk kesimpulan.
- Validasi internal memakai replikasi resep notebook; bila notebook diubah, angka ini harus dihitung ulang.

---

## 7. Rekomendasi (urut dari dampak terbesar)

1. **Pertahankan apa yang sudah benar, tambahkan satu kalimat di laporan.** Metrik diambil dari model hasil split (R² 0,909 / MAE Rp 3,72 jt / MAPE median 11,7%), artefak production boleh tetap hasil refit-all. Tulis eksplisit: *"metrik dihitung pada model sebelum refit; artefak yang dilayan adalah hasil refit pada seluruh data"*. Bila ingin estimasi yang lebih stabil dari satu split 70/30, tambahkan 5-fold CV pada data latih.
2. **Tampilkan rentang, bukan titik tunggal di UI.** Interval jujur untuk satu prediksi adalah **±30%** (P90 APE 30,1%). Menambah pita "Rp X – Rp Y" sekaligus memperkuat pesan "kekurangan model" yang sudah ada di kartu Fitur.
3. **Perbaiki arah koefisien yang terbalik** (`Inches` −277.959/inci, `OLED` −4,31 jt, `IPS` −180 rb). Kandidat: `HistGradientBoostingRegressor`, atau regresi linear ber-`positive=True`, atau fitur teknik (`ppi`, `total_pixel`, kelas GPU ordinal) yang membuat hubungan menjadi monoton.
4. **Bersihkan label sebelum latih ulang.** Ratakan 90 kelompok spesifikasi identik (pakai median kelompok), buang pasangan nama model 2016–2018 + CPU 2026, dan pertimbangkan target `log(Price_rupiah)` agar galat seragam di semua kantong harga (kini Rp 5,84 jt di >30 jt vs Rp 1,24 jt di <8 jt).
5. **Siapkan jalur cadangan untuk laptop di luar katalog.** Untuk kategori tak dikenal, fallback ke median per (kelas GPU × RAM × storage) — MAPE median 24,7%, jauh lebih berguna daripada 422 datar — dengan label "hasil ekstrapolasi" di UI.
6. **Pakai `bobot_laptop`** yang sudah tersedia, dan tambahkan `TypeName` yang benar (kini selalu default `Notebook` dari API, sehingga 218 baris `Notebook` ikut menanggung galat jenis lain).
7. **Peta ulang nama lini ke generasi 2026** (`Nitro 5` → Nitro V 16, `EliteBook 840` → EliteBook 8 G1i, `Legion Y520` → Legion 5) supaya dropdown UI dan kategori model tidak lagi berisi nama yang tidak bisa dibeli.

---

## 8. Angka yang aman dikutip di laporan UTS

| Klaim | Angka | Sumber |
|---|---|---|
| MAE data uji | **Rp 3,72 juta** (3.719.289 / 3.718.709 pada dua replikasi) | model fit-912, dinilai di 391 baris uji |
| RMSE | Rp 5.412.435 | idem |
| R² | **0,909** | idem (jangan kutip 0,933 — itu hasil bocor) |
| MAPE median | 11,72% | idem |
| Prediksi dalam ±10% | 44,5% | idem |
| Prediksi meleset >30% | 10,23% | idem |
| Jumlah fitur | **14** | `model.feature_names_in_` |
| Baris latih / uji | 912 / 391 | `train_test_split(test_size=0.3, random_state=42)` |
| Validasi pasar | 9 dari 15 unit dalam ±15%, galat absolut rata-rata ±15,9% | riset 27-12-2026 |
