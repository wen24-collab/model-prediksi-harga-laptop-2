#[Browser: index.html]
#1. User isi form, klik "Prediksi"
#2. JS mengirim data JSON lewat POST /predict
#Server: app.py (FastAPI)]
# 3. Pydantic cek kelengkapan & tipe data
# 4. Data diubah ke DataFrame -> model.predict()
# 5. Balas hasil JSON: {"harga_prediksi": 12500000}
#[Browser: index.html]
# 6. JS terima balasan & tampilkan ke layar tanpa reload


import joblib
from fastapi import FastAPI

app = FastAPI() #membuat sever API untuk model kita 
model = joblib.load("model_prediksi_harga_laptop") # ini kita tulis diluar agar tidak terbaca berkali kali saat user mengeklik predik

