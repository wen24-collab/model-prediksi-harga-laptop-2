#[Browser: index.html]
#1. User isi form, klik "Prediksi"
#2. JS mengirim data JSON lewat POST /predict
#[Server: API_APP.py (FastAPI)]
# 3. Pydantic cek kelengkapan & tipe data
# 4. Data diubah ke DataFrame -> model.predict()
# 5. Balas hasil JSON: {"harga_prediksi": 12500000}
#[Browser: index.html]
# 6. JS terima balasan & tampilkan ke layar tanpa reload


import math
from pathlib import Path
from typing import Annotated

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationInfo, field_validator

app = FastAPI() #membuat sever API untuk model kita 

# Halaman UI boleh dibuka lewat python -m http.server di port 5500, jadi
# browser perlu izin lintas asal. Kalau UI disajikan dari FastAPI (rute "/" di bawah),
# permintaan sudah satu asal dan aturan ini tidak dipakai.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:5500", "http://localhost:5500"],
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)

BASE_DIR = Path(__file__).resolve().parent
model = joblib.load(BASE_DIR / "model_prediksi_harga_laptop") # ini kita tulis diluar agar tidak terbaca berkali kali saat user mengeklik predik


def _sanitasi_nilai(objek):
    """Ubah float tidak hingga (inf/-inf/nan) menjadi teks agar respons 422 valid sebagai JSON."""
    if isinstance(objek, float) and not math.isfinite(objek):
        return str(objek)
    if isinstance(objek, dict):
        return {kunci: _sanitasi_nilai(nilai) for kunci, nilai in objek.items()}
    if isinstance(objek, (list, tuple)):
        return [_sanitasi_nilai(nilai) for nilai in objek]
    return objek


@app.exception_handler(RequestValidationError)
async def tangani_error_validasi(request: Request, exc: RequestValidationError) -> JSONResponse:
    # FastAPI default gagal membuat JSON jika input berisi NaN/Infinity,
    # jadi detail error dibersihkan dulu sebelum dikirim sebagai 422.
    detail = jsonable_encoder(_sanitasi_nilai(exc.errors()))
    return JSONResponse(status_code=422, content={"detail": detail})


# ===== Daftar kategori resmi diambil dari OneHotEncoder di dalam pipeline model =====
KOLOM_KATEGORI = ["Company", "Product", "TypeName", "Cpu", "Gpu", "OpSys"]
_encoder = model.named_steps["pred"].named_transformers_["encoding"]

KATEGORI: dict[str, list[str]] = {
    kolom: [str(nilai) for nilai in daftar]
    for kolom, daftar in zip(KOLOM_KATEGORI, _encoder.categories_)
}
HIMPUNAN_KATEGORI: dict[str, set[str]] = {
    kolom: set(daftar) for kolom, daftar in KATEGORI.items()
}

# Peta untuk pencocokan tanpa peduli huruf besar/kecil.
# Satu kunci bisa punya lebih dari satu nilai kanonik
# (contoh: "EliteBook 1040" dan "Elitebook 1040" dianggap beda oleh model).
PETA_KATEGORI: dict[str, dict[str, list[str]]] = {}
for _kolom, _daftar in KATEGORI.items():
    _peta: dict[str, list[str]] = {}
    for _nilai in _daftar:
        _peta.setdefault(_nilai.casefold(), []).append(_nilai)
    PETA_KATEGORI[_kolom] = _peta

FITUR_MODEL = list(model.feature_names_in_)


# Teks kategori: spasi di awal/akhir dibuang dan panjangnya dibatasi
Kategori = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=80)]


class LaptopInput(BaseModel):
    """Spesifikasi laptop yang dikirim user untuk diprediksi harganya."""

    # Tolak field asing (mis. Price_rupiah/bobot_laptop) dan nilai NaN/Infinity
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    # Batas numerik mengikuti rentang data latih laptop_clean.csv.
    # strict=True menolak boolean dan string angka (mis. "16" atau true).
    Inches: float = Field(strict=True, ge=10.1, le=18.4, description="Ukuran layar (inci), 10.1-18.4")
    ram_GB: int = Field(strict=True, ge=8, le=96, description="Kapasitas RAM (GB), 8-96")
    Storage_GB: int = Field(strict=True, ge=128, le=3000, description="Kapasitas penyimpanan (GB), 128-3000")
    Res_W: int = Field(strict=True, ge=1920, le=3840, description="Lebar resolusi layar (piksel), 1920-3840")
    Res_H: int = Field(strict=True, ge=1080, le=2234, description="Tinggi resolusi layar (piksel), 1080-2234")
    Touchscreen: int = Field(strict=True, ge=0, le=1, description="1 = layar sentuh, 0 = bukan")
    IPS: int = Field(strict=True, ge=0, le=1, description="1 = panel IPS, 0 = bukan")
    OLED: int = Field(strict=True, ge=0, le=1, description="1 = panel OLED, 0 = bukan")
    Company: Kategori = Field(description="Merek laptop, contoh: Apple")
    Product: Kategori = Field(description="Nama produk, contoh: MacBook Pro")
    # TypeName tidak ditampilkan di UI; nilai default = kategori terbanyak di data latih (727 dari 1.303 baris).
    TypeName: Kategori = Field(default="Notebook", description="Jenis laptop, contoh: Ultrabook")
    Cpu: Kategori = Field(description="Prosesor, contoh: Apple M5")
    Gpu: Kategori = Field(description="Kartu grafis, contoh: Apple M5 10-core GPU")
    OpSys: Kategori = Field(description="Sistem operasi, contoh: macOS")

    @field_validator("Company", "Product", "TypeName", "Cpu", "Gpu", "OpSys", mode="after")
    @classmethod
    def validasi_kategori(cls, nilai: str, info: ValidationInfo) -> str:
        kolom = info.field_name
        if kolom is None:
            raise ValueError("Validator kategori dipanggil tanpa nama field")
        # 1) Cocok persis -> langsung pakai
        if nilai in HIMPUNAN_KATEGORI[kolom]:
            return nilai
        # 2) Coba cocokkan tanpa peduli huruf besar/kecil
        kandidat = PETA_KATEGORI[kolom].get(nilai.casefold(), [])
        if len(kandidat) == 1:
            return kandidat[0]
        if len(kandidat) > 1:
            raise ValueError(
                f"{kolom} {nilai!r} ambigu; gunakan penulisan persis salah satu: {', '.join(kandidat)}"
            )
        raise ValueError(
            f"{kolom} {nilai!r} tidak dikenal. Lihat daftar nilai yang valid di GET /options."
        )


class PrediksiOutput(BaseModel):
    harga_prediksi: int = Field(ge=0)


class OptionsOutput(BaseModel):
    Company: list[str]
    Product: list[str]
    TypeName: list[str]
    Cpu: list[str]
    Gpu: list[str]
    OpSys: list[str]


@app.get("/options", response_model=OptionsOutput)
def daftar_kategori() -> OptionsOutput:
    """Daftar kategori yang dikenal model, untuk dropdown di frontend."""
    return OptionsOutput(**KATEGORI)


@app.post("/predict", response_model=PrediksiOutput)
def prediksi_harga(data: LaptopInput) -> PrediksiOutput:
    # Pipeline model sudah berisi preprocessing (log1p, scaler, one-hot encoding),
    # jadi data cukup diubah menjadi DataFrame dengan urutan fitur sesuai model.
    fitur = pd.DataFrame([data.model_dump()])[FITUR_MODEL]
    harga = float(model.predict(fitur)[0])
    if not math.isfinite(harga) or harga < 0:
        raise HTTPException(
            status_code=422,
            detail="Hasil prediksi tidak valid (negatif/tidak hingga). Periksa kembali input.",
        )
    return PrediksiOutput(harga_prediksi=int(round(harga)))


# ===== Sajikan halaman UI dari server yang sama dengan API =====
# Kalau http://127.0.0.1:8000 dibuka, fetch('/predict') otomatis menuju API ini
# tanpa masalah lintas asal (CORS), dan gambar tim ikut layan dari folder UI/.

@app.get("/", include_in_schema=False)
def halaman_utama() -> FileResponse:
    return FileResponse(BASE_DIR / "ui_draft.html")


@app.get("/team_rofiq_fixed.png", include_in_schema=False)
def foto_rofiq() -> FileResponse:
    return FileResponse(BASE_DIR / "team_rofiq_fixed.png")


app.mount("/UI", StaticFiles(directory=BASE_DIR / "UI"), name="aset-ui")


if __name__ == "__main__":
    # Jalankan: python API_APP.py  lalu buka  http://127.0.0.1:8001
    # Port 8001 dipilih karena port 8000 sudah dipakai server API proyek klasifikasi.
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8001)
