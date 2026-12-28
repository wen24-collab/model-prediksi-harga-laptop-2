"""Bandingkan target Price_rupiah asli dengan log1p(Price_rupiah).

Resep fitur dan LassoCV sama dengan model "lasso" di `model regretion.ipynb`,
kecuali capping Inches yang tidak dipakai (sama seperti model final).
Semua metrik dihitung dalam rupiah. Skrip ini tidak mengubah artefak model.

Jalankan: python _cek_target_log.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.linear_model import LassoCV
from sklearn.model_selection import RepeatedKFold, train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

KOLOM_SKEW = ["ram_GB", "Storage_GB", "Res_W", "Res_H"]
KOLOM_ANGKA = ["Inches"]
KOLOM_BINER = ["Touchscreen", "IPS", "OLED"]
KOLOM_TEKS = ["Company", "Product", "TypeName", "Cpu", "Gpu", "OpSys"]
FITUR = KOLOM_SKEW + KOLOM_ANGKA + KOLOM_BINER + KOLOM_TEKS


def buat_model(target_log: bool):
    praproses = ColumnTransformer([
        ("skew", make_pipeline(FunctionTransformer(np.log1p), StandardScaler()), KOLOM_SKEW),
        ("angka", StandardScaler(), KOLOM_ANGKA),
        ("biner", "passthrough", KOLOM_BINER),
        ("encoding", OneHotEncoder(handle_unknown="ignore"), KOLOM_TEKS),
    ])
    pipa = Pipeline([("pred", praproses), ("model", LassoCV(cv=10, random_state=42))])
    if target_log:
        return TransformedTargetRegressor(pipa, func=np.log1p, inverse_func=np.expm1)
    return pipa


def nilai(target_log: bool, X_latih, X_uji, y_latih, y_uji) -> dict[str, float]:
    prediksi = buat_model(target_log).fit(X_latih, y_latih).predict(X_uji)
    galat = np.abs(prediksi - y_uji)
    ape = galat / y_uji * 100
    return {
        "MAE (Rp)": galat.mean(),
        "RMSE (Rp)": np.sqrt((galat**2).mean()),
        "R2": 1 - (galat**2).sum() / ((y_uji - y_uji.mean()) ** 2).sum(),
        "MAPE median (%)": ape.median(),
        "MAPE mean (%)": ape.mean(),
        "meleset >30% (%)": (ape > 30).mean() * 100,
    }


def main() -> None:
    df = pd.read_csv(Path(__file__).resolve().parent / "laptop_clean.csv")
    X, y = df[FITUR], df["Price_rupiah"]

    # Elemen pertama = split 70/30 yang dipakai notebook, sisanya fold CV.
    pembagian = [train_test_split(X, y, test_size=0.3, random_state=42)]
    for latih, uji in RepeatedKFold(n_splits=5, n_repeats=2, random_state=0).split(X):
        pembagian.append((X.iloc[latih], X.iloc[uji], y.iloc[latih], y.iloc[uji]))

    hasil = Parallel(n_jobs=-2)(
        delayed(nilai)(target_log, *data) for target_log in (False, True) for data in pembagian
    )
    rupiah = pd.DataFrame(hasil[: len(pembagian)])
    log = pd.DataFrame(hasil[len(pembagian):])

    pd.options.display.float_format = "{:,.3f}".format
    print("Split 70/30 notebook (random_state=42)")
    print(pd.DataFrame({"target rupiah": rupiah.iloc[0], "target log": log.iloc[0]}))

    cv_rupiah, cv_log = rupiah.iloc[1:], log.iloc[1:]
    menang = (cv_log < cv_rupiah).sum()
    menang["R2"] = (cv_log["R2"] > cv_rupiah["R2"]).sum()  # R2: makin tinggi makin baik
    print(f"\nRata-rata CV 5-fold x 2 ulangan ({len(cv_log)} fold)")
    print(pd.DataFrame({
        "target rupiah": cv_rupiah.mean(),
        "target log": cv_log.mean(),
        "fold log menang": menang,
    }))


if __name__ == "__main__":
    main()
