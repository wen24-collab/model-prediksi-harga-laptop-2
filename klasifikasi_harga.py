"""Klasifikasi harga laptop: murah / menengah / mahal.

Pemilihan model memakai cross-validation pada data latih saja; data uji hanya
dipakai sekali untuk menilai model terpilih. Pembanding: tebakan kelas terbanyak
dan model regresi Lasso yang hasil harganya dipotong ke kelas yang sama.

Jalankan: python klasifikasi_harga.py
"""
import sys
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LassoCV, LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, classification_report, f1_score
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402

# Ubah dua angka ini untuk menggeser batas kelas (rupiah).
BATAS_MURAH = 15_000_000  # di bawah ini: murah
BATAS_MAHAL = 30_000_000  # di atas ini: mahal
KELAS = ["murah", "menengah", "mahal"]

KOLOM_SKEW = ["ram_GB", "Storage_GB", "Res_W", "Res_H"]
KOLOM_ANGKA = ["Inches"]
KOLOM_BINER = ["Touchscreen", "IPS", "OLED"]
KOLOM_TEKS = ["Company", "Product", "TypeName", "Cpu", "Gpu", "OpSys"]
FITUR = KOLOM_SKEW + KOLOM_ANGKA + KOLOM_BINER + KOLOM_TEKS
KELUARAN = Path(__file__).resolve().parent


def ke_kelas(harga) -> np.ndarray:
    harga = np.asarray(harga)
    return np.select([harga < BATAS_MURAH, harga <= BATAS_MAHAL], KELAS[:2], default=KELAS[2])


def muat_data(jalur: str | Path) -> pd.DataFrame:
    df = pd.read_csv(jalur)
    kunci = df["Product"].str.casefold()  # "Thinkpad" dan "ThinkPad" = produk yang sama
    df["Product"] = df.groupby(kunci)["Product"].transform(lambda s: s.mode().iloc[0])
    return df.drop_duplicates().reset_index(drop=True)


def pipa(model) -> Pipeline:
    return Pipeline([
        ("pred", ColumnTransformer([
            ("skew", make_pipeline(FunctionTransformer(np.log1p), StandardScaler()), KOLOM_SKEW),
            ("angka", StandardScaler(), KOLOM_ANGKA),
            ("biner", "passthrough", KOLOM_BINER),
            ("encoding", OneHotEncoder(handle_unknown="ignore"), KOLOM_TEKS),
        ])),
        ("model", model),
    ])


def main() -> None:
    df = muat_data(sys.argv[1] if len(sys.argv) > 1 else KELUARAN / "laptop_clean.csv")
    X, harga = df[FITUR], df["Price_rupiah"]
    y = pd.Series(ke_kelas(harga), index=df.index)
    print("Jumlah per kelas:", y.value_counts().reindex(KELAS).to_dict())
    X_latih, X_uji, y_latih, y_uji = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

    kandidat = {
        "Tebak kelas terbanyak": DummyClassifier(),
        "Logistic Regression C=1": LogisticRegression(C=1, max_iter=3000),
        "Logistic Regression C=10": LogisticRegression(C=10, max_iter=3000),
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=42),
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    skor = {}
    for nama, model in kandidat.items():
        h = cross_validate(pipa(model), X_latih, y_latih, cv=cv, n_jobs=-2, scoring=["accuracy", "f1_macro"])
        skor[nama] = {"akurasi CV": h["test_accuracy"].mean(), "F1 macro CV": h["test_f1_macro"].mean(),
                      "simpangan F1": h["test_f1_macro"].std()}
    tabel = pd.DataFrame(skor).T
    print("\n" + tabel.round(3).to_string())

    terbaik = tabel["F1 macro CV"].idxmax()
    model = pipa(kandidat[terbaik]).fit(X_latih, y_latih)
    tebakan = model.predict(X_uji)
    print(f"\nTerpilih: {terbaik}. Hasil di {len(y_uji)} data uji:")
    print(classification_report(y_uji, tebakan, labels=KELAS, digits=3))
    urutan = {k: i for i, k in enumerate(KELAS)}
    jarak = np.abs(y_uji.map(urutan).to_numpy() - pd.Series(tebakan).map(urutan).to_numpy())
    print("Salah dua tingkat (murah <-> mahal):", int((jarak == 2).sum()))

    regresi = pipa(LassoCV(cv=5, random_state=42)).fit(X_latih, harga[X_latih.index])
    dari_regresi = ke_kelas(regresi.predict(X_uji))
    print(f"Pembanding regresi Lasso dipotong ke kelas: akurasi {accuracy_score(y_uji, dari_regresi):.3f}, "
          f"F1 macro {f1_score(y_uji, dari_regresi, average='macro'):.3f}")

    ConfusionMatrixDisplay.from_predictions(y_uji, tebakan, labels=KELAS, cmap="Blues", colorbar=False)
    plt.title(f"{terbaik}, data uji")
    plt.xlabel("Tebakan")
    plt.ylabel("Kelas sebenarnya")
    plt.tight_layout()
    plt.savefig(KELUARAN / "confusion_matrix.png", dpi=130)

    # Metrik di atas berasal dari model sebelum langkah ini; file yang disimpan dilatih pada semua data.
    joblib.dump(pipa(kandidat[terbaik]).fit(X, y), KELUARAN / "model_klasifikasi_harga.joblib")
    print("Model disimpan: model_klasifikasi_harga.joblib")


if __name__ == "__main__":
    main()
