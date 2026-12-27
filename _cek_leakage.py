from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
import joblib
import numpy as np
import pandas as pd

df = pd.read_csv("laptop_clean.csv")
artefak = joblib.load("model_prediksi_harga_laptop")
fitur = list(artefak.feature_names_in_)

X = df[fitur]
y = df["Price_rupiah"]
X_latih, X_uji, y_latih, y_uji = train_test_split(X, y, test_size=0.3, random_state=42)

# resep PERSIS sama dengan artefak, hanya datanya dibatasi ke 912 baris latih
bersih = clone(artefak)
bersih.fit(X_latih, y_latih)

a_art = artefak.named_steps["model"].alpha_
a_bersih = bersih.named_steps["model"].alpha_
print(f"alpha_ artefak        = {a_art:.4f}")
print(f"alpha_ fit 912 latih  = {a_bersih:.4f}")
print(f"panjang vektor koefisien: artefak={artefak.named_steps['model'].coef_.size}  fit-912={bersih.named_steps['model'].coef_.size}"
      "  (beda karena encoder artefak mengenal lebih banyak kategori)")
print()
for nama, m in [("ARTEFAK (yang dipakai API)", artefak), ("FIT ULANG 912 latih saja", bersih)]:
    p_uji = m.predict(X_uji)
    p_lat = m.predict(X_latih)
    print(f"{nama:32} R2@uji={r2_score(y_uji, p_uji):.4f}  MAE@uji={mean_absolute_error(y_uji, p_uji):>12,.0f}"
          f"   R2@latih={r2_score(y_latih, p_lat):.4f}")
print()
# tanda khas: seberapa dekat artefak menebak baris yang seharusnya tidak pernah dilihatnya
sel_art = np.abs(artefak.predict(X_uji) / y_uji - 1)
sel_brs = np.abs(bersih.predict(X_uji) / y_uji - 1)
print(f"median APE artefak @uji = {np.median(sel_art)*100:.2f}%   vs fit bersih = {np.median(sel_brs)*100:.2f}%")
print(f"baris uji yang artefak tebak persis (APE<0,5%): {(sel_art < 0.005).sum()} dari {len(sel_art)}")
print(f"baris uji yang fit bersih tebak persis (APE<0,5%): {(sel_brs < 0.005).sum()} dari {len(sel_brs)}")
