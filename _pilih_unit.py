import json

import joblib
import pandas as pd

df = pd.read_csv("laptop_clean.csv")
model = joblib.load("model_prediksi_harga_laptop")
fitur = list(model.feature_names_in_)

# kandidat: (merek, produk, jenis) yang punya padanan nyata di pasaran Indonesia
pilihan = [
    ("Apple", "MacBook Pro", "Notebook"),
    ("Apple", "MacBook Air", "Ultrabook"),
    ("Asus", "VivoBook Max", "Notebook"),
    ("Asus", "Rog Strix", "Gaming"),
    ("Lenovo", "Legion Y520-15IKBN", "Gaming"),
    ("Lenovo", "ThinkPad X1", "Ultrabook"),
    ("Acer", "Nitro 5", "Gaming"),
    ("Acer", "Aspire 3", "Notebook"),
    ("HP", "250 G6", "Notebook"),
    ("HP", "EliteBook 840", "Ultrabook"),
    ("Dell", "XPS 13", "Ultrabook"),
    ("Dell", "Inspiron 3567", "Notebook"),
    ("MSI", "GL62M 7RD", "Gaming"),
    ("Chuwi", "LapBook", "Notebook"),
    ("Google", "Pixelbook", "Ultrabook"),
    ("Microsoft", "Surface Laptop", "Ultrabook"),
]

baris = []
for merek, produk, jenis in pilihan:
    cocok = df[
        (df.Company.str.casefold() == merek.casefold())
        & (df.Product.str.contains(produk, case=False, na=False))
        & (df.TypeName.str.casefold() == jenis.casefold())
    ]
    if cocok.empty:
        cocok = df[
            (df.Company.str.casefold() == merek.casefold())
            & (df.Product.str.contains(produk, case=False, na=False))
        ]
    if cocok.empty:
        print(f"TIDAK ADA DI DATASET: {merek} {produk} ({jenis})")
        continue
    ambil = cocok.iloc[ cocok.Price_rupiah.values.argsort()[len(cocok) // 2] ]
    x = pd.DataFrame([ambil[fitur]], columns=fitur)
    prediksi = float(model.predict(x)[0])
    baris.append(
        {
            "Company": ambil.Company,
            "Product": ambil.Product,
            "TypeName": ambil.TypeName,
            "Inches": float(ambil.Inches),
            "Cpu": ambil.Cpu,
            "Gpu": ambil.Gpu,
            "OpSys": ambil.OpSys,
            "ram_GB": int(ambil.ram_GB),
            "Storage_GB": int(ambil.Storage_GB),
            "Res": f"{int(ambil.Res_W)}x{int(ambil.Res_H)}",
            "Touchscreen": int(ambil.Touchscreen),
            "IPS": int(ambil.IPS),
            "OLED": int(ambil.OLED),
            "harga_dataset": int(ambil.Price_rupiah),
            "prediksi_model": round(prediksi),
            "selisih_vs_dataset_%": round(prediksi / ambil.Price_rupiah * 100 - 100, 1),
        }
    )

for b in baris:
    print(
        f"{b['Company']:9} {b['Product'][:22]:22} {b['TypeName'][:12]:12} "
        f"{b['Cpu'][:26]:26} {b['Gpu'][:24]:24} {b['Inches']}\" {b['ram_GB']:>3}GB "
        f"{b['Storage_GB']:>4}GB {b['Res']:>9} {b['OpSys']:11} "
        f"dataset={b['harga_dataset']:>11,}  model={b['prediksi_model']:>11,}  selisih={b['selisih_vs_dataset_%']:>6}%"
    )

Path_out = "unit_uji.json"
with open(Path_out, "w", encoding="utf-8") as fh:
    json.dump(baris, fh, indent=2, ensure_ascii=False)
print(f"\n{len(baris)} unit tersimpan di {Path_out}")
