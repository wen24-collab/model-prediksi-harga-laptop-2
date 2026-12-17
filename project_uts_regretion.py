import marimo

__generated_with = "0.25.2"
app = marimo.App()


@app.cell
def _():
    import pandas as pd
    import numpy as np
    import seaborn as sns
    from sklearn.model_selection import train_test_split
    from matplotlib import pyplot as plt


    return pd, plt, sns, train_test_split


@app.cell
def _(pd):
    df = pd.read_csv("laptop_price_2026.csv")
    return (df,)


@app.cell
def _(df):
    df.info()
    return


@app.cell
def _(df):
    df.head()
    return


@app.cell
def _(df):
    df.isnull().sum()
    return


@app.cell
def _(df):
    df.duplicated().sum()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    MENGUBAH KARAKET MENJADI ANGKA MENGGUNAKNA METODE PERSING AGR MEMUDAH KAN SAAT PROSES EDA
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    MERIPLACE RAM DAN KG PADA DATA KARNA KITA CUKUP MENGHILNGKAN KARAKTER PADA CLASS NYA
    """)
    return


@app.cell
def _(df):
    df['ram_GB'] = df['Ram'].str.replace("GB","").astype(int)
    return


@app.cell
def _(df):
    df["bobot_laptop"] = df["Weight"].str.replace("kg", "").astype(float)
    return


@app.cell
def _(df):
    m = (df["Memory"].str.replace("TB", "000")   # 1TB -> 1000
                     .str.replace("GB", "")
                     .str.replace("SSD", "")
                     .str.replace(" ", ""))      # sekarang: "512" atau "512+1000"

    parts = m.str.split("+", expand=True)        # pecah jadi kolom 0 dan 1
    df["Drive1"] = parts[0].astype(int)
    df["Drive2"] = parts[1].fillna(0).astype(int)   # tidak ada drive ke-2 -> 0
    df["Storage_GB"] = df["Drive1"] + df["Drive2"]
    return


@app.cell
def _(df):
    res = df["ScreenResolution"].str.split(" ").str[-1]   # "1920x1200"
    wh = res.str.split("x", expand=True)
    df["Res_W"] = wh[0].astype(int)
    df["Res_H"] = wh[1].astype(int)

    df["Touchscreen"] = df["ScreenResolution"].str.contains("Touchscreen").astype(int)
    df["IPS"]  = df["ScreenResolution"].str.contains("IPS").astype(int)
    df["OLED"] = df["ScreenResolution"].str.contains("OLED").astype(int)
    return


@app.cell
def _(df):
    # buang kolom teks lama dan kolom bantu
    df_clean = df.drop(columns=["Ram", "Weight", "Memory", "ScreenResolution",
                                "Drive1", "Drive2", "laptop_ID"])

    df_clean.to_csv("laptop_clean.csv", index=False)
    return (df_clean,)


@app.cell
def _(df_clean):
    df_clean.info()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    CODE DI ATAS MEMANG DI TULIS OLEH AI KARNA WAKTU SAYA TIDAK BISA MENGERJAKN NYA SENDIRI
    """)
    return


@app.cell
def _(df_clean, train_test_split):
    #spliing

    X = df_clean.drop(columns=['Price_rupiah'])
    y = df_clean['Price_rupiah']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    return (X_train,)


@app.cell
def _(X_train):
    x_obejct = X_train.select_dtypes(include=['object'])
    return (x_obejct,)


@app.cell
def _(X_train):
    x_numerik = X_train.select_dtypes(include=['int64', 'float64'])
    return (x_numerik,)


@app.cell
def _(x_obejct):
    for  b in x_obejct.columns:
        print(f"=================== distribusi data {b} =================")
        print(x_obejct[b].value_counts())
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    DISTRIBUSI DATA PADA DATA NUMERIK
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    distribusi banyak yang tidak normal
    """)
    return


@app.cell
def _(plt, sns, x_numerik):
    #melihat distribusi data 

    for i in x_numerik:
        plt.figure(figsize=(10, 5))
        sns.histplot(x_numerik[i], bins=50, kde=True)
        plt.title(f'Distribution of {i}')
        plt.ylabel('Frequency')
        plt.xlabel('Value')
        plt.show()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    banyak outliers poses selanjut nya capping data
    """)
    return


@app.cell
def _(X_train, plt, sns):
    for o in X_train.columns:
        plt.figure(figsize=(10, 5))
        sns.boxplot(x=X_train[o])
        plt.title(f'Boxplot of {o}')
        plt.xlabel('Value')
        plt.show()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    melihat skw pada data kontinu dan distrik untuk kontinu kita menggunakan histoplot dan distrik menggunakan  value counts
    """)
    return


@app.cell
def _(x_numerik):
    batas = 15

    nilai_distrik = []
    nilai_kontinu = []

    for n in x_numerik:
        data_unik = x_numerik[n].nunique()
        if data_unik < batas:
            nilai_distrik.append(n)
        else:
            nilai_kontinu.append(n)
        print(f" {n} : data unik = {data_unik}")

    print(nilai_distrik)
    print(nilai_kontinu)
    return (nilai_kontinu,)


@app.cell
def _(nilai_kontinu, pd):
    df_kontinu = pd.DataFrame(nilai_kontinu)
    return (df_kontinu,)


@app.cell
def _(df_kontinu, plt, sns):
    for k in df_kontinu.items(0,1):
        plt.figure(figsize=(10, 6))
        plt.title(f"melihat skw pada data {k}")
        sns.histplot(data=df_kontinu, x=k, bins=7, kde=True)
        plt.show()
    return


if __name__ == "__main__":
    app.run()
