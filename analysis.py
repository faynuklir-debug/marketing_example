import io
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

PRODUCT = dict(zip("MntWines MntFruits MntMeatProducts MntFishProducts MntSweetProducts MntGoldProds".split(), ["Anggur", "Buah", "Daging", "Ikan", "Manisan", "Produk Gold"]))
CHANNEL = dict(zip("NumWebPurchases NumCatalogPurchases NumStorePurchases".split(), ["Situs web", "Katalog", "Toko fisik"]))
CMP = [f"AcceptedCmp{i}" for i in range(1, 6)] + ["Response"]
COUNTS = ["Kidhome", "Teenhome", "Recency", "NumWebVisitsMonth", "NumDealsPurchases", *CHANNEL]
NUM = ["Year_Birth", *COUNTS, *PRODUCT, *CMP]
REQUIRED = ["ID", "Income", "Education", "Marital_Status", *NUM]

def read_csv(blob):
    d = pd.read_csv(io.BytesIO(blob), sep=None, engine="python", encoding="utf-8-sig")
    d.columns = d.columns.str.strip()
    missing = sorted(set(REQUIRED) - set(d))
    if missing:
        raise ValueError("Kolom wajib belum tersedia: " + ", ".join(missing))
    return d

def prepare(raw):
    d = raw.drop_duplicates().copy()
    log = [("Duplikat penuh dihapus", len(raw)-len(d))]
    income = d.Income.astype(str).str.strip().str.replace(r"^[\s$€£Rp]+","",regex=True)
    income = income.str.replace(r"(?<=\d)[,. ](?=\d{3}(?:[,. ]|$))","",regex=True)
    d["Income"] = pd.to_numeric(income,errors="coerce").replace([np.inf,-np.inf], np.nan)
    for c in NUM:
        d[c] = pd.to_numeric(d[c],errors="coerce")
    ms = d.Marital_Status.astype(str).str.strip().str.lower()
    d["Marital_Status"] = ms.map({**dict.fromkeys(["married","together","partner"],"Partner"),**dict.fromkeys(["single","divorced","widow","alone","tanpa pasangan"],"Tanpa Pasangan")})
    d["Education"] = d.Education.astype(str).str.strip().str.lower().map({s.lower():s for s in ["Graduation","2n Cycle","PhD","Master","Basic"]}).fillna("Tidak diketahui")
    valid = (d.Year_Birth.between(1920,2005) & d.Kidhome.le(2) & d.Marital_Status.notna() & d[CMP].isin([0,1]).all(axis=1) & d[COUNTS+list(PRODUCT)].ge(0).all(axis=1) & np.isfinite(d[NUM]).all(axis=1))
    log.append(("Baris dengan kategori, kode atau angka tidak valid dihapus",int((~valid).sum())))
    d = d.loc[valid].copy()
    if d.empty:
        raise ValueError("Tidak ada profil valid setelah pemeriksaan data.")
    d.loc[~d.Income.between(0,200000),"Income"] = np.nan
    log.append(("Pendapatan kosong atau di luar rentang diganti median",int(d.Income.isna().sum())))
    if d.Income.isna().all():
        raise ValueError("Tidak tersedia pendapatan valid untuk menghitung median.")
    d["Income"] = d.Income.fillna(d.Income.median())
    d["Age"] = 2014-d.Year_Birth
    d["Children"] = d.Kidhome+d.Teenhome
    d["Total_Spend"] = d[list(PRODUCT)].sum(axis=1)
    d["Total_Purchases"] = d[list(CHANNEL)].sum(axis=1)
    scores = {}
    if "Segmen" in d and d.Segmen.notna().all():
        method = "Label segmen diambil dari CSV bersih."
        d["Segmen"] = d.Segmen.astype(str)
    else:
        x = StandardScaler().fit_transform(d[["Income","Total_Spend","Total_Purchases","Recency","Children"]])
        labels = {}
        with threadpool_limits(limits=1):
            for k in range(2,min(8,len(d)-1,len(np.unique(x,axis=0)))+1):
                labels[k] = KMeans(n_clusters=k,n_init=25,random_state=123).fit_predict(x)
                scores[k] = silhouette_score(x,labels[k],sample_size=min(len(d),3000),random_state=123)
        if scores:
            k = max(scores,key=scores.get)
            idx = pd.Series(labels[k],index=d.index)
            order = d.groupby(idx).Total_Spend.mean().sort_values().index
            names = ["Rendah","Tinggi"] if k==2 else [f"{i+1} · tingkat belanja" for i in range(k)]
            d["Segmen"] = idx.map(dict(zip(order,names)))
            method = f"K-Means pada lima fitur baku, k = {k} dipilih melalui silhouette tertinggi. Label diurutkan menurut rata-rata belanja."
        else:
            d["Segmen"] = "Seluruh profil"
            method = "Jumlah profil berbeda belum mencukupi untuk evaluasi silhouette."
    log.append(("ID berulang setelah validasi, profil berbeda dipertahankan",int(d.ID.duplicated().sum())))
    return d, pd.DataFrame(log,columns=["Pemeriksaan","Jumlah baris"]),method,scores
