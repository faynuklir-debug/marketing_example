from pathlib import Path
import altair as alt
import pandas as pd
import streamlit as st
from analysis import PRODUCT, CHANNEL, CMP, read_csv, prepare

st.set_page_config(page_title="Santapan Nusantara · Pelanggan", page_icon="🌿", layout="wide")
@st.cache_data(show_spinner=False)
def load(blob):
    return prepare(read_csv(blob))

def fmt(x, digits=0):
    if pd.isna(x):
        return "—"
    return f"{x:,.{digits}f}".translate(str.maketrans(".,",",."))

def display_chart(title, chart):
    st.subheader(title)
    st.altair_chart(chart.properties(height=285),use_container_width=True)

def scatter(x, title, label):
    chart = alt.Chart(v).mark_circle(size=32,opacity=.48).encode(
        x=alt.X(x+":Q",title=label),y=alt.Y("Total_Spend:Q",title="Belanja dua tahun"),
        color="Segmen:N",tooltip=["Segmen",x,"Total_Spend"])
    display_chart(title,chart.interactive())

def grouped(table, key, value, title, axis, percent=False):
    chart = alt.Chart(table).mark_bar().encode(
        x=alt.X(key+":N",title=None,axis=alt.Axis(labelAngle=0)),xOffset="Segmen:N",
        y=alt.Y(value+":Q",title=axis,axis=alt.Axis(format=".0%" if percent else "~s")),
        color="Segmen:N",tooltip=["Segmen",key,alt.Tooltip(value+":Q",format=".1%" if percent else ",.2f")])
    display_chart(title,chart)

st.sidebar.header("Pelanggan & kampanye")
upload = st.sidebar.file_uploader("Ganti data analisis",type=["csv","tsv"])
root = Path(__file__).parent
path = root / "marketing_clean.csv"
if not path.is_file():
    path = root / "data" / "marketing_clean.csv"
try:
    d, log, method, scores = load(upload.getvalue() if upload else path.read_bytes())
except (ValueError,UnicodeError,pd.errors.ParserError) as e:
    st.error(str(e))
    st.stop()
st.sidebar.caption("Sumber · "+(upload.name if upload else path.name))
st.sidebar.header("Filter pelanggan")
v = d.copy()
for key,label in [("Segmen","Segmen belanja"),("Education","Pendidikan"),("Marital_Status","Status pasangan")]:
    options = sorted(d[key].unique())
    selected = st.sidebar.multiselect(label,options,default=options)
    v = v[v[key].isin(selected)]
rec = st.sidebar.selectbox("Pembelian terakhir",["Semua periode","≤ 60 hari","> 60 hari"])
if rec!="Semua periode":
    v = v[v.Recency.le(60) if rec=="≤ 60 hari" else v.Recency.gt(60)]
st.caption("PT SANTAPAN NUSANTARA RETAIL   /   ANALITIK PEMASARAN")
st.title("Pelanggan & kinerja kampanye")
st.write("Telusuri siapa yang paling banyak berbelanja, produk yang mereka pilih, dan kanal yang menjangkau mereka.")
st.caption(f"{fmt(len(v))} dari {fmt(len(d))} profil terpilih · Belanja agregat dua tahun · Satuan moneter mengikuti dataset.")
if v.empty:
    st.info("Tidak ada profil yang memenuhi kombinasi filter. Pilih kembali segmen atau pendidikan di panel kiri.")
    st.stop()
for cols,metrics in [(st.columns(3),[("Profil pelanggan",fmt(len(v))),("Total belanja",fmt(v.Total_Spend.sum())),("Belanja per profil",fmt(v.Total_Spend.mean(),1))]),
                     (st.columns(3),[("Respons kampanye terakhir",fmt(v.Response.mean()*100,1)+"%"),("Kunjungan web / bulan",fmt(v.NumWebVisitsMonth.mean(),1)),("Hari sejak pembelian",fmt(v.Recency.mean(),1))])]:
    for col,(label,value) in zip(cols,metrics):
        col.metric(label,value,border=True)
people, promos, action, notes = st.tabs(["Profil & produk","Kampanye & kanal","Insight & strategi","Data & metode"])
g = v.groupby("Segmen")
with people:
    scatter("Income","Pendapatan dan nilai belanja","Pendapatan tahunan rumah tangga")
    mix = g[list(PRODUCT)].sum().rename(columns=PRODUCT)
    share = mix.div(mix.sum(axis=1).replace(0,float("nan")),axis=0).reset_index().melt("Segmen",var_name="Kategori",value_name="Pangsa")
    display_chart("Komposisi keranjang per segmen",alt.Chart(share).mark_bar().encode(
        x=alt.X("Pangsa:Q",axis=alt.Axis(format="%"),title="Persentase nilai belanja",stack="zero"),y="Segmen:N",color="Kategori:N",tooltip=["Segmen","Kategori",alt.Tooltip("Pangsa:Q",format=".1%")]))
    st.subheader("Profil rata-rata per segmen")
    st.dataframe(g.agg(Profil=("ID","size"),Usia=("Age","mean"),Anak=("Children","mean"),Pendapatan=("Income","mean"),Belanja=("Total_Spend","mean"),Transaksi=("Total_Purchases","mean")).round(1),use_container_width=True)
with promos:
    c = g[CMP].mean().rename(columns=dict(zip(CMP,["K1","K2","K3","K4","K5","Terakhir"]))).reset_index().melt("Segmen",var_name="Kampanye",value_name="Respons")
    grouped(c,"Kampanye","Respons","Penerimaan enam kampanye","Profil yang menerima penawaran",True)
    channels = g[list(CHANNEL)].mean().rename(columns=CHANNEL).reset_index().melt("Segmen",var_name="Kanal",value_name="Transaksi")
    grouped(channels,"Kanal","Transaksi","Pembelian melalui web, katalog, dan toko","Rata-rata transaksi per profil")
    scatter("NumWebVisitsMonth","Kunjungan situs dan nilai belanja","Kunjungan web dalam satu bulan")
    box = v.assign(Respons=v.Response.map({1:"Menerima",0:"Tidak menerima"}))
    display_chart("Belanja menurut respons kampanye terakhir",alt.Chart(box).mark_boxplot().encode(x="Respons:N",y=alt.Y("Total_Spend:Q",title="Belanja dua tahun"),color="Respons:N"))
with action:
    st.subheader("Temuan pada profil terpilih")
    r = v.Income.corr(v.Total_Spend) if v.Income.nunique()>1 and v.Total_Spend.nunique()>1 else None
    st.markdown(f"**Pendapatan dan belanja.** Korelasi Pearson sebesar **{fmt(r,2)}**. Usia dan komposisi rumah tangga dapat memengaruhi kedua ukuran." if r is not None else "**Pendapatan dan belanja.** Variasi data pada filter ini belum cukup untuk menghitung korelasi.")
    totals = v[list(PRODUCT)].sum()
    if totals.sum():
        st.markdown(f"**Bauran produk.** {PRODUCT[totals.idxmax()]} menyumbang **{fmt(100*totals.max()/totals.sum(),1)}%** nilai belanja pada filter ini. Harga per unit dan margin diperlukan untuk menilai kontribusi laba.")
    rates = g.Response.mean()
    st.markdown(f"**Respons kampanye.** Segmen {', '.join(rates[rates.eq(rates.max())].index)} mencapai **{fmt(100*rates.max(),1)}%** penerimaan pada filter ini. Loyalitas awal dan pemilihan penerima kampanye dapat memengaruhi hasil. Data belanja dua tahun tidak menunjukkan urutan promosi dan transaksi.")
    lead = v[list(CHANNEL)].mean().idxmax()
    st.markdown(f"**Pemilihan kanal.** {CHANNEL[lead]} mencatat rata-rata **{fmt(v[lead].mean(),1)} transaksi per profil**. Pelanggan dapat memakai beberapa kanal dan nilai belanja per kanal tidak tersedia.")
    st.subheader("Tiga strategi untuk diuji")
    st.markdown("1. **Kampanye tertarget.** Acak profil dalam tiap segmen ke kelompok penawaran dan kontrol. Ukur selisih respons dan biaya per respons setelah empat minggu.\n2. **Bundel produk.** Uji dua kategori dengan kontribusi belanja terbesar pada segmen sasaran. Targetkan kenaikan belanja per profil 10% terhadap kontrol dalam satu kuartal.\n3. **Reaktivasi.** Pilih profil dengan pembelian terakhir lebih dari 60 hari. Dalam satu kuartal, targetkan penurunan proporsi profil yang masih melewati ambang tersebut sebesar 5 poin persentase relatif terhadap perubahan kelompok kontrol.")
with notes:
    st.subheader("Dasar perhitungan")
    st.write(method)
    st.write("Rmd menggunakan K-Means pada pendapatan, belanja, jumlah transaksi, recency, dan jumlah anak yang dibakukan. Silhouette membandingkan k dari 2 sampai 8. Filter diterapkan setelah segmentasi.")
    st.write("Total belanja menjumlahkan enam kategori produk. Transaksi menjumlahkan web, katalog, dan toko. Respons adalah proporsi profil dengan Response = 1. Usia menggunakan tahun referensi 2014.")
    st.caption(f"Seluruh data memuat {fmt(len(d))} profil dan {fmt(d.ID.nunique())} ID berbeda. KPI dihitung per baris profil sesuai Rmd.")
    if scores:
        st.dataframe(pd.Series(scores,name="Silhouette").rename_axis("k"))
    st.subheader("Pemeriksaan berkas masukan sebelum filter")
    st.dataframe(log,hide_index=True,use_container_width=True)
    st.caption("Berkas bawaan adalah keluaran bersih Rmd. Pemeriksaan di sini berlaku pada berkas masukan dashboard.")
    st.download_button("Unduh ringkasan segmen terfilter",g.agg(Profil=("ID","size"),Belanja=("Total_Spend","sum"),Respons=("Response","mean")).to_csv().encode("utf-8-sig"),"ringkasan_segmen.csv","text/csv")