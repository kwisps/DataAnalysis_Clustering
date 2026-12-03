import streamlit as st
import pandas as pd
import plotly.express as px
from utils import get_df, CLUS_VARS

st.set_page_config(page_title="Supply Chain Risk Clustering", page_icon="🚢", layout="wide")

st.title("🚢 Segmentasi Risiko Supply Chain Global")
st.markdown(
    "Dashboard **clustering** untuk proyek *Analisis Risiko Supply Chain Global terhadap "
    "Kinerja Logistik 2024–2025* (Group 6, UMN). Setiap anggota kelompok memakai **metode clustering berbeda** "
    "pada 6 variabel numerik yang sama."
)

with st.sidebar:
    st.header("Dataset")
    st.file_uploader("Upload CSV (opsional)", type="csv", key="uploaded_file")
    st.caption("Tanpa upload, aplikasi memakai `data/global_supply_chain_risk_2026.csv`.")

df = get_df()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Jumlah pengiriman", f"{len(df):,}")
if "Disruption_Occurred" in df:
    c2.metric("Disruption", f"{df['Disruption_Occurred'].mean():.1%}")
c3.metric("Rata-rata lead time", f"{df['Lead_Time_Days'].mean():.1f} hari")
c4.metric("Median lead time", f"{df['Lead_Time_Days'].median():.1f} hari")

st.subheader("Pembagian metode per anggota")
st.table(pd.DataFrame({
    "Anggota": ["Michelle Dhena Widjaya", "Nasya Nauli Siregar",
                "Owen Aurelius Budhiman", "Raphael Valerian Wisman"],
    "Metode": ["K-Means", "Hierarchical (Agglomerative)", "DBSCAN", "Gaussian Mixture (GMM)"],
    "Halaman": ["1 KMeans", "2 Hierarchical", "3 DBSCAN", "4 GMM"],
}))
st.info("Halaman **5 Compare & Predict** membandingkan keempat metode dan memprediksi segmen untuk pengiriman baru.")

st.subheader("Variabel yang dipakai (distandarisasi dengan StandardScaler)")
st.write(", ".join(f"`{v}`" for v in CLUS_VARS))
st.subheader("Sampel data")
st.dataframe(df.head(10), width="stretch")
st.plotly_chart(px.histogram(df, x="Lead_Time_Days", nbins=40,
                             title="Distribusi lead time (menceng ke kanan)"), width="stretch")
st.caption("Catatan: dataset bersifat simulasi (synthetic); hasil clustering menggambarkan pola dalam data, "
           "bukan kondisi historis perusahaan tertentu.")
