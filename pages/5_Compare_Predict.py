import numpy as np, pandas as pd, streamlit as st, plotly.express as px
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.mixture import GaussianMixture
from utils import get_df, scale, quality, name_segments, profile, CLUS_VARS, RANDOM_STATE

st.set_page_config(page_title="Compare & Predict", layout="wide")
st.title("Perbandingan Metode & Prediksi Segmen")

df = get_df()
Z, scaler = scale(df)

@st.cache_data(show_spinner="Menjalankan keempat metode (default)...")
def run_all(Z):
    return {
        "K-Means (k=4)": KMeans(4, init="k-means++", n_init=12, random_state=RANDOM_STATE).fit(Z).labels_,
        "Hierarchical Ward (k=4)": AgglomerativeClustering(4, linkage="ward").fit_predict(Z),
        "DBSCAN (eps=1.2, ms=12)": DBSCAN(eps=1.2, min_samples=12).fit_predict(Z),
        "GMM full (k=4)": GaussianMixture(4, n_init=5, random_state=RANDOM_STATE).fit(Z).predict(Z),
    }

res = run_all(Z)
tab = pd.DataFrame({m: quality(Z, l) for m, l in res.items()}).T
st.subheader("Perbandingan kualitas cluster")
st.dataframe(tab, width="stretch")
st.plotly_chart(px.bar(tab.reset_index().rename(columns={"index": "Metode"}),
                       x="Metode", y="Silhouette", text_auto=".3f", title="Silhouette per metode"),
                width="stretch")
st.caption("Pengaturan default; ubah parameter di halaman masing-masing untuk eksplorasi. "
           "Silhouette rendah di semua metode → data tidak membentuk kelompok alami yang tegas; "
           "segmen dipakai sebagai pembagian yang mudah ditafsirkan.")

st.divider()
st.subheader("Prediksi segmen pengiriman baru (K-Means k=4)")
st.caption("Catatan: Lead_Time_Days ikut sebagai fitur clustering, jadi alat ini untuk profiling pengiriman "
           "yang sudah selesai, bukan prediksi sebelum berangkat.")

@st.cache_resource(show_spinner=False)
def km_model(Z):
    return KMeans(4, init="k-means++", n_init=12, random_state=RANDOM_STATE).fit(Z)

km = km_model(Z)
seg_all = name_segments(df, km.labels_)
raw_to_name = dict(zip(km.labels_, seg_all.values))
prof = profile(df, seg_all)

c = st.columns(3)
vals = {}
for i, v in enumerate(CLUS_VARS):
    lo, hi = float(df[v].min()), float(df[v].max())
    vals[v] = c[i % 3].number_input(v, lo, hi, float(df[v].median()))
if st.button("Prediksi segmen", type="primary"):
    x = scaler.transform(pd.DataFrame([vals])[CLUS_VARS])
    s = raw_to_name[int(km.predict(x)[0])]
    st.success(f"Pengiriman ini masuk **segmen {s}**")
    st.dataframe(prof.loc[[s]], width="stretch")
