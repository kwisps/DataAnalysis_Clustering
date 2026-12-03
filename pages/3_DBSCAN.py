import numpy as np, streamlit as st, plotly.express as px, pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.neighbors import NearestNeighbors
from utils import get_df, scale, show_results

st.set_page_config(page_title="DBSCAN", layout="wide")
st.title("DBSCAN (density-based)")

df = get_df()
Z, _ = scale(df)

eps = st.sidebar.slider("eps", 0.3, 3.0, 1.2, 0.1)
min_samples = st.sidebar.slider("min_samples", 3, 50, 12)

with st.expander("K-distance plot (bantu memilih eps)"):
    d, _ = NearestNeighbors(n_neighbors=min_samples).fit(Z).kneighbors(Z)
    kd = np.sort(d[:, -1])
    st.plotly_chart(px.line(pd.DataFrame({"Urutan titik": range(len(kd)), "Jarak ke tetangga ke-k": kd}),
                            x="Urutan titik", y="Jarak ke tetangga ke-k"), width="stretch")
    st.caption("Pilih eps di sekitar 'tekukan' kurva.")

@st.cache_data(show_spinner="Fitting DBSCAN...")
def fit(Z, eps, ms):
    return DBSCAN(eps=eps, min_samples=ms).fit_predict(Z)

labels = fit(Z, eps, min_samples)
st.session_state["labels_dbscan"] = labels
if len(set(labels) - {-1}) < 1:
    st.warning("Tidak ada cluster terbentuk — perbesar eps atau kecilkan min_samples.")
    st.stop()
show_results(df, Z, labels, f" · eps={eps}, min_samples={min_samples}")
