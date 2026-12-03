import streamlit as st, pandas as pd, plotly.express as px
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from utils import get_df, scale, show_results, RANDOM_STATE

st.set_page_config(page_title="K-Means", layout="wide")
st.title("K-Means Clustering")

df = get_df()
Z, _ = scale(df)

@st.cache_data(show_spinner="Menghitung elbow & silhouette...")
def k_eval(Z):
    rows = []
    for k in range(2, 9):
        km = KMeans(n_clusters=k, init="k-means++", n_init=12, random_state=RANDOM_STATE).fit(Z)
        rows.append({"k": k, "Inertia": km.inertia_, "Silhouette": silhouette_score(Z, km.labels_)})
    return pd.DataFrame(rows)

@st.cache_data(show_spinner="Fitting K-Means...")
def fit(Z, k):
    km = KMeans(n_clusters=k, init="k-means++", n_init=12, random_state=RANDOM_STATE).fit(Z)
    return km.labels_

with st.expander("Pemilihan k (elbow & silhouette)", expanded=False):
    ev = k_eval(Z)
    a, b = st.columns(2)
    a.plotly_chart(px.line(ev, x="k", y="Inertia", markers=True, title="Elbow (inertia)"), width="stretch")
    b.plotly_chart(px.line(ev, x="k", y="Silhouette", markers=True, title="Silhouette"), width="stretch")
    st.caption("Silhouette hampir datar (≈0,14–0,15) untuk k=2–8, sehingga k=4 dipilih karena mudah ditafsirkan.")

k = st.sidebar.slider("Jumlah cluster (k)", 2, 8, 4)
labels = fit(Z, k)
st.session_state["labels_kmeans"] = labels
show_results(df, Z, labels)
