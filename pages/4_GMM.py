import numpy as np, pandas as pd, streamlit as st, plotly.express as px
from sklearn.mixture import GaussianMixture
from utils import get_df, scale, show_results, RANDOM_STATE

st.set_page_config(page_title="GMM", layout="wide")
st.title("Gaussian Mixture Model (GMM)")

df = get_df()
Z, _ = scale(df)

k = st.sidebar.slider("Jumlah komponen", 2, 8, 4)
cov = st.sidebar.selectbox("Tipe kovarians", ["full", "tied", "diag", "spherical"])

@st.cache_data(show_spinner="Menghitung BIC...")
def bic_curve(Z, cov):
    return pd.DataFrame([{"Komponen": n, "BIC": GaussianMixture(n, covariance_type=cov,
            random_state=RANDOM_STATE).fit(Z).bic(Z)} for n in range(2, 9)])

@st.cache_data(show_spinner="Fitting GMM...")
def fit(Z, k, cov):
    g = GaussianMixture(k, covariance_type=cov, n_init=5, random_state=RANDOM_STATE).fit(Z)
    return g.predict(Z), g.predict_proba(Z).max(axis=1)

with st.expander("BIC vs jumlah komponen (lebih rendah lebih baik)"):
    st.plotly_chart(px.line(bic_curve(Z, cov), x="Komponen", y="BIC", markers=True), width="stretch")

labels, conf = fit(Z, k, cov)
st.session_state["labels_gmm"] = labels
st.metric("Rata-rata kepastian keanggotaan (max probabilitas)", f"{conf.mean():.1%}")
show_results(df, Z, labels, f" · cov={cov}")
