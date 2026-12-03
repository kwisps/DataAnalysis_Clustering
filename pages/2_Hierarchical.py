import numpy as np, streamlit as st, plotly.figure_factory as ff
from sklearn.cluster import AgglomerativeClustering
from scipy.cluster.hierarchy import linkage
from utils import get_df, scale, show_results, RANDOM_STATE

st.set_page_config(page_title="Hierarchical", layout="wide")
st.title("Hierarchical (Agglomerative) Clustering")

df = get_df()
Z, _ = scale(df)

k = st.sidebar.slider("Jumlah cluster", 2, 8, 4)
link = st.sidebar.selectbox("Linkage", ["ward", "complete", "average"], index=0)

@st.cache_data(show_spinner="Fitting Agglomerative...")
def fit(Z, k, link):
    return AgglomerativeClustering(n_clusters=k, linkage=link).fit_predict(Z)

@st.cache_data(show_spinner=False)
def dendro_data(Z, link, n=150):
    idx = np.random.RandomState(RANDOM_STATE).choice(len(Z), n, replace=False)
    return Z[idx]

with st.expander("Dendrogram (sampel 150 pengiriman)"):
    fig = ff.create_dendrogram(dendro_data(Z, link), linkagefun=lambda x: linkage(x, link))
    fig.update_layout(height=400, xaxis_showticklabels=False)
    st.plotly_chart(fig, width="stretch")

labels = fit(Z, k, link)
st.session_state["labels_hier"] = labels
show_results(df, Z, labels, f" · {link}")
