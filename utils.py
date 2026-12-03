"""Shared helpers: data loading, preprocessing, profiling, metrics."""
import os
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score

# Same 6 numeric variables as the notebook / report (Bab IV.E)
CLUS_VARS = [
    "Distance_km", "Weight_MT", "Fuel_Price_Index",
    "Geopolitical_Risk_Score", "Carrier_Reliability_Score", "Lead_Time_Days",
]
DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "global_supply_chain_risk_2026.csv")
RANDOM_STATE = 42


# ---------------------------------------------------------------- data
@st.cache_data(show_spinner=False)
def _read_csv(path_or_buffer):
    df = pd.read_csv(path_or_buffer)
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    return df


def get_df():
    """Return the dataset: uploaded file (session) or data/ folder. Stops page if none."""
    up = st.session_state.get("uploaded_file")
    if up is not None:
        up.seek(0)
        df = _read_csv(up)
    elif os.path.exists(DATA_PATH):
        df = _read_csv(DATA_PATH)
    else:
        st.warning("Dataset belum ada. Upload CSV di halaman **Home** "
                   "atau taruh file di `data/global_supply_chain_risk_2026.csv`.")
        st.stop()
    missing = [c for c in CLUS_VARS if c not in df.columns]
    if missing:
        st.error(f"Kolom tidak ditemukan: {missing}")
        st.stop()
    return df


@st.cache_data(show_spinner=False)
def scale(df: pd.DataFrame):
    """StandardScaler on the 6 clustering variables (as in the report)."""
    scaler = StandardScaler().fit(df[CLUS_VARS])
    return scaler.transform(df[CLUS_VARS]), scaler


@st.cache_data(show_spinner=False)
def pca_2d(Z):
    p = PCA(n_components=2, random_state=RANDOM_STATE).fit(Z)
    return p.transform(Z), p.explained_variance_ratio_


# ------------------------------------------------------------- profiling
def name_segments(df, labels):
    """Rank clusters by disruption rate (S1 = highest). Noise (-1) -> 'Noise'."""
    s = pd.Series(labels, index=df.index)
    valid = s[s != -1]
    if "Disruption_Occurred" in df.columns:
        order = df.loc[valid.index].groupby(valid)["Disruption_Occurred"].mean() \
                  .sort_values(ascending=False).index
    else:
        order = sorted(valid.unique())
    mapping = {old: f"S{i + 1}" for i, old in enumerate(order)}
    mapping[-1] = "Noise"
    return s.map(mapping)


def profile(df, seg):
    """Cluster profile table like Tabel 5.1 in the report."""
    d = df.assign(Segmen=seg.values)
    g = d.groupby("Segmen")
    out = pd.DataFrame({
        "Jumlah": g.size(),
        "Persen": g.size() / len(d) * 100,
        "Jarak_km": g["Distance_km"].mean(),
        "Berat_MT": g["Weight_MT"].mean(),
        "Fuel_Index": g["Fuel_Price_Index"].mean(),
        "Geopolitik": g["Geopolitical_Risk_Score"].mean(),
        "Carrier": g["Carrier_Reliability_Score"].mean(),
        "Lead_Mean": g["Lead_Time_Days"].mean(),
        "Lead_Median": g["Lead_Time_Days"].median(),
    })
    if "Disruption_Occurred" in d:
        out["Disruption_%"] = g["Disruption_Occurred"].mean() * 100
    if "Weather_Condition" in d:
        out["Storm_Hurricane_%"] = d.assign(x=d["Weather_Condition"].isin(["Storm", "Hurricane"])) \
                                    .groupby("Segmen")["x"].mean() * 100
    if "Transport_Mode" in d:
        out["Sea_%"] = d.assign(x=d["Transport_Mode"].eq("Sea")).groupby("Segmen")["x"].mean() * 100
    return out.sort_index().round(2)


def quality(Z, labels):
    """Silhouette / Davies-Bouldin / Calinski-Harabasz (noise excluded)."""
    mask = np.asarray(labels) != -1
    n_cl = len(set(np.asarray(labels)[mask]))
    if n_cl < 2:
        return {"Jumlah cluster": n_cl, "Silhouette": np.nan,
                "Davies-Bouldin": np.nan, "Calinski-Harabasz": np.nan,
                "Noise (%)": round((~mask).mean() * 100, 2)}
    zm, lm = Z[mask], np.asarray(labels)[mask]
    return {
        "Jumlah cluster": n_cl,
        "Silhouette": round(silhouette_score(zm, lm), 3),
        "Davies-Bouldin": round(davies_bouldin_score(zm, lm), 3),
        "Calinski-Harabasz": round(calinski_harabasz_score(zm, lm), 1),
        "Noise (%)": round((~mask).mean() * 100, 2),
    }


# ---------------------------------------------------------------- UI
def show_results(df, Z, labels, title_suffix=""):
    """Common result block: metrics, profile table, PCA scatter, bar charts."""
    import plotly.express as px
    seg = name_segments(df, labels)
    q = quality(Z, labels)
    cols = st.columns(len(q))
    for c, (k, v) in zip(cols, q.items()):
        c.metric(k, v)
    st.caption("Silhouette makin tinggi makin baik · Davies-Bouldin makin rendah makin baik · "
               "Calinski-Harabasz makin tinggi makin baik.")

    prof = profile(df, seg)
    st.subheader("Profil segmen")
    st.dataframe(prof, width="stretch")
    st.download_button("Download profil segmen (CSV)", prof.to_csv().encode(),
                       "profil_segmen.csv", "text/csv")

    P, ev = pca_2d(Z)
    plot_df = pd.DataFrame({"PC1": P[:, 0], "PC2": P[:, 1], "Segmen": seg.values,
                            "Lead_Time_Days": df["Lead_Time_Days"].values,
                            "Distance_km": df["Distance_km"].values})
    order = sorted(plot_df["Segmen"].unique(), key=lambda s: (s == "Noise", s))
    st.subheader("Visualisasi cluster (PCA 2D)")
    fig = px.scatter(plot_df, x="PC1", y="PC2", color="Segmen", opacity=.6,
                     category_orders={"Segmen": order},
                     hover_data=["Lead_Time_Days", "Distance_km"],
                     title=f"Cluster pada ruang PCA (variansi dijelaskan {ev.sum():.0%}){title_suffix}")
    st.plotly_chart(fig, width="stretch")

    c1, c2 = st.columns(2)
    if "Disruption_%" in prof:
        c1.plotly_chart(px.bar(prof.reset_index(), x="Segmen", y="Disruption_%", text_auto=".1f",
                               title="Proporsi disruption per segmen (%)"), width="stretch")
    c2.plotly_chart(px.bar(prof.reset_index(), x="Segmen", y="Lead_Mean", text_auto=".1f",
                           title="Rata-rata lead time per segmen (hari)"), width="stretch")

    st.subheader("Data + label segmen")
    out = df.assign(Segmen=seg.values)
    st.dataframe(out.head(200), width="stretch")
    st.download_button("Download data berlabel (CSV)", out.to_csv(index=False).encode(),
                       "data_segmen.csv", "text/csv")
    return seg
