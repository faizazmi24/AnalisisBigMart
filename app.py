import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from tslearn.clustering import TimeSeriesKMeans
from tslearn.preprocessing import TimeSeriesScalerMeanVariance
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────
# KONFIGURASI HALAMAN
# ─────────────────────────────────────────
st.set_page_config(
    page_title="BigMart Sales — DTW-KMeans Dashboard",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────
# CSS KUSTOM
# ─────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&family=Space+Grotesk:wght@500;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

h1, h2, h3 {
    font-family: 'Space Grotesk', sans-serif;
}

.main-header {
    background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
    padding: 2rem 2.5rem;
    border-radius: 16px;
    margin-bottom: 2rem;
    color: white;
}

.main-header h1 {
    font-size: 2rem;
    font-weight: 700;
    margin: 0 0 0.3rem 0;
    color: #e94560;
}

.main-header p {
    margin: 0;
    color: #a8b2d8;
    font-size: 0.95rem;
}

.metric-card {
    background: #0f3460;
    border-radius: 12px;
    padding: 1.2rem 1.5rem;
    color: white;
    border-left: 4px solid #e94560;
}

.metric-card .label {
    font-size: 0.78rem;
    color: #a8b2d8;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin-bottom: 0.3rem;
}

.metric-card .value {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.9rem;
    font-weight: 700;
    color: #e94560;
}

.metric-card .sub {
    font-size: 0.78rem;
    color: #a8b2d8;
    margin-top: 0.2rem;
}

.section-header {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.1rem;
    font-weight: 700;
    color: #1a1a2e;
    border-left: 4px solid #e94560;
    padding-left: 0.75rem;
    margin: 1.5rem 0 1rem 0;
}

.cluster-badge {
    display: inline-block;
    padding: 0.25rem 0.75rem;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
    margin-right: 0.4rem;
}

.stAlert {
    border-radius: 10px;
}

div[data-testid="stSidebar"] {
    background: #1a1a2e;
}

div[data-testid="stSidebar"] * {
    color: #e2e8f0 !important;
}

div[data-testid="stSidebar"] .stSelectbox label,
div[data-testid="stSidebar"] .stSlider label {
    color: #a8b2d8 !important;
    font-size: 0.85rem;
}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────
# LOAD & CACHE DATA
# ─────────────────────────────────────────
@st.cache_data(show_spinner=False)
def load_data():
    url = "https://raw.githubusercontent.com/dsrscientist/dataset1/master/BigMart_Train.csv"
    try:
        df = pd.read_csv(url)
    except Exception:
        st.error("Gagal mengunduh dataset. Periksa koneksi internet.")
        st.stop()
    return df

@st.cache_data(show_spinner=False)
def preprocess(df):
    dc = df.copy()
    dc["Item_Weight"] = dc.groupby("Item_Type")["Item_Weight"].transform(
        lambda x: x.fillna(x.median())
    )
    outlet_mode = dc.groupby("Outlet_Type")["Outlet_Size"].agg(
        lambda x: x.mode()[0] if not x.mode().empty else "Medium"
    )
    dc["Outlet_Size"] = dc.apply(
        lambda r: outlet_mode[r["Outlet_Type"]] if pd.isnull(r["Outlet_Size"]) else r["Outlet_Size"],
        axis=1
    )
    fat_map = {"low fat": "Low Fat", "LF": "Low Fat", "reg": "Regular"}
    dc["Item_Fat_Content"] = dc["Item_Fat_Content"].replace(fat_map)
    dc["Outlet_Age"] = 2013 - dc["Outlet_Establishment_Year"]
    return dc

@st.cache_data(show_spinner=False)
def build_timeseries(df_clean):
    le = LabelEncoder()
    df_clean = df_clean.copy()
    df_clean["Outlet_Code"] = le.fit_transform(df_clean["Outlet_Identifier"])
    pivot = df_clean.pivot_table(
        index="Item_Identifier",
        columns="Outlet_Code",
        values="Item_Outlet_Sales",
        aggfunc="mean"
    ).fillna(0)
    return pivot

@st.cache_data(show_spinner=False)
def run_clustering(pivot_vals, k):
    X = pivot_vals.reshape(pivot_vals.shape[0], pivot_vals.shape[1], 1)
    scaler = TimeSeriesScalerMeanVariance()
    X_scaled = scaler.fit_transform(X)
    model = TimeSeriesKMeans(
        n_clusters=k, metric="dtw", max_iter=10, random_state=42, n_jobs=-1
    )
    labels = model.fit_predict(X_scaled)
    return labels, model, X_scaled

@st.cache_data(show_spinner=False)
def compute_scores(pivot_vals, k_range):
    X = pivot_vals.reshape(pivot_vals.shape[0], pivot_vals.shape[1], 1)
    scaler = TimeSeriesScalerMeanVariance()
    X_scaled = scaler.fit_transform(X)
    inertia_list, sil_list = [], []
    for k in k_range:
        m = TimeSeriesKMeans(n_clusters=k, metric="dtw", max_iter=5, random_state=42, n_jobs=-1)
        lbl = m.fit_predict(X_scaled)
        inertia_list.append(m.inertia_)
        X2d = X_scaled.reshape(X_scaled.shape[0], X_scaled.shape[1])
        sil_list.append(silhouette_score(X2d, lbl, metric="euclidean"))
    return inertia_list, sil_list

# ─────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Pengaturan")
    st.markdown("---")
    k_val = st.slider("Jumlah Cluster (k)", min_value=2, max_value=7, value=3, step=1)
    st.markdown("---")
    st.markdown("### 📖 Tentang Dashboard")
    st.markdown("""
Dataset **BigMart Sales Data** dari Kaggle.

Metode: **DTW-KMeans** — mengelompokkan produk berdasarkan pola penjualan lintas outlet.

[🔗 Lihat Dataset](https://www.kaggle.com/datasets/brijbhushannanda1979/bigmart-sales-data)
""")

# ─────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <h1>🛒 BigMart Sales — Analisis Clustering Produk</h1>
    <p>Pengelompokan produk berdasarkan pola penjualan menggunakan metode DTW-KMeans &nbsp;|&nbsp; Dataset: BigMart Sales Data (Kaggle)</p>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────
# LOAD DATA
# ─────────────────────────────────────────
with st.spinner("Memuat dan memproses data..."):
    df_raw       = load_data()
    df_clean     = preprocess(df_raw)
    pivot        = build_timeseries(df_clean)
    pivot_vals   = pivot.values
    labels, model, X_scaled = run_clustering(pivot_vals, k_val)

pivot_result = pivot.copy()
pivot_result["Cluster"] = labels
pivot_result["Rata_Penjualan"] = pivot.mean(axis=1)

item_type_map = df_clean[["Item_Identifier","Item_Type"]].drop_duplicates("Item_Identifier").set_index("Item_Identifier")
pivot_result = pivot_result.join(item_type_map, how="left")

COLORS = ["#e94560","#0f3460","#533483","#e8a838","#2ec4b6","#ff6b6b","#ffd166"]

# ─────────────────────────────────────────
# TAB NAVIGASI
# ─────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Ringkasan",
    "🔍 Eksplorasi Data",
    "📈 Penentuan Cluster Optimal",
    "🎯 Hasil Clustering",
    "📋 Tabel Data"
])

# ══════════════════════════════════════════
# TAB 1 — RINGKASAN
# ══════════════════════════════════════════
with tab1:
    col1, col2, col3, col4 = st.columns(4)
    metrics = [
        ("Total Produk", f"{df_raw['Item_Identifier'].nunique():,}", "item unik"),
        ("Total Outlet", f"{df_raw['Outlet_Identifier'].nunique():,}", "toko"),
        ("Total Transaksi", f"{len(df_raw):,}", "baris data"),
        ("Jumlah Cluster", f"{k_val}", f"k = {k_val}"),
    ]
    for col, (label, value, sub) in zip([col1, col2, col3, col4], metrics):
        with col:
            st.markdown(f"""
            <div class="metric-card">
                <div class="label">{label}</div>
                <div class="value">{value}</div>
                <div class="sub">{sub}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown('<div class="section-header">Distribusi Produk per Cluster</div>', unsafe_allow_html=True)
        dist = pivot_result["Cluster"].value_counts().sort_index().reset_index()
        dist.columns = ["Cluster", "Jumlah Produk"]
        dist["Cluster"] = dist["Cluster"].apply(lambda x: f"Cluster {x}")
        fig_pie = px.pie(
            dist, names="Cluster", values="Jumlah Produk",
            color_discrete_sequence=COLORS,
            hole=0.45
        )
        fig_pie.update_traces(textposition="outside", textinfo="percent+label")
        fig_pie.update_layout(
            showlegend=False, margin=dict(t=20, b=20, l=20, r=20),
            height=300, font=dict(family="Inter")
        )
        st.plotly_chart(fig_pie, use_container_width=True)

    with col_b:
        st.markdown('<div class="section-header">Rata-rata Penjualan per Cluster</div>', unsafe_allow_html=True)
        avg_cluster = pivot_result.groupby("Cluster")["Rata_Penjualan"].mean().reset_index()
        avg_cluster["Cluster"] = avg_cluster["Cluster"].apply(lambda x: f"Cluster {x}")
        fig_bar = px.bar(
            avg_cluster, x="Cluster", y="Rata_Penjualan",
            color="Cluster", color_discrete_sequence=COLORS,
            labels={"Rata_Penjualan": "Rata-rata Penjualan", "Cluster": ""},
            text_auto=".0f"
        )
        fig_bar.update_traces(textposition="outside")
        fig_bar.update_layout(
            showlegend=False, margin=dict(t=20, b=20),
            height=300, font=dict(family="Inter"),
            yaxis_title="Rata-rata Penjualan"
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    st.markdown('<div class="section-header">Statistik Ringkasan per Cluster</div>', unsafe_allow_html=True)
    summary = pivot_result.groupby("Cluster")["Rata_Penjualan"].agg(
        Jumlah_Produk="count",
        Rata2_Penjualan="mean",
        Median="median",
        Std="std",
        Min="min",
        Max="max"
    ).round(2).reset_index()
    summary["Cluster"] = summary["Cluster"].apply(lambda x: f"Cluster {x}")
    summary.columns = ["Cluster","Jumlah Produk","Rata-rata","Median","Std Dev","Min","Max"]
    st.dataframe(summary, use_container_width=True, hide_index=True)

# ══════════════════════════════════════════
# TAB 2 — EKSPLORASI DATA
# ══════════════════════════════════════════
with tab2:
    col1, col2 = st.columns(2)

    with col1:
        st.markdown('<div class="section-header">Distribusi Penjualan (Item_Outlet_Sales)</div>', unsafe_allow_html=True)
        fig_hist = px.histogram(
            df_raw, x="Item_Outlet_Sales", nbins=60,
            color_discrete_sequence=["#e94560"],
            labels={"Item_Outlet_Sales": "Penjualan"}
        )
        fig_hist.update_layout(height=300, margin=dict(t=10,b=10), font=dict(family="Inter"))
        st.plotly_chart(fig_hist, use_container_width=True)

    with col2:
        st.markdown('<div class="section-header">Jumlah Produk per Tipe Item</div>', unsafe_allow_html=True)
        item_count = df_raw["Item_Type"].value_counts().reset_index()
        item_count.columns = ["Item_Type","Jumlah"]
        fig_bar2 = px.bar(
            item_count, x="Jumlah", y="Item_Type", orientation="h",
            color="Jumlah", color_continuous_scale="Blues",
            labels={"Item_Type":"","Jumlah":"Jumlah Produk"}
        )
        fig_bar2.update_layout(height=350, margin=dict(t=10,b=10),
                               font=dict(family="Inter"), coloraxis_showscale=False)
        st.plotly_chart(fig_bar2, use_container_width=True)

    col3, col4 = st.columns(2)

    with col3:
        st.markdown('<div class="section-header">Rata-rata Penjualan per Tipe Outlet</div>', unsafe_allow_html=True)
        avg_outlet = df_raw.groupby("Outlet_Type")["Item_Outlet_Sales"].mean().reset_index()
        avg_outlet.columns = ["Outlet_Type","Rata_Penjualan"]
        fig_outlet = px.bar(
            avg_outlet.sort_values("Rata_Penjualan", ascending=True),
            x="Rata_Penjualan", y="Outlet_Type", orientation="h",
            color="Rata_Penjualan", color_continuous_scale="Oranges",
            labels={"Outlet_Type":"","Rata_Penjualan":"Rata-rata Penjualan"}
        )
        fig_outlet.update_layout(height=280, margin=dict(t=10,b=10),
                                 font=dict(family="Inter"), coloraxis_showscale=False)
        st.plotly_chart(fig_outlet, use_container_width=True)

    with col4:
        st.markdown('<div class="section-header">Penjualan per Item_Fat_Content</div>', unsafe_allow_html=True)
        fig_box = px.box(
            df_raw, x="Item_Fat_Content", y="Item_Outlet_Sales",
            color="Item_Fat_Content",
            color_discrete_sequence=["#e94560","#0f3460"],
            labels={"Item_Fat_Content":"Kadar Lemak","Item_Outlet_Sales":"Penjualan"}
        )
        fig_box.update_layout(height=280, margin=dict(t=10,b=10),
                              font=dict(family="Inter"), showlegend=False)
        st.plotly_chart(fig_box, use_container_width=True)

    st.markdown('<div class="section-header">Korelasi Fitur Numerik</div>', unsafe_allow_html=True)
    num_cols = ["Item_Weight","Item_Visibility","Item_MRP","Item_Outlet_Sales"]
    corr = df_clean[num_cols].corr()
    fig_corr = px.imshow(
        corr, text_auto=".2f", color_continuous_scale="RdBu_r",
        zmin=-1, zmax=1,
        labels=dict(color="Korelasi")
    )
    fig_corr.update_layout(height=350, margin=dict(t=10,b=10), font=dict(family="Inter"))
    st.plotly_chart(fig_corr, use_container_width=True)

# ══════════════════════════════════════════
# TAB 3 — PENENTUAN CLUSTER OPTIMAL
# ══════════════════════════════════════════
with tab3:
    st.info("Proses ini menghitung Elbow Method dan Silhouette Score untuk k = 2 hingga 7. Harap tunggu sebentar.")

    with st.spinner("Menghitung skor untuk setiap k..."):
        k_range = list(range(2, 8))
        inertia_list, sil_list = compute_scores(pivot_vals, k_range)

    best_k = k_range[sil_list.index(max(sil_list))]
    st.success(f"Jumlah cluster optimal berdasarkan Silhouette Score tertinggi: **k = {best_k}**")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown('<div class="section-header">Elbow Method — Inertia</div>', unsafe_allow_html=True)
        fig_elbow = go.Figure()
        fig_elbow.add_trace(go.Scatter(
            x=k_range, y=inertia_list,
            mode="lines+markers",
            line=dict(color="#e94560", width=2.5),
            marker=dict(size=8, color="#e94560"),
            name="Inertia"
        ))
        fig_elbow.update_layout(
            xaxis_title="Jumlah Cluster (k)",
            yaxis_title="Inertia",
            height=320,
            font=dict(family="Inter"),
            margin=dict(t=10,b=10),
            xaxis=dict(tickvals=k_range)
        )
        st.plotly_chart(fig_elbow, use_container_width=True)

    with col2:
        st.markdown('<div class="section-header">Silhouette Score</div>', unsafe_allow_html=True)
        fig_sil = go.Figure()
        fig_sil.add_trace(go.Scatter(
            x=k_range, y=sil_list,
            mode="lines+markers",
            line=dict(color="#0f3460", width=2.5),
            marker=dict(size=8, color="#0f3460"),
            name="Silhouette"
        ))
        fig_sil.add_vline(x=best_k, line_dash="dash", line_color="#e94560",
                          annotation_text=f"k optimal = {best_k}")
        fig_sil.update_layout(
            xaxis_title="Jumlah Cluster (k)",
            yaxis_title="Silhouette Score",
            height=320,
            font=dict(family="Inter"),
            margin=dict(t=10,b=10),
            xaxis=dict(tickvals=k_range)
        )
        st.plotly_chart(fig_sil, use_container_width=True)

    score_df = pd.DataFrame({
        "k": k_range,
        "Inertia": [round(v,2) for v in inertia_list],
        "Silhouette Score": [round(v,4) for v in sil_list]
    })
    st.dataframe(score_df, use_container_width=True, hide_index=True)

# ══════════════════════════════════════════
# TAB 4 — HASIL CLUSTERING
# ══════════════════════════════════════════
with tab4:
    st.markdown('<div class="section-header">Pola Penjualan Tiap Cluster (Centroid + Anggota)</div>', unsafe_allow_html=True)

    n_cols_grid = min(k_val, 3)
    n_rows_grid = (k_val + n_cols_grid - 1) // n_cols_grid
    cols_grid = st.columns(n_cols_grid)

    for k in range(k_val):
        col_idx = k % n_cols_grid
        centroid = model.cluster_centers_[k].flatten()
        member_idx = np.where(labels == k)[0]
        n_members = len(member_idx)

        with cols_grid[col_idx]:
            fig, ax = plt.subplots(figsize=(5, 3))
            fig.patch.set_facecolor("#f8f9fa")
            ax.set_facecolor("#f8f9fa")
            for idx in member_idx[:25]:
                ax.plot(X_scaled[idx].flatten(), color=COLORS[k % len(COLORS)],
                        alpha=0.15, linewidth=1)
            ax.plot(centroid, color="black", linewidth=2.5, linestyle="--", label="Centroid")
            ax.set_title(f"Cluster {k} — {n_members} produk", fontsize=10, fontweight="bold")
            ax.set_xlabel("Outlet", fontsize=8)
            ax.set_ylabel("Penjualan (norm.)", fontsize=8)
            ax.legend(fontsize=7)
            ax.tick_params(labelsize=7)
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

    st.markdown('<div class="section-header">Heatmap Tipe Produk per Cluster</div>', unsafe_allow_html=True)
    cross_tab = pd.crosstab(pivot_result["Item_Type"], pivot_result["Cluster"])
    cross_tab.columns = [f"Cluster {c}" for c in cross_tab.columns]
    fig_heat = px.imshow(
        cross_tab,
        text_auto=True,
        color_continuous_scale="YlOrRd",
        labels=dict(color="Jumlah Produk"),
        aspect="auto"
    )
    fig_heat.update_layout(height=420, margin=dict(t=10,b=10), font=dict(family="Inter"))
    st.plotly_chart(fig_heat, use_container_width=True)

    st.markdown('<div class="section-header">Boxplot Penjualan per Cluster</div>', unsafe_allow_html=True)
    box_data = pivot_result[["Cluster","Rata_Penjualan"]].copy()
    box_data["Cluster"] = box_data["Cluster"].apply(lambda x: f"Cluster {x}")
    fig_box2 = px.box(
        box_data, x="Cluster", y="Rata_Penjualan",
        color="Cluster", color_discrete_sequence=COLORS,
        labels={"Rata_Penjualan":"Rata-rata Penjualan","Cluster":""}
    )
    fig_box2.update_layout(height=350, margin=dict(t=10,b=10),
                           font=dict(family="Inter"), showlegend=False)
    st.plotly_chart(fig_box2, use_container_width=True)

    st.markdown('<div class="section-header">Scatter: MRP vs Penjualan (per Cluster)</div>', unsafe_allow_html=True)
    scatter_df = df_clean[["Item_Identifier","Item_MRP","Item_Outlet_Sales","Item_Type"]].copy()
    scatter_df = scatter_df.merge(
        pivot_result[["Cluster"]].reset_index().rename(columns={"Item_Identifier":"Item_Identifier"}),
        on="Item_Identifier", how="left"
    )
    scatter_df["Cluster"] = scatter_df["Cluster"].apply(
        lambda x: f"Cluster {int(x)}" if pd.notnull(x) else "N/A"
    )
    fig_sc = px.scatter(
        scatter_df.dropna(subset=["Cluster"]),
        x="Item_MRP", y="Item_Outlet_Sales",
        color="Cluster", color_discrete_sequence=COLORS,
        opacity=0.5, size_max=6,
        labels={"Item_MRP":"Harga MRP","Item_Outlet_Sales":"Penjualan"},
        hover_data=["Item_Type"]
    )
    fig_sc.update_layout(height=380, margin=dict(t=10,b=10), font=dict(family="Inter"))
    st.plotly_chart(fig_sc, use_container_width=True)

# ══════════════════════════════════════════
# TAB 5 — TABEL DATA
# ══════════════════════════════════════════
with tab5:
    st.markdown('<div class="section-header">Filter & Eksplorasi Data Produk</div>', unsafe_allow_html=True)

    col_f1, col_f2 = st.columns(2)
    with col_f1:
        cluster_filter = st.multiselect(
            "Filter Cluster",
            options=sorted(pivot_result["Cluster"].unique()),
            default=sorted(pivot_result["Cluster"].unique()),
            format_func=lambda x: f"Cluster {x}"
        )
    with col_f2:
        item_type_filter = st.multiselect(
            "Filter Tipe Produk",
            options=sorted(pivot_result["Item_Type"].dropna().unique()),
            default=sorted(pivot_result["Item_Type"].dropna().unique())
        )

    filtered = pivot_result[
        (pivot_result["Cluster"].isin(cluster_filter)) &
        (pivot_result["Item_Type"].isin(item_type_filter))
    ][["Cluster","Item_Type","Rata_Penjualan"]].reset_index()
    filtered.columns = ["ID Produk","Cluster","Tipe Produk","Rata-rata Penjualan"]
    filtered["Cluster"] = filtered["Cluster"].apply(lambda x: f"Cluster {x}")
    filtered["Rata-rata Penjualan"] = filtered["Rata-rata Penjualan"].round(2)

    st.markdown(f"**{len(filtered):,} produk ditemukan**")
    st.dataframe(filtered, use_container_width=True, hide_index=True, height=420)

    csv = filtered.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="⬇️ Download Tabel sebagai CSV",
        data=csv,
        file_name="bigmart_cluster_result.csv",
        mime="text/csv"
    )

# ─────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<p style='text-align:center; color:#999; font-size:0.8rem;'>"
    "BigMart Sales DTW-KMeans Dashboard &nbsp;|&nbsp; Dataset: Kaggle &nbsp;|&nbsp; Metode: Dynamic Time Warping + K-Means"
    "</p>",
    unsafe_allow_html=True
)
