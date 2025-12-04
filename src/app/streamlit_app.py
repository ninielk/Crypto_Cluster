"""
Application Streamlit pour l'analyse de clustering des cryptomonnaies
"""

import streamlit as st
import pandas as pd
import numpy as np
import sys
from pathlib import Path

# Ajouter le répertoire parent au path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from src.etl.load_data import CryptoDataLoader
from src.etl.transform import CryptoTransformer
from src.features.crypto_stats import CryptoStatistics
from src.models.clustering import CryptoClustering

# Configuration
st.set_page_config(
    page_title="Crypto Clustering Analysis",
    page_icon="₿",
    layout="wide"
)

# Styles CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 600;
        color: #1f1f1f;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1.3rem;
        font-weight: 500;
        color: #4a4a4a;
        margin-top: 2rem;
        margin-bottom: 1rem;
    }
</style>
""", unsafe_allow_html=True)


# Cache
@st.cache_data
def load_crypto_data(filepath: str):
    """Charge les données avec cache."""
    loader = CryptoDataLoader(filepath)
    df = loader.load_data()
    return df, loader


@st.cache_data
def compute_crypto_stats(df: pd.DataFrame):
    """Calcule les stats avec cache."""
    return CryptoStatistics.compute_basic_stats(df)


# ============================================================================
# HEADER
# ============================================================================
st.markdown('<h1 class="main-header">Crypto Clustering Analysis</h1>',
            unsafe_allow_html=True)
st.markdown("Analyse de clustering des cryptomonnaies basée sur leurs caractéristiques techniques")
st.markdown("---")

# ============================================================================
# SIDEBAR
# ============================================================================
st.sidebar.title("Configuration")

# Upload ou fichier par défaut
uploaded_file = st.sidebar.file_uploader("Charger un fichier CSV", type=['csv'])

if uploaded_file:
    filepath = f"data/raw/{uploaded_file.name}"
    with open(filepath, 'wb') as f:
        f.write(uploaded_file.getbuffer())
else:
    filepath = "data/raw/final_dataset_clean.csv"
    if not Path(filepath).exists():
        st.error(f"Fichier introuvable: {filepath}")
        st.stop()

# Chargement des données
with st.spinner("Chargement des données..."):
    df, loader = load_crypto_data(filepath)

st.sidebar.success(f"{len(loader.crypto_list)} cryptos chargées")
date_min, date_max = loader.get_date_range()
st.sidebar.info(f"Période: {date_min.date()} → {date_max.date()}")

# Paramètres clustering
st.sidebar.markdown("### Paramètres")

method = st.sidebar.selectbox(
    "Méthode de clustering",
    options=['kmeans', 'hierarchical', 'dbscan'],
    index=0
)

if method in ['kmeans', 'hierarchical']:
    n_clusters = st.sidebar.slider(
        "Nombre de clusters",
        min_value=2,
        max_value=8,
        value=3
    )
else:
    n_clusters = None

# Cryptos à analyser
selected_cryptos = st.sidebar.multiselect(
    "Sélectionner les cryptos",
    options=loader.crypto_list,
    default=loader.crypto_list[:10]
)

if not selected_cryptos:
    st.warning("Veuillez sélectionner au moins une crypto")
    st.stop()

# Filtrer le DataFrame
df_filtered = df[df['Crypto'].isin(selected_cryptos)].copy()

# ============================================================================
# ONGLETS
# ============================================================================
tab1, tab2, tab3, tab4 = st.tabs([
    "Vue d'ensemble",
    "Clustering",
    "Statistiques",
    "Données"
])

# ----------------------------------------------------------------------------
# TAB 1: VUE D'ENSEMBLE
# ----------------------------------------------------------------------------
with tab1:
    st.markdown('<h2 class="sub-header">Vue d\'ensemble des données</h2>',
                unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Cryptos", len(selected_cryptos))
    with col2:
        st.metric("Observations", len(df_filtered))
    with col3:
        st.metric("Features", len(loader.get_feature_columns()))

    st.markdown("---")

    # Stats de base
    st.markdown("#### Statistiques par crypto")
    stats_df = compute_crypto_stats(df_filtered)
    st.dataframe(stats_df, use_container_width=True)

    # Graphique des rendements
    st.markdown("#### Distribution des rendements")
    import plotly.express as px

    fig = px.box(
        df_filtered,
        x='Crypto',
        y='Return',
        title='Distribution des rendements par crypto'
    )
    st.plotly_chart(fig, use_container_width=True)

# ----------------------------------------------------------------------------
# TAB 2: CLUSTERING
# ----------------------------------------------------------------------------
with tab2:
    st.markdown('<h2 class="sub-header">Analyse de clustering</h2>',
                unsafe_allow_html=True)

    # Préparer les données pour le clustering
    # Agréger par crypto (moyenne des features)
    features_cols = ['MA_14', 'RSI_14', 'MACD', 'Momentum_10', 'ROC_12', 'ATR_14', 'Return']

    crypto_features = df_filtered.groupby('Crypto')[features_cols].mean()
    crypto_names = crypto_features.index.values

    # Clustering
    with st.spinner(f"Clustering en cours ({method})..."):
        model = CryptoClustering(method=method, n_clusters=n_clusters if n_clusters else 3)
        model.fit(crypto_features)

        # PCA
        data_pca = model.compute_pca(n_components=2)
        var_exp = model.get_pca_variance_explained()

    # Métriques
    metrics = model.evaluate_clustering()

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Silhouette Score", f"{metrics['silhouette_score']:.3f}")
    with col2:
        st.metric("Davies-Bouldin", f"{metrics['davies_bouldin_index']:.3f}")
    with col3:
        if 'inertia' in metrics:
            st.metric("Inertie", f"{metrics['inertia']:.2f}")
        else:
            st.metric("Clusters", metrics['n_clusters'])

    st.markdown("---")

    # Visualisation PCA
    st.markdown("#### Projection PCA 2D")

    import plotly.graph_objects as go

    results_df = pd.DataFrame(data_pca, columns=['PC1', 'PC2'])
    results_df['Crypto'] = crypto_names
    results_df['Cluster'] = model.clusters

    fig = px.scatter(
        results_df,
        x='PC1',
        y='PC2',
        color='Cluster',
        text='Crypto',
        title=f'Clustering {method.upper()} - Projection PCA',
        labels={
            'PC1': f'PC1 ({var_exp[0]:.1%} variance)',
            'PC2': f'PC2 ({var_exp[1]:.1%} variance)'
        }
    )
    fig.update_traces(textposition='top center')
    st.plotly_chart(fig, use_container_width=True)

    # Liste par cluster
    st.markdown("#### Cryptos par cluster")
    clusters_dict = model.get_cryptos_by_cluster(crypto_names)

    for cluster_id, cryptos in sorted(clusters_dict.items()):
        with st.expander(f"Cluster {cluster_id} ({len(cryptos)} cryptos)"):
            cols = st.columns(3)
            for idx, crypto in enumerate(cryptos):
                cols[idx % 3].markdown(f"- {crypto}")

# ----------------------------------------------------------------------------
# TAB 3: STATISTIQUES
# ----------------------------------------------------------------------------
with tab3:
    st.markdown('<h2 class="sub-header">Statistiques avancées</h2>',
                unsafe_allow_html=True)

    # Risque ajusté
    st.markdown("#### Métriques ajustées au risque")
    risk_metrics = CryptoStatistics.compute_risk_adjusted_metrics(df_filtered)
    st.dataframe(risk_metrics, use_container_width=True)

    # VaR
    st.markdown("#### Value at Risk (VaR 95%)")
    var_df = CryptoStatistics.compute_value_at_risk(df_filtered)
    st.dataframe(var_df, use_container_width=True)

    # Corrélations
    st.markdown("#### Matrice de corrélation")
    if len(selected_cryptos) > 1:
        corr_matrix = CryptoStatistics.compute_correlation_matrix(
            df_filtered,
            cryptos=selected_cryptos
        )

        fig = px.imshow(
            corr_matrix,
            title='Corrélations entre cryptos',
            color_continuous_scale='RdBu_r',
            zmin=-1, zmax=1
        )
        st.plotly_chart(fig, use_container_width=True)

# ----------------------------------------------------------------------------
# TAB 4: DONNÉES
# ----------------------------------------------------------------------------
with tab4:
    st.markdown('<h2 class="sub-header">Données brutes</h2>',
                unsafe_allow_html=True)

    # Filtres
    col1, col2 = st.columns(2)
    with col1:
        crypto_filter = st.selectbox("Crypto", options=['Toutes'] + selected_cryptos)
    with col2:
        sort_col = st.selectbox("Trier par", options=df_filtered.columns.tolist())

    # Filtrage
    if crypto_filter != 'Toutes':
        display_df = df_filtered[df_filtered['Crypto'] == crypto_filter]
    else:
        display_df = df_filtered

    display_df = display_df.sort_values(by=sort_col, ascending=False)

    st.markdown(f"#### Table des données ({len(display_df)} lignes)")
    st.dataframe(display_df, use_container_width=True)

    # Export
    st.markdown("---")
    st.markdown("#### Export")

    csv = display_df.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="Télécharger (CSV)",
        data=csv,
        file_name="crypto_data.csv",
        mime="text/csv"
    )

# ============================================================================
# FOOTER
# ============================================================================
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666; padding: 1rem;'>
    <p>Crypto Clustering Analysis | Master 2 MOSEF</p>
</div>
""", unsafe_allow_html=True)