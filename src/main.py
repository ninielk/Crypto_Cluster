"""
Script principal pour exécuter l'analyse complète
"""

import sys
from pathlib import Path

# Ajouter le répertoire au path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.etl.load_data import CryptoDataLoader
from src.etl.transform import CryptoTransformer
from src.features.crypto_stats import CryptoStatistics
from src.models.clustering import CryptoClustering
import pandas as pd


def main():
    """
    Pipeline d'analyse complet.
    """
    print("=" * 70)
    print("ANALYSE CRYPTO - PIPELINE COMPLET")
    print("=" * 70)

    # 1. Chargement des données
    print("\n[1/5] Chargement des données...")
    loader = CryptoDataLoader('data/raw/final_dataset_clean.csv')
    df = loader.load_data()
    print(f"  ✓ {len(df)} observations chargées")
    print(f"  ✓ {len(loader.crypto_list)} cryptos: {', '.join(loader.crypto_list[:3])}...")

    # 2. Transformation
    print("\n[2/5] Transformation des données...")
    transformer = CryptoTransformer(scaling_method='standard')

    # Handle missing values
    df = transformer.handle_missing_values(df, method='ffill')
    print(f"  ✓ Valeurs manquantes traitées")

    # Features techniques supplémentaires
    df = transformer.create_technical_indicators(df)
    print(f"  ✓ Indicateurs techniques créés")

    # 3. Calcul des statistiques
    print("\n[3/5] Calcul des statistiques...")
    stats = CryptoStatistics.compute_basic_stats(df)
    print(f"  ✓ Stats de base calculées")
    print(f"\n  Top 3 Sharpe Ratio:")
    top_sharpe = stats.nlargest(3, 'Sharpe_Approx')[['Crypto', 'Mean_Return', 'Std_Return', 'Sharpe_Approx']]
    print(top_sharpe.to_string(index=False))

    risk_metrics = CryptoStatistics.compute_risk_adjusted_metrics(df)
    print(f"  ✓ Métriques de risque calculées")

    # 4. Clustering
    print("\n[4/5] Clustering...")

    # Agréger par crypto
    features_cols = ['MA_14', 'RSI_14', 'MACD', 'Momentum_10', 'ROC_12', 'ATR_14', 'Return']
    crypto_features = df.groupby('Crypto')[features_cols].mean()
    crypto_names = crypto_features.index.values

    # K-Means
    model = CryptoClustering(method='kmeans', n_clusters=3)
    model.fit(crypto_features)

    print(f"  ✓ Clustering K-Means effectué")
    print(f"  ✓ Inertie: {model.inertia:.2f}")

    # Métriques
    metrics = model.evaluate_clustering()
    print(f"  ✓ Silhouette Score: {metrics['silhouette_score']:.3f}")
    print(f"  ✓ Davies-Bouldin Index: {metrics['davies_bouldin_index']:.3f}")

    # Clusters
    clusters_dict = model.get_cryptos_by_cluster(crypto_names)
    print(f"\n  Répartition des clusters:")
    for cluster_id, cryptos in sorted(clusters_dict.items()):
        print(f"    Cluster {cluster_id}: {len(cryptos)} cryptos")
        print(f"      {', '.join(cryptos[:3])}{'...' if len(cryptos) > 3 else ''}")

    # 5. Export des résultats
    print("\n[5/5] Export des résultats...")

    # Stats
    stats.to_csv('data/processed/crypto_stats.csv', index=False)
    print(f"  ✓ crypto_stats.csv")

    # Risk metrics
    risk_metrics.to_csv('data/processed/crypto_risk_metrics.csv', index=False)
    print(f"  ✓ crypto_risk_metrics.csv")

    # Clusters
    results_df = pd.DataFrame({
        'Crypto': crypto_names,
        'Cluster': model.clusters
    })
    results_df.to_csv('data/processed/crypto_clusters.csv', index=False)
    print(f"  ✓ crypto_clusters.csv")

    print("\n" + "=" * 70)
    print("✓ ANALYSE TERMINÉE")
    print("=" * 70)
    print("\nPour lancer l'app Streamlit:")
    print("  streamlit run src/app/streamlit_app.py")


if __name__ == "__main__":
    main()