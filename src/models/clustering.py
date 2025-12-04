"""
Module de clustering pour cryptomonnaies
"""

import pandas as pd
import numpy as np
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, davies_bouldin_score
from typing import Dict, List, Tuple, Optional


class CryptoClustering:
    """
    Classe pour effectuer du clustering sur les cryptomonnaies.

    Attributes:
        method: Méthode de clustering ('kmeans', 'dbscan', 'hierarchical')
        n_clusters: Nombre de clusters (pour kmeans/hierarchical)
        scaler: StandardScaler pour normalisation
        model: Modèle de clustering
        clusters: Labels des clusters
        pca: PCA pour visualisation
    """

    def __init__(self,
                 method: str = 'kmeans',
                 n_clusters: int = 3,
                 random_state: int = 42):
        """
        Initialise le modèle de clustering.

        Args:
            method: 'kmeans', 'dbscan', ou 'hierarchical'
            n_clusters: Nombre de clusters
            random_state: Seed pour reproductibilité
        """
        self.method = method
        self.n_clusters = n_clusters
        self.random_state = random_state

        self.scaler = StandardScaler()
        self.model = None
        self.clusters: Optional[np.ndarray] = None
        self.pca: Optional[PCA] = None
        self.data_scaled: Optional[np.ndarray] = None
        self.data_pca: Optional[np.ndarray] = None

        self._initialize_model()

    def _initialize_model(self):
        """Initialise le modèle selon la méthode choisie."""
        if self.method == 'kmeans':
            self.model = KMeans(
                n_clusters=self.n_clusters,
                random_state=self.random_state,
                n_init=10
            )
        elif self.method == 'dbscan':
            self.model = DBSCAN(eps=0.5, min_samples=5)
        elif self.method == 'hierarchical':
            self.model = AgglomerativeClustering(
                n_clusters=self.n_clusters,
                linkage='ward'
            )
        else:
            raise ValueError("method doit être 'kmeans', 'dbscan' ou 'hierarchical'")

    def fit(self, data: pd.DataFrame) -> 'CryptoClustering':
        """
        Entraîne le modèle de clustering.

        Args:
            data: DataFrame ou matrice de features

        Returns:
            Self pour chaînage
        """
        # Convertir en numpy array si DataFrame
        if isinstance(data, pd.DataFrame):
            data = data.values

        # Standardisation
        self.data_scaled = self.scaler.fit_transform(data)

        # Clustering
        self.clusters = self.model.fit_predict(self.data_scaled)

        return self

    def predict(self, data: pd.DataFrame) -> np.ndarray:
        """
        Prédit les clusters pour de nouvelles données.

        Args:
            data: Nouvelles données

        Returns:
            Labels des clusters
        """
        if self.model is None:
            raise ValueError("Le modèle n'a pas été entraîné.")

        if isinstance(data, pd.DataFrame):
            data = data.values

        data_scaled = self.scaler.transform(data)

        if self.method == 'kmeans':
            return self.model.predict(data_scaled)
        else:
            # Pour DBSCAN et hierarchical, on utilise le cluster le plus proche
            return self.model.fit_predict(data_scaled)

    def compute_pca(self, n_components: int = 2) -> np.ndarray:
        """
        Applique PCA pour réduction dimensionnelle.

        Args:
            n_components: Nombre de composantes principales

        Returns:
            Données transformées par PCA
        """
        if self.data_scaled is None:
            raise ValueError("Données non standardisées. Appelez fit() d'abord.")

        self.pca = PCA(n_components=n_components, random_state=self.random_state)
        self.data_pca = self.pca.fit_transform(self.data_scaled)

        return self.data_pca

    def get_cluster_statistics(self,
                               data: pd.DataFrame,
                               crypto_names: np.ndarray) -> pd.DataFrame:
        """
        Calcule les statistiques par cluster.

        Args:
            data: DataFrame original
            crypto_names: Noms des cryptos

        Returns:
            DataFrame avec stats par crypto et cluster
        """
        if self.clusters is None:
            raise ValueError("Clustering non effectué.")

        results_df = data.copy()

        if isinstance(results_df, np.ndarray):
            results_df = pd.DataFrame(results_df)

        results_df['Crypto'] = crypto_names
        results_df['Cluster'] = self.clusters

        return results_df

    def get_cluster_summary(self, results_df: pd.DataFrame) -> pd.DataFrame:
        """
        Résumé statistique par cluster.

        Args:
            results_df: DataFrame des résultats

        Returns:
            DataFrame résumé par cluster
        """
        numeric_cols = results_df.select_dtypes(include=[np.number]).columns
        numeric_cols = [col for col in numeric_cols if col != 'Cluster']

        summary = results_df.groupby('Cluster')[numeric_cols].agg(['mean', 'std', 'min', 'max'])
        summary['Count'] = results_df.groupby('Cluster').size()

        return summary

    def compute_elbow_curve(self,
                            data: pd.DataFrame,
                            k_range: range = range(2, 11)) -> Dict[int, float]:
        """
        Calcule la courbe du coude (méthode pour kmeans).

        Args:
            data: Données à clustériser
            k_range: Plage de valeurs K

        Returns:
            Dictionnaire {K: inertie}
        """
        if self.method != 'kmeans':
            raise ValueError("Méthode du coude uniquement pour kmeans")

        if isinstance(data, pd.DataFrame):
            data = data.values

        data_scaled = self.scaler.fit_transform(data)

        inertias = {}
        for k in k_range:
            kmeans = KMeans(
                n_clusters=k,
                random_state=self.random_state,
                n_init=10
            )
            kmeans.fit(data_scaled)
            inertias[k] = kmeans.inertia_

        return inertias

    def compute_silhouette_scores(self,
                                  data: pd.DataFrame,
                                  k_range: range = range(2, 11)) -> Dict[int, float]:
        """
        Calcule le silhouette score pour différents K.

        Args:
            data: Données
            k_range: Plage de K

        Returns:
            Dictionnaire {K: silhouette_score}
        """
        if isinstance(data, pd.DataFrame):
            data = data.values

        data_scaled = self.scaler.fit_transform(data)

        scores = {}
        for k in k_range:
            if self.method == 'kmeans':
                model = KMeans(n_clusters=k, random_state=self.random_state, n_init=10)
            elif self.method == 'hierarchical':
                model = AgglomerativeClustering(n_clusters=k, linkage='ward')
            else:
                continue

            labels = model.fit_predict(data_scaled)
            score = silhouette_score(data_scaled, labels)
            scores[k] = score

        return scores

    def evaluate_clustering(self) -> Dict[str, float]:
        """
        Évalue la qualité du clustering.

        Returns:
            Dictionnaire avec métriques (silhouette, davies_bouldin)
        """
        if self.data_scaled is None or self.clusters is None:
            raise ValueError("Modèle non entraîné.")

        # Silhouette score (plus haut = mieux, range [-1, 1])
        silhouette = silhouette_score(self.data_scaled, self.clusters)

        # Davies-Bouldin index (plus bas = mieux)
        davies_bouldin = davies_bouldin_score(self.data_scaled, self.clusters)

        metrics = {
            'silhouette_score': silhouette,
            'davies_bouldin_index': davies_bouldin,
            'n_clusters': len(np.unique(self.clusters))
        }

        if self.method == 'kmeans':
            metrics['inertia'] = self.model.inertia_

        return metrics

    def get_cryptos_by_cluster(self, crypto_names: np.ndarray) -> Dict[int, List[str]]:
        """
        Retourne les cryptos groupées par cluster.

        Args:
            crypto_names: Noms des cryptos

        Returns:
            Dictionnaire {cluster_id: [liste de cryptos]}
        """
        if self.clusters is None:
            raise ValueError("Clustering non effectué.")

        clusters_dict = {}
        for cluster_id in np.unique(self.clusters):
            mask = self.clusters == cluster_id
            clusters_dict[int(cluster_id)] = crypto_names[mask].tolist()

        return clusters_dict

    def get_cluster_centroids(self) -> Optional[np.ndarray]:
        """
        Retourne les centroïdes (pour kmeans).

        Returns:
            Matrice des centroïdes ou None
        """
        if self.method == 'kmeans' and hasattr(self.model, 'cluster_centers_'):
            return self.model.cluster_centers_
        return None

    def get_pca_variance_explained(self) -> Tuple[float, float]:
        """
        Retourne la variance expliquée par PCA.

        Returns:
            Tuple (variance PC1, variance PC2)
        """
        if self.pca is None:
            raise ValueError("PCA non calculée.")

        return (
            self.pca.explained_variance_ratio_[0],
            self.pca.explained_variance_ratio_[1] if len(self.pca.explained_variance_ratio_) > 1 else 0.0
        )

    @property
    def inertia(self) -> Optional[float]:
        """Retourne l'inertie du modèle KMeans."""
        if self.method == 'kmeans' and hasattr(self.model, 'inertia_'):
            return self.model.inertia_
        return None