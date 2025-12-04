"""
Module de transformation des données crypto
"""

import pandas as pd
import numpy as np
from typing import List, Optional
from sklearn.preprocessing import StandardScaler, MinMaxScaler


class CryptoTransformer:
    """
    Classe pour transformer et enrichir les données crypto.

    Attributes:
        scaler: Scaler pour normalisation (StandardScaler ou MinMaxScaler)
        feature_cols: Liste des colonnes de features
    """

    def __init__(self, scaling_method: str = 'standard'):
        """
        Initialise le transformeur.

        Args:
            scaling_method: 'standard' ou 'minmax'
        """
        if scaling_method == 'standard':
            self.scaler = StandardScaler()
        elif scaling_method == 'minmax':
            self.scaler = MinMaxScaler()
        else:
            raise ValueError("scaling_method doit être 'standard' ou 'minmax'")

        self.feature_cols: List[str] = []
        self.is_fitted: bool = False

    def handle_missing_values(self,
                              df: pd.DataFrame,
                              method: str = 'ffill') -> pd.DataFrame:
        """
        Gère les valeurs manquantes.

        Args:
            df: DataFrame avec potentiellement des NaN
            method: 'ffill' (forward fill), 'bfill' (backward fill), 'drop', 'mean'

        Returns:
            DataFrame sans NaN
        """
        df = df.copy()

        if method == 'ffill':
            df = df.fillna(method='ffill')
        elif method == 'bfill':
            df = df.fillna(method='bfill')
        elif method == 'drop':
            df = df.dropna()
        elif method == 'mean':
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].mean())
        else:
            raise ValueError("method doit être 'ffill', 'bfill', 'drop' ou 'mean'")

        return df

    def remove_outliers(self,
                        df: pd.DataFrame,
                        columns: List[str],
                        n_std: float = 3.0) -> pd.DataFrame:
        """
        Retire les outliers basés sur la méthode des n écarts-types.

        Args:
            df: DataFrame
            columns: Colonnes à vérifier
            n_std: Nombre d'écarts-types (3 = 99.7% des données)

        Returns:
            DataFrame sans outliers
        """
        df = df.copy()

        for col in columns:
            if col not in df.columns:
                continue

            mean = df[col].mean()
            std = df[col].std()

            lower_bound = mean - n_std * std
            upper_bound = mean + n_std * std

            mask = (df[col] >= lower_bound) & (df[col] <= upper_bound)
            df = df[mask]

        return df

    def scale_features(self,
                       df: pd.DataFrame,
                       feature_cols: Optional[List[str]] = None,
                       fit: bool = True) -> pd.DataFrame:
        """
        Normalise les features.

        Args:
            df: DataFrame avec features
            feature_cols: Colonnes à scaler (None = toutes les numériques)
            fit: Si True, fit le scaler sur ces données

        Returns:
            DataFrame avec features scalées
        """
        df = df.copy()

        if feature_cols is None:
            # Exclure Date, Crypto, et target
            exclude = ['Date', 'Crypto', 'YT_1']
            feature_cols = [col for col in df.select_dtypes(include=[np.number]).columns
                            if col not in exclude]

        self.feature_cols = feature_cols

        if fit:
            df[feature_cols] = self.scaler.fit_transform(df[feature_cols])
            self.is_fitted = True
        else:
            if not self.is_fitted:
                raise ValueError("Le scaler n'a pas été fitté. Appelez avec fit=True d'abord.")
            df[feature_cols] = self.scaler.transform(df[feature_cols])

        return df

    def create_lag_features(self,
                            df: pd.DataFrame,
                            columns: List[str],
                            lags: List[int],
                            crypto_col: str = 'Crypto') -> pd.DataFrame:
        """
        Crée des features de lag (valeurs passées).

        Args:
            df: DataFrame
            columns: Colonnes pour lesquelles créer des lags
            lags: Liste des décalages (ex: [1, 2, 3])
            crypto_col: Colonne identifiant la crypto

        Returns:
            DataFrame avec features de lag
        """
        df = df.copy()

        for col in columns:
            if col not in df.columns:
                continue

            for lag in lags:
                lag_col_name = f"{col}_lag_{lag}"
                df[lag_col_name] = df.groupby(crypto_col)[col].shift(lag)

        return df

    def create_rolling_features(self,
                                df: pd.DataFrame,
                                columns: List[str],
                                windows: List[int],
                                crypto_col: str = 'Crypto') -> pd.DataFrame:
        """
        Crée des features de rolling (moyennes mobiles, std).

        Args:
            df: DataFrame
            columns: Colonnes pour features rolling
            windows: Tailles de fenêtres (ex: [7, 14, 30])
            crypto_col: Colonne identifiant la crypto

        Returns:
            DataFrame avec features rolling
        """
        df = df.copy()

        for col in columns:
            if col not in df.columns:
                continue

            for window in windows:
                # Moyenne mobile
                mean_col_name = f"{col}_roll_mean_{window}"
                df[mean_col_name] = df.groupby(crypto_col)[col].transform(
                    lambda x: x.rolling(window=window, min_periods=1).mean()
                )

                # Écart-type mobile
                std_col_name = f"{col}_roll_std_{window}"
                df[std_col_name] = df.groupby(crypto_col)[col].transform(
                    lambda x: x.rolling(window=window, min_periods=1).std()
                )

        return df

    def create_technical_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Crée des indicateurs techniques supplémentaires.

        Args:
            df: DataFrame avec colonnes Return, MA_14, etc.

        Returns:
            DataFrame enrichi
        """
        df = df.copy()

        # Volatilité réalisée (rolling std des returns)
        if 'Return' in df.columns:
            df['Realized_Vol_7'] = df.groupby('Crypto')['Return'].transform(
                lambda x: x.rolling(window=7, min_periods=1).std()
            )
            df['Realized_Vol_30'] = df.groupby('Crypto')['Return'].transform(
                lambda x: x.rolling(window=30, min_periods=1).std()
            )

        # Signal MA crossover (si MA proche du prix)
        if 'MA_14' in df.columns and 'Return' in df.columns:
            df['Price_MA_Ratio'] = df['Return'] / (df['MA_14'] + 1e-8)

        # RSI overbought/oversold zones
        if 'RSI_14' in df.columns:
            df['RSI_Overbought'] = (df['RSI_14'] > 70).astype(int)
            df['RSI_Oversold'] = (df['RSI_14'] < 30).astype(int)

        # Momentum strength
        if 'Momentum_10' in df.columns:
            df['Momentum_Abs'] = df['Momentum_10'].abs()

        return df

    def prepare_for_modeling(self,
                             df: pd.DataFrame,
                             target_col: str = 'YT_1',
                             drop_na: bool = True) -> tuple:
        """
        Prépare les données pour le ML: sépare X et y.

        Args:
            df: DataFrame complet
            target_col: Nom de la colonne cible
            drop_na: Si True, retire les lignes avec NaN

        Returns:
            Tuple (X, y) où X = features, y = target
        """
        df = df.copy()

        if drop_na:
            df = df.dropna()

        # Colonnes à exclure de X
        exclude = ['Date', 'Crypto', target_col]
        feature_cols = [col for col in df.columns if col not in exclude]

        X = df[feature_cols]
        y = df[target_col] if target_col in df.columns else None

        return X, y

    def split_by_crypto(self, df: pd.DataFrame) -> dict:
        """
        Split le DataFrame par crypto.

        Args:
            df: DataFrame complet

        Returns:
            Dictionnaire {crypto_name: df_crypto}
        """
        if 'Crypto' not in df.columns:
            raise ValueError("Colonne 'Crypto' absente du DataFrame")

        crypto_dict = {}
        for crypto in df['Crypto'].unique():
            crypto_dict[crypto] = df[df['Crypto'] == crypto].copy()

        return crypto_dict