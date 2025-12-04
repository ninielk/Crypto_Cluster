"""
Module de chargement des données crypto
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple, Optional, List


class CryptoDataLoader:
    """
    Classe pour charger et préparer les données de cryptomonnaies.

    Attributes:
        data_path (Path): Chemin vers le fichier de données
        df (pd.DataFrame): DataFrame des données chargées
        crypto_list (List[str]): Liste des cryptos disponibles
    """

    def __init__(self, data_path: str):
        """
        Initialise le loader avec le chemin du fichier.

        Args:
            data_path: Chemin vers le fichier CSV
        """
        self.data_path = Path(data_path)
        self.df: Optional[pd.DataFrame] = None
        self.crypto_list: List[str] = []

    def load_data(self) -> pd.DataFrame:
        """
        Charge les données depuis le CSV.

        Returns:
            DataFrame des données brutes
        """
        if not self.data_path.exists():
            raise FileNotFoundError(f"Fichier introuvable: {self.data_path}")

        self.df = pd.read_csv(self.data_path)

        # Convertir la colonne Date en datetime
        if 'Date' in self.df.columns:
            self.df['Date'] = pd.to_datetime(self.df['Date'])

        # Extraire la liste des cryptos
        if 'Crypto' in self.df.columns:
            self.crypto_list = sorted(self.df['Crypto'].unique().tolist())

        return self.df

    def get_crypto_data(self, crypto_name: str) -> pd.DataFrame:
        """
        Retourne les données pour une crypto spécifique.

        Args:
            crypto_name: Nom de la crypto (ex: 'XBTUSD Curncy')

        Returns:
            DataFrame filtré pour cette crypto
        """
        if self.df is None:
            raise ValueError("Données non chargées. Appelez load_data() d'abord.")

        if crypto_name not in self.crypto_list:
            raise ValueError(f"Crypto {crypto_name} non trouvée. Disponibles: {self.crypto_list[:5]}...")

        return self.df[self.df['Crypto'] == crypto_name].copy()

    def get_date_range(self) -> Tuple[pd.Timestamp, pd.Timestamp]:
        """
        Retourne la période couverte par les données.

        Returns:
            Tuple (date_min, date_max)
        """
        if self.df is None:
            raise ValueError("Données non chargées.")

        return self.df['Date'].min(), self.df['Date'].max()

    def get_summary_stats(self) -> pd.DataFrame:
        """
        Retourne des statistiques descriptives par crypto.

        Returns:
            DataFrame avec stats (count, mean, std, etc.)
        """
        if self.df is None:
            raise ValueError("Données non chargées.")

        stats = self.df.groupby('Crypto').agg({
            'Return': ['count', 'mean', 'std', 'min', 'max'],
            'MA_14': 'mean',
            'RSI_14': 'mean',
            'ATR_14': 'mean'
        }).round(4)

        return stats

    def check_missing_values(self) -> pd.Series:
        """
        Vérifie les valeurs manquantes par colonne.

        Returns:
            Series avec le nombre de NaN par colonne
        """
        if self.df is None:
            raise ValueError("Données non chargées.")

        return self.df.isnull().sum()

    def get_feature_columns(self) -> List[str]:
        """
        Retourne la liste des colonnes de features.

        Returns:
            Liste des noms de colonnes (sans Date, Crypto, YT_1)
        """
        if self.df is None:
            raise ValueError("Données non chargées.")

        exclude = ['Date', 'Crypto', 'YT_1']
        return [col for col in self.df.columns if col not in exclude]

    def split_by_date(self,
                      split_date: str,
                      crypto_name: Optional[str] = None) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Split les données avant/après une date.

        Args:
            split_date: Date de split au format 'YYYY-MM-DD'
            crypto_name: Optionnel, filtrer par crypto

        Returns:
            Tuple (df_before, df_after)
        """
        if self.df is None:
            raise ValueError("Données non chargées.")

        df = self.df.copy()

        if crypto_name:
            df = df[df['Crypto'] == crypto_name]

        split_dt = pd.to_datetime(split_date)

        df_before = df[df['Date'] < split_dt].copy()
        df_after = df[df['Date'] >= split_dt].copy()

        return df_before, df_after

    def filter_by_date_range(self,
                             start_date: str,
                             end_date: str,
                             crypto_name: Optional[str] = None) -> pd.DataFrame:
        """
        Filtre les données sur une période.

        Args:
            start_date: Date de début 'YYYY-MM-DD'
            end_date: Date de fin 'YYYY-MM-DD'
            crypto_name: Optionnel, filtrer par crypto

        Returns:
            DataFrame filtré
        """
        if self.df is None:
            raise ValueError("Données non chargées.")

        df = self.df.copy()

        if crypto_name:
            df = df[df['Crypto'] == crypto_name]

        start_dt = pd.to_datetime(start_date)
        end_dt = pd.to_datetime(end_date)

        mask = (df['Date'] >= start_dt) & (df['Date'] <= end_dt)
        return df[mask].copy()

    def export_processed_data(self, output_path: str):
        """
        Exporte les données vers un fichier CSV.

        Args:
            output_path: Chemin du fichier de sortie
        """
        if self.df is None:
            raise ValueError("Données non chargées.")

        self.df.to_csv(output_path, index=False)
        print(f"Données exportées vers: {output_path}")