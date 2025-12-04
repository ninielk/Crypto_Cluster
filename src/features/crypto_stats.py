"""
Module de calcul des statistiques crypto
"""

import pandas as pd
import numpy as np
from typing import List, Dict, Optional
from scipy import stats


class CryptoStatistics:
    """
    Classe pour calculer des statistiques avancées sur les cryptos.
    """

    @staticmethod
    def compute_basic_stats(df: pd.DataFrame,
                            return_col: str = 'Return') -> pd.DataFrame:
        """
        Calcule les statistiques de base par crypto.

        Args:
            df: DataFrame avec colonne Return
            return_col: Nom de la colonne des rendements

        Returns:
            DataFrame avec stats (mean, std, sharpe, skew, kurtosis)
        """
        stats_list = []

        for crypto in df['Crypto'].unique():
            crypto_df = df[df['Crypto'] == crypto]
            returns = crypto_df[return_col].dropna()

            if len(returns) == 0:
                continue

            stats_dict = {
                'Crypto': crypto,
                'Count': len(returns),
                'Mean_Return': returns.mean(),
                'Std_Return': returns.std(),
                'Sharpe_Approx': returns.mean() / (returns.std() + 1e-8),
                'Skewness': returns.skew(),
                'Kurtosis': returns.kurtosis(),
                'Min_Return': returns.min(),
                'Max_Return': returns.max(),
                'Median_Return': returns.median()
            }

            stats_list.append(stats_dict)

        return pd.DataFrame(stats_list)

    @staticmethod
    def compute_volatility_metrics(df: pd.DataFrame,
                                   return_col: str = 'Return',
                                   windows: List[int] = [7, 14, 30]) -> pd.DataFrame:
        """
        Calcule différentes mesures de volatilité.

        Args:
            df: DataFrame avec rendements
            return_col: Colonne des rendements
            windows: Fenêtres de calcul

        Returns:
            DataFrame avec volatilités réalisées
        """
        df = df.copy()

        for window in windows:
            col_name = f'Realized_Vol_{window}'
            df[col_name] = df.groupby('Crypto')[return_col].transform(
                lambda x: x.rolling(window=window, min_periods=1).std()
            )

        return df

    @staticmethod
    def compute_correlation_matrix(df: pd.DataFrame,
                                   cryptos: Optional[List[str]] = None) -> pd.DataFrame:
        """
        Calcule la matrice de corrélation entre cryptos.

        Args:
            df: DataFrame avec Return par crypto
            cryptos: Liste des cryptos à inclure (None = toutes)

        Returns:
            Matrice de corrélation
        """
        # Pivot pour avoir cryptos en colonnes
        pivot_df = df.pivot(index='Date', columns='Crypto', values='Return')

        if cryptos:
            pivot_df = pivot_df[cryptos]

        corr_matrix = pivot_df.corr()
        return corr_matrix

    @staticmethod
    def compute_drawdown(df: pd.DataFrame,
                         return_col: str = 'Return') -> pd.DataFrame:
        """
        Calcule le drawdown (baisse depuis le plus haut).

        Args:
            df: DataFrame avec rendements
            return_col: Colonne des rendements

        Returns:
            DataFrame avec colonnes Drawdown et Max_Drawdown
        """
        df = df.copy()

        def calc_drawdown(returns):
            # Calculer la valeur cumulative
            cum_returns = (1 + returns).cumprod()
            # Running maximum
            running_max = cum_returns.expanding().max()
            # Drawdown
            drawdown = (cum_returns - running_max) / running_max
            return drawdown

        df['Drawdown'] = df.groupby('Crypto')[return_col].transform(calc_drawdown)
        df['Max_Drawdown'] = df.groupby('Crypto')['Drawdown'].transform('min')

        return df

    @staticmethod
    def compute_momentum_indicators(df: pd.DataFrame,
                                    return_col: str = 'Return',
                                    periods: List[int] = [5, 10, 20]) -> pd.DataFrame:
        """
        Calcule des indicateurs de momentum.

        Args:
            df: DataFrame
            return_col: Colonne des rendements
            periods: Périodes pour momentum

        Returns:
            DataFrame avec indicateurs
        """
        df = df.copy()

        for period in periods:
            # Momentum = rendement cumulé sur N périodes
            col_name = f'Momentum_{period}'
            df[col_name] = df.groupby('Crypto')[return_col].transform(
                lambda x: x.rolling(window=period, min_periods=1).sum()
            )

            # ROC (Rate of Change)
            roc_name = f'ROC_{period}'
            df[roc_name] = df.groupby('Crypto')[return_col].transform(
                lambda x: x.pct_change(periods=period)
            )

        return df

    @staticmethod
    def compute_risk_adjusted_metrics(df: pd.DataFrame,
                                      return_col: str = 'Return',
                                      rf_rate: float = 0.0) -> pd.DataFrame:
        """
        Calcule des métriques ajustées au risque.

        Args:
            df: DataFrame par crypto
            return_col: Colonne des rendements
            rf_rate: Taux sans risque (annualisé)

        Returns:
            DataFrame avec Sharpe, Sortino, Calmar ratios
        """
        metrics_list = []

        for crypto in df['Crypto'].unique():
            crypto_df = df[df['Crypto'] == crypto]
            returns = crypto_df[return_col].dropna()

            if len(returns) == 0:
                continue

            # Sharpe Ratio
            excess_return = returns.mean() - rf_rate / 252  # daily rf
            sharpe = excess_return / (returns.std() + 1e-8)

            # Sortino Ratio (downside deviation)
            downside_returns = returns[returns < 0]
            downside_std = downside_returns.std() if len(downside_returns) > 0 else returns.std()
            sortino = excess_return / (downside_std + 1e-8)

            # Calmar Ratio (return / max drawdown)
            cum_returns = (1 + returns).cumprod()
            running_max = cum_returns.expanding().max()
            drawdown = (cum_returns - running_max) / running_max
            max_dd = drawdown.min()
            calmar = returns.mean() / (abs(max_dd) + 1e-8)

            metrics_list.append({
                'Crypto': crypto,
                'Sharpe_Ratio': sharpe,
                'Sortino_Ratio': sortino,
                'Calmar_Ratio': calmar,
                'Max_Drawdown': max_dd
            })

        return pd.DataFrame(metrics_list)

    @staticmethod
    def compute_value_at_risk(df: pd.DataFrame,
                              return_col: str = 'Return',
                              confidence_level: float = 0.95) -> pd.DataFrame:
        """
        Calcule la Value at Risk (VaR) par crypto.

        Args:
            df: DataFrame
            return_col: Colonne des rendements
            confidence_level: Niveau de confiance (0.95 = 95%)

        Returns:
            DataFrame avec VaR par crypto
        """
        var_list = []

        for crypto in df['Crypto'].unique():
            crypto_df = df[df['Crypto'] == crypto]
            returns = crypto_df[return_col].dropna()

            if len(returns) == 0:
                continue

            # VaR historique
            var_historical = np.percentile(returns, (1 - confidence_level) * 100)

            # VaR paramétrique (Gaussian)
            mean = returns.mean()
            std = returns.std()
            var_parametric = mean + std * stats.norm.ppf(1 - confidence_level)

            var_list.append({
                'Crypto': crypto,
                'VaR_Historical': var_historical,
                'VaR_Parametric': var_parametric,
                'Confidence_Level': confidence_level
            })

        return pd.DataFrame(var_list)

    @staticmethod
    def rank_cryptos(df: pd.DataFrame,
                     metric: str = 'Sharpe_Ratio',
                     ascending: bool = False) -> pd.DataFrame:
        """
        Classe les cryptos selon une métrique.

        Args:
            df: DataFrame avec la métrique
            metric: Colonne pour le classement
            ascending: True pour ordre croissant

        Returns:
            DataFrame trié avec rang
        """
        df = df.copy()
        df['Rank'] = df[metric].rank(ascending=ascending, method='min')
        df = df.sort_values('Rank')

        return df