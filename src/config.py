"""
Configuration du projet
"""

from pathlib import Path

# Chemins
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

# Paramètres par défaut
DEFAULT_CRYPTO_FILE = RAW_DATA_DIR / "final_dataset_clean.csv"
DEFAULT_METADATA_FILE = RAW_DATA_DIR / "crypto_xlsx_-_Sheet1.csv"

# Features techniques
TECHNICAL_FEATURES = [
    'MA_14', 'RSI_14', 'MACD', 'Momentum_10', 
    'ROC_12', 'ATR_14', 'Return'
]

# Paramètres de clustering
CLUSTERING_PARAMS = {
    'kmeans': {
        'n_clusters': 3,
        'random_state': 42,
        'n_init': 10
    },
    'dbscan': {
        'eps': 0.5,
        'min_samples': 5
    },
    'hierarchical': {
        'n_clusters': 3,
        'linkage': 'ward'
    }
}

# Paramètres de visualisation
VIZ_PARAMS = {
    'figsize': (12, 8),
    'dpi': 100,
    'style': 'seaborn',
    'colors': ['#FF6B6B', '#4ECDC4', '#45B7D1', '#FFA07A', '#98D8C8']
}