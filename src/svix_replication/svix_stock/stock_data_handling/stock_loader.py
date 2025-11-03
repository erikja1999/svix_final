import pandas as pd

from ...config import ReplicationConfig
from ...data_handling.paths import DataPaths


class StockSVIXLoader:
    """Simplified loader for CSV data (index SVIX, yield curves, etc.)"""

    def __init__(self, config: ReplicationConfig, paths: DataPaths):
        self.config = config
        self.paths = paths

    def load_index_svix(self, start_date=None, end_date=None):
        """Load index SVIX from CSV with optional date filtering."""
        df = pd.read_csv(
            self.paths.index_svix,
            usecols=self.config.cols_required_index_svix,
            parse_dates=["date"],
        )

        if start_date and end_date:
            start = pd.to_datetime(start_date)
            end = pd.to_datetime(end_date)
            df = df[(df["date"] >= start) & (df["date"] <= end)]
        return df
