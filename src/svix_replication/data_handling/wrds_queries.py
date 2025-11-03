import pandas as pd
import wrds
from datetime import datetime

from ..config import ReplicationConfig


class WRDSLoader:
    """Loads data available on WRDS servers needed for SVIX calculations"""

    def __init__(
        self,
        config: ReplicationConfig,
        wrds_username: str = None,
    ):
        """Initialize WRDS connection."""
        self.config = config
        try:
            self.db = wrds.Connection(wrds_username=wrds_username)
            print("✓ Successfully connected to WRDS")
        except Exception as e:
            print(f"Failed to connect to WRDS: {e}")
            self.db = None

    def __del__(self):
        """Close WRDS connection on cleanup."""
        if hasattr(self, "db") and self.db:
            self.db.close()

    def _format_target_horizon_list(self):
        """Convert config terms to simple list of target days."""
        target_days = list(self.config.const_maturity_term_base.values())
        return ",".join(map(str, target_days))

    def _load_single_year_option_prices(
        self,
        year_start: str,
        year_end: str,
        year: int,
        secid: int = 108105,
    ) -> pd.DataFrame:
        """Load option prices from year-specific tables."""

        query = f"""
        SELECT
            date,
            exdate,
            cp_flag AS option_type,
            strike_price,
            best_bid AS bid,
            best_offer AS offer,
            am_settlement,
            expiry_indicator
        FROM optionm_all.opprcd{year}
        WHERE date BETWEEN '{year_start}' AND '{year_end}'
            AND secid = {secid}
        ORDER BY date, exdate, strike_price
        """

        try:
            year_data = self.db.raw_sql(query)
            if len(year_data) > 0:
                year_data["date"] = pd.to_datetime(year_data["date"])
            return year_data
        except Exception as e:
            print(f"    ❌ Error loading {year}: {e}")
            return pd.DataFrame()

    def _load_underlying_wrds(
        self,
        start_date: datetime,
        end_date: datetime,
    ) -> pd.DataFrame:
        """Load S&P 500 prices and returns."""

        query = f"""
        SELECT
            caldt AS date,
            spindx AS underlying_price,
            sprtrn AS underlying_return
        FROM crsp_a_indexes.dsia
        WHERE caldt BETWEEN '{start_date.strftime('%Y-%m-%d')}' AND '{end_date.strftime('%Y-%m-%d')}'
        ORDER BY caldt
        """

        try:
            year_data = self.db.raw_sql(query)
            if len(year_data) > 0:
                year_data["date"] = pd.to_datetime(year_data["date"])
            return year_data
        except Exception as e:
            print(f"    ❌ Error loading {start_date}: {e}")
            return pd.DataFrame()
