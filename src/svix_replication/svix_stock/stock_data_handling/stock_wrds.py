import pandas as pd
import wrds
from typing import List, Union
from datetime import datetime, date
import warnings
import time

from ...config import ReplicationConfig

warnings.filterwarnings("ignore")


class WRDSStockLoader:
    """Comprehensive WRDS loader for stock SVIX calculations."""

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

    def _format_date(self, date_input: Union[str, datetime, date]) -> str:
        """Convert date to YYYY-MM-DD string format."""
        if isinstance(date_input, str):
            return date_input
        elif isinstance(date_input, (datetime, date)):
            return date_input.strftime("%Y-%m-%d")
        else:
            raise ValueError(f"Invalid date format: {date_input}")

    def _format_secid_list(self, secids: List[int]) -> str:
        """Convert list of secids to SQL IN clause format."""
        return ",".join(map(str, secids))

    def _format_gvkey_list(self, gvkeys: List[int]) -> str:
        """Convert list of gvkeys to SQL IN clause format."""
        return "','".join(map(str, gvkeys))

    def _format_target_horizon_list(self):
        """Convert config terms to simple list of target days."""
        target_days = list(self.config.const_maturity_term_stock.values())
        return ",".join(map(str, target_days))

    def load_stock_base_data_optimized(
        self, start_date="2010-01-01", end_date="2010-12-31"
    ):
        """Optimized loading: get PERMNOs first, then targeted query."""
        print(f"Loading S&P 500 data {start_date[:4]}: ")

        print(" PERMNOs", end=" → ")
        target_permnos = self._load_sp500_permnos(start_date, end_date)

        print(" Base stock data", end=" → ")
        stock_data = self._load_stock_data_single(
            start_date=start_date,
            end_date=end_date,
            permno_list=target_permnos,
        )

        return stock_data

    def _load_stock_data_single(
        self, start_date: str, end_date: str, permno_list, limit: int = None
    ) -> pd.DataFrame:
        """Load data in single query."""
        # Convert to SQL IN clause
        permno_str = ",".join(map(str, permno_list))

        query = f"""
        SELECT
            date,
            permno,
            ABS(prc) AS price_close_crsp,
            ret AS return_daily_crsp,
            shrout AS shares_outstanding_crsp,
            cusip
        FROM crsp.dsf
        WHERE date BETWEEN '{start_date}' AND '{end_date}'
            AND permno IN ({permno_str})
            AND prc IS NOT NULL
            AND shrout IS NOT NULL
            AND ABS(prc) > 0
        ORDER BY date, permno
        """

        try:
            df = self.db.raw_sql(query)
            df["date"] = pd.to_datetime(df["date"])
            df["shares_outstanding_crsp"] *= 1000
            print(f"{len(df):,} records")
            return df
        except Exception as e:
            print(f"    Error loading stock base data: {e}")
            return pd.DataFrame()

    def _load_sp500_permnos(self, start_date="2010-01-01", end_date="2010-12-31"):
        """Load unique PERMNOs from S&P 500 constituents first."""

        query = f"""
        SELECT DISTINCT permno
        FROM crsp_a_indexes.dsp500list_v2  
        WHERE mbrstartdt <= '{end_date}'
        AND (mbrenddt >= '{start_date}' OR mbrenddt IS NULL)
        """

        permno_df = self.db.raw_sql(query)
        unique_permnos = permno_df["permno"].tolist()

        print(f"{len(unique_permnos):,} PERMNOs")

        return unique_permnos

    def load_sp500_constituents(
        self, start_date: str = "1996-01-04", end_date: str = None
    ) -> pd.DataFrame:
        """Load S&P 500 membership periods from CRSP."""

        query = f"""
        SELECT 
            permno,
            mbrstartdt AS index_member_start_date,
            mbrenddt AS index_member_end_date,
            mbrflg
        FROM crsp_a_indexes.dsp500list_v2
        WHERE (mbrenddt >= '{start_date}' OR mbrenddt IS NULL)
            AND mbrstartdt <= '{end_date}'
        ORDER BY permno, mbrstartdt
        """

        try:
            df = self.db.raw_sql(query)

            df["index_member_start_date"] = pd.to_datetime(
                df["index_member_start_date"]
            )
            df["index_member_end_date"] = pd.to_datetime(df["index_member_end_date"])

            return df

        except Exception as e:
            print(f"Error loading S&P 500 membership data: {e}")
            return pd.DataFrame()

    def load_shrout_and_price_compustat(
        self,
        gvkeys: List[int],
        start_date: str = "1996-01-04",
        end_date: str = None,
    ) -> pd.DataFrame:
        """Load Shares Outstanding and closing price from Compustat."""

        gvkey_list = self._format_gvkey_list(gvkeys)

        query = f"""
            SELECT
                datadate AS date,
                gvkey,
                cshoc AS shares_outstanding_compustat,
                prccd AS price_close_compustat,
                cshoc * prccd AS market_cap_compustat
            FROM comp_na_daily_all.sec_dprc
            WHERE datadate BETWEEN '{start_date}' AND '{end_date}'
                AND gvkey IN ('{gvkey_list}')
                AND cshoc IS NOT NULL 
                AND prccd IS NOT NULL
                AND cshoc > 0
                AND prccd > 0
            ORDER BY datadate, gvkey
            """

        try:
            df = self.db.raw_sql(query)
            df["date"] = pd.to_datetime(df["date"])
            return df

        except Exception as e:
            print(f"Error loading Compustat data: {e}")
            return pd.DataFrame()

    def load_monthly_shrout_and_price_compustat(
        self,
        gvkeys: List[int],
        start_date: str = "1996-01-04",
        end_date: str = None,
    ) -> pd.DataFrame:
        """Load Monthly Shares Outstanding and closing price from Compustat."""

        gvkey_list = self._format_gvkey_list(gvkeys)

        query = f"""
            SELECT
                datadate AS date,
                cmth AS month,
                gvkey,
                cshom AS shares_outstanding_compustat_monthly,
                prccm AS price_close_compustat_monthly,
                trfm AS return_monthly_compustat,
                prccm * cshom AS market_cap_compustat_monthly
            FROM comp_na_daily_all.secm
            WHERE datadate BETWEEN '{start_date}' AND '{end_date}'
                AND gvkey IN ('{gvkey_list}')
                AND cshom IS NOT NULL 
                AND prccm IS NOT NULL
                AND cshom > 0
                AND prccm > 0
            ORDER BY datadate, gvkey
            """

        try:
            df = self.db.raw_sql(query)
            df["date"] = pd.to_datetime(df["date"])
            return df

        except Exception as e:
            print(f"Error loading Monthly Compustat data: {e}")
            return pd.DataFrame()

    def load_permno_gvkey_mapping(self) -> pd.DataFrame:
        """Load PERMNO to GVKEY mapping from CCM link table."""

        query = """
            SELECT
                lpermno AS permno,
                gvkey,
                linkdt AS date_start,
                linkenddt AS date_end,
                linktype,
                linkprim
            FROM crsp.ccmxpf_linktable
            WHERE linktype IN ('LC', 'LU')
                AND linkprim IN ('P', 'C')
            ORDER BY lpermno, linkdt
            """

        try:
            df = self.db.raw_sql(query)
            print(f"{len(df):,} mappings")
            return df

        except Exception as e:
            print(f"Error loading PERMNO-GVKEY mapping: {e}")
            return pd.DataFrame()

    def load_permno_secid_mapping(self) -> pd.DataFrame:
        """Load PERMNO to SECID mapping from WRDS linking table."""

        query = """
        SELECT
            secid,
            permno,
            sdate AS date_start,
            edate AS date_end,
            score
        FROM wrdsapps_link_crsp_optionm.opcrsphist
        ORDER BY secid, permno, sdate
        """

        try:
            df = self.db.raw_sql(query)
            print(f"{len(df):,} mappings")
            return df

        except Exception as e:
            print(f"Error loading PERMNO-SECID mapping: {e}")
            return pd.DataFrame()

    def _load_single_year_volatility(
        self,
        year_secids: List[int],
        year_start: str,
        year_end: str,
        year: int,
    ) -> pd.DataFrame:
        """Load volatility surface data for specific SECIDs from year-specific tables."""
        secid_list = self._format_secid_list(year_secids)
        target_days = self._format_target_horizon_list()

        query = f"""
        SELECT
            secid,
            date,
            days AS term,
            delta,
            cp_flag AS option_type,
            impl_strike,
            impl_volatility,
            impl_premium,
            dispersion
        FROM optionm.vsurfd{year}
        WHERE date BETWEEN '{year_start}' AND '{year_end}'
            AND secid IN ({secid_list})
            AND days In ({target_days})
        ORDER BY secid, date, days, delta
        """

        try:
            year_data = self.db.raw_sql(query)
            if len(year_data) > 0:
                year_data["date"] = pd.to_datetime(year_data["date"])
            return year_data
        except Exception as e:
            print(f"    ❌ Error loading {year}: {e}")
            return pd.DataFrame()

    def load_sp500_market(self, start_date: str, end_date):
        """Loads total market capitalisation of the S&P 500 Index"""

        query = f"""
            SELECT 
                caldt AS date,
                totval AS total_index_value
            FROM crsp_a_indexes.dsia
            WHERE caldt BETWEEN '{start_date}' AND '{end_date}'
            ORDER BY caldt
        """

        try:
            df = self.db.raw_sql(query)
            df["date"] = pd.to_datetime(df["date"])
            df["total_index_value"] *= 1000
            return df
        except Exception as e:
            print(f"Error loading index total values: {e}")
            return pd.DataFrame()
