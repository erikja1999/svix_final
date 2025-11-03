from datetime import datetime
from typing import Optional, Union
from dataclasses import dataclass


@dataclass
class DataPaths:
    """Configuration for data file paths with complete defaults"""

    yield_curve: str = "data/source/yield_curves.csv"
    date_format: str = "%Y-%m-%d"
    date_format_yield_curves: str = "%m/%d/%y"
    start_date: Optional[Union[str, datetime]] = "1996-01-04"  # Default start
    end_date: Optional[Union[str, datetime]] = None  # Default to None

    @classmethod
    def default(cls):
        """Return default paths configuration"""
        return cls()
