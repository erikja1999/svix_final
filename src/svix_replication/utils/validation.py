import logging

import pandas as pd


class CalculationNotPossible(Exception):
    """Raised when any step in the VIX/SVIX workflow cannot complete."""

    def __init__(self, reason: str, severe: bool = False):
        super().__init__(reason)
        self.severe = severe


class SkipLogger:
    """Consolidated tracker for skips, large-exdate events, and min-days exclusions."""

    def __init__(self):
        self.events = []  # list of tuples: (date, terms, reason, severe)
        self.counts = {}

    def log(self, date: pd.Timestamp, term: int, reason: str, severe: bool = False):
        self.events.append((date, term, reason, severe))
        self.counts[reason] = self.counts.get(reason, 0) + 1
        level = logging.ERROR if severe else logging.INFO
        logging.log(
            level, f"{date.date()} for term {term}: {reason}, (severe={severe})"
        )

    def summary(self):
        return {
            "total_events": len(self.events),
            "counts_by_reason": dict(self.counts),
            "events": self.events,
        }

    def reset(self):
        self.events.clear()
        self.counts.clear()
