import time
from contextlib import contextmanager
from collections import defaultdict

from ..config import ReplicationConfig


class Timer:
    """Simple timing utility to record durations of named code sections."""

    def __init__(self, config: ReplicationConfig):
        self.config = config
        self.registry: defaultdict[str, float] = self.config.timing

    @contextmanager
    def timer(self, bucket: str):
        """Context manager to time a code block and accumulate into registry.

        Args:
            bucket: Name of the timing bucket.
        """
        start = time.perf_counter()
        try:
            yield
        finally:
            elapsed = time.perf_counter() - start
            self.registry[bucket] += elapsed

    def reset(self):
        """Reset all timing buckets to zero."""
        for key in list(self.registry.keys()):
            self.registry[key] = 0.0

    def pretty_print(self, minimum: float = 0.0):
        """Print all timing buckets whose elapsed time exceeds the given minimum.

        Args:
            minimum: Skip buckets with total time <= minimum.
        """
        for bucket, total in self.registry.items():
            if total > minimum:
                print(f"{bucket:<35s} {total:8.4f} sec")
