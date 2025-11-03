import pickle
import pandas as pd
import shutil
from typing import Optional, Any
from pathlib import Path


class CacheManager:
    """Handles all caching operations independently of data processing."""

    def __init__(self, cache_dir: str = "data/cache"):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(exist_ok=True, parents=True)

    def _generate_key(self, identifier: str, **params) -> str:
        """Generate cache key from identifier and parameters."""
        # Create a consistent string from parameters
        param_str = "_".join(f"{k}={v}" for k, v in sorted(params.items()))
        return f"{identifier}_{param_str}" if param_str else identifier

    def get(self, identifier: str, **params) -> Optional[Any]:
        """Retrieve data from cache."""
        cache_key = self._generate_key(identifier, **params)
        cache_file = self.cache_dir / f"{cache_key}.pkl"

        if cache_file.exists():
            try:
                with open(cache_file, "rb") as f:
                    data = pickle.load(f)
                print(f"Loaded from cache: {cache_file.name}")
                return data
            except Exception as e:
                print(f"Cache read error: {e}")
                return None
        return None

    def set(self, data: Any, identifier: str, **params) -> None:
        """Save data to cache."""
        cache_key = self._generate_key(identifier, **params)
        cache_file = self.cache_dir / f"{cache_key}.pkl"

        try:
            with open(cache_file, "wb") as f:
                pickle.dump(data, f)
            print(f"Saved to cache: {cache_file.name}")
        except Exception as e:
            print(f"Cache write error: {e}")

    def append(self, new_data: pd.DataFrame, identifier: str, **params) -> bool:
        """
        Append DataFrame to existing cache file without loading entire file into memory.
        """
        cache_key = self._generate_key(identifier, **params)
        cache_file = self.cache_dir / f"{cache_key}.pkl"
        temp_file = self.cache_dir / f"{cache_key}_temp.pkl"

        try:
            if cache_file.exists():
                # Read existing, combine, write to temp
                with open(cache_file, "rb") as f_in:
                    existing_data = pickle.load(f_in)

                combined_data = pd.concat([existing_data, new_data], ignore_index=True)

                with open(temp_file, "wb") as f_out:
                    pickle.dump(combined_data, f_out)

                # Replace original with temp file
                shutil.move(str(temp_file), str(cache_file))
                print(f"Appended {len(new_data):,} records to cache: {cache_file.name}")

                # Clean up memory
                del existing_data, combined_data
                return True
            else:
                # No existing file, just save new data
                self.set(new_data, identifier, **params)
                return True

        except Exception as e:
            print(f"Cache append error: {e}")
            if temp_file.exists():
                temp_file.unlink()
            return False

    def exists(self, identifier: str, **params) -> bool:
        """Check if cache exists."""
        cache_key = self._generate_key(identifier, **params)
        cache_file = self.cache_dir / f"{cache_key}.pkl"
        return cache_file.exists()

    def get_cache_metadata(self, identifier: str, **params) -> dict:
        """Get basic info about cache without loading data."""
        cache_key = self._generate_key(identifier, **params)
        cache_file = self.cache_dir / f"{cache_key}.pkl"

        if not cache_file.exists():
            return {"exists": False, "size_mb": 0}

        stat = cache_file.stat()
        return {
            "exists": True,
            "size_mb": stat.st_size / (1024 * 1024),
            "modified": stat.st_mtime,
        }

    def clear(self, pattern: str = "*") -> int:
        """Clear cache files matching pattern."""
        removed = 0
        for cache_file in self.cache_dir.glob(f"{pattern}.pkl"):
            cache_file.unlink()
            removed += 1
        print(f"Removed {removed} cache files")
        return removed

    def list_caches(self) -> list:
        """List all cache files."""
        return [f.stem for f in self.cache_dir.glob("*.pkl")]

    def clear_all_caches(self) -> int:
        """Clear all cache files in the cache directory."""
        return self.clear("*")

    def get_cache_info(self) -> dict:
        """Get detailed information about all cache files."""
        cache_files = list(self.cache_dir.glob("*.pkl"))
        info = {
            "total_files": len(cache_files),
            "total_size_mb": sum(f.stat().st_size for f in cache_files) / (1024 * 1024),
            "files": {},
        }

        for cache_file in cache_files:
            stat = cache_file.stat()
            info["files"][cache_file.stem] = {
                "size_mb": stat.st_size / (1024 * 1024),
                "modified": stat.st_mtime,
            }

        return info

    def clear_dataset_cache(self, dataset_name: str, cache_type: str = "all") -> int:
        """Clear caches for a specific dataset.

        Args:
            dataset_name: Name of the dataset (e.g., 'options_total')
            cache_type: Type of cache to clear ('all', 'raw', 'processed')

        Returns:
            Number of files removed
        """
        removed = 0

        if cache_type in ["all", "raw"]:
            removed += self.clear(f"raw_{dataset_name}")

        if cache_type in ["all", "processed"]:
            removed += self.clear(f"processed_{dataset_name}*")

        return removed

    def get_dataset_cache_status(self, dataset_name: str) -> dict:
        """Get cache status for a specific dataset.

        Args:
            dataset_name: Name of the dataset (e.g., 'options_total')

        Returns:
            Dictionary with cache status for the dataset
        """
        return {
            "raw": self.exists(f"raw_{dataset_name}"),
            "processed": [
                cache
                for cache in self.list_caches()
                if cache.startswith(f"processed_{dataset_name}")
            ],
        }
