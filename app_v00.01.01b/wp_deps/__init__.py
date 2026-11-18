"""WP-08 dependency check and redownload (implements app/contracts/deps.py)."""
from .fetchers import RealFetcher
from .manager import DependencyManagerImpl, create_manager, load_manifest

__all__ = ["DependencyManagerImpl", "RealFetcher", "create_manager", "load_manifest"]
