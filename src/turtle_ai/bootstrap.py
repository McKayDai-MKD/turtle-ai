# src/turtle_ai/bootstrap.py
"""Download/cache model weights by initializing them once."""
from .config import CACHE_DIR


def ensure_models() -> bool:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    from .detector import TurtleDetector
    from .embedder import CarapaceEmbedder
    TurtleDetector()
    CarapaceEmbedder()
    return True
