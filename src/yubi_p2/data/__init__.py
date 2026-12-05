"""Synthetic and external data interfaces."""

from yubi_p2.data.generator import generate_universe
from yubi_p2.data.sources import CsvSource, SyntheticSource

__all__ = ["CsvSource", "SyntheticSource", "generate_universe"]
