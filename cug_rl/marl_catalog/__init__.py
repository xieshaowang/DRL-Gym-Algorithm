"""Searchable catalogue of widely used multi-agent RL algorithms."""

from .catalog import ALGORITHMS, get_algorithm, list_algorithms
from .models import Algorithm

__all__ = ["ALGORITHMS", "Algorithm", "get_algorithm", "list_algorithms"]
