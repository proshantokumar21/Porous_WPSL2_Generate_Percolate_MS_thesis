"""
Percolation module for WPSL2 project.

This module provides percolation analysis capabilities including:
- UnionFind data structure for efficient connectivity tracking
- Percolator class for Newman-Ziff algorithm implementation
- Parallel processing capabilities
"""

# Import the UnionFind class from the compiled Cython wrapper
from .unionfind_wrapper import UnionFind

# Import main percolation classes
from .percolator import Percolator
from .parallel_percolator import ParallelPercolator
from .preprocessor import Preprocessor

__all__ = [
    'UnionFind',
    'Percolator', 
    'ParallelPercolator',
    'Preprocessor'
]