"""
Data structures and utilities for WPSL2 lattice processing.
"""

import numpy as np
from typing import List, Dict, Any, NamedTuple
from numba import jit


# Constants for lattice array indexing
x_left = 0
x_right = 1
y_bottom = 2
y_top = 3
x_len = 4
y_len = 5
area = 6

# Constants for neighbor indexing
lneighbors = 0
rneighbors = 1
bneighbors = 2
tneighbors = 3
allneighbors = 4


class LatticeInfo(NamedTuple):
    """Structured lattice information."""
    lattice_id: int
    seed: int
    lattice_size: int  # Size of the lattice (number of nodes)
    bonds: List[List[int]]
    periodic_bonds: List[List[int]]
    left_boundary: List[int]
    right_boundary: List[int]
    bottom_boundary: List[int]
    top_boundary: List[int]
    areas: List[float]  # Node areas - NEW FIELD
    time: int
    discard_prob: float
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            'id': np.uint16(self.lattice_id),
            'seed': np.uint64(self.seed),
            'lattice_size': np.uint32(self.lattice_size),
            'bonds': np.array(self.bonds, dtype=np.uint32),
            'periodic_bonds': np.array(self.periodic_bonds, dtype=np.uint32),
            'left_boundary': np.array(self.left_boundary, dtype=np.uint32),
            'right_boundary': np.array(self.right_boundary, dtype=np.uint32),
            'bottom_boundary': np.array(self.bottom_boundary, dtype=np.uint32),
            'top_boundary': np.array(self.top_boundary, dtype=np.uint32),
            'areas': np.array(self.areas, dtype=np.float32),  # Area of each node
            'time': np.uint32(self.time),
            'discard_prob': np.float32(self.discard_prob)
        }


@jit(nopython=True)
def weighted_choice_numba(areas, random_val):
    """Fast weighted choice using numba for area-weighted selection."""
    cumsum = 0.0
    total = areas.sum()
    target = random_val * total
    
    for i in range(len(areas)):
        cumsum += areas[i]
        if cumsum >= target:
            return i
    return len(areas) - 1


def bonds_list_optimized(adjacency_sets):
    """Create bonds list from adjacency sets - optimized version."""
    bonds = []
    processed = set()
    
    for i, neighbors in enumerate(adjacency_sets):
        for neighbor in neighbors:
            # Ensure we don't add the same bond twice
            bond = tuple(sorted([i, neighbor]))
            if bond not in processed and bond[0] != bond[1]:
                bonds.append(list(bond))
                processed.add(bond)
    
    return bonds


def boundary_nodes(lattice):
    """Extract boundary nodes from lattice."""
    left_boundary = []
    right_boundary = []
    bottom_boundary = []
    top_boundary = []
    
    epsilon = 1e-9
    
    for i, block in enumerate(lattice):
        # Left boundary (x_left == 0)
        if abs(block[x_left]) < epsilon:
            left_boundary.append(i)
        
        # Right boundary (x_right == 1)
        if abs(block[x_right] - 1.0) < epsilon:
            right_boundary.append(i)
        
        # Bottom boundary (y_bottom == 0)
        if abs(block[y_bottom]) < epsilon:
            bottom_boundary.append(i)
        
        # Top boundary (y_top == 1)
        if abs(block[y_top] - 1.0) < epsilon:
            top_boundary.append(i)
    
    return left_boundary, right_boundary, bottom_boundary, top_boundary


def periodic_bonds(lattice, left_boundary, right_boundary, bottom_boundary, top_boundary):
    """Create periodic bonds for toroidal topology."""
    periodic_bonds_list = []
    
    # Left-right periodic bonds
    for left_node in left_boundary:
        for right_node in right_boundary:
            left_block = lattice[left_node]
            right_block = lattice[right_node]
            
            # Check if y-coordinates overlap
            if (left_block[y_bottom] < right_block[y_top] and 
                left_block[y_top] > right_block[y_bottom]):
                periodic_bonds_list.append([left_node, right_node])
    
    # Bottom-top periodic bonds
    for bottom_node in bottom_boundary:
        for top_node in top_boundary:
            bottom_block = lattice[bottom_node]
            top_block = lattice[top_node]
            
            # Check if x-coordinates overlap
            if (bottom_block[x_left] < top_block[x_right] and 
                bottom_block[x_right] > top_block[x_left]):
                periodic_bonds_list.append([bottom_node, top_node])
    
    return periodic_bonds_list
