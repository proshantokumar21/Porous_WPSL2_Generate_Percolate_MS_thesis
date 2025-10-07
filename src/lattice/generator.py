"""
Lattice generator with area recording for WPSL2_Generate_Percolate.
Modified to record node areas and store locally.
"""

import os
import gzip
import pickle
import secrets
import numpy as np
from typing import List, Dict
from .data_structures import *

NUM_LATTICE_PER_BATCH = 1000

class LatticeGenerator:
    """Lattice generator with area recording."""
    
    def __init__(self, times: List[int], discard_prob: float, save_dir: str):
        self.times = times
        self.discard_prob = discard_prob
        self.save_dir = save_dir
    
    def generate_database_optimized(self, times: List[int], lattice_id: int, 
                                   discard_prob: float = 0, seed=None, save_dir: str = ""):
        """Generate lattice with area recording."""
        
        # Generate seed if not provided
        if seed is None:
            seed = secrets.randbits(64)
        
        # Create RNG with the seed
        rng = np.random.Generator(np.random.PCG64(seed))
        
        time = max(times)
        total_num_of_blocks = 3 * time + 1

        # Use float32 for memory efficiency
        lattice = np.zeros((total_num_of_blocks, 7), dtype=np.float32)
        
        # Use the same neighbor structure as original but with sets for efficiency
        neighbors = [[set(), set(), set(), set(), set()] for _ in range(total_num_of_blocks)]
        
        # Initialize first block
        lattice[0] = [0, 1, 0, 1, 1, 1, 1]  # [x_left, x_right, y_bottom, y_top, x_len, y_len, area]
        current_lattice_size = 1

        # Pre-generate all random numbers
        random_x = rng.random(time).astype(np.float32)
        random_y = rng.random(time).astype(np.float32)
        random_selection = rng.random(time).astype(np.float32)
        random_discard = rng.random(time).astype(np.float32) if discard_prob > 0 else None

        for t in range(time):
            # Fast area-weighted selection using numba
            areas = lattice[:current_lattice_size, area].astype(np.float64)
            selected_id = weighted_choice_numba(areas, random_selection[t])
            selected_block = lattice[selected_id]

            # Calculate division coordinates
            num_x = selected_block[x_left] + random_x[t] * selected_block[x_len]
            num_y = selected_block[y_bottom] + random_y[t] * selected_block[y_len]

            # Calculate new block dimensions
            hor_length_1 = num_x - selected_block[x_left]
            hor_length_2 = selected_block[x_right] - num_x
            ver_length_1 = num_y - selected_block[y_bottom]
            ver_length_2 = selected_block[y_top] - num_y

            # Decide whether to discard top right block
            should_discard = (discard_prob > 0 and random_discard[t] < discard_prob) # type: ignore

            if should_discard:
                current_lattice_size = self._process_discard_case(
                    lattice, neighbors, selected_id, current_lattice_size,
                    num_x, num_y, hor_length_1, hor_length_2, ver_length_1, ver_length_2
                )
            else:
                current_lattice_size = self._process_no_discard_case(
                    lattice, neighbors, selected_id, current_lattice_size,
                    num_x, num_y, hor_length_1, hor_length_2, ver_length_1, ver_length_2
                )

            # Save data at specified time points
            if t + 1 in times:
                self.save_lattice_data_optimized(lattice, neighbors, current_lattice_size, lattice_id, 
                                               seed, t + 1, discard_prob, save_dir)

    def _process_discard_case(self, lattice, neighbors, selected_id, current_lattice_size,
                             num_x, num_y, hor_length_1, hor_length_2, ver_length_1, ver_length_2):
        """Process discard case and return new lattice size."""
        selected_block = lattice[selected_id]
        
        # Create 2 new blocks (discard top right)
        
        # Bottom right block
        lattice[current_lattice_size] = [
            num_x, selected_block[x_right], selected_block[y_bottom], num_y,
            hor_length_2, ver_length_1, hor_length_2 * ver_length_1
        ]
        neighbors[current_lattice_size] = [set([selected_id]), set(), set(), set(), set()]

        # Top left block
        lattice[current_lattice_size + 1] = [
            selected_block[x_left], num_x, num_y, selected_block[y_top],
            hor_length_1, ver_length_2, hor_length_1 * ver_length_2
        ]
        neighbors[current_lattice_size + 1] = [set(), set(), set([selected_id]), set(), set()]

        # Update selected block (bottom left)
        lattice[selected_id] = [
            selected_block[x_left], num_x, selected_block[y_bottom], num_y,
            hor_length_1, ver_length_1, hor_length_1 * ver_length_1
        ]

        # Save the previous neighbors and update
        parent_neighbors_left = list(neighbors[selected_id][lneighbors])
        parent_neighbors_right = list(neighbors[selected_id][rneighbors])
        parent_neighbors_bottom = list(neighbors[selected_id][bneighbors])
        parent_neighbors_top = list(neighbors[selected_id][tneighbors])

        # Reset neighbors of selected block
        neighbors[selected_id] = [set(), set([current_lattice_size]), 
                                set(), set([current_lattice_size + 1]), set()]

        # Process neighbors
        self._process_neighbors_discard(lattice, neighbors, selected_id, current_lattice_size,
                                      parent_neighbors_left, parent_neighbors_right,
                                      parent_neighbors_bottom, parent_neighbors_top)

        return current_lattice_size + 2

    def _process_no_discard_case(self, lattice, neighbors, selected_id, current_lattice_size,
                                num_x, num_y, hor_length_1, hor_length_2, ver_length_1, ver_length_2):
        """Process no discard case and return new lattice size."""
        selected_block = lattice[selected_id]
        
        # Create 3 new blocks - following original algorithm
        
        # Bottom right block
        lattice[current_lattice_size] = [
            num_x, selected_block[x_right], selected_block[y_bottom], num_y,
            hor_length_2, ver_length_1, hor_length_2 * ver_length_1
        ]
        neighbors[current_lattice_size] = [set([selected_id]), set(), set(),
                                         set([current_lattice_size + 1]), set()]

        # Top right block
        lattice[current_lattice_size + 1] = [
            num_x, selected_block[x_right], num_y, selected_block[y_top],
            hor_length_2, ver_length_2, hor_length_2 * ver_length_2
        ]
        neighbors[current_lattice_size + 1] = [set([current_lattice_size + 2]), set(),
                                             set([current_lattice_size]), set(), set()]

        # Top left block
        lattice[current_lattice_size + 2] = [
            selected_block[x_left], num_x, num_y, selected_block[y_top],
            hor_length_1, ver_length_2, hor_length_1 * ver_length_2
        ]
        neighbors[current_lattice_size + 2] = [set(), set([current_lattice_size + 1]),
                                             set([selected_id]), set(), set()]

        # Update selected block (bottom left)
        lattice[selected_id] = [
            selected_block[x_left], num_x, selected_block[y_bottom], num_y,
            hor_length_1, ver_length_1, hor_length_1 * ver_length_1
        ]

        # Save the previous neighbors and update according to original algorithm
        parent_neighbors_left = list(neighbors[selected_id][lneighbors])
        parent_neighbors_right = list(neighbors[selected_id][rneighbors])
        parent_neighbors_bottom = list(neighbors[selected_id][bneighbors])
        parent_neighbors_top = list(neighbors[selected_id][tneighbors])

        # Reset neighbors of selected block
        neighbors[selected_id] = [set(), set([current_lattice_size]),
                                set(), set([current_lattice_size + 2]), set()]

        # Process neighbors according to original algorithm
        self._process_neighbors_no_discard(lattice, neighbors, selected_id, current_lattice_size,
                                         parent_neighbors_left, parent_neighbors_right,
                                         parent_neighbors_bottom, parent_neighbors_top)

        return current_lattice_size + 3

    def _process_neighbors_discard(self, lattice, neighbors, selected_id, current_lattice_size,
                                  parent_neighbors_left, parent_neighbors_right,
                                  parent_neighbors_bottom, parent_neighbors_top):
        """Process neighbors for discard case."""
        
        # Left neighbors check
        for idx in parent_neighbors_left:
            if lattice[idx][y_bottom] < lattice[selected_id][y_top]:
                neighbors[selected_id][lneighbors].add(idx)
                neighbors[idx][rneighbors].add(selected_id)
            else:
                neighbors[idx][rneighbors].discard(selected_id)

            if lattice[idx][y_top] > lattice[selected_id][y_top]:
                neighbors[current_lattice_size + 1][lneighbors].add(idx)
                neighbors[idx][rneighbors].add(current_lattice_size + 1)

        # Right neighbors check
        for idx in parent_neighbors_right:
            neighbors[idx][lneighbors].discard(selected_id)
            if lattice[idx][y_bottom] < lattice[current_lattice_size][y_top]:
                neighbors[current_lattice_size][rneighbors].add(idx)
                neighbors[idx][lneighbors].add(current_lattice_size)

        # Bottom neighbors check
        for idx in parent_neighbors_bottom:
            if lattice[idx][x_left] < lattice[selected_id][x_right]:
                neighbors[selected_id][bneighbors].add(idx)
                neighbors[idx][tneighbors].add(selected_id)
            else:
                neighbors[idx][tneighbors].discard(selected_id)

            if lattice[idx][x_right] > lattice[selected_id][x_right]:
                neighbors[current_lattice_size][bneighbors].add(idx)
                neighbors[idx][tneighbors].add(current_lattice_size)

        # Top neighbors check
        for idx in parent_neighbors_top:
            neighbors[idx][bneighbors].discard(selected_id)
            if lattice[idx][x_left] < lattice[current_lattice_size + 1][x_right]:
                neighbors[current_lattice_size + 1][tneighbors].add(idx)
                neighbors[idx][bneighbors].add(current_lattice_size + 1)

    def _process_neighbors_no_discard(self, lattice, neighbors, selected_id, current_lattice_size,
                                     parent_neighbors_left, parent_neighbors_right,
                                     parent_neighbors_bottom, parent_neighbors_top):
        """Process neighbors for no discard case."""
        
        # Left neighbors check
        for idx in parent_neighbors_left:
            if lattice[idx][y_bottom] < lattice[selected_id][y_top]:
                neighbors[selected_id][lneighbors].add(idx)
                neighbors[idx][rneighbors].add(selected_id)
            else:
                neighbors[idx][rneighbors].discard(selected_id)

            if lattice[idx][y_top] > lattice[selected_id][y_top]:
                neighbors[current_lattice_size + 2][lneighbors].add(idx)
                neighbors[idx][rneighbors].add(current_lattice_size + 2)

        # Right neighbors check
        for idx in parent_neighbors_right:
            neighbors[idx][lneighbors].discard(selected_id)
            if lattice[idx][y_bottom] < lattice[current_lattice_size][y_top]:
                neighbors[current_lattice_size][rneighbors].add(idx)
                neighbors[idx][lneighbors].add(current_lattice_size)

            if lattice[idx][y_top] > lattice[current_lattice_size][y_top]:
                neighbors[current_lattice_size + 1][rneighbors].add(idx)
                neighbors[idx][lneighbors].add(current_lattice_size + 1)

        # Bottom neighbors check
        for idx in parent_neighbors_bottom:
            if lattice[idx][x_left] < lattice[selected_id][x_right]:
                neighbors[selected_id][bneighbors].add(idx)
                neighbors[idx][tneighbors].add(selected_id)
            else:
                neighbors[idx][tneighbors].discard(selected_id)

            if lattice[idx][x_right] > lattice[selected_id][x_right]:
                neighbors[current_lattice_size][bneighbors].add(idx)
                neighbors[idx][tneighbors].add(current_lattice_size)

        # Top neighbors check
        for idx in parent_neighbors_top:
            neighbors[idx][bneighbors].discard(selected_id)
            if lattice[idx][x_left] < lattice[current_lattice_size + 2][x_right]:
                neighbors[current_lattice_size + 2][tneighbors].add(idx)
                neighbors[idx][bneighbors].add(current_lattice_size + 2)

            if lattice[idx][x_right] > lattice[current_lattice_size + 2][x_right]:
                neighbors[current_lattice_size + 1][tneighbors].add(idx)
                neighbors[idx][bneighbors].add(current_lattice_size + 1)

    def save_lattice_data_optimized(self, lattice, neighbors, current_size, lattice_id, seed, time_step, 
                                   discard_prob, save_dir):
        """Save lattice data efficiently with areas."""
        
        # Convert sets back to lists and create allneighbors
        temp_neighbors = []
        for i in range(current_size):
            block_neighbors = [
                list(neighbors[i][lneighbors]),
                list(neighbors[i][rneighbors]),
                list(neighbors[i][bneighbors]),
                list(neighbors[i][tneighbors]),
                []
            ]
            # Create allneighbors
            all_neighbors = (block_neighbors[lneighbors] + block_neighbors[rneighbors] + 
                            block_neighbors[bneighbors] + block_neighbors[tneighbors])
            block_neighbors[allneighbors] = list(set(all_neighbors))
            temp_neighbors.append(block_neighbors)
        
        # Create bonds using the optimized function but with converted adjacency
        adjacency_sets = [set(neighbor[allneighbors]) for neighbor in temp_neighbors]
        bonds = bonds_list_optimized(adjacency_sets)
        
        # Get boundary nodes
        temp_lattice = lattice[:current_size]
        left_boundary, right_boundary, bottom_boundary, top_boundary = boundary_nodes(temp_lattice)
        
        # Get periodic bonds
        periodic_bonds_list = periodic_bonds(temp_lattice, left_boundary, right_boundary, 
                                           bottom_boundary, top_boundary)
        # Extract areas from lattice
        areas = lattice[:current_size, area].tolist()
        
        # Create optimized data structure
        lattice_info = LatticeInfo(
            lattice_id=lattice_id,
            seed=seed,
            lattice_size=current_size,
            bonds=bonds,
            periodic_bonds=periodic_bonds_list,
            left_boundary=left_boundary,
            right_boundary=right_boundary,
            bottom_boundary=bottom_boundary,
            top_boundary=top_boundary,
            areas=areas, 
            time=time_step,
            discard_prob=discard_prob
        )
        
        # Create directory structure
        batch_dir = f"{save_dir}/time_{time_step}/discard_{discard_prob}/batch_{lattice_id // NUM_LATTICE_PER_BATCH}"
        os.makedirs(batch_dir, exist_ok=True)
        
        # Save with compression
        filename = f"{batch_dir}/wpsl2_lattice_info_time_{time_step}_id_{lattice_id}_discard_prob_{discard_prob}.pkl"
        
        with gzip.open(filename + '.gz', 'wb') as f:
            pickle.dump(lattice_info.to_dict(), f)

    def generate_lattice(self, lattice_id: int, seed=None):
        """Generate lattice for a specific batch ID."""
        return self.generate_database_optimized(self.times, lattice_id, self.discard_prob, seed, self.save_dir)
