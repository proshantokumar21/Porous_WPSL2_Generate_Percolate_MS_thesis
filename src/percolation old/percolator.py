"""
This module implements the Percolator class. It performs percolation using the Newman-Ziff algorithm.
"""
from typing import List, Tuple
import os
import pickle
import gzip
import numpy as np
from scipy.special import gammaln, comb
import numba
from networkx.utils import UnionFind as nx_UnionFind
from .unionfind import UnionFind

rng = np.random.Generator(np.random.PCG64())

# Load logarithm values for entropy calculations
def load_log_n_factorial():
    path = "data/cached/log_n_factorial.npy"
    if os.path.exists(path):
        return np.load(path)
    else:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        log_fact = gammaln(np.arange(1, 3200000 + 2, dtype=np.float64))
        np.save(path, log_fact)
        return log_fact
    
# @numba.njit(cache=False)
# def uf_make(n: int, initial_weights: np.ndarray):
#     """
#     Initializes the Union-Find data structures.
#     """
#     parent = np.arange(n, dtype=np.int64)
#     rank = np.zeros(n, dtype=np.int64)
#     weights = initial_weights.copy()
#     return parent, rank, weights

# @numba.njit(cache=False)
# def uf_find(parent: np.ndarray, i: int) -> int:
#     """
#     Finds the root of the set containing element 'i' with path compression.
#     """
#     if parent[i] != i:
#         parent[i] = uf_find(parent, parent[i])
#     return parent[i]

# @numba.njit(cache=False)
# def uf_union(parent: np.ndarray, rank: np.ndarray, weights: np.ndarray, i: int, j: int) -> bool:
#     """
#     Unites the sets containing elements 'i' and 'j'.
#     """
#     root_i = uf_find(parent, i)
#     root_j = uf_find(parent, j)

#     if root_i == root_j:
#         return False

#     if rank[root_i] < rank[root_j]:
#         parent[root_i] = root_j
#         weights[root_j] += weights[root_i]
#     elif rank[root_i] > rank[root_j]:
#         parent[root_j] = root_i
#         weights[root_i] += weights[root_j]
#     else:
#         parent[root_j] = root_i
#         rank[root_i] += 1
#         weights[root_i] += weights[root_j]

#     return True

# @numba.njit(cache=False)
# def uf_connected(parent: np.ndarray, i: int, j: int) -> bool:
#     """
#     Checks whether elements 'i' and 'j' are in the same set.
#     """
#     return uf_find(parent, i) == uf_find(parent, j)

# @numba.njit(cache=False)
# def uf_cluster_weight(parent: np.ndarray, weights: np.ndarray, i: int) -> float:
#     """
#     Returns the total weight of the cluster that contains element 'i'.
#     """
#     root = uf_find(parent, i)
#     return weights[root]

# def warm_up():
#     dummy_n = 4
#     dummy_weights = np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float64)
#     parent, rank, weights = uf_make(dummy_n, dummy_weights)
#     uf_find(parent, 0)
#     uf_union(parent, rank, weights, 0, 1)

# Optimized version using numba and cached log factorials
@numba.jit(nopython=True, cache=True)
def convolution_numba(Q, N, p_values, log_n_factorial):
    """
    Numba-optimized convolution using cached log factorials.
    """
    Q = np.asarray(Q, dtype=np.float64)
    p_values = np.asarray(p_values, dtype=np.float64)
    
    Qp = np.zeros_like(p_values, dtype=np.float64)
    
    for i in range(len(p_values)):
        p = p_values[i]
        
        # Handle edge cases
        if p == 0.0:
            Qp[i] = Q[0]
            continue
        elif p == 1.0:
            Qp[i] = Q[N]
            continue
            
        # Precompute log terms
        log_p = np.log(p)
        log_1minus_p = np.log(1.0 - p)
        
        # Calculate weighted sum using cached log factorials
        weighted_sum = 0.0
        max_log = -np.inf
        
        # First pass: find maximum log value for numerical stability
        for n in range(N + 1):
            if Q[n] > 0:
                # Log binomial coefficient using cached factorials
                log_binom = log_n_factorial[N] - log_n_factorial[n] - log_n_factorial[N - n]
                log_weight = log_binom + n * log_p + (N - n) * log_1minus_p
                log_term = np.log(Q[n]) + log_weight
                if log_term > max_log:
                    max_log = log_term
        
        # Second pass: calculate sum with numerical stability
        if np.isfinite(max_log):
            for n in range(N + 1):
                if Q[n] > 0:
                    log_binom = log_n_factorial[N] - log_n_factorial[n] - log_n_factorial[N - n]
                    log_weight = log_binom + n * log_p + (N - n) * log_1minus_p
                    log_term = np.log(Q[n]) + log_weight
                    weighted_sum += np.exp(log_term - max_log)
            
            Qp[i] = np.exp(max_log) * weighted_sum
        else:
            Qp[i] = 0.0
    
    return Qp

# Vectorized version for small N
@numba.jit(nopython=True, cache=True)
def convolution_vectorized(Q, N, p_values, log_n_factorial):
    """
    Vectorized convolution for better performance with small N.
    """
    Q = np.asarray(Q, dtype=np.float64)
    p_values = np.asarray(p_values, dtype=np.float64)
    
    Qp = np.zeros_like(p_values, dtype=np.float64)
    n_values = np.arange(N + 1, dtype=np.int64)
    
    # Precompute log binomial coefficients
    log_binom_coeff = (log_n_factorial[N] - log_n_factorial[n_values] - 
                      log_n_factorial[N - n_values])
    
    # Precompute log Q (handle zeros)
    log_Q = np.where(Q > 0, np.log(Q), -np.inf)
    
    for i in range(len(p_values)):
        p = p_values[i]
        
        if p == 0.0:
            Qp[i] = Q[0]
            continue
        elif p == 1.0:
            Qp[i] = Q[N]
            continue
        
        # Vectorized calculation
        log_p_terms = n_values * np.log(p)
        log_1minus_p_terms = (N - n_values) * np.log(1.0 - p)
        log_weights = log_binom_coeff + log_p_terms + log_1minus_p_terms
        log_terms = log_Q + log_weights
        
        # Use logsumexp equivalent
        finite_mask = np.isfinite(log_terms)
        if np.any(finite_mask):
            max_log = np.max(log_terms[finite_mask])
            exp_terms = np.exp(log_terms - max_log)
            Qp[i] = np.exp(max_log) * np.sum(exp_terms[finite_mask])
        else:
            Qp[i] = 0.0
    
    return Qp

# Parallel version for large datasets
@numba.jit(nopython=True, cache=True)
def convolution_parallel(Q, N, p_values, log_n_factorial):
    """
    Parallel convolution for large p_values arrays.
    """
    Q = np.asarray(Q, dtype=np.float64)
    p_values = np.asarray(p_values, dtype=np.float64)
    
    Qp = np.zeros_like(p_values, dtype=np.float64)
    
    for i in numba.prange(len(p_values)):
        p = p_values[i]
        
        if p == 0.0:
            Qp[i] = Q[0]
            continue
        elif p == 1.0:
            Qp[i] = Q[N]
            continue
            
        log_p = np.log(p)
        log_1minus_p = np.log(1.0 - p)
        
        weighted_sum = 0.0
        max_log = -np.inf
        
        # Find maximum for numerical stability
        for n in range(N + 1):
            if Q[n] > 0:
                log_binom = log_n_factorial[N] - log_n_factorial[n] - log_n_factorial[N - n]
                log_weight = log_binom + n * log_p + (N - n) * log_1minus_p
                log_term = np.log(Q[n]) + log_weight
                if log_term > max_log:
                    max_log = log_term
        
        # Calculate sum
        if np.isfinite(max_log):
            for n in range(N + 1):
                if Q[n] > 0:
                    log_binom = log_n_factorial[N] - log_n_factorial[n] - log_n_factorial[N - n]
                    log_weight = log_binom + n * log_p + (N - n) * log_1minus_p
                    log_term = np.log(Q[n]) + log_weight
                    weighted_sum += np.exp(log_term - max_log)
            
            Qp[i] = np.exp(max_log) * weighted_sum
        else:
            Qp[i] = 0.0
    
    return Qp

# Main convolution function that chooses the best method
def convolution(Q, N, p_values):
    """
    Optimized convolution function that automatically selects the best method.
    """
    # Load LOG_N_FACTORIAL locally to avoid multiprocessing issues
    try:
        log_n_factorial = load_log_n_factorial()
    except Exception as e:
        print(f"Error loading log factorials: {e}")
        # Fallback: use scipy.special.gammaln directly (slower but safer)
        log_n_factorial = gammaln(np.arange(1, N + 2, dtype=np.float64))
    
    # Choose method based on problem size
    if len(p_values) > 1000 and N < 10000:
        return convolution_parallel(Q, N, p_values, log_n_factorial)
    elif N < 50000:
        return convolution_vectorized(Q, N, p_values, log_n_factorial)
    else:
        return convolution_numba(Q, N, p_values, log_n_factorial)
    

# LOG_N_FACTORIAL = load_log_n_factorial()  # Remove global variable

class Percolator:
    """
    Percolator class to perform percolation using the Newman-Ziff algorithm.
    """
    def __init__(self, lattice_data: str):
        self.lattice_info = self._input_lattice(lattice_data)
        self.nodes = int(self.lattice_info['lattice_size'])
        self.bonds = list(map(tuple, self.lattice_info['bonds']))
        self.periodic_bonds = list(map(tuple, self.lattice_info['periodic_bonds']))
        self.left_boundary = self.lattice_info['left_boundary']
        self.right_boundary = self.lattice_info['right_boundary']
        self.bottom_boundary = self.lattice_info['bottom_boundary']
        self.top_boundary = self.lattice_info['top_boundary']
        self.areas = np.array(self.lattice_info['areas'], dtype=np.float64)
        self.norm_areas = self.areas / np.sum(self.areas) # Normalize areas
        # self.time = self.lattice_info['time']
        # self.discard_prob = self.lattice_info['discard_prob']

        # Merge the bonds list with periodic bonds list
        self.all_bonds = self.bonds + self.periodic_bonds
        self.num_bonds = len(self.all_bonds)

        # Uniform weights for spanning analysis
        self.uniform_weights = np.ones(self.nodes, dtype=np.float64)

    def _input_lattice(self, lattice_data: str) -> List[List[int]]:
        """Load lattice data from a file.
        
        The lattice data is a pkl.gz file
        containing a dictionary with lattice information.
        The dictionary has following structure:
        {
            'id': lattice_id,
            'seed': seed for lattice generation,
            'lattice_size': number of sites (nodes) in the lattice,
            'bonds': list of bonds (excluding periodic) in the lattice,
            'periodic_bonds': list of periodic bonds in the lattice,
            'left_boundary': ids of nodes on the left boundary,
            'right_boundary': ids of nodes on the right boundary,
            'bottom_boundary': ids of nodes on the bottom boundary,
            'top_boundary': ids of nodes on the top boundary,
            'time': lattice generation time,
            'discard_prob': discard probability used in generation,
            'areas': list of areas for each node
        }
        """
        # Load the lattice data from a gzipped pickle file
        with gzip.open(lattice_data, 'rb') as f:
            lattice_info = pickle.load(f)

        return lattice_info
    
    def _shuffle_bonds(self, bonds: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
        """Shuffle the bonds to ensure randomness."""
        rng.shuffle(bonds)
        return bonds
    
    # def bond_percolation_first_span(self) -> float: # type: ignore
    #     """Perform percolation upto the first spanning cluster using the Newman-Ziff algorithm."""

    #     # Shuffle the bonds
    #     shuffled_bonds = self._shuffle_bonds(self.bonds)

    #     # Create a Union Find structure to detect left-right spanning clusters
    #     uf_left_right = nx_UnionFind(range(self.nodes))
    #     # Assign same root node to all left boundary nodes
    #     for node in self.left_boundary[1:]:
    #         uf_left_right.union(self.left_boundary[0], node)
    #     # Assign same root node to all right boundary nodes
    #     for node in self.right_boundary[1:]:
    #         uf_left_right.union(self.right_boundary[0], node)

    #     # Create a Union Find structure to detect bottom-top spanning clusters
    #     uf_bottom_top = nx_UnionFind(range(self.nodes))
    #     # Assign same root node to all bottom boundary nodes
    #     for node in self.bottom_boundary[1:]:
    #         uf_bottom_top.union(self.bottom_boundary[0], node)
    #     # Assign same root node to all top boundary nodes
    #     for node in self.top_boundary[1:]:
    #         uf_bottom_top.union(self.top_boundary[0], node)

    #     # Start percolation process
    #     for t, bond in enumerate(shuffled_bonds):
    #         # Union the nodes in the bond
    #         uf_left_right.union(bond[0], bond[1])
    #         uf_bottom_top.union(bond[0], bond[1])

    #         # Check if there is a spanning cluster from left to right
    #         if uf_left_right[self.left_boundary[0]] == uf_left_right[self.right_boundary[0]]:
    #             return (t+1) / self.num_bonds
            
    #         # Check if there is a spanning cluster from bottom to top
    #         if uf_bottom_top[self.bottom_boundary[0]] == uf_bottom_top[self.top_boundary[0]]:
    #             return (t+1) / self.num_bonds

    def bond_percolation_first_span(self) -> float: # type: ignore
        """Perform percolation upto the first spanning cluster using the Newman-Ziff algorithm."""

        # Shuffle the bonds
        shuffled_bonds = self._shuffle_bonds(self.bonds)

        # Create a Union Find structure to detect left-right spanning clusters
        uf_left_right = UnionFind(self.nodes, initial_weights=self.norm_areas)
        # Assign same root node to all left boundary nodes
        for node in self.left_boundary[1:]:
            uf_left_right.union(self.left_boundary[0], node)
        # Assign same root node to all right boundary nodes
        for node in self.right_boundary[1:]:
            uf_left_right.union(self.right_boundary[0], node)

        # Create a Union Find structure to detect bottom-top spanning clusters
        uf_bottom_top = UnionFind(self.nodes, initial_weights=self.norm_areas)
        # Assign same root node to all bottom boundary nodes
        for node in self.bottom_boundary[1:]:
            uf_bottom_top.union(self.bottom_boundary[0], node)
        # Assign same root node to all top boundary nodes
        for node in self.top_boundary[1:]:
            uf_bottom_top.union(self.top_boundary[0], node)

        # Start percolation process
        for t, bond in enumerate(shuffled_bonds):
            # Union the nodes in the bond
            uf_left_right.union(bond[0], bond[1])
            uf_bottom_top.union(bond[0], bond[1])

            # Check if there is a spanning cluster from left to right
            if uf_left_right[self.left_boundary[0]] == uf_left_right[self.right_boundary[0]]:
                return (t+1) / self.num_bonds
            
            # Check if there is a spanning cluster from bottom to top
            if uf_bottom_top[self.bottom_boundary[0]] == uf_bottom_top[self.top_boundary[0]]:
                return (t+1) / self.num_bonds

    # def bond_percolation_first_span(self) -> float:  # type: ignore
    #     """Perform percolation up to the first spanning cluster using the Newman-Ziff algorithm (functional Union-Find)."""

    #     shuffled_bonds = self._shuffle_bonds(self.bonds)

    #     # Initialize Union-Find for left-right detection
    #     uf_lr_parent, uf_lr_rank, uf_lr_weights = uf_make(self.nodes, self.uniform_weights)

    #     # Connect all left boundary nodes together
    #     for node in self.left_boundary[1:]:
    #         uf_union(uf_lr_parent, uf_lr_rank, uf_lr_weights, self.left_boundary[0], node)

    #     # Connect all right boundary nodes together
    #     for node in self.right_boundary[1:]:
    #         uf_union(uf_lr_parent, uf_lr_rank, uf_lr_weights, self.right_boundary[0], node)

    #     # Initialize Union-Find for bottom-top detection
    #     uf_bt_parent, uf_bt_rank, uf_bt_weights = uf_make(self.nodes, self.uniform_weights)

    #     # Connect all bottom boundary nodes together
    #     for node in self.bottom_boundary[1:]:
    #         uf_union(uf_bt_parent, uf_bt_rank, uf_bt_weights, self.bottom_boundary[0], node)

    #     # Connect all top boundary nodes together
    #     for node in self.top_boundary[1:]:
    #         uf_union(uf_bt_parent, uf_bt_rank, uf_bt_weights, self.top_boundary[0], node)

    #     # Percolation process
    #     for t, (i, j) in enumerate(shuffled_bonds):
    #         uf_union(uf_lr_parent, uf_lr_rank, uf_lr_weights, i, j)
    #         uf_union(uf_bt_parent, uf_bt_rank, uf_bt_weights, i, j)

    #         # Check if left-right spanning occurred
    #         if uf_find(uf_lr_parent, self.left_boundary[0]) == uf_find(uf_lr_parent, self.right_boundary[0]):
    #             return (t + 1) / self.num_bonds

    #         # Check if bottom-top spanning occurred
    #         if uf_find(uf_bt_parent, self.bottom_boundary[0]) == uf_find(uf_bt_parent, self.top_boundary[0]):
    #             return (t + 1) / self.num_bonds
            
    def multiple_bond_percolation_first_span(self, n: int = 1000) -> List[float]:
        """Perform spanning cluster percolation n times in parallel."""
        # warm_up()  # Warm up the Numba JIT compilation
        results = []
        for _ in range(n):
            try:
                result = self.bond_percolation_first_span()
                results.append(result)
            except Exception as e:
                print(f"Error during percolation: {e}")
        return results
    
    def _bond_percolation_thermodynamic(self):
        """Perform percolation to extract thermodynamic properties.
        We will extract following properties at each percolation step:
        - Fraction of bonds occupied (Relative link density) (RLD)
        - Largest cluster size(area) (LCS)
        - Shanon entropy of the system (Intrinsic) (Entropy) 
            H = -Σ mu_i log(mu_i)
            here, mu_i=s_i / Σ s_i, where s_i is the size(area) of the i-th cluster.        """
        # Shuffle the bonds
        shuffled_bonds = self._shuffle_bonds(self.all_bonds)

        # Create a Union Find structure to extract thermodynamic properties
        uf = UnionFind(self.nodes, initial_weights=self.norm_areas)

        # Initialize numpy arrays to store properties
        lcs = np.zeros(self.num_bonds+1, dtype=np.float64) # Largest cluster size
        entropy = np.zeros(self.num_bonds+1, dtype=np.float64) # Boltzmann entropy (not normalized)

        # Initialize the first entry for LCS, and entropy
        lcs[0] = max(self.norm_areas)  # The largest cluster size starts as the largest area
        epsilon = np.finfo(np.float64).eps
        entropy[0] = -np.sum(self.norm_areas * np.log(self.norm_areas + epsilon))
        for t, bond in enumerate(shuffled_bonds):
            # # Get the roots of the nodes in the bond we are connecting
            parent1 = uf.find(bond[0])
            parent2 = uf.find(bond[1])

            if parent1 != parent2:
                # Get the size of the clusters before union
                size1 = uf.get_cluster_weight(bond[0])
                size2 = uf.get_cluster_weight(bond[1])

                # Union the nodes in the bond
                uf.union(bond[0], bond[1])

                # Get the size of the updated cluster
                cluster_size = uf.get_cluster_weight(bond[0])

                # Update the largest cluster size and its change
                if cluster_size > lcs[t]:
                    lcs[t+1] = cluster_size
                else:
                    lcs[t+1] = lcs[t]
                # Update the entropy and its change based on the sizes of the clusters
                epsilon = np.finfo(np.float64).eps
                entropy[t+1] = entropy[t] + size1*np.log(size1 + epsilon) + size2*np.log(size2 + epsilon) - cluster_size*np.log(cluster_size + epsilon)

            else:
                # Union the nodes in the bond
                uf.union(bond[0], bond[1])
                
                # If they were the same, the cluster size and entropy remains the same
                lcs[t+1] = lcs[t]
                entropy[t+1] = entropy[t]

            # If the largest cluster size is equal to total areas of all nodes,
            # we don't need to continue
            if abs(lcs[t+1] - 1.0) < 0.000001:
                # Fill the remaining arrays with the last values
                lcs[t+2:] = lcs[t+1]
                entropy[t+2:] = entropy[t+1]

                # reutrn the results
                return {
                    'lcs': lcs,
                    'entropy': entropy,
                }
        # If the loop completes without early return, return the arrays anyway
        return {
            'lcs': lcs,
            'entropy': entropy,
        }

    # def _bond_percolation_thermodynamic(self):
    #     """
    #     Perform bond percolation to extract thermodynamic properties using
    #     a functional Union-Find approach. Extracts:
    #     - Largest Cluster Size (LCS)
    #     - Shannon Entropy (H)
    #     """
    #     shuffled_bonds = self._shuffle_bonds(self.all_bonds)

    #     # Initialize Union-Find data structures
    #     parent, rank, weights = uf_make(self.nodes, self.norm_areas)

    #     # Pre-allocate results
    #     lcs = np.zeros(self.num_bonds + 1, dtype=np.float64)
    #     entropy = np.zeros(self.num_bonds + 1, dtype=np.float64)

    #     # Initial values
    #     lcs[0] = np.max(self.norm_areas)
    #     epsilon = np.finfo(np.float64).eps
    #     entropy[0] = -np.sum(self.norm_areas * np.log(self.norm_areas + epsilon))

    #     for t, (u, v) in enumerate(shuffled_bonds):
    #         root_u = uf_find(parent, u)
    #         root_v = uf_find(parent, v)

    #         if root_u != root_v:
    #             size_u = weights[root_u]
    #             size_v = weights[root_v]

    #             uf_union(parent, rank, weights, u, v)

    #             new_root = uf_find(parent, u)
    #             new_size = weights[new_root]

    #             # Update LCS
    #             if new_size > lcs[t]:
    #                 lcs[t + 1] = new_size
    #             else:
    #                 lcs[t + 1] = lcs[t]

    #             # Update entropy
    #             entropy[t + 1] = (
    #                 entropy[t]
    #                 + size_u * np.log(size_u + epsilon)
    #                 + size_v * np.log(size_v + epsilon)
    #                 - new_size * np.log(new_size + epsilon)
    #             )
    #         else:
    #             # Redundant union
    #             uf_union(parent, rank, weights, u, v)
    #             lcs[t + 1] = lcs[t]
    #             entropy[t + 1] = entropy[t]

    #         # Early stopping if percolation completed
    #         if abs(lcs[t + 1] - 1.0) < 1e-5:
    #             lcs[t + 2:] = lcs[t + 1]
    #             entropy[t + 2:] = entropy[t + 1]
    #             return {
    #                 "lcs": lcs,
    #                 "entropy": entropy,
    #             }

    #     return {
    #         "lcs": lcs,
    #         "entropy": entropy,
    #     }
    
    def multiple_bond_percolation_thermodynamic(self, n: int = 1000, prob_points: int = 1000) -> dict:
        """Perform thermodynamic percolation n times in parallel.
        Arguments:
        n: Number of percolation runs to perform.
        num_processes: Number of parallel processes to use.
        prob_points: Number of points in the probability space to calculate the results.
        Returns:
        A dictionary containing the following keys:
        - 'order_param': Canonical order parameter <Q>(p) for the system.
        - 'entropy': Canonical entropy S(p) for the system.
        - 'p_points': The probability points used for the calculations.
        - 'susceptibility': Susceptibility of the system.
        - 'specific_heat': Specific heat of the system.
        - 'binder_cumulant': Binder cumulant of the system.
        """
        # warm_up()  # Warm up the Numba JIT compilation

        results_sum = {}

        # Add necessary keys to results dictionary
        results_sum['rlcs'] = np.zeros(self.num_bonds+1) # Relative largest cluster size
        results_sum['entropy'] = np.zeros(self.num_bonds+1)
        results_sum['rlcs_squared'] = np.zeros(self.num_bonds+1)
        results_sum['rlcs_fourth'] = np.zeros(self.num_bonds+1)

        for _ in range(n):
            try:
                result = self._bond_percolation_thermodynamic()
                # Process the results
                rel_largest_cluster_size = result['lcs']  # type: ignore
                results_sum['rlcs'] += rel_largest_cluster_size
                results_sum['entropy'] += result['entropy']  # type: ignore
                results_sum['rlcs_squared'] += rel_largest_cluster_size ** 2
                results_sum['rlcs_fourth'] += rel_largest_cluster_size ** 4
            except Exception as e:
                print(f"Error during percolation: {e}")

        # Average the results
        for key in results_sum.keys():
            results_sum[key] /= n  # Results_sum now contains the average of the results

        # Apply convolution and get results
        epsilon = 1e-15  # Epsilon to avoid numerical issues
        # Create probability points from epsilon to 1-epsilon
        p_points = np.linspace(epsilon, 1 - epsilon, prob_points)

        results = {}
        results['order_param'] = convolution(results_sum['rlcs'], self.num_bonds, p_points)
        results['entropy'] = convolution(results_sum['entropy'], self.num_bonds, p_points)
        results['p_points'] = p_points

        # Calculate susceptibility, specific heat, and Binder cumulant
        # Susceptibility is the derivative of the order parameter with respect to p
        dp = p_points[1] - p_points[0] # We have uniform spacing
        results['susceptibility'] = np.gradient(results['order_param'], dp)

        # Specific heat is the derivative of entropy with respect to T
        # and multiplied by T (Here T is 1-p)
        results['specific_heat'] = -np.gradient(results['entropy'], dp) * (1 - p_points)

        # Binder cumulant is defined as 1 - <Q^4> / (3 * <Q^2>^2)
        order_squared = convolution(results_sum['rlcs_squared'], self.num_bonds, p_points)
        order_fourth = convolution(results_sum['rlcs_fourth'], self.num_bonds, p_points)
        results['binder_cumulant'] = 1 - (order_fourth / (3 * order_squared ** 2))

        return results
