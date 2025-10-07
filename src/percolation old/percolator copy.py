"""
This module implements the Percolator class. It performs percolation using the Newman-Ziff algorithm.
"""
from typing import List, Tuple
import os
import pickle
import gzip
import numpy as np
from networkx.utils import UnionFind
from scipy.special import gammaln, comb
import numba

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
@numba.jit(nopython=True, parallel=True, cache=True)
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
    # Choose method based on problem size
    if len(p_values) > 1000 and N < 10000:
        return convolution_parallel(Q, N, p_values, LOG_N_FACTORIAL)
    elif N < 50000:
        return convolution_vectorized(Q, N, p_values, LOG_N_FACTORIAL)
    else:
        return convolution_numba(Q, N, p_values, LOG_N_FACTORIAL)
    

LOG_N_FACTORIAL = load_log_n_factorial()

class Percolator:
    """
    Percolator class to perform percolation using the Newman-Ziff algorithm.
    """
    def __init__(self, lattice_data: str):
        self.lattice_info = self._input_lattice(lattice_data)
        self.nodes = self.lattice_info['lattice_size']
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
    
    def bond_percolation_first_span(self) -> float: # type: ignore
        """Perform percolation upto the first spanning cluster using the Newman-Ziff algorithm."""

        # Shuffle the bonds
        shuffled_bonds = self._shuffle_bonds(self.bonds)

        # Create a Union Find structure to detect left-right spanning clusters
        uf_left_right = UnionFind(range(self.nodes))
        # Assign same root node to all left boundary nodes
        for node in self.left_boundary[1:]:
            uf_left_right.union(self.left_boundary[0], node)
        # Assign same root node to all right boundary nodes
        for node in self.right_boundary[1:]:
            uf_left_right.union(self.right_boundary[0], node)

        # Create a Union Find structure to detect bottom-top spanning clusters
        uf_bottom_top = UnionFind(range(self.nodes))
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
            
    def multiple_bond_percolation_first_span(self, n: int = 1000) -> List[float]:
        """Perform spanning cluster percolation n times in parallel."""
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
            here, mu_i=s_i / Σ s_i, where s_i is the size(area) of the i-th cluster.
        """
        # Shuffle the bonds
        shuffled_bonds = self._shuffle_bonds(self.all_bonds)

        # Create a Union Find structure to extract thermodynamic properties
        uf = UnionFind(range(self.nodes))

        # Assign area as weights to each node in the Union Find structure
        for i, area in enumerate(self.norm_areas):
            uf.weights[i] = np.float64(area)

        # Initialize numpy arrays to store properties
        lcs = np.zeros(self.num_bonds+1, dtype=np.float64) # Largest cluster size
        entropy = np.zeros(self.num_bonds+1, dtype=np.float64) # Boltzmann entropy (not normalized)

        # Initialize the first entry for LCS, and entropy
        lcs[0] = max(self.norm_areas)  # The largest cluster size starts as the largest area
        epsilon = np.finfo(np.float64).eps
        entropy[0] = -np.sum(self.norm_areas * np.log(self.norm_areas + epsilon))

        # Start percolation process
        for t, bond in enumerate(shuffled_bonds):

            # Get the roots of the nodes in the bond we are connecting
            parent1 = uf[bond[0]]
            parent2 = uf[bond[1]]

            # Get the size of the clusters before union
            size1 = uf.weights[parent1]
            size2 = uf.weights[parent2]

            # Union the nodes in the bond
            uf.union(bond[0], bond[1])

            # Get the root of the updated cluster
            root = uf[bond[0]]

            # Get the size of the updated cluster
            cluster_size = uf.weights[root]

            # If the parent nodes were different, we have merged two clusters
            if parent1 != parent2:
                # Update the largest cluster size and its change
                if cluster_size > lcs[t]:
                    lcs[t+1] = cluster_size
                else:
                    lcs[t+1] = lcs[t]
                # Update the entropy and its change based on the sizes of the clusters
                epsilon = np.finfo(np.float64).eps
                entropy[t+1] = entropy[t] + size1*np.log(size1 + epsilon) + size2*np.log(size2 + epsilon) - cluster_size*np.log(cluster_size + epsilon)

            else:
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
