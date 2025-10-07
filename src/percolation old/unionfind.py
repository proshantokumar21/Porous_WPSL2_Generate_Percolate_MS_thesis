import numpy as np
import numba

# Numba-jitted function to initialize the Union-Find data structures
@numba.jit(nopython=True, cache=False)  # Disable cache to avoid multiprocessing conflicts
def _make_set_numba(n: int, initial_weights: np.ndarray) -> (np.ndarray, np.ndarray, np.ndarray):
    """
    Initializes parent, rank, and weights arrays for the Union-Find structure.

    Args:
        n (int): The number of elements/nodes.
        initial_weights (np.ndarray): A 1D NumPy array of initial weights (float64)
                                      for each node. Its length must be 'n'.

    Returns:
        tuple: A tuple containing (parent_array, rank_array, weights_array).
               - parent_array (np.ndarray): Stores the parent of each element.
                                            Initially, each element is its own parent.
               - rank_array (np.ndarray): Stores the rank (or approximate height)
                                          of each tree. Used for union by rank.
                                          Initially, all ranks are 0.
               - weights_array (np.ndarray): Stores the sum of weights for each cluster,
                                             maintained at the root of the cluster.
                                             Initially, each element's weight is its own.
    """
    # Initialize parent array: each element is its own parent
    parent = np.arange(n, dtype=np.int64)
    # Initialize rank array: all ranks are 0
    rank = np.zeros(n, dtype=np.int64)
    # Initialize weights array: create an empty array of float64 and then copy data
    weights = np.empty(n, dtype=np.float64)
    weights[:] = initial_weights[:]
    return parent, rank, weights

# Numba-jitted function for the 'find' operation with path compression
@numba.jit(nopython=True, cache=False)  # Disable cache to avoid multiprocessing conflicts
def _find_numba(parent: np.ndarray, i: int) -> int:
    """
    Finds the representative (root) of the set containing element 'i'
    with path compression.

    Args:
        parent (np.ndarray): The parent array of the Union-Find structure.
        i (int): The element whose set representative is to be found.

    Returns:
        int: The root of the set containing element 'i'.
    """
    # If 'i' is not the root of its set, recursively find the root and apply path compression
    if parent[i] == i:
        return i
    # Path compression: make 'i' directly point to its root
    parent[i] = _find_numba(parent, parent[i])
    return parent[i]

# Numba-jitted function for the 'union' operation with union by rank and weight update
@numba.jit(nopython=True, cache=False)  # Disable cache to avoid multiprocessing conflicts
def _union_numba(parent: np.ndarray, rank: np.ndarray, weights: np.ndarray, i: int, j: int) -> bool:
    """
    Unites the sets containing elements 'i' and 'j' using union by rank
    and updates the combined weight at the root of the new set.

    Args:
        parent (np.ndarray): The parent array.
        rank (np.ndarray): The rank array.
        weights (np.ndarray): The weights array, storing cluster weights at roots.
        i (int): The first element.
        j (int): The second element.

    Returns:
        bool: True if a union occurred (i.e., 'i' and 'j' were in different sets),
              False otherwise.
    """
    root_i = _find_numba(parent, i)
    root_j = _find_numba(parent, j)

    # If already in the same set, do nothing
    if root_i == root_j:
        return False

    # Union by rank: attach the smaller rank tree under the root of the larger rank tree
    if rank[root_i] < rank[root_j]:
        parent[root_i] = root_j
        weights[root_j] += weights[root_i] # Add weight of i's cluster to j's
    elif rank[root_i] > rank[root_j]:
        parent[root_j] = root_i
        weights[root_i] += weights[root_j] # Add weight of j's cluster to i's
    else:
        # Ranks are equal, choose one as root and increment its rank
        parent[root_j] = root_i
        rank[root_i] += 1
        weights[root_i] += weights[root_j] # Add weight of j's cluster to i's

    return True # Union occurred

class UnionFind:
    """
    An efficient Union-Find data structure implemented using Numba
    for speed, supporting path compression, union by rank, and
    maintaining a sum of weights for each disjoint set.
    """
    def __init__(self, n: int, initial_weights: np.ndarray):
        """
        Initializes the Union-Find structure.

        Args:
            n (int): The number of elements/nodes (0 to n-1).
            initial_weights (np.ndarray): A 1D NumPy array of initial float64
                                          weights for each node. Its length must be 'n'.
        """
        if not isinstance(n, int) or n < 0:
            raise ValueError("Number of elements 'n' must be a non-negative integer.")
        if not isinstance(initial_weights, np.ndarray) or initial_weights.ndim != 1 or initial_weights.dtype != np.float64:
            raise ValueError("initial_weights must be a 1D NumPy array of float64.")
        if len(initial_weights) != n:
            raise ValueError(f"Length of initial_weights ({len(initial_weights)}) must match n ({n}).")

        # Initialize the underlying NumPy arrays using the Numba function
        self._parent, self._rank, self._weights = _make_set_numba(n, initial_weights)
        self._n_elements = n

    def find(self, i: int) -> int:
        """
        Finds the representative (root) of the set containing element 'i'.

        Args:
            i (int): The element whose set representative is to be found.

        Returns:
            int: The root of the set containing element 'i'.
        
        Raises:
            IndexError: If 'i' is out of bounds.
        """
        if not (0 <= i < self._n_elements):
            raise IndexError(f"Element index {i} is out of bounds (0 to {self._n_elements - 1}).")
        return _find_numba(self._parent, i)

    def union(self, i: int, j: int) -> bool:
        """
        Unites the sets containing elements 'i' and 'j'.

        Args:
            i (int): The first element.
            j (int): The second element.

        Returns:
            bool: True if a union occurred (i.e., 'i' and 'j' were in different sets),
                  False otherwise.
        
        Raises:
            IndexError: If 'i' or 'j' is out of bounds.
        """
        if not (0 <= i < self._n_elements):
            raise IndexError(f"Element index {i} is out of bounds (0 to {self._n_elements - 1}).")
        if not (0 <= j < self._n_elements):
            raise IndexError(f"Element index {j} is out of bounds (0 to {self._n_elements - 1}).")
        return _union_numba(self._parent, self._rank, self._weights, i, j)

    def get_cluster_weight(self, i: int) -> float:
        """
        Gets the total weight of the cluster to which element 'i' belongs.

        Args:
            i (int): The element whose cluster weight is to be retrieved.

        Returns:
            float: The total weight of the cluster.

        Raises:
            IndexError: If 'i' is out of bounds.
        """
        if not (0 <= i < self._n_elements):
            raise IndexError(f"Element index {i} is out of bounds (0 to {self._n_elements - 1}).")
        root = _find_numba(self._parent, i)
        return self._weights[root]

    def connected(self, i: int, j: int) -> bool:
        """
        Checks if elements 'i' and 'j' are in the same set (connected).

        Args:
            i (int): The first element.
            j (int): The second element.

        Returns:
            bool: True if 'i' and 'j' are in the same set, False otherwise.
        
        Raises:
            IndexError: If 'i' or 'j' is out of bounds.
        """
        if not (0 <= i < self._n_elements):
            raise IndexError(f"Element index {i} is out of bounds (0 to {self._n_elements - 1}).")
        if not (0 <= j < self._n_elements):
            raise IndexError(f"Element index {j} is out of bounds (0 to {self._n_elements - 1}).")
        return _find_numba(self._parent, i) == _find_numba(self._parent, j)

    @property
    def num_elements(self) -> int:
        """Returns the total number of elements in the Union-Find structure."""
        return self._n_elements

    @property
    def parent_array(self) -> np.ndarray:
        """Returns the internal parent array (for inspection, use with caution)."""
        return self._parent

    @property
    def rank_array(self) -> np.ndarray:
        """Returns the internal rank array (for inspection, use with caution)."""
        return self._rank

    @property
    def weights_array(self) -> np.ndarray:
        """Returns the internal weights array (for inspection, use with caution)."""
        return self._weights
