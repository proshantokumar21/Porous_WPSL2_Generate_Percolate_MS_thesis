# distutils: language = c++
# distutils: sources = unionfind.cpp

from libcpp.vector cimport vector
import numpy as np
cimport numpy as np

cdef extern from "unionfind.hpp" namespace "":
    cdef cppclass UnionFindCpp "UnionFind":
        UnionFindCpp(int size, const vector[double]& weights)
        int find(int x)
        bint unite(int x, int y)
        double get_weight(int x)
        bint connected(int x, int y)
        const vector[int]& parents()
        const vector[int]& ranks()
        const vector[double]& weights_arr()

cdef class UnionFind:
    cdef UnionFindCpp* thisptr
    cdef int _n_elements

    def __cinit__(self, int n, np.ndarray[np.float64_t, ndim=1] initial_weights):
        if not isinstance(initial_weights, np.ndarray):
            raise TypeError("initial_weights must be a NumPy array")
        if initial_weights.ndim != 1 or initial_weights.dtype != np.float64:
            raise ValueError("initial_weights must be a 1D NumPy array of float64.")
        if len(initial_weights) != n:
            raise ValueError(f"Length of initial_weights ({len(initial_weights)}) must match n ({n}).")

        cdef vector[double] weights_vec
        for i in range(n):
            weights_vec.push_back(initial_weights[i])
        self.thisptr = new UnionFindCpp(n, weights_vec)
        self._n_elements = n

    def __dealloc__(self):
        del self.thisptr

    def find(self, int i):
        if not (0 <= i < self._n_elements):
            raise IndexError(f"Element index {i} is out of bounds (0 to {self._n_elements - 1}).")
        return self.thisptr.find(i)

    def union(self, int i, int j):
        if not (0 <= i < self._n_elements):
            raise IndexError(f"Element index {i} is out of bounds (0 to {self._n_elements - 1}).")
        if not (0 <= j < self._n_elements):
            raise IndexError(f"Element index {j} is out of bounds (0 to {self._n_elements - 1}).")
        return self.thisptr.unite(i, j)

    def get_cluster_weight(self, int i):
        if not (0 <= i < self._n_elements):
            raise IndexError(f"Element index {i} is out of bounds (0 to {self._n_elements - 1}).")
        return self.thisptr.get_weight(i)

    def connected(self, int i, int j):
        if not (0 <= i < self._n_elements):
            raise IndexError(f"Element index {i} is out of bounds (0 to {self._n_elements - 1}).")
        if not (0 <= j < self._n_elements):
            raise IndexError(f"Element index {j} is out of bounds (0 to {self._n_elements - 1}).")
        return self.thisptr.connected(i, j)

    @property
    def num_elements(self):
        return self._n_elements

    @property
    def parent_array(self):
        cdef vector[int] v = self.thisptr.parents()
        cdef list result = []
        cdef int i
        for i in range(v.size()):
            result.append(v[i])
        return np.array(result, dtype=np.int32)

    @property
    def rank_array(self):
        cdef vector[int] v = self.thisptr.ranks()
        cdef list result = []
        cdef int i
        for i in range(v.size()):
            result.append(v[i])
        return np.array(result, dtype=np.int32)

    @property
    def weights_array(self):
        cdef vector[double] v = self.thisptr.weights_arr()
        cdef list result = []
        cdef int i
        for i in range(v.size()):
            result.append(v[i])
        return np.array(result, dtype=np.float64)
