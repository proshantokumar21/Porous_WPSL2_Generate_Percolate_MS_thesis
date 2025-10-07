// unionfind.cpp
#include "unionfind.hpp"

UnionFind::UnionFind(int n, const std::vector<double>& weights) {
    parent.resize(n);
    rank.assign(n, 0);
    weight = weights;
    for (int i = 0; i < n; ++i) parent[i] = i;
}

int UnionFind::find(int x) {
    if (parent[x] != x) parent[x] = find(parent[x]);
    return parent[x];
}

bool UnionFind::unite(int x, int y) {
    int rx = find(x), ry = find(y);
    if (rx == ry) return false;
    if (rank[rx] < rank[ry]) {
        parent[rx] = ry;
        weight[ry] += weight[rx];
    } else {
        parent[ry] = rx;
        weight[rx] += weight[ry];
        if (rank[rx] == rank[ry]) rank[rx]++;
    }
    return true;
}

double UnionFind::get_weight(int x) {
    return weight[find(x)];
}

bool UnionFind::connected(int x, int y) {
    return find(x) == find(y);
}

const std::vector<int>& UnionFind::parents() const { return parent; }
const std::vector<int>& UnionFind::ranks() const { return rank; }
const std::vector<double>& UnionFind::weights_arr() const { return weight; }
