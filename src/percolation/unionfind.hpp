// unionfind.hpp
#ifndef UNIONFIND_HPP
#define UNIONFIND_HPP

#pragma once

#include <vector>

class UnionFind {
public:
    UnionFind(int size, const std::vector<double>& weights);
    int find(int x);
    bool unite(int x, int y);
    double get_weight(int x);
    bool connected(int x, int y);
    const std::vector<int>& parents() const;
    const std::vector<int>& ranks() const;
    const std::vector<double>& weights_arr() const;

private:
    std::vector<int> parent;
    std::vector<int> rank;
    std::vector<double> weight;
};

#endif
